#pragma once

#include "kernels.cuh"
#include "storage.cuh"
#include <algorithm>
#include <tuple>
#include "loader.h"

namespace fastnano {

// Allocate each tensor at its final address before scheduling reads.
class Checkpoint {
    Storage &gpu;
    Reader reader;
    struct Conversion { BF *out; int count; size_t offset; };
    std::vector<Conversion> conversions;
    std::vector<std::tuple<std::string,int,int>> scales;
    size_t scaleCount = 0;
    int primary = 0, peer = -1;
    BF *coldBase = nullptr;
    int coldLayer = 0;

    void copy(const std::string &name, void *out, const char *dtype, int rows, int cols = 0,
              bool host = false, int part = -1) {
        reader.tensor(name, out, dtype, rows, cols, host ? -1 : (part == 1 ? peer : primary), part);
    }

    void matrix(const std::string &name, BF *out, int rows, int cols, bool mx) {
        copy(name + ".weight", out, "BF16", rows, cols);
        if (mx) {
            conversions.push_back({out, rows * cols, scaleCount});
            scales.emplace_back(name + ".qscale_weight", rows, cols / 32);
            scaleCount += size_t(rows) * cols / 32;
        }
    }

    Connection connection(const std::string &prefix, const std::string &branch) {
        std::string base = prefix + branch + "_connection.";
        return {bf(base + "reader.read_logit", Streams), bf(prefix + branch + "_norm.weight", Hidden),
                bf(base + "writer.write_logit", Streams),
                bf(base + "writer.discount.retention_logit", Streams)};
    }

    void expertProjections(Layer &l, const std::string &p, bool draft) {
        l.shortcut = {draft ? nullptr : bf(p + "shortcut_moe_reader.read_logit", Streams),
                      bf(p + "shortcut_moe_pre_norm.weight", Hidden)};
        l.gateDown = gpu.make<BF>((Experts + Latent) * Hidden);
        matrix(p + "gate", l.gateDown, Experts, Hidden, false);
        matrix(p + "routed_expert_down_proj", l.gateDown + Experts * Hidden, Latent, Hidden, false);
        l.raise = bf(p + "routed_expert_up_proj.weight", Hidden, Latent);
        l.latentNorm = bf(p + "routed_expert_norm.weight", Latent);
        l.routerBias = gpu.make<float>(Experts);
        copy(p + "router_biases", l.routerBias, "F32", Experts);
    }

public:
    BF *vocabShard(Storage &owner, int rank) {
        auto out = owner.make<BF>(size_t(Vocab / 2) * Hidden);
        copy("output.weight", out, "BF16", Vocab, Hidden, false, rank);
        return out;
    }

    Connection boundary(int layer) {
        return connection("layers." + std::to_string(layer) + ".", "ffn");
    }

    // Read each tensor once. TP splits complete output rows into adjacent
    // records, ready for a cache miss without further repacking.
    void experts(Layer &l, int layer, bool hybrid) {
        std::string p = layer < 0 ? "mtp_layers.0.experts." : "layers." + std::to_string(layer) + ".experts.";
        Expert *host = nullptr;
        if (hybrid) {
            auto &records = gpu.host(Experts * ExpertBytes);
            host = static_cast<Expert *>(records.Host());
            l.backing = static_cast<const Expert *>(records.Device());
        }
        for (int i = 0; i < Experts; ++i) {
            auto base = p + std::to_string(i);
            auto schedule = [&](auto &rec, int part) {
                copy(base + ".w1.weight", rec.w1, "U8", ExpertDim, Latent / 2, host, part);
                copy(base + ".w2.weight", rec.w2, "U8", Latent, ExpertDim / 2, host, part);
                copy(base + ".w1.weight_scale", rec.s1, "U8", ExpertDim, Latent / 32, host, part);
                copy(base + ".w2.weight_scale", rec.s2, "U8", Latent, ExpertDim / 32, host, part);
            };
            if (!l.localShard) schedule(host ? host[i] : l.expert(i), -1);
            else for (int r = 0; r < 2; ++r) {
                auto *target = host ? reinterpret_cast<Shard *>(host+i)+r
                                    : (r ? l.peerShard : l.localShard)+i*l.expertStride;
                schedule(*target, r);
            }
        }
    }

    void finish(int threads) {
        Storage scratch;
        float *all = scratch.make<float>(scaleCount);
        for (size_t i = 0; i < scales.size(); ++i) {
            auto &[name, rows, cols] = scales[i];
            copy(name, all + conversions[i].offset, "F32", rows, cols);
        }
        reader.finish(threads);
        for (auto &op : conversions)
            ConvertMX8<<<(op.count + 255)/256, 256>>>(op.out, all + op.offset, op.count);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
    }

    Checkpoint(Storage &gpu, const std::string &dir, int other) : gpu(gpu), reader(dir), peer(other) {
        check(cudaGetDevice(&primary));
    }

    BF *bf(const std::string &name, int rows, int cols = 0) {
        auto x = gpu.make<BF>(size_t(rows) * (cols ? cols : 1));
        copy(name, x, "BF16", rows, cols);
        return x;
    }

    BF *draftProjection() {
        auto out = gpu.make<BF>(2 * Hidden * Hidden);
        matrix("mtp_linear", out, Hidden, 2 * Hidden, true);
        return out;
    }

    Layer load(int i, int capacity, int hot, int sparseLayers, int indexBatch = 1) {
        Layer l{};
        bool draft = i == -1;
        std::string p = draft ? "mtp_layers.0." : "layers." + std::to_string(i) + ".";
        auto a = p + "attention.";
        if (draft) l.mixer.norm = bf(p + "attention_norm.weight", Hidden);
        else l.mixer = connection(p, "attention");
        bool delta = !draft && Pattern[i] == 'M';
        l.project = gpu.make<BF>((delta ? GDP : Sparse) * Hidden);
        BF *next = l.project;
        auto proj = [&](const char *name, int n, bool mx = false) {
            matrix(a + name, next, n, Hidden, mx);
            next += n * Hidden;
        };
        if (delta) {
            proj("wq", Q);
            proj("wk", Keys);
            proj("wv", Values);
            proj("wo_gate", Heads * V);
            proj("w_decay", Heads);
            proj("w_beta", Heads * Steps);
            l.filter = gpu.make<BF>(Conv * 4);
            copy(a + "q_conv1d.weight", l.filter, "BF16", Q, 4);
            copy(a + "k_conv1d.weight", l.filter + Q * 4, "BF16", Keys, 4);
            copy(a + "v_conv1d.weight", l.filter + (Q + Keys) * 4, "BF16", Values, 4);
            l.aLog = bf(a + "decay.A_log", Heads);
            l.bias = bf(a + "decay.dt_bias", Heads);
            l.oNorm = bf(a + "o_norm.weight", Heads * V);
            l.state = gpu.make<float>(Heads * V * K);
            l.history = gpu.make<BF>(Conv * 3);
        } else {
            proj("wq", Queries, true);
            proj("wk", Head, true);
            proj("wv", Head, true);
            proj("indexer.wq_b", 4 * Index, true);
            proj("indexer.wk", Index);
            proj("indexer.weights_proj", 4);
            l.indexQNorm = bf(a + "indexer.q_input_norm.weight", Hidden);
            l.indexQBias = bf(a + "indexer.q_input_norm.bias", Hidden);
            l.indexKNorm = bf(a + "indexer.k_norm.weight", Index);
            l.indexKBias = bf(a + "indexer.k_norm.bias", Index);
            l.hot = hot;
            l.index = gpu.make<BF>(size_t(capacity) * indexBatch * Index);
            if (hot < capacity) {
                size_t stride = size_t(capacity - hot) * 2 * Head;
                if (!coldBase) {
                    coldBase = static_cast<BF *>(gpu.host(sparseLayers * stride * sizeof(BF)).Device());
                }
                require(coldLayer < sparseLayers, "unexpected sparse layer count");
                l.cold = coldBase + coldLayer++ * stride;
            }
        }
        int dim = delta ? Heads * V : Queries;
        l.output = gpu.make<BF>(Hidden * dim);
        matrix(a + "wo", l.output, Hidden, dim, !delta);
        char ffn = draft ? 'E' : Pattern[i + 1];
        if (ffn == 'E' || ffn == '-') {
            bool moe = ffn == 'E';
            // Expert tensors live under the mixer sublayer, dense FFNs under
            // the next numbered sublayer in the Megatron checkpoint.
            if (moe) expertProjections(l, p, draft);
            else p = "layers." + std::to_string(i + 1) + ".";
            if (draft) l.ffn.norm = bf(p + "ffn_norm.weight", Hidden);
            else l.ffn = connection(p, "ffn");
            auto base = p + (moe ? "shared_experts." : "ffn.ffn.");
            int d = moe ? ExpertDim : DenseDim;
            l.up = gpu.make<BF>(Hidden * d);
            l.down = gpu.make<BF>(Hidden * d);
            matrix(base + "w1", l.up, d, Hidden, true);
            matrix(base + "w2", l.down, Hidden, d, true);
        }
        return l;
    }
};

} // namespace fastnano
