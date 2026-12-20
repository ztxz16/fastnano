#pragma once

#include "batch.cuh"
#include "storage.cuh"
#include <algorithm>
#include <tuple>
#include "loader.h"

namespace fastnano {

// Allocate each tensor at its final address before scheduling reads.
class Checkpoint {
    Storage &gpu;
    Reader reader;
    int readers;
    bool deferExperts;
    struct ColdLayer {
        Layer *layer;
        cuda::MappedHostBuffer *records;
        std::string prefix;
        std::vector<int> order;
    };
    std::vector<ColdLayer> pending;
    struct Conversion { BF *out; int count; size_t offset; int part; };
    std::vector<Conversion> conversions;
    std::vector<std::tuple<std::string,int,int>> scales;
    size_t scaleCount[2]{};
    Storage *densePeer = nullptr;
    int primary = 0, peer = -1;
    BF *coldBase = nullptr;
    int coldLayer = 0;

    void copy(const std::string &name, void *out, const char *dtype, int rows, int cols = 0,
              bool host = false, int part = -1) {
        reader.tensor(name, out, dtype, rows, cols, host ? -1 : (part == 1 ? peer : primary), part);
    }

    void matrix(const std::string &name, BF *out, int rows, int cols, bool mx, int part = -1) {
        copy(name + ".weight", out, "BF16", rows, cols, false, part);
        if (mx) {
            int count = rows * cols / (part < 0 ? 1 : 2);
            auto &offset = scaleCount[part == 1];
            conversions.push_back({out, count, offset, part});
            scales.emplace_back(name + ".qscale_weight", rows, cols / 32);
            offset += count / 32;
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

    void readExpert(const std::string &base, Expert *row, int device) {
        reader.tensor(base + ".w1.weight", row->w1, "U8", ExpertDim, Latent / 2, device);
        reader.tensor(base + ".w2.weight", row->w2, "U8", Latent, ExpertDim / 2, device);
        reader.tensor(base + ".w1.weight_scale", row->s1, "U8", ExpertDim, Latent / 32, device);
        reader.tensor(base + ".w2.weight_scale", row->s2, "U8", Latent, ExpertDim / 32, device);
    }

    // Reader threads have finished writing the final host ranges. Some
    // drivers accept registration but cannot map every segment contiguously.
    // Release the failed mapping before retrying just its cold rows.
    void pinExperts() {
        for (auto &[layer, records, prefix, order] : pending) {
            if (records->Register() != cudaSuccess) {
                check(records->Allocate((Experts - layer->residentSlots) * ExpertBytes));
                auto *host = static_cast<Expert *>(records->Host());
                for (int i = layer->residentSlots; i < Experts; ++i) {
                    int key = order.empty() ? i : order[i - layer->residentSlots];
                    readExpert(prefix + std::to_string(key), host + (i - layer->residentSlots), -1);
                }
            }
            layer->backing = static_cast<Expert *>(records->Device());
        }
        pending.clear();
    }

public:
    void split(Storage &storage) { densePeer = &storage; }

    BF *embedding(bool mapped) {
        if (!densePeer && !mapped) return bf("tok_embeddings.weight", Vocab, Hidden);
        // Read only the selected rows over PCIe. Leave VRAM for the expert pool.
        auto &buf = gpu.host(size_t(Vocab) * Hidden * sizeof(BF));
        copy("tok_embeddings.weight", buf.Host(), "BF16", Vocab, Hidden, true);
        return static_cast<BF *>(buf.Device());
    }

    PackedRows packRows(Storage &owner, Storage &tmp, const unsigned short *input, int rows) {
        auto masks = tmp.make<PackedRows::Row>(rows);
        InspectVocab<<<rows, 256>>>(input, masks);
        check(cudaGetLastError());
        std::vector<PackedRows::Row> layout(rows);
        const size_t bytes = rows * sizeof(PackedRows::Row);
        check(cudaMemcpy(layout.data(), masks, bytes, cudaMemcpyDeviceToHost));
        unsigned units = 0;
        for (auto &row : layout) units = row.place(units);
        if (size_t(units) * 128 + bytes < size_t(rows) * Hidden * sizeof(BF)) {
            auto index = owner.make<PackedRows::Row>(rows);
            auto data = owner.make<unsigned>(units * 32);
            check(cudaMemcpy(index, layout.data(), bytes, cudaMemcpyHostToDevice));
            PackVocab<<<rows, PackedRows::Blocks * 32>>>(input, index, data);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(nullptr));
            return {nullptr, index, data};
        }
        return {};
    }

    VocabHead vocabShard(Storage &owner, int rank, const cudaDeviceProp &prop) {
        const int rows = rank < 0 ? Vocab : Vocab / 2;
        const size_t elements = size_t(rows) * Hidden;
        if (prop.major == 7 && prop.minor == 5) {
            // Load before allocating the expert pool. Only the final
            // representation is charged to the persistent memory budget.
            Storage tmp;
            auto input = tmp.make<unsigned short>(elements);
            copy("output.weight", input, "BF16", Vocab, Hidden, false, rank);
            reader.flush(readers);
            auto packed = packRows(owner, tmp, input, rows);
            if (packed.data) return packed;
        }
        auto out = owner.make<BF>(elements);
        copy("output.weight", out, "BF16", Vocab, Hidden, false, rank);
        return {out};
    }

    Connection boundary(int layer) {
        return connection("layers." + std::to_string(layer) + ".", "ffn");
    }

    // Read both projections directly into the rank that owns the expert.
    void experts(Layer &l, int layer, bool hybrid, const int *order = nullptr, Expert *host = nullptr) {
        std::string p = layer < 0 ? "mtp_layers.0.experts." : "layers." + std::to_string(layer) + ".experts.";
        if (hybrid) {
            // The main layer array is stable through finish(). Let the
            // readers fault in cold pages as they populate them, then pin
            // them once. Draft and shared records retain their eager maps.
            size_t bytes = (Experts - l.residentSlots) * ExpertBytes;
            auto &records = gpu.host(bytes, -1, 0, layer >= 0 && deferExperts);
            host = static_cast<Expert *>(records.Host());
            l.backing = static_cast<Expert *>(records.Device());
            if (!l.backing) {
                pending.push_back({&l, &records, p, {}});
                if (order) pending.back().order.assign(order + l.residentSlots, order + Experts);
            }
        }
        for (int i = 0; i < Experts; ++i) {
            auto base = p + std::to_string(order ? order[i] : i);
            bool cold = host && i >= l.residentSlots;
            auto *row = cold ? host + (i - l.residentSlots) : nullptr;
            int device = cold ? -1 : primary;
            if (!cold && l.placement.total) {
                int slot = l.placement.locate(i);
                if (slot < 0) device = peer;
                row = slot < 0 ? l.peerRecords + ~slot : l.records + slot;
            } else if (!cold) row = &l.expert(i);
            readExpert(base, row, device);
        }
    }

    void flush() { reader.flush(readers); }

    void finish(bool keepReader = false) {
        Storage scratch[2];
        float *all[2]{};
        for (int r = 0; r < 2; ++r) if (scaleCount[r]) {
            DeviceGuard guard(r ? peer : primary);
            all[r] = scratch[r].make<float>(scaleCount[r]);
        }
        for (size_t i = 0; i < scales.size(); ++i) {
            auto &[name, rows, cols] = scales[i];
            auto &op = conversions[i];
            copy(name, all[op.part == 1] + op.offset, "F32", rows, cols, false, op.part);
        }
        if (!pending.empty()) {
            flush();
            pinExperts();
        }
        if (keepReader) flush();
        else reader.finish(readers);
        for (int r = 0; r < 2; ++r) if (scaleCount[r]) {
            DeviceGuard guard(r ? peer : primary);
            for (auto &op : conversions) if ((op.part == 1) == r)
                ConvertMX8<<<(op.count + 255)/256, 256>>>(op.out, all[r] + op.offset, op.count);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(nullptr));
            scratch[r].clear();
            scaleCount[r] = 0;
        }
        conversions.clear();
        scales.clear();
    }

#if FASTNANO_SM7X == 75
    void compactRank(std::vector<Layer> &layers, Storage &owner, bool remote, bool projects) {
        Storage scratch;
        int *bad = scratch.make<int>(1);
        auto pack = [&](BF *&src, unsigned char *&dst, int rows, int cols) {
            const size_t bytes = packedBytes(rows, cols);
            dst = owner.make<unsigned char>(bytes);
            check(cudaMemset(bad, 0, sizeof(int)));
            int blocks = rows * cols / (8 * 256);
            PackDense<<<blocks, 256>>>(src, dst, rows, cols);
            ExpandDense<true><<<blocks, 256>>>(dst, src, rows, cols, 0, rows, bad);
            int failed;
            check(cudaMemcpy(&failed, bad, sizeof(int), cudaMemcpyDeviceToHost));
            if (failed) owner.release(dst, bytes);
            else owner.release(src, size_t(rows) * cols);
        };
        for (auto &l : layers) {
            if (l.state && projects) {
                Storage tmp;
                auto &matrix = remote ? l.peerKeys : l.project;
                auto &packed = remote ? l.packedKeys : l.packedProject;
                int rows = remote ? Keys : densePeer ? GDP - Keys : GDP;
                packed = packRows(owner, tmp, reinterpret_cast<unsigned short *>(matrix), rows);
                if (packed.data) owner.release(matrix, rows * Hidden);
            }
            auto &up = remote ? l.peerUp : l.up;
            if (!up) continue;
            int d = l.gateDown ? ExpertDim : DenseDim;
            int parts = densePeer ? 2 : 1;
            pack(up, remote ? l.peerUp8 : l.up8, d / parts, Hidden);
            pack(remote ? l.peerDown : l.down, remote ? l.peerDown8 : l.down8, Hidden / parts, d);
        }
    }

    void compact(std::vector<Layer> &layers, int workspace) {
        finish(true);
        compactRank(layers, gpu, false, densePeer || workspace == MaxPrefill);
        if (densePeer) {
            DeviceGuard guard(peer);
            compactRank(layers, *densePeer, true, true);
        }
    }
#endif

    Checkpoint(Storage &gpu, const std::string &dir, int other, int threads, bool defer)
        : gpu(gpu), reader(dir), readers(threads), deferExperts(defer), peer(other) {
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
        bool split = densePeer && !draft;
        l.project = gpu.make<BF>((delta ? GDP - (split ? Keys : 0) : Sparse) * Hidden);
        BF *next = l.project;
        auto proj = [&](const char *name, int n, bool mx = false) {
            matrix(a + name, next, n, Hidden, mx);
            next += n * Hidden;
        };
        if (delta) {
            proj("wq", Q);
            if (split) {
                DeviceGuard guard(peer);
                l.peerKeys = densePeer->make<BF>(Keys * Hidden);
                reader.tensor(a + "wk.weight", l.peerKeys, "BF16", Keys, Hidden, peer);
            } else proj("wk", Keys);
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
            auto loadPair = [&](Storage &owner, BF *&up, BF *&down, int part) {
                int count = Hidden * d / (split ? 2 : 1);
                up = owner.make<BF>(count);
                down = owner.make<BF>(count);
                matrix(base + "w1", up, d, Hidden, true, part);
                matrix(base + "w2", down, Hidden, d, true, part);
            };
            loadPair(gpu, l.up, l.down, split ? 0 : -1);
            if (split) {
                DeviceGuard guard(peer);
                loadPair(*densePeer, l.peerUp, l.peerDown, 1);
            }
        }
        return l;
    }
};

} // namespace fastnano
