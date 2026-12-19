// CUDA Graph runner for Mistral's consolidated Nano preview.
// Architecture: github.com/mistral/Mistral5-NemoChonk-Preview (16916ca).
#include "prefill.cuh"
#include "mtp.cuh"
#include "mtp_sampling.cuh"
#include "nano.h"
#include "adaptive_draft.h"

#include <algorithm>
#include <chrono>
#include <list>
#include <span>
#include <type_traits>
#include <map>
#include <cstring>
#include <mutex>

namespace nano95 {
using Lanes = std::span<const int>;

__device__ inline int warpMin(int x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

template<bool Shortlist = false>
__global__ void Greedy(Work w, int *choices = nullptr, float *peaks = nullptr, const Candidates *list = nullptr) {
    w.logits += blockIdx.x * Vocab;
    int size = Shortlist ? Common + list[blockIdx.x].size : Vocab;
    int t = threadIdx.x;
    float best = -CUDART_INF_F;
    int id = Vocab;
    for (int i = t; i < size; i += blockDim.x) {
        if (w.logits[i] > best) {
            best = w.logits[i];
            id = i;
        }
    }
    __shared__ float maxima[32];
    __shared__ int ids[32];
    float value = warpMax(best);
    int winner = warpMin(best == value ? id : Vocab);
    if (!(t & 31)) {
        maxima[t / 32] = value;
        ids[t / 32] = winner;
    }
    __syncthreads();
    if (t < 32) {
        value = warpMax(maxima[t]);
        winner = warpMin(maxima[t] == value ? ids[t] : Vocab);
        if (!t) {
            if constexpr (Shortlist)
                if (winner >= Common && winner < size) winner = list[blockIdx.x].ids[winner - Common];
            if (choices) choices[blockIdx.x] = winner;
            else w.tokens[*w.position] = winner;
        }
    }
    if (peaks) {
        __syncthreads();
        float peak = warpMax(maxima[t % 32]), mass = 0.f;
        for (int i = t; i < size; i += blockDim.x) mass += expf(w.logits[i] - peak);
        mass = blockSum(mass);
        if (!t) peaks[blockIdx.x] = 1.f / mass;
    }
}

// The split follows the 14th MoE. Transmit the pending residual update
// unchanged, so the next device uses exactly the same fused WideRead.
constexpr int Boundary = (Streams + 2) * Hidden;
template<bool Pack>
__global__ void PipelineBoundary(Work w, BF *wire) {
    int token = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Work row = w.row(token);
    BF *data = i < Streams * Hidden ? row.residual + i :
               i < (Streams + 1) * Hidden ? row.update + (i - Streams * Hidden) :
               row.extra + (i - (Streams + 1) * Hidden);
    if (Pack) {
        wire[token * Boundary + i] = *data;
        if (!token && !i && w.position) *w.position += gridDim.y;
    } else {
        *data = wire[token * Boundary + i];
    }
}

struct Graph {
    cudaGraphExec_t executable = nullptr;
    Graph() = default;
    Graph(const Graph &) = delete;
    Graph &operator=(const Graph &) = delete;
    Graph(Graph &&other) noexcept : executable(other.executable) { other.executable = nullptr; }
    ~Graph() { if (executable) cudaGraphExecDestroy(executable); }
};

struct Stream {
    cudaStream_t handle = nullptr;
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

// Only mutable sequence state is replicated. Weights, expert slots and
// temporary projections belong to the same ordered execution stream.
struct Sequence {
    Graph decode[2][2], prefill[2][2]; // [hybrid][long context]
    std::vector<Layer> layers;
    Rollback rollback{};
    int length = 0, reused = 0;
    int *position = nullptr, *tokens = nullptr;
    unsigned char *snapshot = nullptr;
    std::vector<int> prefix;
};

struct PrefixStorage {
    unsigned char *data = nullptr;
    bool pinned = false;
    void allocate(size_t bytes) {
        // Bound locked host memory, and keep pageable caching available
        // on systems with a low pinning limit.
        if (bytes <= (512ull << 20)) {
            if (cudaMallocHost(&data, bytes) == cudaSuccess) {
                pinned = true;
                return;
            }
            cudaGetLastError();
        }
        data = new unsigned char[bytes];
    }
    PrefixStorage() = default;
    PrefixStorage(const PrefixStorage &) = delete;
    PrefixStorage &operator=(const PrefixStorage &) = delete;
    ~PrefixStorage() {
        if (pinned) cudaFreeHost(data);
        else delete[] data;
    }
};

struct PrefixRecord {
    std::vector<int> ids;
    unsigned char *data = nullptr;
    size_t bytes = 0;
};

// Compare time per committed token at each concurrency, including proposal
// and rollback. Ignore the first sample for each path (graph construction).
struct BatchCost {
    struct Sample {
        double ms = 0, output = 0;
        int count = 0;
        void observe(double elapsed, int tokens) {
            if (++count == 1) return;
            // Track time and committed tokens with identical weights.
            // Averaging the ratios overprices rounds with few acceptances.
            if (ms) elapsed = std::min(elapsed, 2 * ms);
            double weight = 1. / std::min(count - 1, 20);
            ms += weight * (elapsed - ms);
            output += weight * (tokens - output);
        }
    } plain, speculative;

    bool usePlain() const {
        if (plain.count < 3) return true;
        if (speculative.count < 9) return false;
        // Recheck a rejected draft path sooner as the content changes.
        bool preferPlain = plain.ms * speculative.output < speculative.ms * plain.output;
        return (plain.count + speculative.count) % (preferPlain ? 8 : 32) ? preferPlain : !preferPlain;
    }
};

struct WorkspaceSize {
    size_t bytes = 0;
    template<class T> T *make(size_t count) {
        bytes += sizeof(T) * count;
        return nullptr;
    }
};

class Nano {
    std::unique_ptr<TensorParallel> tp;
    int rank = 0;
    int depth = 0;
    Draft draft{};
    Sampler sampler;
    AdaptiveDraftWindow windows[2][4];
    BatchCost costs[2][4];
    DraftStats counters{};
    std::map<uint64_t, Graph> batchGraphs;
    BF *debug = nullptr;
    // A decode round can overwrite at most 4 lanes x (3 drafts + 1) rows.
    static constexpr int DecodeRows = 4 * (3 + 1);
    BF *paused = nullptr;
    int pausedLane = -1, nextLayer = 0;
    int *batchChoices = nullptr;
    BF *wire = nullptr;
    Connection previous{};
    Nano *second = nullptr;
    Storage gpu;
    Stream stream, prefixCopy;
    Blas blas;
    std::vector<Sequence> sequences;
    std::vector<int> reserved;
    int current = 0;
    std::list<PrefixRecord> saved, unused;
    PrefixStorage prefixArena;
    size_t savedBytes = 0, prefixBudget = 0;
    int prefixRecords = 0;
    BF *poolEnd = nullptr;
    size_t snapshotBytes = 0;
    bool warmed = false;
    int active = 0, maxSlots = 0;
    int *liveSpan = nullptr;
    size_t kvBytes = 0, slotBytes = 0;
    Work w{};
    BF *embedding = nullptr, *head = nullptr;
    Connection final;
    int capacity;
    std::vector<Cache> caches;
    unsigned long long *stats;
    int slots, hot, chunk;
    static constexpr size_t HistoryBytes = Conv * 3 * sizeof(BF);
    static constexpr size_t StateBytes = Heads * V * K * sizeof(float);

    Sequence &sequence() { return sequences[current]; }

    // Graphs keep the original token and state addresses for each lane.
    void select(int id) {
        require(id >= 0 && size_t(id) < sequences.size(), "invalid sequence");
        current = id;
        w.position = sequence().position;
        w.tokens = sequence().tokens;
    }

    Work laneWork(int id, int offset = 0) const {
        Work row = w.row(offset);
        row.tokens = sequences[id].tokens;
        row.position = sequences[id].position;
        return row;
    }

    // All possible products of 1-4 lanes and 1-4 verification rows.
    // Only the TP vocabulary exchange is limited to four rows at a time.
    template<class Fn>
    void tiles(int n, Fn fn, bool split = false) {
        for (int j = 0; j < n; j += 4) {
            Work row = w.row(j);
            row.logits += j * Vocab;
            switch (split ? std::min(4, n - j) : n) {
                case 1: fn(row, std::integral_constant<int, 1>{}); break;
                case 2: fn(row, std::integral_constant<int, 2>{}); break;
                case 3: fn(row, std::integral_constant<int, 3>{}); break;
                case 4: fn(row, std::integral_constant<int, 4>{}); break;
                case 6: fn(row, std::integral_constant<int, 6>{}); break;
                case 8: fn(row, std::integral_constant<int, 8>{}); break;
                case 9: fn(row, std::integral_constant<int, 9>{}); break;
                case 12: fn(row, std::integral_constant<int, 12>{}); break;
                case 16: fn(row, std::integral_constant<int, 16>{}); break;
                default: require(false, "unsupported decode shape");
            }
            if (!split) break;
        }
    }

    void project(Layer l, int n, cudaStream_t s) {
        int blocks = ((l.state ? GDP : Sparse) + (l.gateDown ? Experts + Latent : 0)) / Warps;
        tiles(n, [&](Work row, auto count) {
            BatchProject<count><<<blocks, Threads, 0, s>>>(row, l);
        });
    }

    template<int Dim>
    void output(Layer l, int n, cudaStream_t s) {
        tiles(n, [&](Work row, auto count) {
            int rows = Hidden + (l.gateDown && !l.localShard ? count * Selected * ExpertDim : 0);
            OutputAndExperts<Dim, count><<<rows / Warps, Threads, 0, s>>>(row, l);
        });
    }

    void vocabulary(int n, cudaStream_t s, int first = 0, int size = Vocab) {
        const int blocks = (tp ? size / 2 : size) / Warps;
        tiles(n, [&](Work row, auto count) {
            row.input += first * Hidden;
            auto launch = [&](Work part, BF *weight, cudaStream_t stream, int stride) {
                BatchVocabulary<count><<<blocks, Threads, 0, stream>>>(part, weight, stride);
            };
            if (tp) tp->vocabulary(row, head, count, s, launch);
            else launch(row, head, s, Vocab);
        }, tp != nullptr);
    }

    // Each time step interleaves the lanes. Copy only this lane's rows.
    void transferPrefix(PrefixRecord &rec, bool save) {
        auto s = save && prefixCopy.handle ? prefixCopy.handle : stream.handle;
        size_t n = rec.ids.size() - (depth != 0);
        auto *p = rec.data;
        auto copy = [&](void *live, size_t size) {
            check(cudaMemcpyAsync(save ? p : live, save ? live : p, size, cudaMemcpyDefault, s));
            p += size;
        };
        copy(sequence().snapshot, snapshotBytes);
        size_t rows = std::min(n, size_t(hot)), pitch = kvBytes * sequences.size();
        auto *live = reinterpret_cast<unsigned char *>(poolEnd) - (current + 1) * kvBytes - (rows - 1) * pitch;
        check(cudaMemcpy2DAsync(save ? p : live, save ? kvBytes : pitch, save ? live : p,
                                save ? pitch : kvBytes, kvBytes, rows, cudaMemcpyDefault, s));
        p += rows * kvBytes;
        for (auto &l : sequence().layers) if (!l.state) {
            copy(l.index, n * Index * sizeof(BF));
            if (n > size_t(hot)) {
                // Both endpoints are host memory. Synchronize before the
                // CPU sees a mapped region written by the GPU.
                check(cudaStreamSynchronize(s));
                size_t bytes=(n-hot)*2*Head*sizeof(BF);
                auto *cpu=static_cast<unsigned char *>(gpu.hostAddress(l.cold));
                std::memcpy(save?p:cpu,save?cpu:p,bytes);
                p+=bytes;
            }
        }
        if (depth) {
            auto l = draftLayer(current);
            copy(l.kv - (n - 1) * 2 * Head, n * 2 * Head * sizeof(BF));
            copy(l.index, n * Index * sizeof(BF));
        }
        check(cudaStreamSynchronize(s));
    }

    int match(const std::vector<int> &prefix, const int *ids, int count) const {
        const int follow = depth != 0;
        if (!ids || count <= 0 || prefix.empty() || int(prefix.size()) > count - 1 + follow) return 0;
        return std::equal(prefix.begin(), prefix.end(), ids) ? int(prefix.size()) - follow : 0;
    }

    void remember() {
        const auto &prefix = sequence().prefix;
        if (!prefixRecords || prefix.empty()) return;
        size_t bytes = snapshotBytes + (prefix.size() - (depth != 0)) *
                       (kvBytes + kvBytes / 4 + (depth ? CacheRow * sizeof(BF) : 0));
        if (bytes > prefixBudget) return;
        for (auto it = saved.begin(); it != saved.end(); ++it) {
            if (it->ids == prefix) {
                saved.splice(saved.begin(), saved, it);
                return;
            }
        }
        while (unused.empty() || bytes > prefixBudget - savedBytes) {
            auto last = std::prev(saved.end());
            savedBytes -= last->bytes;
            unused.splice(unused.begin(), saved, last);
        }
        // Search in address order without changing the LRU. Leave a little
        // room for growing conversations if the gap permits it. Padding
        // is fully reclaimable, so it never changes which records fit.
        auto nextAfter = [&](size_t offset) {
            PrefixRecord *next = nullptr;
            for (auto &rec : saved)
                if (rec.data >= prefixArena.data + offset && (!next || rec.data < next->data)) next = &rec;
            return next;
        };
        size_t tail = 0;
        // Short continuations usually fit in the unused end of a slot.
        size_t stride = prefixBudget / std::min(size_t(prefixRecords), prefixBudget / bytes);
        bool compact = false;
        for (;;) {
            auto *next = nextAfter(tail);
            size_t limit = next ? size_t(next->data - prefixArena.data) : prefixBudget;
            if (bytes <= limit - tail) {
                size_t padding = (stride - tail % stride) % stride;
                if (padding <= limit - tail - bytes) tail += padding;
                break;
            }
            if (!next) {
                // Reclaim padding and holes only up to the first usable gap.
                compact = true;
                tail = 0;
            } else if (compact && tail != limit) {
                auto *dst = prefixArena.data + tail;
                std::memmove(dst, next->data, next->bytes);
                next->data = dst;
                tail += next->bytes;
            } else {
                tail = limit + next->bytes;
            }
        }
        auto &rec = unused.front();
        rec.ids.assign(prefix.begin(),prefix.end());
        rec.bytes=bytes;
        rec.data=prefixArena.data+tail;
        transferPrefix(rec,true);
        saved.splice(saved.begin(),unused,unused.begin());
        savedBytes += bytes;
    }

    void checkpoint(bool save) {
        auto *p = sequence().snapshot;
        auto transfer = [&](void *live, size_t bytes) {
            check(cudaMemcpyAsync(save ? p : live, save ? live : p, bytes,
                                  cudaMemcpyDeviceToDevice, stream.handle));
            p += bytes;
        };
        transfer(w.position, sizeof(int));
        for (const auto &l : sequence().layers) {
            if (!l.state) continue;
            transfer(l.state, StateBytes);
            transfer(l.history, HistoryBytes);
        }
    }
    static constexpr int Threads = 128, Warps = Threads / 32;

    template<int Dim>
    void ffn(Layer l, cudaStream_t s, int n) {
        constexpr bool moe = Dim == ExpertDim;
        tiles(n, [&](Work row, auto count) {
            int rows = Dim + (moe && !l.localShard ? count * Selected * Latent : 0);
            SharedAndDown<Dim, count><<<rows / Warps, Threads, 0, s>>>(row, l);
        });
        PrepareDown<false><<<dim3(Dim / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
        constexpr int size = (moe ? 2 : 1) * Hidden / Warps;
        tiles(n, [&](Work row, auto count) {
            BatchFinish<count><<<size, Threads, 0, s>>>(row, l);
        });
    }

    Layer draftLayer(int id) const {
        Layer l = draft.layer;
        l.kv += size_t(id) * capacity * 2 * Head;
        l.index += size_t(id) * capacity * Index;
        return l;
    }

    // Only rows with a known next embedding enter draft KV.
    void draftPrefill(int n, const BF *hidden, int tail = 0) {
        Layer l = draftLayer(current);
        Work d = w;
        auto s = stream.handle;
        if (!blas.planning) DraftInput<<<dim3(2, 1, n), 768, 0, s>>>(w, draft, embedding, hidden, nullptr, tail);
        blas.gemm(n, Hidden, 2 * Hidden, draft.linear, w.shortcut, w.residual);
        if (!blas.planning) DraftNorm<0><<<dim3(1, 1, n), 768, 0, s>>>(w, l, l.mixer.norm);
        blas.gemm(n, Head * 2, Hidden, l.project + Queries * Hidden, w.input,
                  w.projected + Queries, Hidden, GDP);
        blas.gemm(n, Index, Hidden, l.project + (QKV + 4 * Index) * Hidden, w.shortcut + Hidden,
                  w.projected + QKV + 4 * Index, 2 * Hidden, GDP);
        if (blas.planning) return;
        d.position = draft.position;
        DraftCachePosition<<<1, 1, 0, s>>>(d.position, w.position, n + tail);
        SparseCache<<<dim3(9, 1, n), Experts, 0, s>>>(d, l);
    }

    void projectDraft(int batch) {
        auto s = stream.handle;
        auto l = draft.layer;
        DraftLinear<<<dim3(Hidden / Warps, batch), Threads, 0, s>>>(w, draft.linear);
        DraftNorm<0><<<dim3(1, 1, batch), 768, 0, s>>>(w, l, l.mixer.norm);
        if (batch == 1) Project<false><<<(Sparse + Experts + Latent) / Warps, Threads, 0, s>>>(w, l);
        else project(l, batch, s);
    }

    // Ordinary decoding with MTP loaded still commits one shifted draft KV
    // row. This lets an active lane switch back to speculation in any batch.
    void advanceDraft(Lanes lanes) {
        auto s = stream.handle;
        int n = int(lanes.size());
        for (int j = 0; j < n; ++j) {
            int id = lanes[j];
            DraftInput<<<2, 768, 0, s>>>(laneWork(id, j), draft, embedding, draft.hidden + id * Hidden);
        }
        projectDraft(n);
        for (int j = 0; j < n; ++j) {
            int id = lanes[j];
            Work row = laneWork(id, j);
            DraftCachePosition<<<1, 1, 0, s>>>(draft.position + j, row.position, 1);
            row.position = draft.position + j;
            SparseCache<<<9, Experts, 0, s>>>(row, draftLayer(id));
        }
    }

    // Save only the rows that Decode can overwrite. The remaining rows
    // stay in place. No intermediate rounding or change of GEMM shape.
    void preserve(bool save) {
        BF *ptr = paused;
        auto transfer = [&](BF *data, int streams) {
            int count = DecodeRows * streams * Hidden;
            check(cudaMemcpyAsync(save ? ptr : data, save ? data : ptr,
                                  count * sizeof(BF), cudaMemcpyDeviceToDevice, stream.handle));
            ptr += count;
        };
        transfer(w.residual, Streams);
        transfer(w.update, 1);
        transfer(w.extra, 1);
    }

    void body(int n, int end, BF *trace, bool withHead = true, bool verify = false,
              const Lanes *lanes = nullptr, const PrefillBatch *packed = nullptr,
              size_t first = 0, size_t stop = SIZE_MAX, bool initialBatch = false) {
        dim3 rows(1, 1, n);
        cudaStream_t s = stream.handle;
        Connection prev = previous;
        const auto &layers = sequence().layers;
        int stateIndex = 0;
        int batch = lanes ? int(lanes->size()) : 1;
        int width = n / batch;
        if (lanes && depth && !verify && !initialBatch) advanceDraft(*lanes);
        const BF *lastResidual = trace ? w.residual + (n - 1) * Streams * Hidden : nullptr;
        bool extra = rank == 2;
        if (rank == 2) PipelineBoundary<false><<<dim3(Boundary / 256, n), 256, 0, s>>>(w, wire);
        if (first) {
            const auto &l = layers[first - 1];
            prev = l.up ? l.ffn : l.mixer;
            extra = l.gateDown != nullptr;
            preserve(false);
        }
        for (size_t i = first; i < layers.size(); ++i) {
            if (i == stop) {
                preserve(true);
                return;
            }
            const auto &l = layers[i];
            bool moe = l.gateDown != nullptr;
            if (i == 0 && packed) {
                for (int j = 0; j < packed->size; ++j) {
                    const auto &span = packed->spans[j];
                    WideRead<true, false, false><<<dim3(1, 1, span.count), 768, 0, s>>>(
                        span.view(w), prev, l.mixer, l.shortcut, embedding, nullptr, nullptr, false);
                }
            } else if (i == 0 && lanes && rank != 2) {
                for (int j = 0; j < batch; ++j) {
                    Work row = laneWork((*lanes)[j], j * width);
                    WideRead<true, false, false><<<dim3(1, 1, width), 768, 0, s>>>(row, prev, l.mixer, l.shortcut,
                        embedding, nullptr, nullptr, false);
                }
            } else if (i == 0 && rank != 2) {
                WideRead<true, false, false><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    embedding, nullptr, nullptr, false);
            } else if (l.state) {
                WideRead<false, false, false><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    nullptr, nullptr, nullptr, extra);
            } else {
                WideRead<false, true, true><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    nullptr, l.indexQNorm, l.indexQBias, extra);
            }
            if (trace && i) check(cudaMemcpyAsync(trace + (i-1) * Streams * Hidden, lastResidual,
                Streams * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
            int routes = moe ? Experts + Latent : 0;
            int outRows = Hidden + (moe && !tp ? Selected * ExpertDim : 0);
            if (lanes) {
                project(l, n, s);
                if (l.state) {
                    DecodeState lanesState{};
                    lanesState.pitch = Recurrent * depth;
                    for (int j = 0; j < batch; ++j) {
                        const auto &layer = sequences[(*lanes)[j]].layers[i];
                        lanesState.history[j] = layer.history;
                        lanesState.state[j] = layer.state;
                    }
                    int offset = stateIndex++ * depth;
                    Convolve<<<dim3((Conv + 255) / 256, 1, batch), 256, 0, s>>>(w, l, width, lanesState,
                        verify ? draft.histories + offset * Conv * 3 : nullptr);
                    if (verify) {
                        if (moe) Router<<<n, Experts, 0, s>>>(w, l);
                        DeltaProduct<true><<<dim3(Heads, V / RowsPerBlock, batch), RowsPerBlock * 32, 0, s>>>(
                            w, l, width, lanesState, draft.states + offset * Heads * V * K);
                        NormalizeHeads<<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
                    } else {
                        DeltaProduct<false><<<dim3(Heads + int(moe), 1, batch), Experts, 0, s>>>(w, l, 1, lanesState);
                    }
                } else if (batch > 1 && !l.cold) {
                    AttentionBatch group{};
                    group.width = width;
                    for (int j = 0; j < batch; ++j) {
                        auto &seq = sequences[(*lanes)[j]];
                        auto &layer = seq.layers[i];
                        group.spans[j] = {seq.position, layer.index, layer.kv};
                    }
                    sparseAttention(w, l, n, end, s, false, group);
                } else {
                    for (int j = 0; j < batch; ++j) {
                        int id = (*lanes)[j];
                        sparseAttention(laneWork(id, j * width), sequences[id].layers[i], width, end, s);
                    }
                }
                if (moe && active < Experts) caches[i].ensure(l, w.routes, Selected * n, s);
                if (l.state) output<Heads * V>(l, n, s);
                else output<Queries>(l, n, s);
            } else if (n > 1) {
                prefillMixer(blas, w, l, n, end, s, packed, int(i));
            } else if (l.state) {
                Project<true><<<(GDP + routes) / Warps, Threads, 0, s>>>(w, l);
                DeltaProduct<false><<<Heads + int(moe), Experts, 0, s>>>(w, l, 1);
                if (moe && active < Experts) caches[i].ensure(l, w.routes, Selected, s);
                OutputAndExperts<Heads * V><<<outRows / Warps, Threads, 0, s>>>(w, l);
            } else {
                Project<false><<<(Sparse + routes) / Warps, Threads, 0, s>>>(w, l);
                sparseAttention(w, l, 1, end, s);
                if (moe && active < Experts) caches[i].ensure(l, w.routes, Selected, s);
                OutputAndExperts<Queries><<<outRows / Warps, Threads, 0, s>>>(w, l);
            }
            if (tp && moe && (n == 1 || lanes)) tp->experts<false>(w, l, n, Selected * n, s);
            if (l.up) {
                WideRead<false, true, false><<<rows, 768, 0, s>>>(w, l.mixer, l.ffn, {}, nullptr, nullptr, nullptr, false);
                if (n > 1 && !lanes)
                    prefillFFN(blas, w, l, n, s, caches[i], active == Experts ? Experts : slots, tp.get(), packed);
                else if (moe) ffn<ExpertDim>(l, s, n);
                else ffn<DenseDim>(l, s, n);
            }
            prev = l.up ? l.ffn : l.mixer;
            extra = moe;
        }
        if (rank == 1) {
            // A multi-request step commits each lane only after the peer's
            // vocabulary projection, when the chosen tokens are available.
            Work boundary = w;
            if (lanes) boundary.position = nullptr;
            PipelineBoundary<true><<<dim3(Boundary / 256, n), 256, 0, s>>>(boundary, wire);
            check(cudaGetLastError());
            return;
        }
        auto finish = [&](Work row, int count) {
            WideRead<false, false, false><<<dim3(1, 1, count), 768, 0, s>>>(
                row, prev, final, {}, nullptr, nullptr, nullptr, extra);
        };
        if (packed) {
            for (int j = 0; j < packed->size; ++j) {
                const auto &span = packed->spans[j];
                finish(span.view(w), span.count);
            }
            return;
        }
        if (lanes) {
            for (int j = 0; j < batch; ++j) finish(laneWork((*lanes)[j], j * width), width);
        } else finish(w, n);
        if (trace) check(cudaMemcpyAsync(trace + (layers.size()-1) * Streams * Hidden, lastResidual,
            Streams * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
        if (lanes) {
            vocabulary(n, s);
            Greedy<<<n, 1024, 0, s>>>(w, verify ? draft.choices : batchChoices);
            if (!verify) {
                for (int j = 0; j < n; ++j) {
                    int id = (*lanes)[j];
                    if (depth) check(cudaMemcpyAsync(draft.hidden + id * Hidden, w.input + j * Hidden,
                                                    Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                    SaveToken<<<1, 1, 0, s>>>(sequences[id].position, sequences[id].tokens, batchChoices + j);
                }
            }
        } else if (withHead) {
            vocabulary(1, s, n - 1);
            Greedy<<<1, 1024, 0, s>>>(w);
            if (depth) {
                check(cudaMemcpyAsync(draft.hidden + current * Hidden, w.input + (n - 1) * Hidden,
                                      Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                if (n > 1) draftPrefill(n - 1, w.input, 1);
            }
        } else if (depth) draftPrefill(n, w.input);
        check(cudaGetLastError());
    }

    void capture(Graph &graph, int end, int n, bool verify = false,
                 const Lanes *lanes = nullptr) {
        cudaGraph_t g = nullptr;
        check(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal));
        try {
            body(n, end, nullptr, n == 1, verify, lanes);
        } catch (...) {
            cudaStreamEndCapture(stream.handle, &g);
            if (g) cudaGraphDestroy(g);
            throw;
        }
        check(cudaStreamEndCapture(stream.handle, &g));
        auto status = cudaGraphInstantiate(&graph.executable, g, 0);
        cudaGraphDestroy(g);
        check(status);
    }

    void reserveContext(int end, int lane = -1) {
        if (!liveSpan) return;
        reserved[lane < 0 ? current : lane] = end;
        // Only lend complete, unused time steps across ALL lanes. The high
        // water mark also covers pending writes and saved device prefixes.
        int used = *std::max_element(reserved.begin(), reserved.end());
        int next = slots + int(std::max(0, hot - used) * kvBytes * sequences.size() / slotBytes);
        next = std::min(next, maxSlots);
        if (next == active) return;
        auto s = stream.handle;
        // One two-int span shared by all layers and captured graphs.
        SetSpan<<<1, 1, 0, s>>>(liveSpan, next);
        if (next < active || next == Experts) {
            const auto &layers = sequence().layers;
            for (size_t i = 0; i < layers.size(); ++i)
                if (layers[i].backing) caches[i].resize(layers[i], next, s);
        }
        active = next;
    }

    void reset() {
        check(cudaMemsetAsync(w.position, 0, sizeof(int), stream.handle));
        for (const auto &l : sequence().layers) {
            if (l.state) {
                check(cudaMemsetAsync(l.history, 0, Conv * 3 * sizeof(BF), stream.handle));
                check(cudaMemsetAsync(l.state, 0, Heads * V * K * sizeof(float), stream.handle));
            }
        }
        // KV positions beyond the new prefix are never read.
    }

public:
    const int device;
    std::mutex lock;
    Nano(const Config &kv,int dev,int stage)
        : capacity(kv.maxTokens), slots(kv.slots), hot(kv.residentTokens ? kv.residentTokens : capacity), device(dev) {
        const int batch=kv.batch, records=kv.records, mtp=kv.mtp, tensorPeer=kv.tensor;
        const size_t budget=kv.budget;
        const bool savePrefix=kv.prefix;
        int expertSlots=slots;
        size_t freeBytes, totalBytes;
        check(cudaMemGetInfo(&freeBytes, &totalBytes));
        require(slots >= Selected && slots <= Experts, "expert slots must be in [10,512]");
        require(capacity > 0 && capacity <= 1048576, "context must be in [1, 1048576]");
        require(batch > 0 && batch <= 128 && records >= 0, "invalid concurrency or cache limit");
        require(hot > 0 && hot <= capacity, "invalid resident KV length");
        constexpr size_t kvRowBytes = 8 * 2 * Head * sizeof(BF);
        require(size_t(capacity - hot) * batch * kvRowBytes <= kv.hostBytes,
                "KVMem host budget cannot hold all cold rows");
        require(kv.prefillTokens >= ProjectionRows && kv.prefillTokens <= MaxPrefill &&
                kv.prefillTokens % ProjectionRows == 0, "invalid prefill_tokens");
        sequences.resize(batch);
        reserved.resize(batch);
        rank = stage;
        if (tensorPeer >= 0) {
            require(!rank && tensorPeer != device, "TP requires distinct devices and no pipeline parallelism");
            tp = std::make_unique<TensorParallel>(device, tensorPeer, kv.backend);
        }
        require(mtp >= 0 && mtp <= 3 && !(mtp && rank), "MTP supports depth 1-3 without pipeline parallelism");
        depth = mtp;
        prefixBudget = rank ? kv.prefixBytes/2 : kv.prefixBytes;
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device));
        require(prop.major >= 8, "requires SM80 or newer");
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, TensorExpert<true>));
        require(attr.binaryVersion >= 80 && attr.ptxVersion >= 80, "build Nano for SM80 or newer");
        check(cudaStreamCreateWithFlags(&stream.handle, cudaStreamNonBlocking));
        stats = gpu.make<unsigned long long>(2);
        check(cudaMemset(stats, 0, 2 * sizeof(unsigned long long)));
        Checkpoint ckpt(gpu, kv.directory, tensorPeer);
        sampler.init(gpu, depth, batch, kv.seed);
        if (depth) draft.load(ckpt, gpu, capacity, batch, depth);
        if (rank != 2) embedding = ckpt.bf("tok_embeddings.weight", Vocab, Hidden);
        if (rank != 1) {
            head = tp ? ckpt.vocabShard(gpu, 0) : ckpt.bf("output.weight", Vocab, Hidden);
            final = {ckpt.bf("wide_residual_readout.read_logit", Streams), ckpt.bf("norm.weight", Hidden)};
        }
        if (rank == 2) previous = ckpt.boundary(34);
        auto &layers = sequence().layers;
        std::vector<int> source;
        size_t moeLayers = 0, recurrent = 0;
        for (int i = 0; i < int(Pattern.size()); ++i) {
            if ((rank == 1 && i >= 36) || (rank == 2 && i < 36)) continue;
            if (Pattern[i] != 'M' && Pattern[i] != '*') continue;
            source.push_back(i);
            layers.push_back(ckpt.load(i, capacity, hot, rank ? 4 : 8));
            moeLayers += layers.back().gateDown != nullptr;
            recurrent += layers.back().state != nullptr;
        }
        require(!depth || recurrent == Recurrent, "invalid recurrent layer count");
        snapshotBytes = sizeof(int) + recurrent * (HistoryBytes + StateBytes);
        check(cudaStreamSynchronize(nullptr));
        debug = gpu.make<BF>(layers.size()*Streams*Hidden);
        require(records <= 1024, "too many prefix records");
        if (savePrefix && records && prefixBudget > snapshotBytes) {
            prefixRecords = int(std::min(size_t(records),prefixBudget/snapshotBytes));
            prefixArena.allocate(prefixBudget);
            if (prefixArena.pinned && !rank && !tp && hot == capacity && batch > 1)
                check(cudaStreamCreateWithFlags(&prefixCopy.handle, cudaStreamNonBlocking));
            for(int i=0;i<prefixRecords;++i) unused.emplace_back().ids.reserve(capacity);
        } else prefixRecords = 0;
        if (hot < capacity) w.stage = gpu.make<BF>(size_t(StageRows) * Top * 2 * Head);
        // Keep the original workspace for tight budgets and small sessions.
        chunk = budget || expertSlots < Experts ? ProjectionRows :
                std::clamp(capacity / ProjectionRows * ProjectionRows, ProjectionRows, kv.prefillTokens);
        kvBytes = (layers.size() - recurrent) * 2 * Head * sizeof(BF);
        slotBytes = moeLayers * (tp ? sizeof(Shard) : ExpertBytes);
        size_t kvPool = batch * size_t(hot) * kvBytes;
        for (int i = 0; i < batch; ++i) {
            auto &seq = sequences[i];
            if (savePrefix) seq.prefix.reserve(capacity);
            seq.position = gpu.make<int>(1);
            seq.tokens = gpu.make<int>(capacity + 1);
            if (savePrefix && capacity > ProjectionRows) seq.snapshot = gpu.make<unsigned char>(snapshotBytes);
            if (i == 0) continue;
            seq.layers = layers;
            for (auto &l : seq.layers) {
                if (l.state) {
                    l.state = gpu.make<float>(StateBytes / sizeof(float));
                    l.history = gpu.make<BF>(HistoryBytes / sizeof(BF));
                } else {
                    l.index = gpu.make<BF>(size_t(capacity) * Index);
                    if (hot < capacity)
                        l.cold = static_cast<BF *>(gpu.host(size_t(capacity - hot) * 2 * Head * sizeof(BF)).Device());
                }
            }
        }
        if (depth) for (auto &seq : sequences) {
            int i = 0;
            for (const auto &layer : seq.layers) if (layer.state) {
                seq.rollback.state[i] = layer.state;
                seq.rollback.history[i++] = layer.history;
            }
        }
        select(0);
        w.scores = gpu.make<unsigned>(size_t(capacity) * ProjectionRows);
        w.logits = gpu.make<float>(Vocab * (1 + depth) * std::min(batch, 4));
        if (batch > 1) batchChoices = gpu.make<int>(4);
        w.capacity = capacity;
        // Only the packed prompt workspace grows. Budget KV, experts,
        // dense weights and a driver reserve before admitting extra spans.
        BF *scratch = nullptr;
        auto buffers = [&](auto &storage, Work &w, int workspace) {
            int maxRoutes = workspace * Selected;
            if (rank) wire = storage.template make<BF>(workspace * Boundary);
            w.jobs = storage.template make<Job>(maxJobs(maxRoutes));
            w.numJobs = storage.template make<int>(1);
            w.images = storage.template make<const BF *>(1);
            w.routes = storage.template make<int>(maxRoutes);
            w.order = storage.template make<int>(maxRoutes);
            if (budget || tp || expertSlots < Experts) w.sorted = storage.template make<int>(maxRoutes);
            w.indices = storage.template make<int>(workspace * Top);
            w.residual = storage.template make<BF>(workspace * Streams * Hidden);
            w.input = storage.template make<BF>(workspace * Hidden);
            w.shortcut = storage.template make<BF>(workspace * 2 * Hidden);
            w.indexQ = storage.template make<BF>(workspace * Hidden);
            w.projected = storage.template make<BF>(workspace * GDP);
            w.mix = storage.template make<BF>(workspace * Queries);
            w.update = storage.template make<BF>(workspace * Hidden);
            w.extra = storage.template make<BF>(workspace * Hidden);
            w.latent = storage.template make<BF>(workspace * Latent);
            w.expertUp = storage.template make<BF>(workspace * Selected * ExpertDim);
            w.expertDown = storage.template make<BF>(workspace * Selected * Latent);
            w.sharedUp = storage.template make<BF>(workspace * DenseDim);
            w.router = storage.template make<float>(workspace * Experts);
            w.weights = storage.template make<float>(workspace * Selected);
            w.parts = storage.template make<float>(std::max(ProjectionRows * AttnHeads * Splits * (Head + 2), workspace * Heads * V));
            if (!tp && !budget && expertSlots == Experts)
                scratch = storage.template make<BF>(workspace * Heads * sizeof(GdpInputs) / sizeof(BF));
        };
        int workspace = chunk;
        bool fullBatch = !budget && !tp && !rank && slots == Experts && hot == capacity && batch > 1 && chunk == MaxPrefill;
        if (fullBatch) {
            size_t free, total;
            check(cudaMemGetInfo(&free, &total));
            size_t fixed = kvPool + slots * slotBytes + (2ull << 30) + blas.denseBytes(layers, chunk);
            for (int n = std::min(batch, 4); n > 1; --n) {
                WorkspaceSize estimate;
                Work probe{};
                buffers(estimate, probe, n * chunk);
                if (fixed + estimate.bytes <= free) {
                    workspace = n * chunk;
                    break;
                }
            }
        }
        buffers(gpu, w, workspace);
        // Between layers this plane is dead. Decode and short draft
        // repairs only touch the first DecodeRows rows.
        static_assert(Boundary <= Selected * ExpertDim && 2 * DecodeRows <= MaxPrefill);
        if (fullBatch) paused = w.expertUp + DecodeRows * Selected * ExpertDim;
        blas.init(stream.handle, gpu, workspace, chunk);
        if (scratch) blas.overlap(scratch);
        if (tp) tp->init(ckpt, chunk, budget, gpu);
        if (budget || tp) {
            // Leave room for CUDA graphs, cuBLAS, registration and allocator
            // overhead. The configured budget limits this session's allocations.
            constexpr size_t reserve = 1024ull << 20;
            size_t available = budget ? std::min(freeBytes, budget) : freeBytes;
            size_t fixed = gpu.bytes + kvPool + reserve + moeLayers * (Experts * 24 + 12) + 2 * sizeof(int);
            require(available >= fixed + Selected * slotBytes,
                    "GPU budget too small for ten experts per layer and fixed weights");
            slots = int(std::min(size_t(slots), (available - fixed) / slotBytes));
            if (tp) {
                size_t peerFixed = tp->storage.bytes + reserve;
                require(tp->available >= peerFixed + Selected * slotBytes, "TP peer has insufficient memory");
                expertSlots = int(std::min(size_t(expertSlots), (tp->available - peerFixed) / slotBytes));
                slots = std::min(slots, expertSlots);
            }
        }
        require(!depth || slots >= Selected * (depth + 1), "insufficient expert slots for MTP");
        // Interleave the layers so one slot across all experts can borrow an
        // integral suffix of the KV pool. KV grows backwards, experts forwards.
        // A single owner frees both, regardless of the last graph replayed.
        maxSlots = std::min(expertSlots, slots + int((hot - 1) * kvBytes * batch / slotBytes));
        size_t poolBytes = slots * slotBytes + kvPool;
        auto *pool = gpu.make<unsigned char>(poolBytes);
        if (tp) tp->allocate(maxSlots * moeLayers);
        poolEnd = reinterpret_cast<BF *>(pool + poolBytes);
        if (maxSlots > slots) liveSpan = gpu.make<int>(2);
        caches.resize(layers.size());
        int kvIndex = 0, moeIndex = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = layers[i];
            if (!l.state) {
                l.kvStride = int(kvBytes * batch / sizeof(BF));
                l.kv = reinterpret_cast<BF *>(pool + poolBytes - kvBytes) + kvIndex++ * 2 * Head;
            }
            if (!l.gateDown) continue;
            l.expertStride = int(moeLayers);
            if (tp) {
                l.localShard = reinterpret_cast<Shard *>(pool) + moeIndex;
                l.peerShard = tp->pool + moeIndex;
            } else {
                l.records = reinterpret_cast<Expert *>(pool) + moeIndex;
            }
            ckpt.experts(l, source[i], slots < Experts);
            ++moeIndex;
            if (l.backing) {
                caches[i].init(gpu, maxSlots, stats);
                caches[i].view.liveSlots = liveSpan;
                if (tp && tp->nccl) caches[i].transport = tp.get();
            }
        }
        ckpt.finish(kv.readers);
        if (prop.major == 12 && !budget && slots == Experts && chunk >= 128)
            blas.prepareDense(gpu, layers, chunk);
        for (int lane = 1; lane < batch; ++lane) {
            for (size_t i = 0; i < layers.size(); ++i) {
                auto &l = sequences[lane].layers[i];
                auto &base = layers[i];
                l.up8 = base.up8;
                l.down8 = base.down8;
                l.out8 = base.out8;
                l.records = base.records;
                l.localShard = base.localShard;
                l.peerShard = base.peerShard;
                l.expertStride = base.expertStride;
                l.backing = base.backing;
                if (!l.state) {
                    l.kvStride = base.kvStride;
                    l.kv = base.kv - size_t(lane) * kvBytes / sizeof(BF);
                }
            }
        }
        check(cudaStreamSynchronize(nullptr));
        active = liveSpan ? 0 : slots;
    }

    ~Nano() {
        if (second) {
            int other = second->device;
            cudaSetDevice(other);
            delete second;
            cudaSetDevice(device);
        }
    }

    void attach(Nano *stage) { second = stage; }

    int findIdle(const int *ids, int count, Lanes pending = {}) const {
        int best = -1, longest = 0;
        for (int i = 0; i < int(sequences.size()); ++i) {
            const auto &seq = sequences[i];
            if (seq.length || std::find(pending.begin(), pending.end(), i) != pending.end()) continue;
            int hit = match(seq.prefix, ids, count);
            if (best < 0 || hit > longest ||
                (!longest && seq.prefix.empty() && !sequences[best].prefix.empty())) {
                best = i;
                longest = hit;
            }
        }
        return best;
    }

    void release(int lane) {
        std::lock_guard<std::mutex> guard(lock);
        select(lane);
        if (pausedLane == lane) pausedLane = -1;
        sequence().length = 0;
        if (liveSpan) {
            auto &prefix = sequence().prefix;
            // Keep the only copy of a device prefix, but never pin KV for
            // a retired request when its checkpoint is already on the host.
            if (!prefix.empty() && std::any_of(saved.begin(), saved.end(),
                    [&](const PrefixRecord &rec) { return rec.ids == prefix; })) prefix.clear();
            reserveContext(prefix.empty() ? 0 : int(prefix.size()) - (depth != 0));
            check(cudaStreamSynchronize(stream.handle));
        }
        if (second) {
            DeviceGuard peerGuard(second->device);
            second->release(lane);
        }
    }

    DraftStats draftStats() { std::lock_guard guard(lock); return counters; }
    void readStats(unsigned long long *out) {
        std::lock_guard<std::mutex> guard(lock);
        check(cudaMemcpy(out, stats, 2 * sizeof(*out), cudaMemcpyDeviceToHost));
        out[2] = gpu.bytes + (tp ? tp->storage.bytes : 0);
        out[3] = gpu.hostBytes + savedBytes;
        out[4] = active ? active : maxSlots;
        out[5] = sequence().reused;
        out[6] = slots;
        out[7] = liveSpan != nullptr;
        out[8] = tp ? (tp->nccl ? 2 : 1) : 0;
        if (second) {
            DeviceGuard guard(second->device);
            unsigned long long other[9];
            second->readStats(other);
            out[7] |= other[7];
            for (int i = 0; i < 4; ++i) out[i] += other[i];
            for (int i = 4; i < 7; ++i) out[i] = std::min(out[i], other[i]);
        }
    }

    static double nowMs() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void propose(Lanes lanes, int step, int maxEnd, bool confidence, const Sampling *params, bool shortlist = false) {
        auto s = stream.handle;
        int batch = int(lanes.size());
        auto l = draft.layer;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            // Proposal storage is step-major. Each active request reads its
            // own previous token and hidden state.
            const BF *hidden = step ? w.input + j * Hidden : draft.hidden + id * Hidden;
            DraftInput<<<2, 768, 0, s>>>(laneWork(id, j), draft, embedding, hidden,
                                               draft.proposal + step * batch + j);
        }
        projectDraft(batch);
        dim3 rows(1, 1, batch);
        AttentionBatch group{};
        group.width = 1;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            auto layer = draftLayer(id);
            DraftCachePosition<<<1, 1, 0, s>>>(draft.position + j, sequences[id].position, 1 - step);
            group.spans[j] = {draft.position + j, layer.index, layer.kv};
        }
        sparseAttention(w, l, batch, maxEnd, s, false, group);
        output<Queries>(l, batch, s);
        DraftNorm<1><<<rows, 768, 0, s>>>(w, l, l.ffn.norm);
        ffn<ExpertDim>(l, s, batch);
        DraftNorm<2><<<rows, 768, 0, s>>>(w, l, draft.norm);
        auto list = shortlist ? draft.candidates : nullptr;
        if (list) {
            if (!step) for (int j = 0; j < batch; ++j) {
                Work row = laneWork(lanes[j]);
                CollectCandidates<<<1, 512, 0, s>>>(row.tokens, row.position, list + j);
            }
            RecentVocabulary<<<dim3(Recent / Warps, batch), Threads, 0, s>>>(w, head, list);
        }
        vocabulary(batch, s, 0, list ? Common : Vocab);
        auto tokens = draft.proposal + (step + 1) * batch;
        auto peaks = confidence ? draft.peaks : nullptr;
        if (params) sampler.propose(w.logits, tokens, peaks, params, step, depth, batch, s);
        else if (list) Greedy<true><<<batch, 1024, 0, s>>>(w, tokens, peaks, list);
        else Greedy<<<batch, 1024, 0, s>>>(w, tokens, peaks);
    }

    // Pack proposals from step-major to request-major order, then validate
    // all rows together. Only the accepted prefix can affect the next round.
    int speculate(Lanes lanes, int limit, float minP, int *out, int *counts,
                  const Sampling *params) {
        std::lock_guard<std::mutex> guard(lock);
        const int batch = int(lanes.size());
        require(depth && limit > 0 && limit <= depth && batch <= 4 &&
                (minP == -1.f || (minP >= 0.f && minP <= 1.f)), "invalid speculative round");
        limit = std::min(limit, slots / (Selected * batch) - 1);
        require(limit > 0, "insufficient expert slots for MTP batch");
        int base[4], longest = 0;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            require(id >= 0 && size_t(id) < sequences.size() && (!j || id > lanes[j-1]), "invalid lane order");
            base[j] = sequences[id].length;
            require(base[j] > 0 && base[j] + limit + 1 <= capacity, "invalid MTP context length");
            longest = std::max(longest, base[j]);
        }
        // A new prompt is waiting for the next group of layers. Keep the
        // gap short without teaching the cost model a forced decision.
        bool interleaved = pausedLane >= 0 && minP < 0 && !params;
        BatchCost *cost = minP < 0 && batch > 1 ? &costs[params != nullptr][batch-1] : nullptr;
        double started = cost ? nowMs() : 0;
        if (interleaved || (cost && cost->usePlain())) {
            if (batch == 1) out[0] = run(nullptr, 1, false, nullptr, nullptr, lanes[0], nullptr, 0, nullptr);
            else decodeBatch(lanes, out, params);
            std::fill_n(counts, batch, 1);
            if (!interleaved) cost->plain.observe(nowMs() - started, batch);
            ++counters.batches[batch-1][0];
            return 0;
        }
        auto s = stream.handle;
        auto copy = [&](void *to, const void *from, size_t size) {
            check(cudaMemcpyAsync(to, from, size, cudaMemcpyDeviceToDevice, s));
        };
        for (int j = 0; j < batch; ++j)
            copy(draft.proposal + j, laneWork(lanes[j]).tokens + base[j], sizeof(int));
        AdaptiveDraftWindow *window = minP < 0 ? &windows[params != nullptr][batch-1] : nullptr;
        if (window) {
            window->Reset(depth);
            window->BeginSequence(batch, nowMs());
        }
        float peaks[3][4] = {};
        int width = 0;
        for (int step = 0; step < limit; ++step) {
            propose(lanes, step, longest + step, minP != 0, params, window && !params && !tp);
            if (minP != 0) {
                check(cudaMemcpyAsync(peaks[step], draft.peaks, batch * sizeof(float), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                if (window) {
                    auto action = window->Step(step, peaks[step], nowMs());
                    if (action == AdaptiveDraftWindow::Action::Discard && step) break;
                    ++width;
                    if (action != AdaptiveDraftWindow::Action::Continue) break;
                    continue;
                }
                if (*std::min_element(peaks[step], peaks[step] + batch) < minP) {
                    width = std::max(step, 1);
                    break;
                }
            }
            ++width;
        }
        const int rows = width + 1;
        double start = window ? nowMs() : 0;
        for (int j = 0; j < batch; ++j) {
            reserveContext(base[j] + rows, lanes[j]);
            auto dst = laneWork(lanes[j]).tokens + base[j];
            if (batch == 1) copy(dst, draft.proposal, rows * sizeof(int));
            else PackProposal<<<1, 32, 0, s>>>(dst, draft.proposal + j, batch, rows);
            if (params) copy(sampler.ids + j * depth, dst + 1, width * sizeof(int));
        }
        launchBatch(lanes, longest + rows, rows);
        int proposed[12], acceptedRows[4]{};
        copy(draft.verified, w.input, batch * rows * Hidden * sizeof(BF));
        if (params) {
            sampler.verify(w.logits, out, acceptedRows, params, batch, width, depth, s);
            check(cudaMemcpyAsync(draft.choices, out, batch * rows * sizeof(int), cudaMemcpyHostToDevice, s));
        } else {
            check(cudaMemcpyAsync(out, draft.choices, batch * rows * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(proposed, draft.proposal + batch, batch * width * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
        }
        for (int j = 0; j < batch; ++j) {
            select(lanes[j]);
            int accepted = acceptedRows[j];
            if (!params) {
                while (accepted < width && out[j * rows + accepted] == proposed[accepted * batch + j]) ++accepted;
            }
            int committed = base[j] + accepted + 1;
            if (accepted < width) {
                size_t offset = size_t(j) * Recurrent * depth + accepted;
                constexpr int blocks = (StateVectors + HistoryVectors + 255) / 256;
                RestoreDraft<<<dim3(blocks, Recurrent), 256, 0, s>>>(sequence().rollback,
                    draft.states + offset * Heads * V * K, draft.histories + offset * 3 * Conv, depth);
            }
            int *choice = draft.choices + j * rows + accepted;
            const BF *hidden = draft.verified + j * rows * Hidden;
            DraftPosition<<<1, 1, 0, s>>>(w.position, committed);
            copy(w.tokens + committed, choice, sizeof(int));
            copy(draft.hidden + current * Hidden, hidden + accepted * Hidden, Hidden * sizeof(BF));
            if (accepted) draftPrefill(accepted + 1, hidden);
            sequence().length = committed;
            counts[j] = accepted + 1;
            if (window) window->ObservePrefix({peaks[0][j], peaks[1][j], peaks[2][j]}, width, accepted);
        }
        check(cudaStreamSynchronize(s));
        ++counters.batches[batch-1][width];
        counters.drafted+=batch*width;
        for(int j=0;j<batch;++j) counters.accepted+=counts[j]-1;
        if (window) window->ObserveTime(width, nowMs() - start);
        if (cost) {
            int tokens = 0;
            for (int j = 0; j < batch; ++j) tokens += counts[j];
            cost->speculative.observe(nowMs() - started, tokens);
        }
        return width;
    }

    void launchBatch(Lanes lanes, int maxEnd, int width = 1, bool prepare = false) {
        // Each graph binds the persistent state pointers of its participant lanes.
        uint64_t key = (width * 4 + 2 * (active < Experts) + (maxEnd > Top));
        for (int lane : lanes) key = (key << 8) | (lane + 1);
        auto it = batchGraphs.find(key);
        if (it == batchGraphs.end()) {
            if (sealed() || batchGraphs.size() >= 256) {
                body(int(lanes.size()) * width, maxEnd, nullptr, true, width > 1, &lanes);
                return;
            }
            it = batchGraphs.try_emplace(key).first;
            capture(it->second, maxEnd > Top ? capacity : Top, int(lanes.size()) * width, width > 1, &lanes);
        }
        if (!prepare) check(cudaGraphLaunch(it->second.executable, stream.handle));
    }

    void batchStep(Lanes lanes, int *out, const Sampling *params) {
        std::lock_guard<std::mutex> guard(lock);
        decodeBatch(lanes, out, params);
    }

    void decodeBatch(Lanes lanes, int *out, const Sampling *params) {
        int n = int(lanes.size());
        require(n >= 2 && n <= 4 && slots >= Selected * n &&
                (!second || second->slots >= Selected * n), "invalid decode batch");
        int maxEnd = 0, previousLane = -1;
        for (int id : lanes) {
            require(id > previousLane && size_t(id) < sequences.size(), "invalid lane order");
            int len = sequences[id].length;
            require(len > 0 && len < capacity, "inactive or full lane");
            maxEnd = std::max(maxEnd, len + 1);
            previousLane = id;
        }
        for (int id : lanes) {
            int end = sequences[id].length + 1;
            reserveContext(end, id);
            if (second) {
                DeviceGuard guard(second->device);
                second->reserveContext(end, id);
            }
        }
        launchBatch(lanes, maxEnd);
        if (params && !second) sampleBatch(lanes, params, out);
        if (second) {
            check(cudaStreamSynchronize(stream.handle));
            {
                DeviceGuard guard(second->device);
                check(cudaMemcpyPeerAsync(second->wire, second->device, wire, device,
                                          size_t(n) * Boundary * sizeof(BF), second->stream.handle));
                second->launchBatch(lanes, maxEnd);
                if (params) second->sampleBatch(lanes, params, out);
                check(cudaStreamSynchronize(second->stream.handle));
            }
            check(cudaMemcpyPeerAsync(batchChoices, device, second->batchChoices, second->device,
                                      n * sizeof(int), stream.handle));
            for (int j = 0; j < n; ++j) {
                int id = lanes[j];
                SaveToken<<<1, 1, 0, stream.handle>>>(sequences[id].position, sequences[id].tokens,
                                                      batchChoices + j, true);
            }
        }
        if (!params) check(cudaMemcpyAsync(out, batchChoices, n * sizeof(int), cudaMemcpyDeviceToHost, stream.handle));
        check(cudaStreamSynchronize(stream.handle));
        for (int id : lanes) ++sequences[id].length;
    }

    void sampleBatch(Lanes lanes, const Sampling *params, int *out) {
        auto s = stream.handle;
        sampler.draw(w.logits, params, int(lanes.size()), out, s);
        check(cudaMemcpyAsync(batchChoices, out, lanes.size() * sizeof(int), cudaMemcpyHostToDevice, s));
        for (size_t j = 0; j < lanes.size(); ++j) {
            const auto &seq = sequences[lanes[j]];
            SaveToken<<<1, 1, 0, s>>>(seq.position, seq.tokens, batchChoices + j);
        }
    }

    void execute(int rows, int end, bool last) {
        bool captureOK = last || (rows == chunk && warmed && (active == Experts || slots >= ProjectionRows));
        if (captureOK) {
            Graph &graph = (last ? sequence().decode : sequence().prefill)[active < Experts][end > Top];
            if (!graph.executable && !sealed()) capture(graph, end > Top ? capacity : Top, rows);
            if (graph.executable) check(cudaGraphLaunch(graph.executable, stream.handle));
            else body(rows, end, nullptr, last);
        } else {
            body(rows, end, nullptr, false);
            if (rows == chunk) warmed = true;
        }
        if (second) {
            check(cudaStreamSynchronize(stream.handle));
            DeviceGuard guard(second->device);
            check(cudaMemcpyPeerAsync(second->wire, second->device, wire, device,
                                      size_t(rows) * Boundary * sizeof(BF), second->stream.handle));
            second->execute(rows, end, last);
            check(cudaStreamSynchronize(second->stream.handle));
        }
    }

    int run(const int *ids, int count, bool fresh, float *logits, unsigned short *residuals,
            int lane, const BF *images, int imageRows, const Sampling *params) {
        select(lane);
        auto &seq = sequence();
        auto &prefix = seq.prefix;
        require(!second || !residuals, "residual tracing requires one GPU");
        require(count > 0 && count <= capacity - (fresh ? 0 : seq.length), "invalid length or context limit");
        require(fresh || seq.length > 0, "start a new sequence before appending");
        require(pausedLane == -1 || (!fresh && !ids), "resume or release the paused prompt first");
        require(ids || (!fresh && count == 1), "missing input");
        require(imageRows >= 0 && (!imageRows || (images && fresh)), "invalid image buffer");
        for (int i = 0; ids && i < count; ++i) require(ids[i] >= -imageRows && ids[i] < Vocab, "invalid token");
        cudaStream_t s = stream.handle;
        if (imageRows) check(cudaMemcpyAsync(w.images, &images, sizeof(images), cudaMemcpyHostToDevice, s));
        // A failed launch may advance the device position. Do not allow
        // appending until the whole step succeeds. Protect KV before restore.
        int end = fresh ? count : seq.length + count;
        seq.length = 0;
        reserveContext(end);
        int skip = 0, saveAt = 0;
        if (fresh) {
            seq.reused = 0;
            if (seq.snapshot && !imageRows) {
                // Keep checkpoints aligned even when projection chunks are larger.
                saveAt = (count - 1) / ProjectionRows * ProjectionRows;
                // The last draft KV row depends on the following embedding.
                skip = match(prefix, ids, count);
                auto best = saved.end();
                for (auto it = saved.begin(); it != saved.end(); ++it) {
                    if (int(it->ids.size()) <= skip + (depth != 0)) continue;
                    int hit = match(it->ids, ids, count);
                    if (hit > skip) {
                        best = it;
                        skip = hit;
                    }
                }
                if (best != saved.end()) {
                    transferPrefix(*best, false);
                    saved.splice(saved.begin(), saved, best);
                }
            }
            prefix.clear();
            if (skip) checkpoint(false);
            else reset();
        }
        if (second) {
            DeviceGuard guard(second->device);
            second->select(lane);
            second->reserveContext(end);
            if (fresh) {
                auto &peer = second->sequence();
                if (skip) {
                    if (int(peer.prefix.size()) != skip || !std::equal(peer.prefix.begin(), peer.prefix.end(), ids)) {
                        auto &records = second->saved;
                        auto match = std::find_if(records.begin(), records.end(), [&](const auto &item) {
                            return int(item.ids.size()) == skip && std::equal(item.ids.begin(), item.ids.end(), ids);
                        });
                        require(match != records.end(), "inconsistent pipeline checkpoint");
                        second->transferPrefix(*match, false);
                        records.splice(records.begin(), records, match);
                    }
                    second->checkpoint(false);
                } else second->reset();
                peer.prefix.clear();
                peer.reused = skip;
            }
        }
        // Host snapshots can migrate between lanes. Restore the token history
        // as well as KV so the draft candidate list sees the right prompt.
        if (ids) check(cudaMemcpyAsync(w.tokens + end - count, ids, count * sizeof(int), cudaMemcpyHostToDevice, s));
        if (depth && !fresh) advanceDraft(Lanes(&lane,1));
        return finishPrompt(ids, count, end, skip, saveAt, skip, params, logits, residuals);
    }

    int finishPrompt(const int *ids, int count, int end, int done, int saveAt, int skip,
                     const Sampling *params, float *logits = nullptr, unsigned short *residuals = nullptr) {
        auto s = stream.handle;
        // Use identical target projections with or without MTP. Only
        // project the vocabulary for the final hidden row of the chunk.
        int tail = !rank && !saveAt && count <= chunk ? count : 1;
        int remaining = count - done - tail;
        while (remaining > 0) {
            int n = std::min(chunk, remaining);
            // Snapshot on the same 64-row boundary, and preserve single-row
            // tails that use the fused decode projections instead of cuBLAS.
            int untilSave = saveAt - (count - 1 - remaining);
            if (untilSave > 0) n = std::min(n, untilSave);
            if (n > 1 && n % ProjectionRows == 1) --n;
            int last = end - remaining + n - 1;
            if (residuals) body(n, last, nullptr, false);
            else execute(n, last, false);
            remaining -= n;
            if (saveAt && count - 1 - remaining == saveAt) {
                checkpoint(true);
                if (second) {
                    DeviceGuard guard(second->device);
                    second->checkpoint(true);
                }
            }
        }
        if (residuals) {
            size_t n = sequence().layers.size() * Streams * Hidden;
            body(tail, end, debug);
            check(cudaMemcpyAsync(residuals, debug, n * sizeof(BF), cudaMemcpyDeviceToHost, s));
        } else if (tail > 1) {
            body(tail, end, nullptr);
        } else {
            execute(1, end, true);
        }
        return readToken(ids, end, saveAt, skip, params, logits);
    }

    int readToken(const int *ids, int end, int saveAt, int skip, const Sampling *params, float *logits) {
        auto &seq = sequence();
        auto s = stream.handle;
        int token;
        // The token buffer is also the next decode input. Only the first
        // pipeline stage reads it, so a sampled ID needs just one upload.
        if (params || logits) {
            Nano &target = second ? *second : *this;
            DeviceGuard guard(target.device);
            auto ts = target.stream.handle;
            if (logits) check(cudaMemcpyAsync(logits, target.w.logits, Vocab * sizeof(float), cudaMemcpyDeviceToHost, ts));
            if (params) target.sampler.draw(target.w.logits, params, 1, &token, ts);
            else if (second) check(cudaStreamSynchronize(ts));
        }
        if (params) {
            check(cudaMemcpyAsync(w.tokens + end, &token, sizeof(int), cudaMemcpyHostToDevice, s));
        } else {
            if (second) check(cudaMemcpyPeerAsync(w.tokens + end, device, second->w.tokens + end,
                                                  second->device, sizeof(int), s));
            check(cudaMemcpyAsync(&token, w.tokens + end, sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        check(cudaStreamSynchronize(s));
        require(token >= 0 && token < Vocab, "no finite logits");
        if (saveAt) {
            auto &prefix = seq.prefix;
            prefix.assign(ids, ids + saveAt + (depth != 0));
            seq.reused = skip;
            remember();
            if (second) {
                DeviceGuard guard(second->device);
                second->sequence().prefix = prefix;
                second->remember();
            }
        }
        seq.length = end;
        return token;
    }
    bool longerHostPrefix(const Prompt &p, int skip) const {
        return std::any_of(saved.begin(), saved.end(), [&](const auto &r) {
            return int(r.ids.size()) > skip + (depth != 0) && match(r.ids, p.ids, p.count) > skip;
        });
    }

    bool slice(Prompt &p) {
        require(p.ids && p.count > 0 && p.count <= capacity, "invalid prompt");
        int lane = p.lane == -1 ? findIdle(p.ids, p.count) : p.lane;
        select(lane);
        auto &seq = sequence();
        int save = seq.snapshot ? (p.count - 1) / ProjectionRows * ProjectionRows : 0;
        int n = save ? save : p.count;
        auto s = stream.handle;
        if (pausedLane == -1) {
            require(!seq.length, "expected idle lane");
            if (!paused || n < 1024 || n > chunk ||
                (save && (match(seq.prefix, p.ids, p.count) || longerHostPrefix(p, 0)))) {
                startPrompts(&p, 1);
                return true;
            }
            for (int i = 0; i < p.count; ++i) require(unsigned(p.ids[i]) < Vocab, "invalid text token");
            if (p.sampling.temperature) (void)SamplingRows(&p.sampling, 1);
            seq.prefix.clear();
            seq.reused = p.reused = 0;
            seq.length = -p.count; // reserved and not yet decodable
            p.lane = pausedLane = lane;
            nextLayer = 0;
            reset();
            check(cudaMemcpyAsync(w.tokens, p.ids, p.count * sizeof(int), cudaMemcpyHostToDevice, s));
        }
        require(pausedLane == lane && seq.length == -p.count, "resume the same prompt");
        // Scale the layer budget inversely with prompt length. Keep whole
        // GEMMs, convolution history, KV rows and the prefix boundary intact.
        int layers = int(seq.layers.size());
        int rounds = 1 + n / 1024;
        int stop = nextLayer + (layers + rounds - 1) / rounds;
        body(n, n, nullptr, !save, false, nullptr, nullptr, nextLayer, stop);
        if (stop < layers) {
            nextLayer = stop;
            check(cudaStreamSynchronize(s));
            return false;
        }
        auto *params = p.sampling.temperature ? &p.sampling : nullptr;
        if (save) {
            checkpoint(true);
            p.token = finishPrompt(p.ids, p.count, p.count, save, save, 0, params);
        } else p.token = readToken(p.ids, p.count, 0, 0, params, nullptr);
        pausedLane = -1;
        return true;
    }

    int startPrompts(Prompt *requests, int count) {
        require(pausedLane == -1, "resume or release the paused prompt first");
        PrefillBatch pack{};
        int lanes[4], rows = 0;
        bool snapshot = false;
        bool resident = !tp && !rank && slots == Experts && hot == capacity && !liveSpan;
        for (int j = 0; j < count; ++j) {
            const auto &p = requests[j];
            require(p.ids && p.count > 0 && p.count <= capacity, "invalid prompt");
            int id = p.lane == -1 ? findIdle(p.ids, p.count, Lanes(lanes, j)) : p.lane;
            if (id == -1 && j) break;
            require(id >= 0 && size_t(id) < sequences.size() && !sequences[id].length &&
                    std::find(lanes, lanes + j, id) == lanes + j, "expected distinct idle lanes");
            lanes[j] = id;
            const auto &seq = sequences[id];
            int save = seq.snapshot ? (p.count - 1) / ProjectionRows * ProjectionRows : 0;
            int skip = save ? match(seq.prefix, p.ids, p.count) : 0;
            if ((skip && !resident) || (save && longerHostPrefix(p, skip))) break;
            int n = save ? save - skip : p.count;
            // Repeated prompts may already be at the snapshot boundary.
            // Keep these together so no zero-sized span reaches a kernel.
            if (rank || n == 1 || n > chunk || rows + n > blas.capacity ||
                (j && (snapshot != bool(save) || pack.small != (n <= 128) || (rows == 0) != (n == 0)))) break;
            pack.small = n <= 128;
            snapshot = save != 0;
            pack.spans[j] = {seq.layers.data(), seq.tokens, seq.position, rows, n, skip};
            rows += n;
            ++pack.size;
        }
        auto sample = [](const Prompt &p) { return p.sampling.temperature ? &p.sampling : nullptr; };
        if (pack.size < 2) {
            auto &p = requests[0];
            p.token = run(p.ids, p.count, true, nullptr, nullptr, lanes[0], nullptr, 0, sample(p));
            p.lane = lanes[0];
            p.reused = sequence().reused;
            return 1;
        }
        auto s = stream.handle;
        int size = pack.size;
        Sampling params[4];
        bool sampling = false;
        for (int j = 0; j < size; ++j) {
            const auto &p = requests[j];
            for (int i = 0; i < p.count; ++i) require(unsigned(p.ids[i]) < Vocab, "invalid text token");
            params[j] = p.sampling;
            sampling |= sample(p) != nullptr;
        }
        if (sampling) (void)SamplingRows(params, size);
        for (int j = 0; j < size; ++j) {
            const auto &p = requests[j];
            select(lanes[j]);
            sequence().prefix.clear();
            sequence().reused = pack.spans[j].skip;
            reserveContext(p.count);
            if (pack.spans[j].skip) checkpoint(false);
            else reset();
            check(cudaMemcpyAsync(w.tokens, p.ids, p.count * sizeof(int), cudaMemcpyHostToDevice, s));
        }
        auto project = [&](const PrefillBatch &group, int total, int tail) {
            if (!total) return;
            body(total, 0, nullptr, false, false, nullptr, &group);
            // Draft projections overwrite w.input. Keep target rows in
            // the idle mixer and replay each lane's original KV plan.
            static_assert(Queries >= Hidden);
            if (!depth) return;
            check(cudaMemcpyAsync(w.mix, w.input, total * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
            for (int j = 0; j < size; ++j) {
                const auto &span = group.spans[j];
                select(lanes[j]);
                draftPrefill(span.count - tail, w.mix + span.first * Hidden, tail);
            }
        };
        project(pack, rows, snapshot ? 0 : 1);
        if (snapshot) {
            // The rows after each checkpoint still share a set of weights.
            // Preserve the fused single-row path for the very last token.
            PrefillBatch suffix{};
            suffix.small = true;
            int total = 0;
            bool join = resident;
            for (int j = 0; j < size; ++j) {
                const auto &span = pack.spans[j];
                select(lanes[j]);
                if (span.count) checkpoint(true);
                int done = span.skip + span.count;
                int n = requests[j].count - done - 1;
                suffix.spans[j] = {span.layers, span.tokens, span.position, total, n, done};
                total += n;
                join &= n >= 2 && total <= blas.capacity;
            }
            suffix.size = size;
            // Freeze the prefix before launching the suffix. Its KV and
            // snapshot are read-only until the next request, so the host
            // copies can overlap the suffix on a separate stream.
            bool overlap = join && prefixCopy.handle;
            if (overlap) check(cudaStreamSynchronize(s));
            if (join) project(suffix, total, 0);
            if (join && !sampling) {
                // Unlike a Decode round, all shifted draft rows already
                // exist. Consume the final inputs without advancing twice.
                int end = 0;
                for (int j = 0; j < size; ++j) end = std::max(end, requests[j].count);
                Lanes group(lanes, size);
                body(size, end, nullptr, true, false, &group, nullptr, 0, SIZE_MAX, true);
            }
            if (overlap) for (int j = 0; j < size; ++j) {
                const auto &p = requests[j];
                select(lanes[j]);
                int save = suffix.spans[j].skip;
                sequence().prefix.assign(p.ids, p.ids + save + (depth != 0));
                remember();
            }
            for (int j = 0; j < size; ++j) {
                auto &p = requests[j];
                select(lanes[j]);
                int save = overlap ? 0 : suffix.spans[j].skip;
                int skip = pack.spans[j].skip;
                if (join && !sampling) p.token = readToken(p.ids, p.count, save, skip, nullptr, nullptr);
                else if (join) {
                    execute(1, p.count, true);
                    p.token = readToken(p.ids, p.count, save, skip, sample(p), nullptr);
                } else p.token = finishPrompt(p.ids, p.count, p.count, save, save, skip, sample(p));
            }
        } else {
            // Every span has at least two rows. Gathering in ascending
            // order cannot overwrite a source that has yet to be read.
            for (int j = 0; j < size; ++j) {
                const auto &span = pack.spans[j];
                auto *last = (depth ? w.mix : w.input) + (span.first + span.count - 1) * Hidden;
                if (depth) check(cudaMemcpyAsync(draft.hidden + lanes[j] * Hidden, last,
                                                 Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                check(cudaMemcpyAsync(w.input + j * Hidden, last, Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
            }
            vocabulary(size, s);
            int tokens[4];
            if (sampling) sampleBatch(Lanes(lanes, size), params, tokens);
            else {
                Greedy<<<size, 1024, 0, s>>>(w, batchChoices);
                for (int j = 0; j < size; ++j) {
                    const auto &span = pack.spans[j];
                    SaveToken<<<1, 1, 0, s>>>(span.position, span.tokens, batchChoices + j);
                }
                check(cudaMemcpyAsync(tokens, batchChoices, size * sizeof(int), cudaMemcpyDeviceToHost, s));
            }
            check(cudaStreamSynchronize(s));
            for (int j = 0; j < size; ++j) {
                require(unsigned(tokens[j]) < Vocab, "no finite logits");
                requests[j].token = tokens[j];
                sequences[lanes[j]].length = requests[j].count;
            }
        }
        for (int j = 0; j < size; ++j) {
            requests[j].lane = lanes[j];
            requests[j].reused = pack.spans[j].skip;
        }
        return size;
    }

    void prepare() {
        require(!sealed(), "warm before sealing");
        if (second) {
            DeviceGuard peer(second->device);
            second->prepare();
        }
        // cuBLASLt plans are mutable per session. Prime every aligned size
        // before capture. Non-aligned tail rows use BF16 on a plan miss.
#if CUDART_VERSION >= 12080
        if (blas.input8) {
            for (int n = ProjectionRows; n <= chunk; n += ProjectionRows) {
                for (auto &l : sequences.front().layers) {
                    auto plan = [&](unsigned char *p, int rows, int k) {
                        if (p) nano_lt::GetPlan(blas.lt,n,rows,k,p+rows*k,blas.input8+n*k,false);
                    };
                    int d = l.gateDown ? ExpertDim : DenseDim;
                    plan(l.out8,Hidden,Queries);
                    plan(l.up8,d,Hidden);
                    plan(l.down8,Hidden,d);
                }
            }
        }
#endif
        if (tp) tp->prepare(stream.handle);
        // Walk the same projections as execution, skipping non-GEMM work.
        // Adding a projection now also prebuilds its replay automatically.
        blas.planning=true;
        blas.planBatch = !rank && sequences.size() > 1;
        for(int n=1;n<=blas.capacity;) {
            auto &layers=sequence().layers;
            for(size_t i=0;i<layers.size();++i) {
                const auto &l=layers[i];
                prefillMixer(blas,w,l,n,n,stream.handle);
                if(l.up) prefillFFN(blas,w,l,n,stream.handle,caches[i],slots,tp.get());
            }
            if(depth && n <= chunk) draftPrefill(n,w.input);
            if (n==blas.capacity) break;
            n=blas.bucket(n+1);
        }
        blas.planning=false;
        // Force lazy CUDA runtime lookups (also the non-graph sampling
        // and rollback paths) before we disallow host allocation.
        auto s=stream.handle;
        auto seed=sampler.counter;
        DraftPosition<<<1,1,0,s>>>(w.position,0);
        if (liveSpan) SetSpan<<<1,1,0,s>>>(liveSpan,slots);
        Sampling cfg[4]={{.8f,20,.9f},{1.f,0,1.f},{},{1.f,1,1.f}};
        int ids[16]{}, accepted[4]{};
        int peak=std::min(4,int(sequences.size()));
        check(cudaMemsetAsync(w.logits,0,size_t(peak)*(depth+1)*Vocab*sizeof(float),s));
        sampler.draw(w.logits,cfg,peak,ids,s);
        if(depth) {
            sampler.propose(w.logits,draft.proposal,draft.peaks,cfg,0,depth,peak,s);
            check(cudaMemsetAsync(sampler.ids,0,peak*depth*sizeof(int),s));
            PackProposal<<<1,32,0,s>>>(w.tokens,draft.proposal,1,1);
            sampler.verify(w.logits,ids,accepted,cfg,peak,1,depth,s);
        }
        check(cudaStreamSynchronize(s));
        // Discard this graph after binding lazy runtime stubs. No model
        // state, prefix or sampler history is committed by a capture.
        cudaGraph_t probe{};
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        try {
            if (depth) {
                int id=0;
                propose(Lanes(&id,1),0,capacity,true,nullptr,!tp);
                RestoreDraft<<<1, 256, 0, s>>>(sequence().rollback, draft.states, draft.histories, depth);
                if (peak>1) {
                    int subset[]={0,1,2,3};
                    propose(Lanes(subset,peak),0,capacity,true,nullptr);
                }
            }
            if (liveSpan) for(size_t i=0;i<caches.size();++i)
                if (sequence().layers[i].backing) caches[i].resize(sequence().layers[i],maxSlots,s);
            body(2,capacity,nullptr,true);
            if (peak == 4 && !rank)
                RecurrentGDP<1><<<dim3(Heads, V / RowsPerBlock, 4), RowsPerBlock * GdpLanes, 0, s>>>(
                    w, sequence().layers[0], 2);
            if(rank!=2) SaveToken<<<1,1,0,s>>>(w.position,w.tokens,w.tokens,true);
            check(cudaStreamEndCapture(s,&probe));
        } catch(...) {
            cudaStreamEndCapture(s,&probe);
            if (probe) cudaGraphDestroy(probe);
            throw;
        }
        check(cudaGraphDestroy(probe));
        sampler.counter=seed;
        int keepActive=active;
        int lanes[4];
        const int count=std::min(4,int(sequences.size()));
        for (int hybrid=0;hybrid<=1;++hybrid) {
            if (hybrid ? slots==Experts : maxSlots<Experts) continue;
            active=hybrid ? slots : Experts;
            for(int indexed=0;indexed<=int(capacity>Top);++indexed) {
                const int end=indexed ? capacity : Top;
                for(int i=0;i<count;++i) {
                    select(i);
                    auto &g=sequence().decode[hybrid][indexed];
                    if (!g.executable) capture(g,end,1);
                    if (capacity>chunk && (!hybrid || slots>=ProjectionRows)) {
                        auto &p=sequence().prefill[hybrid][indexed];
                        if (!p.executable) capture(p,end,chunk);
                    }
                }
                for(int mask=1;mask<(1<<count);++mask) {
                    int n=0;
                    for(int j=0;j<count;++j) if(mask&(1<<j)) lanes[n++]=j;
                    for(int width=(n==1?2:1);width<=depth+1;++width) {
                        if (n*width*Selected<=slots) launchBatch(Lanes(lanes,n),end,width,true);
                    }
                }
            }
        }
        warmed=true;
        active=keepActive;
        select(0);
        check(cudaDeviceSynchronize());
    }
};

Nano *open(const Config &cfg) {
    require(cfg.directory && cfg.pipeline != cfg.device, "missing directory or duplicate device");
    DeviceGuard guard(cfg.device);
    auto create = [&](int id,int rank) {
        return new Nano(cfg,id,rank);
    };
    std::unique_ptr<Nano> engine(create(cfg.device,cfg.pipeline<0?0:1));
    if (cfg.pipeline>=0) {
        DeviceGuard peer(cfg.pipeline);
        engine->attach(create(cfg.pipeline,2));
    }
    return engine.release();
}

void close(Nano *m) {
    if (!m) return;
    DeviceGuard guard(m->device);
    delete m;
}
void warm(Nano *m) { DeviceGuard guard(m->device); m->prepare(); }
int idleLane(Nano *m,const int *ids,int count) {
    std::lock_guard guard(m->lock);
    return m->findIdle(ids,count);
}
void release(Nano *m,int lane) { DeviceGuard guard(m->device); m->release(lane); }
DraftStats draftStats(Nano *m) { return m->draftStats(); }
Stats stats(Nano *m) {
    DeviceGuard guard(m->device);
    unsigned long long s[9];
    m->readStats(s);
    return {s[0],s[1],s[2],s[3],s[4],s[5],s[6],s[7],s[8]};
}
int step(Nano *m,int lane,const int *ids,int count,bool fresh,const Sampling *params,
         const void *images,int imageRows,float *logits,unsigned short *trace) {
    DeviceGuard guard(m->device);
    std::lock_guard locked(m->lock);
    return m->run(ids,count,fresh,logits,trace,lane,static_cast<const BF *>(images),imageRows,params);
}
int prefill(Nano *m,Prompt *prompts,int count) {
    DeviceGuard guard(m->device);
    std::lock_guard locked(m->lock);
    require(prompts && count>=1 && count<=4,"invalid prompt batch");
    return m->startPrompts(prompts,count);
}
bool prefillSlice(Nano *m,Prompt &prompt) {
    DeviceGuard guard(m->device);
    std::lock_guard locked(m->lock);
    return m->slice(prompt);
}
void batch(Nano *m,int n,const int *lanes,int *out,const Sampling *params) {
    DeviceGuard guard(m->device);
    require(lanes && out && n>=2 && n<=4,"invalid batch");
    m->batchStep(Lanes(lanes,n),out,params);
}
int speculate(Nano *m,int n,const int *lanes,int limit,float minP,int *out,int *counts,const Sampling *params) {
    DeviceGuard guard(m->device);
    require(lanes && out && counts && n>=1 && n<=4,"invalid MTP batch");
    return m->speculate(Lanes(lanes,n),limit,minP,out,counts,params);
}
} // namespace nano95
