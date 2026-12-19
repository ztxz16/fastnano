#pragma once

#include "attention.cuh"
#include "grouped.cuh"
#include "cache.cuh"
#include "tensor_parallel.cuh"
#include <cublas_v2.h>
#include <map>
#include <tuple>
#if CUDART_VERSION >= 12080
#include "lt.cuh"
#endif

namespace fastnano {

// Batched Decode and MTP verification update history in place.
// Verification stores a rollback point for each draft token.
__global__ void Convolve(Work batch, Layer l, int count, const __grid_constant__ DecodeState lanes, BF *saved) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Conv) return;
    int seq = blockIdx.z;
    BF *history = lanes.history[seq] + i * 3;
    float a = float(history[0]), b = float(history[1]), c = float(history[2]);
    const BF *f = l.filter + i * 4;
    for (int j = 0; j < count; ++j) {
        BF &x = batch.projected[(seq * count + j) * GDP + i];
        float d = float(x);
        x = convolve4(f, a, b, c, d);
        a = b;
        b = c;
        c = d;
        if (saved && j + 1 < count) {
            BF *dest = saved + ((seq * lanes.pitch + j) * Conv + i) * 3;
            dest[0] = BF(a);
            dest[1] = BF(b);
            dest[2] = BF(c);
        }
    }
    history[0] = BF(a);
    history[1] = BF(b);
    history[2] = BF(c);
}

__global__ void Router(Work w, Layer l) {
    route(w.row(blockIdx.x), l.routerBias);
}

struct Blas {
    struct Op {
        cudaGraphExec_t graph = nullptr;
        Op() = default;
        Op(const Op &) = delete;
        ~Op() { if(graph) cudaGraphExecDestroy(graph); }
    };
    // All GEMM destinations are scratch planes of capacity rows. Only GEMMs
    // may see extra rows. Routing, position updates and KV use the true n.
    using Key = std::tuple<uintptr_t,uintptr_t,uintptr_t,int>;
    std::map<Key,Op> ops;
    int capacity=0, chunk=0;
    cudaStream_t main=nullptr;
    bool planning=false, planBatch=false;
    int bucket(int n) const {
        if(n<=4) return n;
        if(n>32 && n<64) return 63; // Preserve the sub-64 BF16 path.
        int unit=n<=32 ? 8 : n<=128 ? 32 : n<=512 ? 64 : n<=1024 ? 128 : n<=MaxPrefill ? 256 : 1024;
        return std::min((n+unit-1)/unit*unit,capacity);
    }
    template<class F>
    bool replay(const void *weight, const void *src, const void *out, int n, F submit) {
        if(!planning && !sealed()) return false;
        n=bucket(n);
        Key key{uintptr_t(weight),uintptr_t(src),uintptr_t(out),n};
        if(planning) {
            auto [it, inserted]=ops.try_emplace(key);
            if(!inserted) return true;
            cudaGraph_t graph=nullptr;
            check(cudaStreamBeginCapture(main,cudaStreamCaptureModeThreadLocal));
            try { submit(n); }
            catch(...) {
                cudaStreamEndCapture(main,&graph);
                if(graph) cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(main,&graph));
            auto status=cudaGraphInstantiate(&it->second.graph,graph,0);
            cudaGraphDestroy(graph);
            check(status);
        } else {
            auto it=ops.find(key);
            require(it!=ops.end(),"unplanned matrix multiplication");
            check(cudaGraphLaunch(it->second.graph,main));
        }
        return true;
    }
    cublasHandle_t handle = nullptr;
    cudaStream_t side = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    BF *gdpScratch = nullptr;

    // BF16 remains available for short tails and cuBLASLt plan misses.
    // Both Prefill and Decode read the packed weights when available.
#if CUDART_VERSION >= 12080
    fastnano_lt::State lt;
    unsigned char *input8 = nullptr;
    void *workspace = nullptr;
    static constexpr size_t workspaceBytes = 32ull << 20;
#endif
    template<class Fn>
    static void denseMatrices(std::vector<Layer> &layers, Fn visit) {
        for (Layer &l : layers) {
            if (!l.state) visit(l.out8, l.output, Hidden, Queries);
            if (l.up) {
                int d = l.gateDown ? ExpertDim : DenseDim;
                visit(l.up8, l.up, d, Hidden);
                visit(l.down8, l.down, Hidden, d);
            }
        }
    }

    static size_t denseBytes(std::vector<Layer> &layers, int chunk) {
        size_t bytes = packedBytes(chunk, DenseDim);
        denseMatrices(layers, [&](unsigned char *&, const BF *, int rows, int k) { bytes += packedBytes(rows, k); });
        return bytes;
    }

    void prepareDense(Storage &gpu, std::vector<Layer> &layers, int chunk) {
#if CUDART_VERSION >= 12080
        size_t bytes = denseBytes(layers, chunk);
        size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        if (free < bytes + workspaceBytes + (1ull << 30) ||
            !fastnano_lt::Supported(cublasLtCreate(&lt.handle))) return;
        workspace = gpu.make<unsigned char>(workspaceBytes);
        input8 = gpu.make<unsigned char>(bytes);
        auto *next = input8 + packedBytes(chunk, DenseDim);
        denseMatrices(layers, [&](unsigned char *&dst, const BF *src, int rows, int k) {
            dst = next;
            next += packedBytes(rows, k);
            PackDense<<<(rows * k / 8 + 255) / 256, 256>>>(src, dst, rows, k);
            check(cudaGetLastError());
        });
#endif
    }

    void dense(int n, int rows, int k, BF *weight, BF *src, BF *out, unsigned char *packed, cudaStream_t s) {
        if (!replay(weight,src,out,n,[&](int m){denseOp(m,rows,k,weight,src,out,packed,s);}))
            denseOp(n,rows,k,weight,src,out,packed,s);
    }
    void denseOp(int n, int rows, int k, BF *weight, BF *src, BF *out, unsigned char *packed, cudaStream_t s) {
#if CUDART_VERSION >= 12080
        // Prefix snapshots are aligned to 64 tokens. Keep that first tile
        // on the same arithmetic path as the rest of an extended prompt.
        if (packed && n >= ProjectionRows) {
            auto *a = packed + rows * k, *b = input8 + n * k;
            cudaStreamCaptureStatus capture;
            check(cudaStreamIsCapturing(s, &capture));
            auto *plan = fastnano_lt::GetPlan(lt, n, rows, k, a, b, capture != cudaStreamCaptureStatusNone);
            if (plan && plan->workspaceBytes <= workspaceBytes) {
                PackDense<<<(n * k / 8 + 255) / 256, 256, 0, s>>>(src, input8, n, k);
                if (fastnano_lt::Run(lt, *plan, packed, input8, out, a, b, workspace, s)) return;
            }
        }
#endif
        multiply(n,rows,k,weight,src,out,0,0);
    }

    void overlap(BF *temp) {
        gdpScratch = temp;
        check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }

    ~Blas() {
        if (side) cudaStreamDestroy(side);
        if (ready) cudaEventDestroy(ready);
        if (done) cudaEventDestroy(done);
        if (handle) cublasDestroy(handle);
    }

    void init(cudaStream_t s, Storage &gpu, int rows, int limit) {
        main=s;
        capacity=rows;
        chunk=limit;
        constexpr size_t bytes = 32ull << 20;
        void *work = gpu.make<unsigned char>(bytes);
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(handle, s) == CUBLAS_STATUS_SUCCESS &&
                cublasSetWorkspace(handle, work, bytes) == CUBLAS_STATUS_SUCCESS, "cannot initialize cuBLAS");
    }

    template<class T>
    void gemm(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride = 0, int outStride = 0) {
        auto submit=[&](int m){multiply(m,rows,k,weight,src,out,inStride,outStride);};
        if(!replay(weight,src,out,n,submit)) submit(n);
    }
    template<class T>
    void multiply(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride, int outStride) {
        float one = 1, zero = 0;
        const auto type = sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_16BF;
        int lhs = inStride ? inStride : k, dst = outStride ? outStride : rows;
        auto err = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one,
                                weight, CUDA_R_16BF, k, src, CUDA_R_16BF, lhs,
                                &zero, out, type, dst, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        require(err == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");
    }
};

inline void sparseAttention(Work w, Layer l, int n, int maxPosition, cudaStream_t s, bool prefill = false,
                            AttentionBatch lanes = {}) {
    SparseCache<<<dim3(10, 1, n), Experts, 0, s>>>(w, l, lanes);
    const bool stage = l.cold && maxPosition > l.hot;
    // Sparse layers start their experts after attention. Use that idle
    // plane to select more queries per launch without growing KV scratch.
    int group = ProjectionRows;
    if (prefill && maxPosition > Top && n > ProjectionRows) {
        constexpr int words = Selected * ExpertDim * sizeof(BF) / sizeof(unsigned);
        int tiles = n * words / w.capacity / ProjectionRows;
        if (tiles >= 2) {
            w.scores = reinterpret_cast<unsigned *>(w.expertUp);
            group = std::min(8, tiles) * ProjectionRows;
        }
    }
    for (int start = 0; start < n; start += ProjectionRows) {
        int count = std::min(n - start, ProjectionRows);
        if (maxPosition > Top && start % group == 0) {
            int span = std::min(n - start, group);
            int blocks = std::min(2048, (maxPosition + 3) / 4);
            if (prefill) PrefillIndex<<<dim3((blocks + 7) / 8, (span + 3) / 4), 128, 0, s>>>(w, l.index, start, span);
            else IndexScores<<<dim3(blocks, 1, count), 128, 0, s>>>(w, l.index, start, lanes);
            SelectPositions<<<dim3(1, 1, span), 256, 0, s>>>(w, start, lanes);
        }
        int step = stage ? StageRows : count;
        for (int i = 0; i < count; i += step) {
            int rows = std::min(step, count - i);
            if (stage) GatherCold<<<dim3(Top, 1, rows), 2 * Head / 8, 0, s>>>(w, l, start + i);
            if (prefill) PrefillAttention<<<dim3(Splits, 1, rows), 128, 0, s>>>(w, l, start + i);
            else AttentionTiles<<<dim3(Splits, AttnHeads, rows), Head, 0, s>>>(w, l, start + i, lanes);
        }
        AttentionMerge<<<dim3(AttnHeads, 1, count), Head, 0, s>>>(w, start, lanes);
    }
}

inline void tensorExperts(Work w, Layer l, int jobs, cudaStream_t s) {
    TensorExpert<true><<<dim3(ExpertDim / TensorColumns, jobs), 128, 0, s>>>(w, l);
    TensorExpert<false><<<dim3(Latent / TensorColumns, jobs), 128, 0, s>>>(w, l);
}

struct PrefillBatch {
    static constexpr int SmallRows = 128;
    struct Span {
        const Layer *layers;
        int *tokens, *position;
        int first, count, skip;
        int end() const { return skip + count; }
        Work view(Work w) const {
            Work row = w.row(first);
            row.tokens = tokens;
            row.position = position;
            // Attention tiles run serially and each starts at scratch row 0.
            row.scores = w.scores;
            row.parts = w.parts;
            return row;
        }
    } spans[4];
    int size = 0;
    bool small = false;
};

// Reuse the prewarmed single-request plans when joining GEMMs
// would change the reduction order. Stage through fixed scratch addresses
// so graph keys do not depend on the preceding prompts' lengths.
template<class T, class F>
inline void projectSpans(const PrefillBatch &batch, BF *src, int stride, T *out, int pitch,
                         BF *input, T *output, cudaStream_t s, F project) {
    for (int j = 0; j < batch.size; ++j) {
        const auto &span = batch.spans[j];
        check(cudaMemcpyAsync(input, src + span.first * stride, span.count * stride * sizeof(BF),
                              cudaMemcpyDeviceToDevice, s));
        project(span.count, input, output);
        check(cudaMemcpyAsync(out + span.first * pitch, output, span.count * pitch * sizeof(T),
                              cudaMemcpyDeviceToDevice, s));
    }
}

inline void denseRows(Blas &blas, Work w, int n, int rows, int k, BF *weight, BF *src, BF *out,
                      unsigned char *packed, cudaStream_t s, const PrefillBatch *batch) {
    auto project = [&](int m, BF *in, BF *dst) { blas.dense(m, rows, k, weight, in, dst, packed, s); };
    // Once the mixer has consumed its projection, the same plane fits
    // the largest dense input and output, including GEMM bucket padding.
    static_assert(GDP >= Hidden + DenseDim && DenseDim >= Queries && DenseDim >= ExpertDim);
    auto *temp = w.projected + blas.capacity * k;
    if (blas.planning && n > blas.chunk) return;
    if (blas.planning && blas.planBatch) project(n, w.projected, temp);
    if (batch) projectSpans(*batch, src, k, out, rows, w.projected, temp, s, project);
    else project(n, src, out);
}

inline void prefillMixer(Blas &blas, Work w, Layer l, int n, int end, cudaStream_t s,
                         const PrefillBatch *batch = nullptr, int layer = 0) {
    if (l.gateDown) {
        // A wider FP32 gate GEMM can change the reduction order and flip
        // top-10 routing. Replay each lane's original shape at fixed addresses.
        // Both scratch planes are dead until the mixer projection below.
        auto gate = [&](int m, BF *in, float *out) { blas.gemm(m, Experts, Hidden, l.gateDown, in, out, 2 * Hidden); };
        auto down = [&](int m, BF *in, BF *out) {
            blas.gemm(m, Latent, Hidden, l.gateDown + Experts * Hidden, in, out, 2 * Hidden);
        };
        auto *temp = reinterpret_cast<BF *>(w.parts);
        if (blas.planning && blas.planBatch && n <= blas.chunk) {
            gate(n, w.projected, w.parts);
            down(n, w.projected, temp);
        }
        if (batch) {
            // The gate and latent projections share one input. Reuse both
            // the staged rows and the output workspace in stream order.
            for (int j = 0; j < batch->size; ++j) {
                const auto &span = batch->spans[j];
                Work row = span.view(w);
                check(cudaMemcpyAsync(w.projected, row.shortcut, span.count * 2 * Hidden * sizeof(BF),
                                      cudaMemcpyDeviceToDevice, s));
                gate(span.count, w.projected, w.parts);
                check(cudaMemcpyAsync(row.router, w.parts, span.count * Experts * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s));
                down(span.count, w.projected, temp);
                check(cudaMemcpyAsync(row.latent, temp, span.count * Latent * sizeof(BF),
                                      cudaMemcpyDeviceToDevice, s));
            }
        } else {
            gate(n, w.shortcut, w.router);
            down(n, w.shortcut, w.latent);
        }
    }
    if (l.state) {
        // The wide GDP input projection also batches short continuations.
        // Its narrower output still needs each lane's own reduction plan.
        blas.gemm(n, GDP, Hidden, l.project, w.input, w.projected);
        if (!blas.planning) {
            if (l.gateDown) Router<<<n, Experts, 0, s>>>(w, l);
            if (l.gateDown && blas.side) {
                // The router reads the pre-mixer shortcut. Experts can run
                // concurrently with GDP once their scratch spaces are disjoint.
                check(cudaEventRecord(blas.ready, s));
                check(cudaStreamWaitEvent(blas.side, blas.ready));
                SortRoutes<<<1, Experts, 0, blas.side>>>(w, n * Selected, nullptr);
                tensorExperts(w, l, maxJobs(n * Selected), blas.side);
                check(cudaEventRecord(blas.done, blas.side));
                w.expertUp = blas.gdpScratch;
            }
            GdpBatch gdp{};
            int lanes = batch ? batch->size : 1;
            for (int j = 0; j < lanes; ++j) {
                Work part = w;
                Layer local = l;
                int count = n;
                if (batch) {
                    const auto &span = batch->spans[j];
                    local = span.layers[layer];
                    count = span.count;
                    part.projected += span.first * GDP;
                    part.expertUp += span.first * Heads * (sizeof(GdpInputs) / sizeof(BF));
                    gdp.spans[j] = {local.state, span.first, count};
                }
                PrepareGDP<<<dim3(Heads, count), 32 * (Steps + 1), 0, s>>>(part, local);
                AdvanceHistory<<<(Conv + 255) / 256, 256, 0, s>>>(part, local, count);
            }
            dim3 grid(Heads, V / RowsPerBlock, lanes);
            if (lanes == 4) RecurrentGDP<1><<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
            else RecurrentGDP<<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
            NormalizeHeads<true><<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
        }
        auto output = [&](int m, BF *in, BF *out) {
            blas.gemm(m, Hidden, Heads * V, l.output, in, out, Queries);
        };
        auto *temp = w.projected + blas.capacity * Queries;
        if (blas.planning && blas.planBatch && n <= PrefillBatch::SmallRows) output(n, w.projected, temp);
        if (batch && batch->small)
            projectSpans(*batch, w.mix, Queries, w.update, Hidden, w.projected, temp, s, output);
        else output(n, w.mix, w.update);
    } else {
        auto qkv = [&](int m, BF *in, BF *out) { blas.gemm(m, QKV, Hidden, l.project, in, out, Hidden, GDP); };
        if (blas.planning && blas.planBatch && n <= PrefillBatch::SmallRows) qkv(n, w.sharedUp, w.expertUp);
        if (batch && batch->small)
            projectSpans(*batch, w.input, Hidden, w.projected, GDP, w.sharedUp, w.expertUp, s, qkv);
        else qkv(n, w.input, w.projected);
        // Short prompts only need the index keys. Longer spans query
        // their own index with the same projections as standalone Prefill.
        constexpr int key = QKV + 4 * Index;
        auto queries = [&](int m, BF *in, BF *out) {
            blas.gemm(m, 4 * Index, Hidden, l.project + QKV * Hidden, in, out + QKV, Hidden, GDP);
        };
        auto keys = [&](int m, BF *in, BF *out) {
            blas.gemm(m, Index + 4, Hidden, l.project + key * Hidden, in + Hidden,
                      out + key, 2 * Hidden, GDP);
        };
        static_assert(DenseDim >= 2 * Hidden && Selected * ExpertDim >= GDP);
        if (blas.planning && blas.planBatch && n <= blas.chunk) {
            queries(n, w.sharedUp, w.expertUp);
            keys(n, w.sharedUp, w.expertUp);
        }
        if (batch) {
            for (int j = 0; j < batch->size; ++j) {
                const auto &span = batch->spans[j];
                Work row = span.view(w);
                int last = span.end();
                if (last > Top) {
                    check(cudaMemcpyAsync(w.sharedUp, row.indexQ, span.count * Hidden * sizeof(BF),
                                          cudaMemcpyDeviceToDevice, s));
                    queries(span.count, w.sharedUp, w.expertUp);
                }
                check(cudaMemcpyAsync(w.sharedUp, row.shortcut, span.count * 2 * Hidden * sizeof(BF),
                                      cudaMemcpyDeviceToDevice, s));
                keys(span.count, w.sharedUp, w.expertUp);
                int begin = last > Top ? QKV : key;
                check(cudaMemcpy2DAsync(row.projected + begin, GDP * sizeof(BF), w.expertUp + begin, GDP * sizeof(BF),
                                        (Sparse - begin) * sizeof(BF), span.count, cudaMemcpyDeviceToDevice, s));
                sparseAttention(row, span.layers[layer], span.count, last, s, true);
            }
        } else {
            queries(n, w.indexQ, w.projected);
            keys(n, w.shortcut, w.projected);
            if (!blas.planning) sparseAttention(w, l, n, end, s, true);
        }
        denseRows(blas, w, n, Hidden, Queries, l.output, w.mix, w.update, l.out8, s, batch);
    }
}

inline void prefillFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int active,
                       TensorParallel *tp, const PrefillBatch *batch = nullptr) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : DenseDim;
    bool early = moe && l.state && blas.side;
    if (!blas.planning && moe && !early) {
        bool hybrid = active < Experts;
        SortRoutes<<<1, Experts, 0, s>>>(w, n * Selected, hybrid ? cache.view.keyToSlot : nullptr);
        int stride = hybrid ? active : n * Selected;
        for (int first = 0; first < n * Selected; first += stride) {
            int rows = std::min(stride, n * Selected - first);
            if (hybrid) {
                cache.ensure(l, w.sorted + first, rows, s);
                GroupRoutes<<<1, Experts, 0, s>>>(w.sorted + first, rows, w.jobs, w.numJobs, first);
            }
            int jobs = maxJobs(rows);
            if (tp) tp->experts<true>(w, l, n, jobs, s);
            else tensorExperts(w, l, jobs, s);
        }
    }
    denseRows(blas, w, n, d, Hidden, l.up, w.input, w.sharedUp, l.up8, s, batch);
    if (!blas.planning) {
        if (early) check(cudaStreamWaitEvent(s, blas.done));
        PrepareDown<true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    }
    denseRows(blas, w, n, Hidden, d, l.down, w.sharedUp, w.update, l.down8, s, batch);
    if (moe) {
        auto raise = [&](int m, BF *in, BF *out) { blas.gemm(m, Hidden, Latent, l.raise, in, out); };
        if (blas.planning && blas.planBatch && n <= PrefillBatch::SmallRows) raise(n, w.sharedUp, w.projected);
        if (batch && batch->small)
            projectSpans(*batch, w.latent, Latent, w.extra, Hidden, w.sharedUp, w.projected, s, raise);
        else raise(n, w.latent, w.extra);
    }
}
} // namespace fastnano
