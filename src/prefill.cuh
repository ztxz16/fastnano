#pragma once

#include "attention.cuh"
#include "grouped.cuh"
#include "cache.cuh"
#ifdef FASTNANO_SM7X
#include "sm75.cuh"
#endif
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
#ifdef FASTNANO_SM7X
    MatrixEngine engine;
#endif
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
    bool planning=false, planBatch=false, compact=false;
    int bucket(int n) const {
#ifdef FASTNANO_SM7X
        return std::min(MatrixEngine::planColumns(n), capacity);
#else
        if(n<=4) return n;
        if(n>32 && n<64) return 63; // Preserve the sub-64 BF16 path.
        int unit=n<=32 ? 8 : n<=128 ? 32 : n<=512 ? 64 : n<=1024 ? 128 : n<=MaxPrefill ? 256 : 1024;
        // On constrained sessions, fewer large GEMM shapes leave space
        // for a full prompt chunk. Only GEMM may touch the extra rows.
        if (compact && n > 256) unit = n <= 512 ? 256 : n <= 1024 ? 512 : n <= 2048 ? 1024 : 2048;
        return std::min((n+unit-1)/unit*unit,capacity);
#endif
    }
    template<class F>
    bool replay(const void *weight, const void *src, const void *out, int n, F submit) {
#ifdef FASTNANO_SM7X
        // Only the inner GEMM uses the engine's fixed scratch addresses.
        return false;
#else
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
#endif
    }
    cublasHandle_t handle = nullptr;
    SideStream side, experts;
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
        side.init();
        if (!temp) experts.init();
    }

    // The extra stream serves either a full-residency GDP projection
    // with its own scratch, or the single-device SM75 expert cache.
    bool streamExperts() const { return experts.stream; }

    ~Blas() {
        if (handle) cublasDestroy(handle);
    }

    void init(cudaStream_t s, Storage &gpu) {
        main=s;
#ifdef FASTNANO_SM7X
        engine.init(gpu, s);
#else
        constexpr size_t bytes = 32ull << 20;
        void *work = gpu.make<unsigned char>(bytes);
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(handle, s) == CUBLAS_STATUS_SUCCESS &&
                cublasSetWorkspace(handle, work, bytes) == CUBLAS_STATUS_SUCCESS, "cannot initialize cuBLAS");
#endif
    }

    template<class T>
    void gemm(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride = 0, int outStride = 0) {
        auto submit=[&](int m){multiply(m,rows,k,weight,src,out,inStride,outStride);};
        if(!replay(weight,src,out,n,submit)) submit(n);
    }
    template<class T>
    void multiply(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride, int outStride) {
#ifdef FASTNANO_SM7X
        if (planning) engine.prepare(n, rows, k);
        else engine.multiply(n, rows, k, weight, src, out, inStride ? inStride : k, outStride ? outStride : rows);
#else
        float one = 1, zero = 0;
        const auto type = sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_16BF;
        int lhs = inStride ? inStride : k, dst = outStride ? outStride : rows;
        auto err = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one,
                                weight, CUDA_R_16BF, k, src, CUDA_R_16BF, lhs,
                                &zero, out, type, dst, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        require(err == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");
#endif
    }
};

constexpr int PeerSelectionMin = 32 * 1024;
constexpr int SplitIndexRows = 64 * 1024;

#if FASTNANO_SM7X == 75
// The peer's expert intermediate is idle throughout attention. Score one
// tile ahead of the owner and return only the selected IDs. No new storage
// or persistent duplicate of the KV index is required.
struct IndexPipeline {
    static constexpr int Pitch = Sparse - QKV;
    int scoreRows = ProjectionRows;
    Work local;
    BF *keys;
    TensorParallel *tp;

    bool init(TensorParallel *pair, Work w, Layer l, int n, int limit, cudaStream_t s) {
        if (!pair || !pair->splitDense || n < 512 || limit <= 8192) return false;
        // The returned ID tile uses uint4 transactions, even on an odd tail.
        size_t query = (size_t(n) * Pitch + 7) & ~size_t(7);
        size_t ids = size_t(n) * Top * 2;
        size_t need = 8 + query + ids + size_t(limit) * Index;
        size_t space = size_t(pair->scratchRows) * Selected * ExpertDim;
        if (need > space) return false;
        // The two contiguous half input planes of the peer GEMM hold
        // up to twelve 1M score rows. Tile the scores independently of
        // the attention tile when a complete score matrix no longer fits.
        bool borrow = need + size_t(limit) * 2 * ProjectionRows > space;
        if (borrow) {
            if (limit <= SplitIndexRows) return false;
            scoreRows = std::min(ProjectionRows, MatrixEngine::Elements / limit / 2 * 2);
            if (scoreRows < 1) return false;
        }
        tp = pair;
        local = w;
        local.capacity = limit;
        local.projected = tp->work.expertUp;
        local.indices = reinterpret_cast<int *>(local.projected + query);
        keys = local.projected + query + ids;
        local.position = reinterpret_cast<int *>(keys + size_t(limit) * Index);
        local.scores =
            borrow ? reinterpret_cast<unsigned *>(tp->peerGemm.a) : reinterpret_cast<unsigned *>(local.position + 4);
        // No dense operation uses the peer GEMM output during sparse selection.
        static_assert(sizeof(Selection) * ProjectionRows <= MatrixEngine::Out * sizeof(float));
        local.parts = tp->peerGemm.c;
        tp->begin(s);
        DeviceGuard guard(tp->peer);
        auto p = tp->stream;
        PullTile<<<1, 1, 0, p>>>(local.position, w.position, 1, 1);
        // SelectPositions skips the dense initial prefix. A captured tile
        // can span that boundary; initialize the IDs copied back in bulk.
        check(cudaMemsetAsync(local.indices, 0, std::min(n, Top) * Top * sizeof(int), p));
        // Score the same transposed index on either rank. Unlike decode
        // graphs, this prefill call knows the exact live prefix.
        PullTile<<<(limit + 7) / 8, 128, 0, p>>>(reinterpret_cast<uint4 *>(keys),
            reinterpret_cast<const uint4 *>(l.index), limit * (Index / 8), limit * (Index / 8));
        PullTile<<<dim3((Pitch + 255) / 256, n), 128, 0, p>>>(reinterpret_cast<unsigned *>(local.projected),
                                                              reinterpret_cast<const unsigned *>(w.projected + QKV),
                                                              Pitch / 2, GDP / 2);
        return true;
    }

    // The owner's fixed work (KV staging, 16 heads and merge) costs
    // about as much as scoring 4M key/query pairs. As the prefix grows,
    // split more evenly. Keep both tiles even for two-query scoring.
    int peerRows(int count) const {
        if (local.capacity <= SplitIndexRows) return count;
        int extra = ((1 << 20) + local.capacity / 2) / local.capacity;
        return std::min(count, ProjectionRows / 2 + 2 * extra);
    }

    // Both ranks score the same packed index. Compact only the long
    // tiles, where rescanning every key for the low radix digits dominates.
    template<int Stride>
    static void score(Work w, const BF *index, int limit, int first, int rows, cudaStream_t s) {
        if (limit >= 2 * SplitIndexRows) {
            TiledIndex<1, Stride, true, 4><<<dim3(rows, 256), 96, 0, s>>>(w, index, first, rows);
            return selectTiles<true>(w, limit, s, first, rows);
        }
        constexpr int blocks = Stride == Pitch ? 128 : 256;
        TiledIndex<2, Stride, true><<<dim3((rows + 1) / 2, blocks), 128, 0, s>>>(w, index, first, rows);
        if (limit > PeerSelectionMin) selectTiles(w, limit, s, first, rows);
        else SelectPositions<<<dim3(1, 1, rows), 256, 0, s>>>(w, first);
    }

    void submit(Work w, int start, int n) {
        DeviceGuard guard(tp->peer);
        auto p = tp->stream;
        int count = peerRows(std::min(n - start, ProjectionRows));
        for (int i = 0; i < count; i += scoreRows) {
            int rows = std::min(scoreRows, count - i);
            score<Pitch>(local, keys, local.capacity, start + i, rows, p);
        }
        int length = count * Top / 4;
        PullTile<<<(length + 127) / 128, 128, 0, p>>>(reinterpret_cast<uint4 *>(w.indices + start * Top),
                                                      reinterpret_cast<const uint4 *>(local.indices + start * Top),
                                                      length, length);
        check(cudaEventRecord(tp->done, p));
    }
};

// The peer finishes whole causal queries while the owner works on later
// rows. Only copy the prefix visible to the peer's last query.
__global__ void PullAttention(BF *kv, BF *index, const __grid_constant__ Layer src, int limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (CacheRow / 8), col = i % (CacheRow / 8) * 8;
    if (row < limit) {
        auto from = col < 2 * Head ? src.kvRow(row) + col : src.index + row * Index + col - 2 * Head;
        auto to = col < 2 * Head ? kv + (limit - 1 - row) * 2 * Head + col : index + row * Index + col - 2 * Head;
        *reinterpret_cast<Vec8 *>(to) = *reinterpret_cast<const Vec8 *>(from);
    }
}

inline int peerAttention(TensorParallel &tp, Work w, Layer l, int n, int end, cudaStream_t s) {
    // The first Top queries have a triangular work distribution. With
    // a full prefix both sides process the same number of keys per row.
    int dense = std::clamp(Top - (end - n), 0, n);
    int rows = (n / 2 + dense / 8) / ProjectionRows * ProjectionRows;
    int limit = end - n + rows;
    // Reuse the idle peer expert and GEMM planes. The routing permutation
    // and latent are still in use by the expert phase after the mixer.
    size_t need = size_t(rows) * (GDP + Top * 2) + size_t(limit) * CacheRow + 8;
    if (need > size_t(tp.scratchRows) * Selected * ExpertDim) return 0;
    static_assert(ProjectionRows * AttnHeads * Splits * (Head + 2) <= MatrixEngine::Elements);
    static_assert(ProjectionRows * SplitIndexRows <= MatrixEngine::Out);
    Work q = w;
    q.projected = tp.work.expertUp;
    q.indices = reinterpret_cast<int *>(q.projected + rows * GDP);
    BF *kv = reinterpret_cast<BF *>(q.indices + rows * Top);
    BF *index = kv + limit * 2 * Head;
    q.position = reinterpret_cast<int *>(index + limit * Index);
    q.capacity = limit;
    q.parts = reinterpret_cast<float *>(tp.peerGemm.a);
    q.scores = reinterpret_cast<unsigned *>(tp.peerGemm.c);
    tp.fork(s, [&] {
        auto stream = tp.stream;
        PullTile<<<1, 1, 0, stream>>>(q.position, w.position, 1, 1);
        int vectors = limit * (CacheRow / 8);
        PullAttention<<<(vectors + 127) / 128, 128, 0, stream>>>(kv, index, l, limit);
        check(cudaMemcpy2DAsync(q.projected, GDP * sizeof(BF), w.projected, GDP * sizeof(BF),
                                Sparse * sizeof(BF), rows, cudaMemcpyDeviceToDevice, stream));
        l.kv = kv + (limit - 1) * 2 * Head;
        l.kvStride = 2 * Head;
        l.hot = limit;
        for (int i = 0; i < rows; i += ProjectionRows) {
            if (end - n + i + ProjectionRows > Top)
                IndexPipeline::score<GDP>(q, index, limit, i, ProjectionRows, stream);
            SharedAttention<8><<<dim3(Splits, AttnHeads / 8, ProjectionRows), SharedThreads, 0, stream>>>(q, l, i);
            AttentionMerge<<<dim3(AttnHeads, 1, ProjectionRows), Head, 0, stream>>>(q, i);
        }
    });
    return rows;
}

#endif

inline void sparseAttention(Work w, Layer l, int n, int maxPosition, cudaStream_t s, bool prefill = false,
                            AttentionBatch lanes = {}, TensorParallel *tp = nullptr, int workspaceRows = 0,
                            int reserved = 0) {
    if (prefill || lanes.width || n > StageRows) l.recent = {};
    SparseCache<<<dim3(10, 1, n), Experts, 0, s>>>(w, l, lanes);
#if FASTNANO_SM7X == 75
    IndexPipeline pipe;
#endif
    int *table = nullptr;
    int slots = 0;
    bool stage = l.cold && maxPosition > l.hot;
    // The FFN's up projection is idle during the sparse mixer. Scores
    // grow from its front, and a long cold prefix can use the other end.
    // Never copy more rows than the individual top-k gathers would read.
    constexpr int rowWords = 2 * Head * sizeof(BF) / sizeof(unsigned);
    // An unpacked local mixer can borrow the entire FFN workspace even
    // for a short append. Packed and interleaved spans own only n rows.
    auto scratchBase = w.expertUp + reserved * Selected * ExpertDim;
    int rows = workspaceRows ? workspaceRows - reserved : n;
    int scratch = rows * Selected * ExpertDim * int(sizeof(BF)) / int(sizeof(unsigned));
    if (stage && prefill) {
        int cold = maxPosition - l.hot;
        bool rolling = (workspaceRows || (tp && tp->splitDense)) && maxPosition - n >= Top &&
                       scratch / rowWords >= ProjectionRows * Top && cold + 2 <= rows * DenseDim / 2;
        if (cold <= n * Top && (cold <= StageRows * Top || cold <= scratch / rowWords) &&
            !(workspaceRows && rolling && cold > n * Top / 8)) {
            if (cold > StageRows * Top) {
                scratch -= cold * rowWords;
                w.stage = scratchBase + size_t(scratch) * (sizeof(unsigned) / sizeof(BF));
            }
            StageContiguous<<<std::min(4096, cold), 2 * Head / 8, 0, s>>>(w.stage, l.cold, w.position, n, l.hot);
            l.cold = w.stage;
            stage = false;
        } else if (rolling) {
            // Keep a rolling window of selected cold rows when the entire
            // prefix no longer fits. Both scratch planes die before FFN.
            slots = scratch / rowWords;
            table = reinterpret_cast<int *>(w.sharedUp + reserved * DenseDim);
            check(cudaMemsetAsync(table, 0, (cold + 2) * sizeof(int), s));
            w.stage = scratchBase;
            scratch = 0;
            stage = false;
        }
    }
    int first = 0;
#if FASTNANO_SM7X == 75
    if (prefill && tp && tp->splitDense && n >= 1024 && maxPosition <= SplitIndexRows && !stage && !table)
        first = peerAttention(*tp, w, l, n, maxPosition, s);
    bool peerIndex = !first && prefill && pipe.init(tp, w, l, n, maxPosition, s);
    if (peerIndex) pipe.submit(w, 0, n);
#else
    constexpr bool peerIndex = false;
#endif
    int group = ProjectionRows;
    const bool parallel = maxPosition > (prefill ? SplitIndexRows : ParallelSelectionMin);
    if (!peerIndex && !parallel && prefill && maxPosition > Top && n > ProjectionRows) {
        int tiles = scratch / w.capacity / ProjectionRows;
        if (tiles >= 2) {
            w.scores = reinterpret_cast<unsigned *>(scratchBase);
            group = std::min(8, tiles) * ProjectionRows;
        }
    }
    for (int start = first; start < n; start += ProjectionRows) {
        int count = std::min(n - start, ProjectionRows);
#if FASTNANO_SM7X == 75
        if (peerIndex) {
            int remote = pipe.peerRows(count);
            if (remote < count)
                IndexPipeline::score<GDP>(w, l.index, maxPosition, start + remote, count - remote, s);
            tp->join(s);
            if (start + count < n) pipe.submit(w, start + count, n);
        } else
#endif
        if (maxPosition > Top && (start - first) % group == 0) {
            int span = std::min(n - start, group);
#ifdef FASTNANO_SM7X
            int width = lanes.width ? lanes.width : span;
            int blocks = prefill ? 128 : std::min(2048, (maxPosition + 15) / 16);
            if (prefill && maxPosition >= 2 * SplitIndexRows && !lanes.width)
                TiledIndex<1, GDP, true, 4><<<dim3(span, 256), 96, 0, s>>>(w, l.index, start, span);
            else if (width == 1)
                TiledIndex<1, GDP, true><<<dim3(1, blocks, span), 128, 0, s>>>(w, l.index, start, 1, lanes);
            else
                TiledIndex<2, GDP, true><<<dim3((width + 1) / 2, blocks, span / width), 128, 0, s>>>(
                    w, l.index, start, width, lanes);
#else
            int blocks = std::min(2048, (maxPosition + 3) / 4);
            if (prefill) PrefillIndex<<<dim3((blocks + 7) / 8, (span + 3) / 4), 128, 0, s>>>(w, l.index, start, span);
            else IndexScores<<<dim3(blocks, 1, count), 128, 0, s>>>(w, l.index, start, lanes);
#endif
            if (prefill && workspaceRows && maxPosition >= 2 * SplitIndexRows)
                selectTiles<true>(w, maxPosition, s, start, span, lanes);
            else if (parallel) selectTiles(w, maxPosition, s, start, span, lanes);
            else SelectPositions<<<dim3(1, 1, span), 256, 0, s>>>(w, start, lanes);
        }
        Layer rowsLayer = l;
        if (table) {
            StageSelected<<<std::min(2048, count * Top / 8), 256, 0, s>>>(w, l, start, count, slots, table);
            ResolveSelected<<<count * Top / 256, 256, 0, s>>>(w.indices + start * Top, count, l.hot, slots, table);
            rowsLayer.cold = w.stage;
        }
        // Keep each lane's verification rows in the same staging pass.
        // Marks refer to global token rows, but the stage is reused per pass.
        int width = lanes.width ? lanes.width : n;
        const bool share = stage && !prefill && width > 1 && width <= StageRows;
        const unsigned *shared = share ? w.scores : nullptr;
        if (share) MarkCold<<<dim3((Top + 255) / 256, n), 256, 0, s>>>(w, l.hot, lanes);
        int step = !stage ? count : share ? StageRows / width * width : StageRows;
        for (int i = 0; i < count; i += step) {
            int rows = std::min(step, count - i);
            if (stage) GatherCold<<<dim3(Top, 1, rows), 2 * Head / 8, 0, s>>>(w, l, start + i, shared, lanes);
#ifdef FASTNANO_SM7X
            if (prefill) SharedAttention<8><<<dim3(Splits, AttnHeads / 8, rows), SharedThreads, 0, s>>>(w, rowsLayer, start + i);
#else
            if (prefill) PrefillAttention<<<dim3(Splits, 1, rows), 128, 0, s>>>(w, rowsLayer, start + i);
#endif
            else if (lanes.width && rows >= 4)
                SharedAttention<4><<<dim3(Splits, AttnHeads / 4, rows), SharedThreads, 0, s>>>(w, l, start + i, lanes, shared);
            else AttentionTiles<<<dim3(Splits, AttnHeads, rows), Head, 0, s>>>(w, l, start + i, lanes, shared);
        }
        AttentionMerge<<<dim3(AttnHeads, 1, count), Head, 0, s>>>(w, start, lanes);
    }
    if (first) tp->join(s);
}

struct PrefillBatch {
    static constexpr int SmallRows = 128;
#ifdef FASTNANO_SM7X
    // cuBLAS can change its reduction order even for large GEMMs.
    // Preserve the geometry of each prompt on SM7x.
    static constexpr bool SeparateProjections = true;
#else
    static constexpr bool SeparateProjections = false;
#endif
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
        // SM7x graphs bind only the inner GEMM scratch, not these pointers.
        if constexpr (PrefillBatch::SeparateProjections) {
            project(span.count, src + span.first * stride, out + span.first * pitch);
            continue;
        }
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

inline void prefillShortcut(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const PrefillBatch *batch) {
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
    if (batch && PrefillBatch::SeparateProjections) {
        projectSpans(*batch, w.shortcut, 2 * Hidden, w.router, Experts, w.projected, w.parts, s, gate);
        projectSpans(*batch, w.shortcut, 2 * Hidden, w.latent, Latent, w.projected, temp, s, down);
    } else if (batch) {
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

inline void prefillMixer(Blas &blas, Work w, Layer l, int n, int end, cudaStream_t s,
                         const PrefillBatch *batch = nullptr, int layer = 0, TensorParallel *tp = nullptr,
                         int reserved = 0) {
    if (l.gateDown) prefillShortcut(blas, w, l, n, s, batch);
    if (l.state) {
        auto input = [&](int m, BF *src, BF *out) {
#if FASTNANO_SM7X == 75
            if (l.splitGDP()) return tp->prefillProject(src, out, l, m, s, blas.planning);
            if (blas.streamExperts()) {
                // Match the three cuBLAS shapes used by the split projection.
                // Only W2 correction lists use this plane during GDP.
                static_assert(MaxPrefill * DenseDim >= Keys * Hidden + MaxPrefill * Selected * FixStride);
                auto slice = [&](int first, int rows) {
                    BF *weight;
                    if (l.packedProject.data) {
                        weight = w.sharedUp + MaxPrefill * DenseDim - rows * Hidden;
                        if (!blas.planning)
                            ExpandRows<<<rows, PackedRows::Blocks * 32, 0, s>>>(l.packedProject, first, weight);
                    } else weight = l.project + first * Hidden;
                    blas.gemm(m, rows, Hidden, weight, src, out + first, Hidden, GDP);
                };
                slice(0, Q);
                slice(Q, Keys);
                slice(Q + Keys, GDP - Q - Keys);
                return;
            }
#endif
            blas.gemm(m, GDP, Hidden, l.project, src, out);
        };
        if (batch && PrefillBatch::SeparateProjections)
            projectSpans(*batch, w.input, Hidden, w.projected, GDP, nullptr, static_cast<BF *>(nullptr), s, input);
        else input(n, w.input, w.projected);
        if (!blas.planning) {
            int tile = n;
#if FASTNANO_SM7X == 75
            if (reserved && size_t(blas.capacity - reserved) * Selected * ExpertDim * sizeof(BF) <
                            size_t(n) * Heads * sizeof(GdpInputs)) {
                // The GEMM weight buffer is dead between input and output
                // projections. Keep all experts in flight while scanning GDP.
                w.expertUp = reinterpret_cast<BF *>(blas.engine.a);
                tile = MatrixEngine::Elements * sizeof(half) / (Heads * sizeof(GdpInputs));
            } else
#endif
                w.expertUp += reserved * Selected * ExpertDim;
            if (l.gateDown) Router<<<n, Experts, 0, s>>>(w, l);
            if (l.gateDown && blas.gdpScratch) {
                // The router reads the pre-mixer shortcut. Experts can run
                // concurrently with GDP once their scratch spaces are disjoint.
                blas.side.fork(s, [&](cudaStream_t stream) {
                    SortRoutes<<<1, Experts, 0, stream>>>(w, n * Selected, nullptr);
                    tensorExperts<true>(w, l, n, maxJobs(n * Selected), stream);
                });
                w.expertUp = blas.gdpScratch;
            }
            GdpBatch gdp{};
            int lanes = batch ? batch->size : 1;
            auto prepare = [&](Work part, Layer local, int count) {
                PrepareGDP<<<dim3(Heads, count), 32 * (Steps + 1), 0, s>>>(part, local);
                AdvanceHistory<<<(Conv + 255) / 256, 256, 0, s>>>(part, local, count);
            };
            dim3 grid(Heads, V / RowsPerBlock, lanes);
            if (batch) {
                for (int j = 0; j < lanes; ++j) {
                    const auto &span = batch->spans[j];
                    Layer local = span.layers[layer];
                    Work part = w;
                    part.projected += span.first * GDP;
                    part.expertUp += span.first * Heads * (sizeof(GdpInputs) / sizeof(BF));
                    gdp.spans[j] = {local.state, span.first, span.count};
                    prepare(part, local, span.count);
                }
                if (lanes == 4) RecurrentGDP<1><<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
                else RecurrentGDP<<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
            } else {
                for (int i = 0; i < n; i += tile) {
                    Work part = w;
                    part.projected += i * GDP;
                    part.parts += i * Heads * V;
                    int count = std::min(tile, n - i);
                    prepare(part, l, count);
                    RecurrentGDP<<<grid, RowsPerBlock * GdpLanes, 0, s>>>(part, l, count, gdp);
                }
            }
            NormalizeHeads<true><<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
        }
        auto output = [&](int m, BF *in, BF *out) {
            blas.gemm(m, Hidden, Heads * V, l.output, in, out, Queries);
        };
        auto *temp = w.projected + blas.capacity * Queries;
        if (blas.planning && blas.planBatch && n <= PrefillBatch::SmallRows) output(n, w.projected, temp);
        if (batch && (batch->small || PrefillBatch::SeparateProjections))
            projectSpans(*batch, w.mix, Queries, w.update, Hidden, w.projected, temp, s, output);
        else output(n, w.mix, w.update);
    } else {
        auto qkv = [&](int m, BF *in, BF *out) { blas.gemm(m, QKV, Hidden, l.project, in, out, Hidden, GDP); };
        if (blas.planning && blas.planBatch && n <= PrefillBatch::SmallRows) qkv(n, w.sharedUp, w.expertUp);
        if (batch && (batch->small || PrefillBatch::SeparateProjections))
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
                if constexpr (PrefillBatch::SeparateProjections) {
                    if (last > Top) queries(span.count, row.indexQ, row.projected);
                    keys(span.count, row.shortcut, row.projected);
                } else {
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
                }
                Layer local = span.layers[layer];
                local.routerBias = l.routerBias;
                sparseAttention(row, local, span.count, last, s, true, {}, tp);
            }
        } else {
            queries(n, w.indexQ, w.projected);
            keys(n, w.shortcut, w.projected);
            if (!blas.planning)
                sparseAttention(w, l, n, end, s, true, {}, tp, blas.streamExperts() ? blas.capacity : 0, reserved);
        }
        denseRows(blas, w, n, Hidden, Queries, l.output, w.mix, w.update, l.out8, s, batch);
    }
}

#if FASTNANO_SM7X == 75
inline void streamedExperts(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int slots,
                            bool concurrent = false) {
    // Save the exact packed latent across waves. W2 correction lists and
    // the packed latent fit side by side until the shared FFN starts.
    static_assert(Selected * FixStride + LatentStride <= DenseDim);
    Work up = w;
    w.corrections = reinterpret_cast<short *>(w.sharedUp);
    static_assert(LatentStride <= Hidden);
    up.corrections = l.state ? reinterpret_cast<short *>(w.indexQ) : w.corrections + n * Selected * FixStride;
    PackLatent<<<n, Latent / 8, 0, s>>>(up);
    int wave = slots / 3;
    Expert *stage = nullptr;
    constexpr int minWave = 12;
    if (cache.hostRow && !cache.view.liveSlots && wave >= minWave && (!concurrent || l.state)) {
        BF *scratch = w.projected;
        size_t space = size_t(blas.capacity) * GDP;
        if (concurrent) {
            size_t used = size_t(n) * (Selected * ExpertDim + Heads * sizeof(GdpInputs) / sizeof(BF));
            space = size_t(blas.capacity) * Selected * ExpertDim;
            if (used <= space) {
                scratch = w.expertUp + used;
                space -= used;
            } else space = 0;
            const size_t scoreSpace = size_t(w.capacity) * ProjectionRows * sizeof(unsigned) / sizeof(BF);
            if (scoreSpace > space) {
                scratch = reinterpret_cast<BF *>(w.scores);
                space = scoreSpace;
            }
        }
        int available = int(space * sizeof(BF) / (2 * ExpertBytes));
        if (available >= minWave) {
            wave = std::min(wave, available);
            stage = reinterpret_cast<Expert *>(scratch + space - 2 * wave * ExpertBytes / sizeof(BF));
        }
    }
    auto compute = [&](int jobs) {
        TensorExpert<true><<<dim3(ExpertDim / TensorColumns, jobs), 128, 0, s>>>(up, l, stage);
        IndexTiny<<<jobs, 256, 0, s>>>(w);
        TensorExpert<false><<<dim3(Latent / TensorColumns, jobs), 128, 0, s>>>(w, l, stage);
    };
    int rows = n * Selected;
    if (slots == Experts) {
        SortRoutes<<<1, Experts, 0, s>>>(w, rows, nullptr);
        return compute(maxJobs(rows));
    }
    // Leave room for the wave being consumed, the one being loaded,
    // and at most one wave of protected suffix hits.
    int limit = std::min(Experts, rows);
    SortRoutes<true><<<1, Experts, 0, s>>>(w, rows, cache.view.keyToSlot, cache.view.hitCount,
                                           cache.view.lastUsed, wave, stage ? wave : 0);
    auto load = [&](int first) {
        int offset = stage ? (first / wave % 2) * wave : -1;
        cache.plan(l, w.routes + first, std::min(wave, limit - first), s, offset);
        blas.side.fork(s, [&](cudaStream_t stream) { cache.fillRank(l, dim3(6), false, stream, stage); });
    };
    load(0);
    for (int first = 0; first < limit; first += wave) {
        int count = std::min(wave, limit - first);
        ExpertJobs<<<1, Experts, 0, s>>>(w, first, count);
        blas.side.join(s);
        if (first + wave < limit) load(first + wave);
        compute(maxJobs(rows, count));
    }
}

// Keep the TP projection shapes, pitch, and GEMV tail. Changing the cuBLAS
// reduction geometry before routing can change the selected experts.
inline void localSplitFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const PrefillBatch *batch, int split) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : DenseDim;
    // Spread each half over all spans before reusing the expert workspace.
    // Preserve the original GEMM shapes at each split and short tail.
    auto spans = [&](auto project) {
        auto part = [&](Work row, int count) {
            int main = count / TileN * TileN;
            if (main) project(row, main);
            if (main < count) project(row.row(main), count - main);
        };
        if (split) {
            part(w, split);
            part(w.row(split), n - split);
        } else if (batch) {
            for (int j = 0; j < batch->size; ++j) {
                auto &span = batch->spans[j];
                part(span.view(w), span.count);
            }
        } else part(w, n);
    };
    auto weight = [&](BF *src, const unsigned char *packed, int rows, int cols, int j) {
        if (!packed) return src + j * rows / 2 * cols;
        if (!blas.planning)
            ExpandDense<<<rows * cols / (16 * 256), 256, 0, s>>>(packed, w.expertUp, rows, cols,
                                                                  j * rows / 2, rows / 2);
        return w.expertUp;
    };
    for (int j = 0; j < 2; ++j) {
        BF *up = weight(l.up, l.up8, d, Hidden, j);
        spans([&](Work row, int m) {
            blas.gemm(m, d / 2, Hidden, up, row.input, row.sharedUp + j * d / 2, Hidden, DenseDim);
        });
    }
    if (!blas.planning)
        PrepareDown<true, true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    for (int j = 0; j < 2; ++j) {
        BF *down = weight(l.down, l.down8, Hidden, d, j);
        spans([&](Work row, int m) {
            blas.gemm(m, Hidden / 2, d, down, row.sharedUp, row.update + j * Hidden / 2, DenseDim, Hidden);
        });
    }
    if (moe) spans([&](Work row, int m) { blas.gemm(m, Hidden, Latent, l.raise, row.latent, row.extra); });
}
#endif

inline void prefillFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int active,
                       TensorParallel *tp, const PrefillBatch *batch = nullptr, int split = 0, bool routed = false) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : DenseDim;
#if FASTNANO_SM7X == 75
    if (blas.streamExperts()) {
        if (routed) blas.experts.join(s);
        else if (moe && !blas.planning) streamedExperts(blas, w, l, n, s, cache, active);
        return localSplitFFN(blas, w, l, n, s, batch, split);
    }
#endif
    bool early = moe && l.state && blas.gdpScratch;
    bool pipelined = moe && cache.canPipeline(l, n);
    if (!blas.planning && moe && !early && !pipelined) {
        bool hybrid = active < Experts;
        int routes = n * Selected;
        SortRoutes<<<1, Experts, 0, s>>>(w, routes, hybrid ? cache.view.keyToSlot : nullptr, cache.view.hitCount);
        int keys = std::min(routes, Experts);
        for (int first = 0; first < keys; first += active) {
            int count = std::min(active, keys - first);
            if (hybrid) {
                cache.ensure(l, w.sorted + first, count, s);
                GroupRoutes<<<1, Experts, 0, s>>>(w.sorted + first, count, w.jobs, w.numJobs);
            }
            int jobs = maxJobs(routes, count);
            if (tp) tp->experts<true>(w, l, n, jobs, s, first == 0);
            else tensorExperts<true>(w, l, n, jobs, s);
        }
    }
#if FASTNANO_SM7X == 75
    if (l.splitFFN()) {
        if (blas.planning) tp->prepareFFN(n, d);
        else {
            auto project = [&](Work row, int count) {
                if (moe) tp->sharedFFN<ExpertDim>(row, l, count, s);
                else tp->sharedFFN<DenseDim>(row, l, count, s);
            };
            if (batch) {
                for (int j = 0; j < batch->size; ++j)
                    project(batch->spans[j].view(w), batch->spans[j].count);
            } else project(w, n);
        }
        return;
    }
    // Packed experts borrow sharedUp through the end of W2.
    if (early && !blas.planning) blas.side.join(s);
#endif
    denseRows(blas, w, n, d, Hidden, l.up, w.input, w.sharedUp, l.up8, s, batch);
    if (!blas.planning) {
#if FASTNANO_SM7X != 75
        if (early) blas.side.join(s);
#endif
        PrepareDown<true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    }
    denseRows(blas, w, n, Hidden, d, l.down, w.sharedUp, w.update, l.down8, s, batch);
    if (moe) {
        auto raise = [&](int m, BF *in, BF *out) { blas.gemm(m, Hidden, Latent, l.raise, in, out); };
        if (blas.planning && blas.planBatch && n <= PrefillBatch::SmallRows) raise(n, w.sharedUp, w.projected);
        if (batch && (batch->small || PrefillBatch::SeparateProjections))
            projectSpans(*batch, w.latent, Latent, w.extra, Hidden, w.sharedUp, w.projected, s, raise);
        else raise(n, w.latent, w.extra);
    }
}
} // namespace fastnano
