#pragma once

#include "batch.cuh"
#include "grouped.cuh"
#include "weights.cuh"
#include <nccl.h>
#ifdef FASTNANO_SM75
#include "sm75.cuh"
#endif

namespace fastnano {

// Each rank owns a range of output rows per routed matrix. Exchange
// complete BF16 activations between W1 and W2 so no partial dot product
// is rounded or reduced across devices.
template <bool Up, bool Grouped>
__global__ void ShardedExperts(Work w, Shard records, int stride, int first) {
    int i = blockIdx.y;
    if constexpr (Grouped) {
        if (i >= *w.numJobs) return;
        const auto &job = w.jobs[i];
        groupedTile<Up>(w, records[job.expert * stride], job, first, Up ? records.up : records.down);
    } else {
        int row = rowId();
        const auto &rec = records[w.routes[i] * stride];
        if constexpr (Up) {
            float x = expertDot<Latent>(rec.w1, rec.s1, w.latent + (i / Selected) * Latent, row);
            if (!(threadIdx.x & 31)) w.expertUp[i * ExpertDim + row + first] = clampRelu2(x);
        } else {
            float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + i * ExpertDim, row);
            if (!(threadIdx.x & 31)) w.expertDown[i * Latent + row + first] = BF(x);
        }
    }
}

#ifdef FASTNANO_SM75
// Compact jobs on each rank without duplicating the permutation. Decode
// uses individual routes and preserves their original top-10 ordering.
__global__ void PlaceJobs(Work w, Placement placement, bool peer, const Job *input, const int *length) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    int count = *length;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        Job job = input[i];
        int id = placement.locate(job.expert);
        if ((id < 0) != peer) continue;
        job.expert = peer ? ~id : id;
        w.jobs[atomicAdd(&total, 1)] = job;
    }
    __syncthreads();
    if (!threadIdx.x) *w.numJobs = total;
}

template<bool Up, bool Peer>
__global__ void LocalExpert(Work w, Shard records, Placement placement) {
    int i = blockIdx.y;
    int id = placement.locate(w.routes[i]);
    if ((id < 0) != Peer) return;
    auto rec = records[Peer ? ~id : id];
    int row = rowId();
    if constexpr (Up) {
        float x = expertDot<Latent>(rec.w1, rec.s1, w.latent + i / Selected * Latent, row);
        if (!(threadIdx.x & 31)) w.expertUp[i * ExpertDim + row] = clampRelu2(x);
    } else {
        float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + i * ExpertDim, row);
        if (!(threadIdx.x & 31)) w.expertDown[i * Latent + row] = BF(x);
    }
}
#endif

template<int Dim, bool Grouped>
__global__ void ExchangeRows(Work w, BF *dst, const BF *src, int first, int count) {
    int i = blockIdx.y;
    if constexpr (Grouped) {
        if (i >= *w.numJobs) return;
        const auto &job = w.jobs[i];
        if (blockIdx.z >= job.count) return;
        i = w.order[job.first + blockIdx.z];
    }
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= count) return;
    size_t offset = size_t(i) * Dim + first + col;
    *reinterpret_cast<uint4 *>(dst + offset) = *reinterpret_cast<const uint4 *>(src + offset);
}

inline void checkNccl(ncclResult_t status) {
    if (status != ncclSuccess)
        throw std::runtime_error(std::string("fastnano TP NCCL: ") + ncclGetErrorString(status));
}

// A device kernel avoids queueing tiny cross-device copies behind
// outstanding PCIe reads in a captured graph.
template <class T>
__global__ void PullTile(T *dst, const T *src, int count, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[blockIdx.y * count + i] = src[blockIdx.y * stride + i];
}

__global__ void PullRoutes(Work dst, Work src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * Selected) dst.routes[i] = src.routes[i];
    if (i < n * Latent / 8) reinterpret_cast<uint4 *>(dst.latent)[i] = reinterpret_cast<const uint4 *>(src.latent)[i];
}

#ifdef FASTNANO_SM75
// Keep entire K rows on the peer. Concatenate Q and the remaining
// projections on the main GPU, scattering results into the normal GDP layout.
template <int N, bool Peer>
__global__ void ProjectGDP(Work w, Layer l) {
    int row = rowId();
    if constexpr (Peer) {
        dotRows<N, Hidden>(l.peerKeys + row * Hidden, w.input, Hidden, w.projected + row, Keys);
    } else if (row < GDP - Keys) {
        int out = row < Q ? row : row + Keys;
        dotRows<N, Hidden>(l.project + row * Hidden, w.input, Hidden, w.projected + out, GDP);
    } else {
        row -= GDP - Keys;
        const auto *weight = l.gateDown + row * Hidden;
        if (row < Experts)
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.router + row, Experts);
        else
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.latent + row - Experts, Latent);
    }
}

__global__ void ReturnKeys(BF *dst, const BF *src) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col < Keys)
        *reinterpret_cast<uint4 *>(dst + blockIdx.y * GDP + Q + col) =
            *reinterpret_cast<const uint4 *>(src + blockIdx.y * Keys + col);
}

// The peer consumes just the input tile. Each warp writes one BF16
// result to its final address, including across the NVLink aperture.
template <int N, int Dim, bool Up, bool Peer>
__global__ void SplitFFN(Work w, Layer l, const BF *input) {
    int r = rowId();
    if constexpr (Up) {
        auto weight = Peer ? l.peerUp : l.up;
        dotRows<N, Hidden>(weight + r * Hidden, input, Hidden, w.sharedUp + (Peer ? Dim / 2 : 0) + r, DenseDim);
    } else if (r < Hidden / 2) {
        auto weight = Peer ? l.peerDown : l.down;
        dotRows<N, Dim>(weight + r * Dim, input, Peer ? Dim : DenseDim, w.update + (Peer ? Hidden / 2 : 0) + r, Hidden);
    } else if constexpr (!Peer) {
        r -= Hidden / 2;
        dotRows<N, Latent>(l.raise + r * Latent, w.latent, Latent, w.extra + r, Hidden);
    }
}
#endif

struct TensorParallel {
    // The two communicators are private to this session. Neither rank
    // dereferences memory on the other GPU in NCCL mode.
    ncclComm_t comm[2]{};
    bool nccl = false;
    // NCCL builds host tasks in ncclGroupEnd. When sealed, use persistent
    // two-rank transfers on a set of pre-captured staging sizes.
    struct Link {
        cudaGraphExec_t exec{};
        ~Link() { if(exec) cudaGraphExecDestroy(exec); }
    };
    Link links[3][32];
    int lastPower=0;
    size_t linkBytes=0;
    int scratchRows = 0;
    BF *send[2]{}, *recv[2]{};
    int *cachePlan = nullptr;
    float *headRows = nullptr;
    int main, peer;
    Storage storage;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    VocabHead head{};
    Shard local, pool;
    bool splitDense = false;
#ifdef FASTNANO_SM75
    Job *localJobs = nullptr;
    int *localCount = nullptr;
    MatrixEngine *ownerGemm = nullptr;
    MatrixEngine peerGemm;
#endif
    struct TransferLane {
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        void init() {
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        }
        void close() {
            if (stream) cudaStreamDestroy(stream);
            if (done) cudaEventDestroy(done);
        }
    } transfers[2];
    Work work{};
    size_t available = 0;

    TensorParallel(int device, int other, int backend) : main(device), peer(other) {
        require(backend >= 0 && backend <= 2, "invalid tensor parallel backend");
        int a = 0, b = 0;
        if (backend != 2) {
            check(cudaDeviceCanAccessPeer(&a, main, peer));
            check(cudaDeviceCanAccessPeer(&b, peer, main));
        }
        require(backend != 1 || (a && b), "P2P requires bidirectional access; use --tp-backend nccl");
        nccl = !(a && b);
    }
    TensorParallel(const TensorParallel &) = delete;
    ~TensorParallel() {
        int previous = main;
        cudaGetDevice(&previous);
        for (auto &row:links) for(auto &link:row) if(link.exec) {
            cudaGraphExecDestroy(link.exec);
            link.exec=nullptr;
        }
        for (auto c : comm) if (c) ncclCommDestroy(c);
        cudaSetDevice(peer);
#ifdef FASTNANO_SM75
        peerGemm.close();
#endif
        transfers[1].close();
        if (stream) cudaStreamDestroy(stream);
        if (done) cudaEventDestroy(done);
        storage.clear();
        cudaSetDevice(main);
        transfers[0].close();
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(previous);
    }

    static void enable(int to) {
        auto status = cudaDeviceEnablePeerAccess(to, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(status);
    }

    void init(Checkpoint &ckpt, int chunk, size_t budget, Storage &gpu) {
        scratchRows = chunk;
        size_t plane = size_t(chunk) * Selected * (ExpertDim / 2);
        linkBytes = plane * sizeof(BF);
        while ((size_t(1)<<lastPower) < linkBytes) ++lastPower;
        if (nccl) {
            int ids[] = {main, peer};
            DeviceGuard restore(main);
            checkNccl(ncclCommInitAll(comm, 2, ids));
            check(cudaSetDevice(main));
            send[0] = gpu.make<BF>(plane);
            recv[0] = gpu.make<BF>(plane);
            headRows = gpu.make<float>(4 * (Vocab / 2));
        } else enable(peer);
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        DeviceGuard guard(peer);
        if (!nccl) enable(main);
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, peer));
        require(prop.major * 10 + prop.minor >= 75, "TP peer requires SM75 or newer");
        size_t total;
        check(cudaMemGetInfo(&available, &total));
        if (budget) available = std::min(available, budget);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        head = ckpt.vocabShard(storage, 1, prop);
        if (nccl) {
            send[1] = storage.make<BF>(plane);
            recv[1] = storage.make<BF>(plane);
            work.logits = storage.make<float>(4 * (Vocab / 2));
        }
        work.latent = storage.make<BF>(chunk * Latent);
        // Decode receives route IDs, Prefill receives a permutation.
        // The peer consumes only one of these arrays in each projection.
        work.routes = work.order = storage.make<int>(chunk * Selected);
        work.jobs = storage.make<Job>(maxJobs(chunk * Selected));
        work.numJobs = storage.make<int>(1);
        work.expertUp = storage.make<BF>(chunk * Selected * ExpertDim);
        work.expertDown = storage.make<BF>(chunk * Selected * Latent);
#ifdef FASTNANO_SM75
        // The peer gets all GDP key rows and half of each FFN matrix.
        // Preserve the original path on other architectures and small peers.
        cudaDeviceProp owner{};
        check(cudaGetDeviceProperties(&owner, main));
        if (!nccl && owner.major == 7 && owner.minor == 5 && prop.major == 7 && prop.minor == 5) {
            size_t denseRows = 0;
            for (char c : Pattern) {
                if (c == 'M') denseRows += Keys;
                if (c == 'E') denseRows += ExpertDim;
                if (c == '-') denseRows += DenseDim;
            }
            size_t fixed = (denseRows * Hidden + 16 * Keys + 16 * DenseDim) * sizeof(BF);
            splitDense = available >= storage.bytes + fixed + (size_t(2) << 30);
        }
#endif
        if (nccl || splitDense) cachePlan = storage.make<int>(2 * Experts + 1);
#ifdef FASTNANO_SM75
        if (splitDense) {
            ckpt.split(storage);
            peerGemm.init(storage, stream);
            static_assert(size_t(MaxPrefill) * Selected * FixStride <= 2 * MatrixEngine::Elements);
            work.corrections = reinterpret_cast<short *>(peerGemm.a);
            transfers[1].init();
            DeviceGuard ownerDevice(main);
            transfers[0].init();
            localCount = gpu.make<int>(1);
            localJobs = gpu.make<Job>(maxJobs(chunk * Selected));
        }
#endif
        // Up to four lanes, each with an initial token and three drafts.
        // Use separate inputs so an outstanding expert tile cannot alias
        // the shared FFN when verifying more than four rows.
        work.input = storage.make<BF>(splitDense ? 16 * DenseDim : 4 * Hidden);
        if (splitDense) work.projected = storage.make<BF>(16 * Keys);
    }

    // The main GPU also owns the dense layers and the KV pool. Choose
    // the split that fits the most complete slots across both ranks.
    // When capacity ties, keep W1 and W2 load proportional on each GPU.
    // NCCL currently uses fixed-size half-width exchange buffers.
    void balance(size_t mainBytes, size_t peerBytes, int limit) {
        if (!splitDense) return;
        auto capacity = [&](const Shard &a, const Shard &b) {
            return int(std::min({size_t(limit), mainBytes / a.bytes(), peerBytes / b.bytes()}));
        };
        int best = capacity(local, pool), skew = 0;
        if (best == limit) return;
        // Eight BF16 elements per vectorized row exchange.
        for (int up = 8; up < ExpertDim; up += 8) {
            for (int down = 8; down < Latent; down += 8) {
                Shard a{nullptr, up, down}, b{nullptr, ExpertDim - up, Latent - down};
                int fit = capacity(a, b);
                int delta = std::abs(up * Latent - down * ExpertDim);
                if (fit > best || (fit == best && delta < skew)) {
                    local = a;
                    pool = b;
                    best = fit;
                    skew = delta;
                }
            }
        }
    }

    void allocate(size_t bytes) {
        DeviceGuard guard(peer);
        pool.data = storage.make<unsigned char>(bytes);
    }

    // Submit matching sends/receives together from the single host worker.
    // Always close the group, including when one operation fails validation.
    struct Transfer {
        const void *src;
        void *dst;
        size_t bytes;
        int from = 0;
    };
    void exchange(cudaStream_t s, std::initializer_list<Transfer> transfers) {
        if(!sealed()) return direct(s,transfers);
        size_t bytes[2]{};
        int mask=0;
        for (auto t:transfers) {
            int a=t.from;
            mask|=1<<a;
            require(t.bytes<=linkBytes-bytes[a],"NCCL staging overflow");
            auto *dst=reinterpret_cast<char *>(send[a])+bytes[a];
            if (dst!=t.src) {
                DeviceGuard guard(a?peer:main);
                check(cudaMemcpyAsync(dst,t.src,t.bytes,cudaMemcpyDeviceToDevice,a?stream:s));
            }
            bytes[a]+=t.bytes;
        }
        int power=12;
        while((size_t(1)<<power)<std::max(bytes[0],bytes[1])) ++power;
        finish(s);
        check(cudaGraphLaunch(links[mask-1][power].exec,s));
        begin(s);
        bytes[0]=bytes[1]=0;
        for(auto t:transfers) {
            int b=1-t.from;
            auto *src=reinterpret_cast<char *>(recv[b])+bytes[b];
            if (src!=t.dst) {
                DeviceGuard guard(b?peer:main);
                check(cudaMemcpyAsync(t.dst,src,t.bytes,cudaMemcpyDeviceToDevice,b?stream:s));
            }
            bytes[b]+=t.bytes;
        }
    }

    void prepare(cudaStream_t s) {
        if(!nccl) return;
        for(int power=12;power<=lastPower;++power) {
            size_t n=std::min(linkBytes,size_t(1)<<power);
            Transfer ab{send[0],recv[1],n}, ba{send[1],recv[0],n,1};
            for(int m=1;m<=3;++m) {
                cudaGraph_t graph{};
                check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                try {
                    begin(s);
                    if(m==1) direct(s,{ab});
                    if(m==2) direct(s,{ba});
                    if(m==3) direct(s,{ab,ba});
                    finish(s);
                } catch(...) {
                    cudaStreamEndCapture(s,&graph);
                    if(graph) cudaGraphDestroy(graph);
                    throw;
                }
                check(cudaStreamEndCapture(s,&graph));
                auto &link=links[m-1][power];
                auto result=cudaGraphInstantiate(&link.exec,graph,0);
                cudaGraphDestroy(graph);
                check(result);
                check(cudaGraphLaunch(link.exec,s));
            }
        }
        check(cudaStreamSynchronize(s));
    }

    void direct(cudaStream_t s, std::initializer_list<Transfer> transfers) {
        checkNccl(ncclGroupStart());
        ncclResult_t error = ncclSuccess;
        for (auto t : transfers) {
            int a = t.from, b = 1 - a;
            auto sent = ncclSend(t.src, t.bytes, ncclUint8, b, comm[a], a ? stream : s);
            auto received = ncclRecv(t.dst, t.bytes, ncclUint8, a, comm[b], b ? stream : s);
            if (sent != ncclSuccess) error = sent;
            if (received != ncclSuccess) error = received;
        }
        auto status = ncclGroupEnd();
        checkNccl(error);
        checkNccl(status);
    }

    void begin(cudaStream_t s) {
        check(cudaEventRecord(ready, s));
        DeviceGuard guard(peer);
        check(cudaStreamWaitEvent(stream, ready));
    }

    void finish(cudaStream_t s) {
        {
            DeviceGuard guard(peer);
            check(cudaEventRecord(done, stream));
        }
        join(s);
    }

    template<class Fn>
    void vocabulary(Work row, VocabHead local, int n, cudaStream_t s, Fn launch) {
        Work part = row;
        part.input = work.input;
        size_t bytes = size_t(n) * Hidden * sizeof(BF);
        if (!nccl) {
            fork(s, [&] {
                part.logits += Vocab / 2;
                copy(part.input, row.input, bytes);
                launch(part, head, stream, Vocab);
            });
            launch(row, local, s, Vocab);
            join(s);
            return;
        }
        begin(s);
        exchange(s, {{row.input, work.input, bytes}});
        {
            DeviceGuard guard(peer);
            part.logits = work.logits;
            launch(part, head, stream, Vocab / 2);
        }
        launch(row, local, s, Vocab);
        constexpr size_t half = Vocab / 2 * sizeof(float);
        exchange(s, {{work.logits, headRows, n * half, 1}});
        check(cudaMemcpy2DAsync(row.logits + Vocab / 2, 2 * half, headRows, half,
                                half, n, cudaMemcpyDeviceToDevice, s));
        finish(s);
    }

    // Event edges join the second stream back into the owner's CUDA graph.
    template<class Fn>
    void fork(cudaStream_t owner, Fn fn) {
        begin(owner);
        DeviceGuard guard(peer);
        fn();
        check(cudaEventRecord(done, stream));
    }

    void join(cudaStream_t owner) { check(cudaStreamWaitEvent(owner, done)); }

    void copy(void *dst, const void *src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
    }

#ifdef FASTNANO_SM75
    // Keep small P2P activation transfers on the same compute stream.
    void inputTile(BF *dst, const BF *src, int width, int stride, int n) {
        dim3 grid((width + 1023) / 1024, n);
        PullTile<<<grid, 128, 0, stream>>>(reinterpret_cast<uint4 *>(dst), reinterpret_cast<const uint4 *>(src),
                                           width / 8, stride / 8);
    }

    // The peer's routed intermediate is dead during the mixer and shared FFN.
    template <int K, int Width>
    void peerTile(int n, const BF *x, int pitch, const BF *matrix, BF *out, int ld) {
        static_assert(K <= Selected * ExpertDim);
        BF *scratch = work.expertUp;
        inputTile(scratch, x, K, pitch, n);
        // Stream the final converted values straight into the peer's
        // disjoint output columns. The owner waits before consuming them.
        peerGemm.multiply(n, Width, K, matrix, scratch, out, K, ld);
    }

    void prefillProject(BF *input, BF *out, Layer l, int n, cudaStream_t s, bool planning) {
        if (planning) {
            ownerGemm->prepare(n, Q, Hidden);
            ownerGemm->prepare(n, GDP - Q - Keys, Hidden);
            DeviceGuard guard(peer);
            peerGemm.prepare(n, Keys, Hidden);
            return;
        }
        fork(s, [&] { peerTile<Hidden, Keys>(n, input, Hidden, l.peerKeys, out + Q, GDP); });
        ownerGemm->multiply(n, Q, Hidden, l.project, input, out, Hidden, GDP);
        ownerGemm->multiply(n, GDP - Q - Keys, Hidden, l.project + Q * Hidden, input,
                            out + Q + Keys, Hidden, GDP);
        join(s);
    }

    template <int N>
    void project(Work row, Layer l, cudaStream_t s) {
        fork(s, [&] {
            inputTile(work.input, row.input, Hidden, Hidden, N);
            ProjectGDP<N, true><<<Keys / 4, 128, 0, stream>>>(work, l);
            ReturnKeys<<<dim3((Keys + 1023) / 1024, N), 128, 0, stream>>>(row.projected, work.projected);
        });
        int rows = GDP - Keys + (l.gateDown ? Experts + Latent : 0);
        ProjectGDP<N, false><<<rows / 4, 128, 0, s>>>(row, l);
        join(s);
    }

    template <int N, int Dim, bool Up>
    void ffnTile(Work row, Layer l, cudaStream_t s) {
        constexpr int width = Up ? Hidden : Dim;
        constexpr int rows = (Up ? Dim : Hidden) / 2;
        constexpr int extra = !Up && Dim == ExpertDim ? Hidden : 0;
        auto input = Up ? row.input : row.sharedUp;
        fork(s, [&] {
            inputTile(work.input, input, width, Up ? Hidden : DenseDim, N);
            SplitFFN<N, Dim, Up, true><<<rows / 4, 128, 0, stream>>>(row, l, work.input);
        });
        SplitFFN<N, Dim, Up, false><<<(rows + extra) / 4, 128, 0, s>>>(row, l, input);
        join(s);
    }

    template <int Dim, bool Up>
    void ffn(Work w, Layer l, int n, cudaStream_t s) {
        int j = n / TileN * TileN;
        if (j) {
            constexpr int k = Up ? Hidden : Dim, rows = (Up ? Dim : Hidden) / 2;
            constexpr int pitch = Up ? Hidden : DenseDim, ld = Up ? DenseDim : Hidden;
            BF *x = Up ? w.input : w.sharedUp, *y = Up ? w.sharedUp : w.update;
            fork(s, [&] { peerTile<k, rows>(j, x, pitch, Up ? l.peerUp : l.peerDown, y + rows, ld); });
            ownerGemm->multiply(j, rows, k, Up ? l.up : l.down, x, y, pitch, ld);
            if constexpr (!Up && Dim == ExpertDim)
                ownerGemm->multiply(j, Hidden, Latent, l.raise, w.latent, w.extra, Latent, Hidden);
            join(s);
        }
        for (; j + 4 <= n; j += 4) ffnTile<4, Dim, Up>(w.row(j), l, s);
        // Reuse each weight row across short verification windows too.
        switch (n - j) {
            case 3: ffnTile<3, Dim, Up>(w.row(j), l, s); break;
            case 2: ffnTile<2, Dim, Up>(w.row(j), l, s); break;
            case 1: ffnTile<1, Dim, Up>(w.row(j), l, s); break;
        }
    }

    template <int Dim, int N>
    void decodeFFN(Work w, Layer l, cudaStream_t s) {
        static_assert(N <= 16);
        ffnTile<N, Dim, true>(w, l, s);
        if (l.placement.total) for (auto &t : transfers) check(cudaStreamWaitEvent(s, t.done));
        PrepareDown<true, true><<<dim3(Dim / 256 + int(Dim == ExpertDim), 1, N), 256, 0, s>>>(w, l.latentNorm);
        ffnTile<N, Dim, false>(w, l, s);
    }

    template <int Dim>
    void sharedFFN(Work w, Layer l, int n, cudaStream_t s) {
        ffn<Dim, true>(w, l, n, s);
        PrepareDown<true, true><<<dim3(Dim / 256 + int(Dim == ExpertDim), 1, n), 256, 0, s>>>(w, l.latentNorm);
        ffn<Dim, false>(w, l, n, s);
    }

    void prepareFFN(int n, int dim) {
        ownerGemm->prepare(n, dim / 2, Hidden);
        ownerGemm->prepare(n, Hidden / 2, dim);
        if (dim == ExpertDim) ownerGemm->prepare(n, Hidden, Latent);
        DeviceGuard guard(peer);
        peerGemm.prepare(n, dim / 2, Hidden);
        peerGemm.prepare(n, Hidden / 2, dim);
    }
#endif

    // Compact strided output halves for NCCL, preserving the BF16 values.
    // A hybrid tile writes a subset of slots. Earlier rows stay intact on
    // both ranks, so the last gather includes every tile of the layer.
    template<bool Up, bool Grouped>
    void ncclProjection(Work w, Layer l, int n, int jobs, cudaStream_t s) {
        constexpr int width = Up ? ExpertDim : Latent;
        constexpr size_t half = width / 2 * sizeof(BF);
        const int rows = n * Selected;
        auto project = [&](int rank, Work r, cudaStream_t target) {
            ShardedExperts<Up, Grouped><<<dim3(width / (Grouped ? 2 * TensorColumns : 8), jobs), 128, 0, target>>>(
                r, rank ? l.peerShard : l.localShard, l.expertStride, rank * (width / 2));
            if (Up || rank) {
                BF *src = Up ? r.expertUp : r.expertDown;
                check(cudaMemcpy2DAsync(send[rank], half, src + rank * (width / 2),
                                        2 * half, half, rows, cudaMemcpyDeviceToDevice, target));
            }
        };
        project(0, w, s);
        {
            DeviceGuard guard(peer);
            project(1, work, stream);
        }
        if constexpr (Up) {
            exchange(s, {{send[0], recv[1], rows * half}, {send[1], recv[0], rows * half, 1}});
            DeviceGuard guard(peer);
            check(cudaMemcpy2DAsync(work.expertUp, 2 * half, recv[1], half,
                                    half, rows, cudaMemcpyDeviceToDevice, stream));
        } else exchange(s, {{send[1], recv[0], rows * half, 1}});
        auto dst = Up ? w.expertUp : w.expertDown;
        check(cudaMemcpy2DAsync(dst + width / 2, 2 * half, recv[0], half,
                                half, rows, cudaMemcpyDeviceToDevice, s));
    }

#ifdef FASTNANO_SM75
    // A complete expert no longer has a cross-rank dependency between W1
    // and W2. Continue on the cache streams while both mixers are running.
    void startOwned(Work w, Layer l, int n, bool filling, cudaStream_t owner) {
        if (!filling) check(cudaEventRecord(ready, owner));
        for (int d = 0; d < 2; ++d) {
            DeviceGuard guard(d ? peer : main);
            auto &lane = transfers[d];
            if (!filling) check(cudaStreamWaitEvent(lane.stream, ready));
            if (d) owned<true, false>(w, l, n, n * Selected, true, lane.stream);
            else owned<false, false>(w, l, n, n * Selected, true, lane.stream);
            check(cudaEventRecord(lane.done, lane.stream));
        }
    }

    template<bool Peer, bool Grouped>
    void owned(Work w, Layer l, int n, int jobs, bool first, cudaStream_t s) {
        auto records = Peer ? l.peerShard : l.localShard;
        Work row = Peer ? work : w;
        if constexpr (Grouped) {
            if (Peer && first) {
                copy(row.latent, w.latent, size_t(n) * Latent * sizeof(BF));
                copy(row.order, w.order, size_t(n) * Selected * sizeof(int));
            }
            if (!Peer) {
                row.jobs = localJobs;
                row.numJobs = localCount;
                row.corrections = reinterpret_cast<short *>(row.sharedUp);
            }
            PlaceJobs<<<1, 512, 0, s>>>(row, l.placement, Peer, w.jobs, w.numJobs);
            PackLatent<<<n, Latent / 8, 0, s>>>(row);
            ShardedExperts<true, true><<<dim3(ExpertDim / TensorColumns, jobs), 128, 0, s>>>(row, records, 1, 0);
            IndexTiny<<<jobs, 256, 0, s>>>(row);
            ShardedExperts<false, true><<<dim3(Latent / TensorColumns, jobs), 128, 0, s>>>(row, records, 1, 0);
            if (Peer) ExchangeRows<Latent, true><<<dim3(1, jobs, TensorGroup), 128, 0, s>>>(
                row, w.expertDown, row.expertDown, 0, Latent);
        } else {
            if (Peer) {
                PullRoutes<<<(n * (Latent / 8) + 127) / 128, 128, 0, s>>>(row, w, n);
                row.expertDown = w.expertDown;
            }
            LocalExpert<true, Peer><<<dim3(ExpertDim / 4, jobs), 128, 0, s>>>(row, records, l.placement);
            LocalExpert<false, Peer><<<dim3(Latent / 4, jobs), 128, 0, s>>>(row, records, l.placement);
        }
    }
#endif

    template <bool Grouped>
    void experts(Work w, Layer l, int n, int jobs, cudaStream_t s, bool fuseOutput = false, bool firstTile = true) {
        if (nccl) {
            begin(s);
            Transfer inputs{w.latent, work.latent, size_t(n) * Latent * sizeof(BF)};
            if constexpr (Grouped)
                exchange(s, {inputs, {w.numJobs, work.numJobs, sizeof(int)},
                             {w.jobs, work.jobs, jobs * sizeof(Job)},
                             {w.order, work.order, size_t(n) * Selected * sizeof(int)}});
            else exchange(s, {inputs, {w.routes, work.routes, jobs * sizeof(int)}});
            ncclProjection<true, Grouped>(w, l, n, jobs, s);
            ncclProjection<false, Grouped>(w, l, n, jobs, s);
            finish(s);
            return;
        }
#ifdef FASTNANO_SM75
        if (l.placement.total) {
            fork(s, [&] { owned<true, Grouped>(w, l, n, jobs, firstTile, stream); });
            owned<false, Grouped>(w, l, n, jobs, firstTile, s);
            join(s);
            return;
        }
#endif
        const auto &a = l.localShard, &b = l.peerShard;
        if (Grouped && splitDense) w.corrections = reinterpret_cast<short *>(w.sharedUp);
        auto cols = [&](int n) { return Grouped ? (n + TensorColumns - 1) / TensorColumns : n / 4; };
        dim3 up(cols(a.up), jobs), down(cols(a.down), jobs);
        dim3 peerUp(cols(b.up), jobs), peerDown(cols(b.down), jobs);
        dim3 exchange((std::max(a.up, b.up) + 1023) / 1024, jobs, Grouped ? TensorGroup : 1);
        dim3 gather(1, jobs, Grouped ? TensorGroup : 1);
        fork(s, [&] {
            if constexpr (Grouped) {
                if (firstTile) {
                    copy(work.latent, w.latent, size_t(n) * Latent * sizeof(BF));
                    copy(work.order, w.order, size_t(n) * Selected * sizeof(int));
                }
                copy(work.jobs, w.jobs, jobs * sizeof(Job));
                copy(work.numJobs, w.numJobs, sizeof(int));
            } else if (splitDense) {
                PullRoutes<<<(n * (Latent / 8) + 127) / 128, 128, 0, stream>>>(work, w, n);
            } else {
                copy(work.latent, w.latent, size_t(n) * Latent * sizeof(BF));
                copy(work.routes, w.routes, jobs * sizeof(int));
            }
            if (Grouped && splitDense) PackLatent<<<n, Latent / 8, 0, stream>>>(work);
            ShardedExperts<true, Grouped><<<peerUp, 128, 0, stream>>>(work, b, l.expertStride, a.up);
            ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, stream>>>(work, w.expertUp, work.expertUp, a.up, b.up);
        });
        if (Grouped && splitDense) PackLatent<<<n, Latent / 8, 0, s>>>(w);
        if (fuseOutput) {
            // Only the unbatched target step can combine the local W1 rows
            // with the mixer output. The peer still executes W1 concurrently.
            int blocks = (Hidden + Selected * a.up) / 4;
            if (l.state) OutputAndExperts<Heads * V, 1, true><<<blocks, 128, 0, s>>>(w, l);
            else OutputAndExperts<Queries, 1, true><<<blocks, 128, 0, s>>>(w, l);
        } else ShardedExperts<true, Grouped><<<up, 128, 0, s>>>(w, a, l.expertStride, 0);
        ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, s>>>(w, work.expertUp, w.expertUp, 0, a.up);
        join(s);
        fork(s, [&] {
            if (Grouped && splitDense) IndexTiny<<<jobs, 256, 0, stream>>>(work);
            ShardedExperts<false, Grouped><<<peerDown, 128, 0, stream>>>(work, b, l.expertStride, a.down);
            ExchangeRows<Latent, Grouped>
                <<<gather, 128, 0, stream>>>(work, w.expertDown, work.expertDown, a.down, b.down);
        });
        if (Grouped && splitDense) IndexTiny<<<jobs, 256, 0, s>>>(w);
        ShardedExperts<false, Grouped><<<down, 128, 0, s>>>(w, l.localShard, l.expertStride, 0);
        join(s);
    }
};

} // namespace fastnano
