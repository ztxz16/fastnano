#pragma once

#include "grouped.cuh"
#include "weights.cuh"
#include <nccl.h>

namespace fastnano {

// Both ranks own half the output rows of every routed matrix. Exchange
// complete BF16 activations between W1 and W2 so no partial dot product
// is rounded or reduced across devices.
template<bool Up, bool Grouped>
__global__ void ShardedExperts(Work w, const Shard *records, int stride, int first) {
    int i = blockIdx.y;
    if constexpr (Grouped) {
        if (i >= *w.numJobs) return;
        const auto &job = w.jobs[i];
        groupedTile<Up>(w, records[job.expert * stride], job, first);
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
    BF *send[2]{}, *recv[2]{};
    int *cachePlan = nullptr;
    float *headRows = nullptr;
    int main, peer;
    Storage storage;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    BF *head = nullptr;
    Shard *pool = nullptr;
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
        if (stream) cudaStreamDestroy(stream);
        if (done) cudaEventDestroy(done);
        storage.clear();
        cudaSetDevice(main);
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(previous);
    }

    static void enable(int to) {
        auto status = cudaDeviceEnablePeerAccess(to, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(status);
    }

    void init(Checkpoint &ckpt, int chunk, size_t budget, Storage &gpu) {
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
        require(prop.major >= 8, "TP peer requires SM80 or newer");
        size_t total;
        check(cudaMemGetInfo(&available, &total));
        if (budget) available = std::min(available, budget);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        head = ckpt.vocabShard(storage, 1);
        if (nccl) {
            send[1] = storage.make<BF>(plane);
            recv[1] = storage.make<BF>(plane);
            work.logits = storage.make<float>(4 * (Vocab / 2));
            cachePlan = storage.make<int>(2 * Experts + 1);
        }
        work.input = storage.make<BF>(4 * Hidden);
        work.latent = storage.make<BF>(chunk * Latent);
        // Decode receives route IDs, Prefill receives a permutation.
        // The peer consumes only one of these arrays in each projection.
        work.routes = work.order = storage.make<int>(chunk * Selected);
        work.jobs = storage.make<Job>(maxJobs(chunk * Selected));
        work.numJobs = storage.make<int>(1);
        work.expertUp = storage.make<BF>(chunk * Selected * ExpertDim);
        work.expertDown = storage.make<BF>(chunk * Selected * Latent);
    }

    void allocate(size_t records) {
        DeviceGuard guard(peer);
        pool = storage.make<Shard>(records);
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
    void vocabulary(Work row, BF *local, int n, cudaStream_t s, Fn launch) {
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

    template<bool Grouped>
    void experts(Work w, Layer l, int n, int jobs, cudaStream_t s) {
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
        constexpr int columns = Grouped ? 2 * TensorColumns : 8;
        dim3 up(ExpertDim / columns, jobs), down(Latent / columns, jobs);
        dim3 exchange(ExpertDim / 2 / (128 * 8), jobs, Grouped ? TensorGroup : 1);
        dim3 gather(1, jobs, Grouped ? TensorGroup : 1);
        fork(s, [&] {
            copy(work.latent, w.latent, size_t(n) * Latent * sizeof(BF));
            if constexpr (Grouped) {
                copy(work.order, w.order, size_t(n) * Selected * sizeof(int));
                copy(work.jobs, w.jobs, jobs * sizeof(Job));
                copy(work.numJobs, w.numJobs, sizeof(int));
            } else copy(work.routes, w.routes, jobs * sizeof(int));
            ShardedExperts<true, Grouped><<<up, 128, 0, stream>>>(work, l.peerShard, l.expertStride, ExpertDim / 2);
            ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, stream>>>(
                work, w.expertUp, work.expertUp, ExpertDim / 2, ExpertDim / 2);
        });
        ShardedExperts<true, Grouped><<<up, 128, 0, s>>>(w, l.localShard, l.expertStride, 0);
        ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, s>>>(w, work.expertUp, w.expertUp, 0, ExpertDim / 2);
        join(s);
        fork(s, [&] {
            ShardedExperts<false, Grouped><<<down, 128, 0, stream>>>(work, l.peerShard, l.expertStride, Latent / 2);
            ExchangeRows<Latent, Grouped><<<gather, 128, 0, stream>>>(
                work, w.expertDown, work.expertDown, Latent / 2, Latent / 2);
        });
        ShardedExperts<false, Grouped><<<down, 128, 0, s>>>(w, l.localShard, l.expertStride, 0);
        join(s);
    }
};

} // namespace fastnano
