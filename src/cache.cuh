#pragma once
#include "tensor_parallel.cuh"
#include "lru.cuh"
#include <algorithm>

namespace fastnano {

using flrt::moe::SetSpan;

struct RecordLayout {
    const Layer layer;
    Expert *stage;
    bool peer;
    __device__ int exclusive() const { return layer.residentSlots; }
    __device__ uint4 *source(int row) const { return reinterpret_cast<uint4 *>(layer.backing + row); }
    __device__ uint4 *destination(int slot) const {
        if (slot >= Experts) return reinterpret_cast<uint4 *>(stage + (slot - Experts));
        const int id = layer.placement.total ? layer.placement.locate(slot) : slot * layer.expertStride;
        if ((id < 0) != peer) return nullptr;
        return reinterpret_cast<uint4 *>(id < 0 ? layer.peerRecords + ~id : layer.records + id);
    }
};

// Rank the initial permanent slots from the gate weights themselves.
// A component parallel to the mean gate is shared by the alternatives.
// Negative alignment is a proxy for a larger margin on the common input.
// Only placement changes. Routing and checkpoint key order stay untouched.
inline void initialOrder(const Layer &l, int *order) {
    std::vector<BF> rows(Experts * Hidden);
    check(cudaMemcpy(rows.data(), l.gateDown, rows.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    float mean[Hidden]{}, score[Experts]{};
    for (int i = 0; i < Experts; ++i)
        for (int j = 0; j < Hidden; ++j) mean[j] += float(rows[i * Hidden + j]);
    for (int i = 0; i < Experts; ++i) {
        order[i] = i;
        for (int j = 0; j < Hidden; ++j) score[i] += float(rows[i * Hidden + j]) * mean[j];
    }
    std::stable_sort(order, order + Experts, [&](int i, int j) { return score[i] < score[j]; });
    // Read permanent slots in file order to avoid unnecessary seeks.
    std::sort(order, order + l.residentSlots);
    std::sort(order + l.residentSlots, order + Experts);
}

struct Cache {
    cuda::ExpertCacheView view{};
    int *missing = nullptr, *dest = nullptr, *count = nullptr;
    int *hostRow = nullptr;

    void init(Storage &gpu, int slots, unsigned long long *stats, int base, const int *order) {
        view.slots = slots;
        view.keyToSlot = gpu.make<int>(Experts);
        view.slotKeys = gpu.make<int>(slots);
        view.lastUsed = gpu.make<unsigned long long>(slots + 1);
        view.step = view.lastUsed + slots;
        view.hitCount = stats;
        view.missCount = stats + 1;
        check(cudaMemset(view.keyToSlot, -1, Experts * sizeof(int)));
        check(cudaMemset(view.slotKeys, -1, slots * sizeof(int)));
        check(cudaMemset(view.lastUsed, 0, (slots + 1) * sizeof(unsigned long long)));
        missing = gpu.make<int>(slots * 2 + 1);
        dest = missing + slots;
        count = dest + slots;
        if (base) {
            hostRow = gpu.make<int>(Experts + base);
            flrt::moe::SeedExperts<Experts><<<1, Experts>>>(view, hostRow, base, order);
            check(cudaGetLastError());
        }
    }

    TensorParallel *transport = nullptr;

    void fillRank(Layer l, dim3 grid, bool peer, cudaStream_t s, Expert *stage = nullptr) const {
        int *plan = peer ? transport->cachePlan : missing;
        if (peer && !transport->staged) {
            int words = 2 * view.slots + 1;
            PullTile<<<(words + 255) / 256, 256, 0, s>>>(plan, missing, words, words);
        }
        flrt::moe::FillExperts<Experts, ExpertBytes / sizeof(uint4)><<<grid, 256, 0, s>>>(
            RecordLayout{l, stage, peer}, plan, plan + view.slots, plan + 2 * view.slots);
    }

    void fill(Layer l, dim3 grid, cudaStream_t s) const {
        if (!transport) return fillRank(l, grid, false, s);
        // Share only the replacement plan. Both GPUs fetch their experts
        // directly from the same portable, mapped host expert records.
        auto &tp = *transport;
        tp.begin(s);
        if (tp.staged)
            tp.exchange(s, {{missing, tp.cachePlan, size_t(2 * view.slots + 1) * sizeof(int)}});
        fillRank(l, grid, false, s);
        {
            DeviceGuard guard(tp.peer);
            fillRank(l, grid, true, tp.stream);
        }
        tp.finish(s);
    }

    void plan(Layer l, int *ids, int n, cudaStream_t s, int stage = -1) const {
        require(n > 0 && n <= view.slots, "invalid expert tile");
        if (n == Selected && stage < 0)
            flrt::moe::PlanExperts<Experts, 128, Selected>
                <<<1, 128, 0, s>>>(view, ids, n, missing, dest, count, hostRow, l.residentSlots);
        else
            flrt::moe::PlanExperts<Experts, 256, Experts>
                <<<1, 256, 0, s>>>(view, ids, n, missing, dest, count, hostRow, l.residentSlots, stage);
    }

    // Protect the whole decode or verification tile before either rank
    // replaces a slot. Only expert evaluation waits for both transfers.
    void startDecode(Work w, Layer l, int rows, bool fill, cudaStream_t s) const {
        if (fill) plan(l, w.routes, rows * Selected, s);
        dispatch(w, l, rows, fill, transport->overlapDecode, s);
    }

    void dispatch(Work w, Layer l, int rows, bool fill, bool overlap, cudaStream_t s) const {
        auto &tp = *transport;
        // Both schedules group repeated routes. Splitting the jobs adds a
        // second W1/W2 launch even when the entire tile hits in the cache.
        tp.onExpertStreams(s, [&](bool peer, cudaStream_t lane) {
            if (fill && overlap && rows >= 4 && rows * Selected <= DecodeRoutes) {
                int routes = rows * Selected;
                auto row = peer ? tp.work : w;
                auto *records = peer ? l.peerRecords : l.records;
                if (peer) {
                    PullRoutes<<<(rows * (Latent / 8) + 127) / 128, 128, 0, lane>>>(row, w, rows);
                    row.expertDown = w.expertDown;
                }
                auto &hits = tp.resident[peer];
                hits.fork(lane, [&](cudaStream_t stream) {
                    if (peer) DecodeJobs<true><<<1, DecodeRoutes, 0, stream>>>(row, l.placement, routes, dest, count);
                    else DecodeJobs<false><<<1, DecodeRoutes, 0, stream>>>(row, l.placement, routes, dest, count);
                    runDecodeJobs(row, records, routes, stream);
                });
                fillRank(l, dim3(tp.splitDense ? 6 : 32), peer, lane);
                hits.join(lane);
                runDecodeJobs(row, records, routes, lane, true);
                return;
            }
            if (fill) fillRank(l, dim3(tp.splitDense ? 6 : 32), peer, lane);
            if (peer) tp.owned<true, false>(w, l, rows, rows * Selected, true, lane);
            else tp.owned<false, false>(w, l, rows, rows * Selected, true, lane);
        });
    }

    bool canPipeline(const Layer &l, int n) const {
        // Borrowed slots can disappear between graph replays. Only
        // permanent slots count towards the single-pass guarantee.
        if (!l.placement.total || transport->staged) return false;
        if (!l.backing) return true;
        return hostRow && l.residentSlots >= Experts / 2 &&
               n * Selected >= 3 * Experts;
    }

    template <class Mixer>
    void pipeline(Work w, Layer l, int n, cudaStream_t s, Mixer mixer) const {
        auto &tp = *transport;
        int jobs = maxJobs(n * Selected);
        if (l.backing) {
            flrt::moe::Partition<Experts><<<1, Experts, 0, s>>>(w.routes, w.order, w.sorted,
                n * Selected, view, hostRow, missing, dest, count, l.residentSlots, l.placement);
            EmitJobs<<<1, Experts, 0, s>>>(w, 0);
            tp.experts<true>(w, l, n, jobs, s);
            tp.onExpertStreams(s, [&](bool peer, cudaStream_t lane) {
                // Keep mapped reads in flight without starving the concurrent
                // recurrent kernel on the primary or the peer's expert tiles.
                int blocks = tp.splitDense ? (peer ? 2 : 1) : 12;
                fillRank(l, dim3(blocks), peer, lane);
            });
        } else SortRoutes<<<1, Experts, 0, s>>>(w, n * Selected, nullptr);
        tp.begin(s);
        mixer();
        // Each stream owns its job storage. Phase zero already copied
        // latent and order. Only wait for this rank's transfers before
        // consuming misses, then join once before the shared FFN.
        auto run = [&]<bool Peer>(cudaStream_t lane) {
            if (!l.backing) return tp.owned<Peer, true>(w, l, n, jobs, true, lane);
            tp.owned<Peer, true>(w, l, n, jobs, false, lane, 1);
            tp.transfers[Peer].join(lane);
            tp.owned<Peer, true>(w, l, n, jobs, false, lane, 2);
        };
        {
            DeviceGuard guard(tp.peer);
            run.template operator()<true>(tp.stream);
        }
        run.template operator()<false>(s);
        tp.finish(s);
    }

    void resize(Layer l, int active, cudaStream_t s) const {
        flrt::moe::ResizeCache<Experts><<<1, Experts, 0, s>>>(view, active, missing, dest, count);
        if (active == Experts) fill(l, dim3(32, Experts), s);
    }

    void ensure(Layer l, int *ids, int n, cudaStream_t s) const {
        plan(l, ids, n, s);
        // Small decode tiles have few misses to hide PCIe latency.
        int blocks = transport && transport->splitDense ? (n == Selected ? 8 : 4) : (n == Selected ? 128 : 16);
        fill(l, dim3(blocks, n), s);
    }
};

} // namespace fastnano
