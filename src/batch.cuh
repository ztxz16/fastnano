#pragma once

#include "dot.cuh"
#include "selection.cuh"
#include <type_traits>

namespace fastnano {

__global__ void SaveToken(int *position, int *tokens, const int *choice, bool advance = false) {
    if (advance) ++*position;
    tokens[*position] = *choice;
}

template<int N, int Dim, bool Activate = false>
__device__ inline void denseDot(const BF *matrix, const unsigned char *packed, int row, int rows,
                                const BF *input, int stride, BF *out, int pitch) {
    if (packed)
        dotRows<N, Dim, Activate, true>(nullptr, input, stride, out + row, pitch, packed, row, rows);
    else
        dotRows<N, Dim, Activate>(matrix + row * Dim, input, stride, out + row, pitch);
}

constexpr int PairedBatch = 8;

// Reduce one token per pair of lanes. At each stage keep the lower or upper
// half of the token sums and exchange the other half with the XOR partner.
// All outputs follow the same 16, 8, 4, 2, 1 addition tree as warpSum.
template<int N>
__device__ __forceinline__ float scatterSum(float (&sum)[N]) {
    static_assert(N >= 8 && N <= 16);
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 16; d > 1; d >>= 1) {
        #pragma unroll
        for (int i = 0; i < d / 2; ++i) {
            float a = sum[i], b = i + d / 2 < N ? sum[i + d / 2] : 0.f;
            float other = __shfl_xor_sync(-1u, lane & d ? a : b, d);
            sum[i] = (lane & d ? b : a) + other;
        }
    }
    return sum[0] + __shfl_xor_sync(-1u, sum[0], 1);
}

// Two adjacent output rows share the BF16 input load and conversion. Keep
// the original eight FMAs per lane, including raw blocks of the packed GDP.
template<int N, int Dim, int Pitch, bool Activate = false, bool GDPWeight = false, class T>
__device__ __forceinline__ void pairedRows(const BF *matrix, const unsigned char *packed, int row, int rows,
                                          const BF *input, T *out, int stride, PackedRows head = {}) {
    float sum[2][N] = {};
    int lane = threadIdx.x & 31;
    PackedRows::Row meta[2];
    if constexpr (GDPWeight) {
        meta[0] = head.rows[row];
        meta[1] = head.rows[row + 1];
    }
    #pragma unroll 1
    for (int i = lane * 8; i < Dim; i += 256) {
        float weight[2][8];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (GDPWeight)
                unpackBlock(head, meta[r], i / 256, lane, weight[r]);
            else if (packed)
                rowWeight<Dim, true>(nullptr, packed, row + r, rows, i, weight[r]);
            else
                rowWeight<Dim, false>(matrix + (row + r) * Dim, nullptr, 0, 0, i, weight[r]);
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            Vec8 x = *reinterpret_cast<const Vec8 *>(input + t * Pitch + i);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum[0][t] = fmaf(weight[0][j], float(x.a[j]), sum[0][t]);
                sum[1][t] = fmaf(weight[1][j], float(x.a[j]), sum[1][t]);
            }
        }
    }
    float a = scatterSum(sum[0]), b = scatterSum(sum[1]);
    if (!(lane & 1) && lane / 2 < N) {
        if constexpr (std::is_same_v<T, float>) {
            *reinterpret_cast<float2 *>(out + stride * (lane / 2)) = make_float2(a, b);
        } else {
            BF x = Activate ? clampRelu2(a) : BF(a), y = Activate ? clampRelu2(b) : BF(b);
            *reinterpret_cast<__nv_bfloat162 *>(out + stride * (lane / 2)) = __nv_bfloat162(x, y);
        }
    }
}

template<int N, bool Attention, bool Packed = false>
__global__ void PairedProject(Work w, Layer l) {
    int row = 2 * rowId();
    static_assert((GDP + Experts + Latent) % 8 == 0 && Sparse % 2 == 0);
    constexpr int rows = Attention ? Sparse : GDP;
    if constexpr (Attention) {
        constexpr int end = QKV + 4 * Index;
        // Sparse has four trailing elements in its last block.
        if (row >= rows + (l.gateDown ? Experts + Latent : 0)) return;
        if (row < end) {
            auto *x = row < QKV ? w.input : w.indexQ;
            return pairedRows<N, Hidden, Hidden>(l.project, nullptr, row, end, x, w.projected + row, GDP);
        }
        if (row < rows)
            return pairedRows<N, Hidden, 2 * Hidden>(l.project, nullptr, row, rows, w.shortcut + Hidden,
                                                      w.projected + row, GDP);
    } else if (row < rows) {
        return pairedRows<N, Hidden, Hidden, false, Packed>(l.project, nullptr, row, rows, w.input,
                                                            w.projected + row, GDP, l.packedProject);
    }
    row -= rows;
    if (row < Experts)
        pairedRows<N, Hidden, 2 * Hidden>(l.gateDown, nullptr, row, Experts + Latent,
                                         w.shortcut, w.router + row, Experts);
    else
        pairedRows<N, Hidden, 2 * Hidden>(l.gateDown, nullptr, row, Experts + Latent,
                                         w.shortcut, w.latent + row - Experts, Latent);
}

template<int N, int Dim>
__global__ void PairedFinish(Work w, Layer l) {
    int row = 2 * rowId();
    if (row < Hidden)
        pairedRows<N, Dim, DenseDim>(l.down, l.down8, row, Hidden, w.sharedUp, w.update + row, Hidden);
    else {
        row -= Hidden;
        pairedRows<N, Latent, Latent>(l.raise, nullptr, row, Hidden, w.latent, w.extra + row, Hidden);
    }
}

template<int N, int Dim>
__global__ void PairedUp(Work w, Layer l) {
    int row = 2 * rowId();
    pairedRows<N, Hidden, Hidden, true>(l.up, l.up8, row, Dim, w.input, w.sharedUp + row, DenseDim);
}

template<int N, int Dim>
__global__ void PairedOutput(Work w, Layer l) {
    int row = 2 * rowId();
    pairedRows<N, Dim, Queries>(l.output, l.out8, row, Hidden, w.mix, w.update + row, Hidden);
}

// Route from the original shortcut concurrently with the final mixer projection.
// The top-10 rows directly address the packed experts; no token sort or padding.
template<int Dim, int N = 1>
__global__ void OutputAndExperts(Work w, Layer l) {
    int row = rowId();
    if (row < Hidden) {
        if constexpr (Dim == Queries)
            denseDot<N, Dim>(l.output, l.out8, row, Hidden, w.mix, Queries, w.update, Hidden);
        else
            dotRows<N, Dim>(l.output + row * Dim, w.mix, Queries, w.update + row, Hidden);
    } else {
        row -= Hidden;
        int token = row / (Selected * ExpertDim);
        int e = w.routes[row / ExpertDim];
        const auto &rec = l.expert(e);
        float x = expertDot<Latent>(rec.w1, rec.s1, w.latent + token * Latent, row % ExpertDim);
        if (!(threadIdx.x & 31)) w.expertUp[row] = clampRelu2(x);
    }
}

template<int Dim, int N = 1>
__global__ void SharedAndDown(Work w, Layer l) {
    int row = rowId();
    if (row < Dim) {
        denseDot<N, Hidden, true>(l.up, l.up8, row, Dim, w.input, Hidden, w.sharedUp, DenseDim);
    } else {
        row -= Dim;
        int k = row / Latent;
        const auto &rec = l.expert(w.routes[k]);
        float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + k * ExpertDim, row % Latent);
        if (!(threadIdx.x & 31)) w.expertDown[row] = BF(x);
    }
}

template<int N, bool ShortcutOnly = false>
__global__ void BatchProject(Work w, Layer l, int first = 0) {
    int row = first + rowId();
    int rows = ShortcutOnly ? 0 : (l.state ? GDP : Sparse);
    if (row < rows) {
        auto input = w.input;
        int stride = Hidden;
        if (!l.state && row >= QKV) {
            input = row < QKV + 4 * Index ? w.indexQ : w.shortcut + Hidden;
            if (row >= QKV + 4 * Index) stride *= 2;
        }
        if (l.packedProject.data) return packedDot<N>(input, l.packedProject, row, w.projected + row, GDP);
        dotRows<N, Hidden>(l.project + row * Hidden, input, stride, w.projected + row, GDP);
    } else {
        row -= rows;
        const BF *weight = l.gateDown + row * Hidden;
        if (row < Experts)
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.router + row, Experts);
        else
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.latent + row - Experts, Latent);
    }
}

template<int N>
__global__ void BatchVocabulary(Work w, const BF *head, int stride) {
    int row = rowId();
    dotRows<N, Hidden>(head + row * Hidden, w.input, Hidden, w.logits + row, stride);
}

template<int N>
__global__ void PackedVocabulary(Work w, VocabHead head, int stride) {
    int row = rowId();
    packedDot<N>(w.input, head, row, w.logits + row, stride);
}

template<int N>
__global__ void BatchFinish(Work w, Layer l) {
    int row = rowId();
    if (row >= Hidden) {
        row -= Hidden;
        dotRows<N, Latent>(l.raise + row * Latent, w.latent, Latent, w.extra + row, Hidden);
    } else if (l.gateDown) {
        denseDot<N, ExpertDim>(l.down, l.down8, row, Hidden, w.sharedUp, DenseDim, w.update, Hidden);
    } else {
        denseDot<N, DenseDim>(l.down, l.down8, row, Hidden, w.sharedUp, DenseDim, w.update, Hidden);
    }
}

// Adaptive MTP restricts only the proposal. Verification still uses the
// entire target vocabulary, including words absent from this request.
constexpr int Common = 32768, Recent = 4096;
static_assert(DraftCommon >= Common && DraftCommon + Recent <= Vocab && DraftCommon % 4 == 0);
struct Candidates {
    int size;
    int ids[Recent];
};

__global__ void CollectCandidates(const int *tokens, const int *position, Candidates *list, int common = Common) {
    constexpr int Words = (Vocab - Common) / 32;
    __shared__ unsigned seen[Words];
    __shared__ int prefix[16];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    constexpr int PerThread = Words / 512;
    static_assert(PerThread * 512 == Words);
    for (int i = t; i < Words; i += 512) seen[i] = 0;
    __syncthreads();
    int end = *position + 1;
    for (int i = max(0, end - Recent) + t; i < end; i += 512) {
        int token = tokens[i];
        if (token < common || token >= Vocab) continue;
        unsigned id = token - Common;
        atomicOr(seen + id / 32, 1u << (id % 32));
    }
    __syncthreads();
    // Enumerate IDs in order so ties keep the lowest original token ID.
    int count = 0;
    for (int j = 0; j < PerThread; ++j) count += __popc(seen[t * PerThread + j]);
    int sum = count;
    for (int d = 1; d < 32; d *= 2) {
        int left = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += left;
    }
    if (lane == 31) prefix[warp] = sum;
    __syncthreads();
    for (int j = 0; j < warp; ++j) sum += prefix[j];
    if (t == 511) list->size = sum;
    int at = sum - count;
    for (int j = 0; j < PerThread; ++j) {
        int i = t * PerThread + j;
        for (unsigned bits = seen[i]; bits; bits &= bits - 1)
            list->ids[at++] = Common + i * 32 + __ffs(bits) - 1;
    }
}

// Sampling needs q in original token order for both the acceptance test
// and the positive residual. Never reuse logits from an earlier proposal.
__global__ void MaskDraft(float *logits) {
    int i = Common + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Vocab) logits[blockIdx.y * Vocab + i] = -CUDART_INF_F;
}

// In a P2P session the common rows are local. Only the distinct recent
// IDs in the upper half of the vocabulary need a peer weight read.
__global__ void RecentVocabulary(Work w, VocabHead head, const Candidates *list, VocabHead peer,
                                  bool sampled = false, int common = Common, HeadBounds bounds = {}) {
    int i = rowId(), j = blockIdx.y;
    if (i >= list[j].size) return;
    int id = list[j].ids[i];
    float *out = w.logits + j * Vocab + (sampled ? id : common + i);
    if ((peer.data || peer.plain) && id >= Vocab / 2) {
        head = peer;
        id -= Vocab / 2;
    }
    if (bounds.delta) headDot<1>(w.input + j * Hidden, bounds, id, out, Vocab);
    else if (head.data) packedDot<1>(w.input + j * Hidden, head, id, out, Vocab);
    else dotRows<1, Hidden>(head.plain + id * Hidden, w.input + j * Hidden, Hidden, out, Vocab);
}

} // namespace fastnano
