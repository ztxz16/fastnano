#pragma once

#include "experts.cuh"

namespace fastnano {

__global__ void SaveToken(int *position, int *tokens, const int *choice, bool advance = false) {
    if (advance) ++*position;
    tokens[*position] = *choice;
}

// Reuse each BF16 weight vector across requests or draft verification rows.
// The lane layout, FMA sequence and warp tree match the single-row GEMV.
template<int N, int Dim, bool Activate = false, bool Packed = false, class T>
__device__ inline void dotRows(const BF *matrix, const BF *x, int stride, T *out, int pitch,
                               const unsigned char *packed = nullptr, int row = 0, int rows = 0) {
    if constexpr (N == 1 && !Packed) {
        float s = dot<Dim>(matrix, x);
        if (!(threadIdx.x & 31)) *out = Activate ? T(clampRelu2(s)) : T(s);
        return;
    }
    float sum[N] = {};
    int lane = threadIdx.x & 31;
    #pragma unroll 2
    for (int i = lane * 8; i < Dim; i += 256) {
        float weight[8];
        if constexpr (Packed) {
            // Reuse the MXFP8 plane built for Prefill. Expanding E4M3 by
            // its original power of two is exact in FP32.
            uint2 q = *reinterpret_cast<const uint2 *>(packed + row * Dim + i);
            unsigned scale = packed[rows * Dim + scaleIndex(row, i, Dim)];
            float factor = __uint_as_float(scale << 23);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned short pair = (k < 2 ? q.x : q.y) >> ((k % 2) * 16);
                __half2 h = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
                float2 v = __half22float2(h);
                weight[2 * k] = v.x * factor;
                weight[2 * k + 1] = v.y * factor;
            }
        } else {
            Vec8 v = *reinterpret_cast<const Vec8 *>(matrix + i);
            #pragma unroll
            for (int k = 0; k < 8; ++k) weight[k] = float(v.a[k]);
        }
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 input = *reinterpret_cast<const Vec8 *>(x + j * stride + i);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sum[j] = fmaf(weight[k], float(input.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float s = warpSum(sum[j]);
        if (!lane) out[j * pitch] = Activate ? T(clampRelu2(s)) : T(s);
    }
}

template<int N, int Dim, bool Activate = false>
__device__ inline void denseDot(const BF *matrix, const unsigned char *packed, int row, int rows,
                                const BF *input, int stride, BF *out, int pitch) {
    if (packed)
        dotRows<N, Dim, Activate, true>(nullptr, input, stride, out + row, pitch, packed, row, rows);
    else
        dotRows<N, Dim, Activate>(matrix + row * Dim, input, stride, out + row, pitch);
}

// Route from the original shortcut concurrently with the final mixer projection.
// The top-10 rows directly address the packed experts; no token sort or padding.
template<int Dim, int N = 1, bool Sharded = false>
__global__ void OutputAndExperts(Work w, Layer l) {
    int row = rowId();
    if (row < Hidden) {
        if constexpr (Dim == Queries)
            denseDot<N, Dim>(l.output, l.out8, row, Hidden, w.mix, Queries, w.update, Hidden);
        else
            dotRows<N, Dim>(l.output + row * Dim, w.mix, Queries, w.update + row, Hidden);
    } else if constexpr (Sharded) {
        row -= Hidden;
        int slot = row / l.localShard.up;
        int localRow = row - slot * l.localShard.up;
        auto rec = l.localShard[w.routes[slot] * l.expertStride];
        float x = expertDot<Latent>(rec.w1, rec.s1, w.latent, localRow);
        if (!(threadIdx.x & 31)) w.expertUp[slot * ExpertDim + localRow] = clampRelu2(x);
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
__global__ void BatchProject(Work w, Layer l) {
    int row = rowId();
    int rows = ShortcutOnly ? 0 : (l.state ? GDP : Sparse);
    if (row < rows) {
        auto input = w.input;
        int stride = Hidden;
        if (!l.state && row >= QKV) {
            input = row < QKV + 4 * Index ? w.indexQ : w.shortcut + Hidden;
            if (row >= QKV + 4 * Index) stride *= 2;
        }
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

// The consolidated BF16 vocabulary has a narrow exponent distribution.
// A warp reads 256 values per iteration. Store the sign and all seven
// mantissa bits, plus the exponent relative to a common base. A single
// outlier makes the entire block raw BF16, including zeros and subnormals.
struct VocabHead {
    static constexpr unsigned MinExponent = 108; // Biased exponents 108..123.
    static constexpr int Blocks = Hidden / 256;
    static_assert(Hidden % 256 == 0 && Blocks <= 32);
    struct Row {
        unsigned raw, offset; // Mask and starting offset in 128-byte units.
        __device__ unsigned start(int block) const {
            return 32 * (offset + 3 * block + __popc(raw & ((1u << block) - 1)));
        }
        // A packed block takes three units, a raw block takes four.
        unsigned place(unsigned units) {
            offset = units;
            for (unsigned mask = raw; mask; mask &= mask - 1) ++units;
            return units + 3 * Blocks;
        }
    };
    const BF *plain = nullptr;
    const Row *rows = nullptr;
    const unsigned *data = nullptr;
};

__global__ void InspectVocab(const unsigned short *input, VocabHead::Row *layout) {
    __shared__ unsigned mask;
    int row = blockIdx.x, t = threadIdx.x;
    if (!t) mask = 0;
    __syncthreads();
    for (int b = 0; b < VocabHead::Blocks; ++b) {
        unsigned e = (input[row * Hidden + b * 256 + t] >> 7) & 255;
        if (e - VocabHead::MinExponent >= 16) atomicOr(&mask, 1u << b);
    }
    __syncthreads();
    if (!t) layout[row] = {mask, 0};
}

__global__ void PackVocab(const unsigned short *input, const VocabHead::Row *layout, unsigned *data) {
    int row = blockIdx.x, block = threadIdx.x / 32, lane = threadIdx.x & 31;
    auto meta = layout[row];
    unsigned *dst = data + meta.start(block);
    const auto *src = input + row * Hidden + block * 256 + lane * 8;
    if (meta.raw & (1u << block)) {
        reinterpret_cast<uint4 *>(dst)[lane] = *reinterpret_cast<const uint4 *>(src);
        return;
    }
    // Two coalesced planes per warp. Each lane packs two groups of four
    // 12-bit codes, with the upper 16 bits of each group in the last plane.
    unsigned v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = ((src[i] & 0x7fff) - (VocabHead::MinExponent << 7)) | ((src[i] & 0x8000) >> 4);
    reinterpret_cast<uint2 *>(dst)[lane] = make_uint2(v[0] | (v[1] << 12) | (v[2] << 24),
                                                     v[4] | (v[5] << 12) | (v[6] << 24));
    dst[64 + lane] = (v[2] >> 8) | (v[3] << 4) | ((v[6] >> 8) << 16) | (v[7] << 20);
}

__device__ inline float vocabValue(unsigned code) {
    unsigned magnitude = (code & 0x7ff) + (VocabHead::MinExponent << 7);
    return __uint_as_float(((code & 0x800) << 20) | (magnitude << 16));
}

template<int N>
__device__ inline void packedVocabDot(const BF *input, VocabHead head, int row, float *out, int stride) {
    int lane = threadIdx.x & 31;
    auto meta = head.rows[row];
    float sum[N] = {};
    #pragma unroll 4
    for (int b = 0; b < VocabHead::Blocks; ++b) {
        const unsigned *src = head.data + meta.start(b);
        float weight[8];
        if (meta.raw & (1u << b)) {
            Vec8 raw = reinterpret_cast<const Vec8 *>(src)[lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) weight[k] = float(raw.a[k]);
        } else {
            uint2 low = reinterpret_cast<const uint2 *>(src)[lane];
            unsigned high = src[64 + lane];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                unsigned lo = i ? low.y : low.x, hi = high >> (16 * i);
                weight[4 * i] = vocabValue(lo);
                weight[4 * i + 1] = vocabValue(lo >> 12);
                weight[4 * i + 2] = vocabValue((lo >> 24) | (hi << 8));
                weight[4 * i + 3] = vocabValue(hi >> 4);
            }
        }
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 x = reinterpret_cast<const Vec8 *>(input + j * Hidden)[b * 32 + lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[j] = fmaf(weight[k], float(x.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float result = warpSum(sum[j]);
        if (!lane) out[j * stride] = result;
    }
}

template<int N>
__global__ void PackedVocabulary(Work w, VocabHead head, int stride) {
    int row = rowId();
    packedVocabDot<N>(w.input, head, row, w.logits + row, stride);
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

// Greedy auto mode verifies every suggestion against the full target
// vocabulary. Limit only the proposed tokens to common low ranks and the
// distinct higher ranks seen in this lane's recent context.
constexpr int Common = 32768, Recent = 4096;
struct Candidates {
    int size;
    int ids[Recent];
};

__global__ void CollectCandidates(const int *tokens, const int *position, Candidates *list) {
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
        unsigned id = unsigned(tokens[i]) - Common;
        if (id < Vocab - Common) atomicOr(seen + id / 32, 1u << (id % 32));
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

// In a P2P session the common rows are local. Only the distinct recent
// IDs in the upper half of the vocabulary need a peer weight read.
__global__ void RecentVocabulary(Work w, VocabHead head, const Candidates *list, VocabHead peer) {
    int i = rowId(), j = blockIdx.y;
    if (i >= list[j].size) return;
    int id = list[j].ids[i];
    if ((peer.data || peer.plain) && id >= Vocab / 2) {
        head = peer;
        id -= Vocab / 2;
    }
    float *out = w.logits + j * Vocab + Common + i;
    if (head.data) packedVocabDot<1>(w.input + j * Hidden, head, id, out, Vocab);
    else dotRows<1, Hidden>(head.plain + id * Hidden, w.input + j * Hidden, Hidden, out, Vocab);
}

} // namespace fastnano
