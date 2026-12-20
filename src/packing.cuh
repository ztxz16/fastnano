#pragma once
#include "device.cuh"

namespace fastnano {

// Re-encode the already rounded E4M3 inputs for cuBLASLt. A smaller
// power-of-two scale can be used losslessly when a group has headroom.
// The scale plane follows the data in 128-row by 4-block tiles.
inline size_t packedBytes(int rows, int cols) {
    return size_t(rows) * cols + size_t((rows + 127) / 128) * 128 * (cols / 32);
}

static __global__ void PackDense(const BF *input, unsigned char *out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols / 8) return;
    int row = i / (cols / 8), col = i % (cols / 8) * 8;
    Vec8 a = reinterpret_cast<const Vec8 *>(input)[i];
    float x[8], m = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = float(a.a[j]);
        m = fmaxf(m, fabsf(x[j]));
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    float scale = m ? scale8(m) : 1.f;
    float inv = 1.f / scale;
    #pragma unroll
    for (float &v : x) v *= inv;
    __nv_fp8x4_e4m3 lo(make_float4(x[0], x[1], x[2], x[3]));
    __nv_fp8x4_e4m3 hi(make_float4(x[4], x[5], x[6], x[7]));
    reinterpret_cast<uint2 *>(out)[i] = make_uint2(lo.__x, hi.__x);
    if (!(i % 4)) {
        int offset = scaleIndex(row, col, cols);
        out[rows * cols + offset] = __float_as_uint(scale) >> 23;
    }
}

template<bool Check = false>
__global__ void ExpandDense(const unsigned char *packed, BF *dst, int rows, int cols, int first, int count,
                            int *bad = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * cols / 8) return;
    int pos = first * cols / 8 + i;
    uint2 q = reinterpret_cast<const uint2 *>(packed)[pos];
    int scale = packed[rows * cols + scaleIndex(pos * 8 / cols, pos * 8 % cols, cols)];
    Vec8 a;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 v = expandPair((j < 2 ? q.x : q.y) >> (16 * (j % 2)), scale);
        a.a[j * 2] = BF(v.x);
        a.a[j * 2 + 1] = BF(v.y);
        if constexpr (Check) {
            BF *p = dst + 8 * i + 2 * j;
            if (scale >= 247 || __float_as_uint(float(p[0])) != __float_as_uint(v.x) ||
                __float_as_uint(float(p[1])) != __float_as_uint(v.y)) atomicExch(bad, 1);
        }
    }
    if constexpr (!Check) reinterpret_cast<Vec8 *>(dst)[i] = a;
}

static __global__ void InspectVocab(const unsigned short *input, VocabHead::Row *layout) {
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

static __global__ void PackVocab(const unsigned short *input, const VocabHead::Row *layout, unsigned *data) {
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

} // namespace fastnano
