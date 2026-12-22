#pragma once

#include "device.cuh"
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

namespace fastnano {

// W2 weights and scales share a 256-output strip and row permutation.
__device__ inline int downOffset(int k, int row) {
    return row / 256 * (256 * ExpertDim / 2) + k * 128 + row % 256 / 2;
}

__device__ inline int downScaleOffset(int k, int row) {
    return row / 256 * (256 * ExpertDim / 32) + k / 32 * 256 + row % 256;
}

__device__ inline BF clampRelu2(float x) {
    float y = 16.f * tanhf(fmaxf(0.f, rounded(x)) * (1.f / 16.f));
    return BF(y * y);
}

// The packed expert format is E2M1 (even column in the low nibble), with a
// separate E8M0 scale per 32 columns. Convert to an exact multiple of 0.5.
__device__ inline float e2m1(unsigned x) {
    int v = x & 7;
    int twice = v < 4 ? v : (2 + (v & 1)) << ((v >> 1) - 1);
    return (x & 8) ? -.5f * twice : .5f * twice;
}

__device__ __forceinline__ float2 expertPair(unsigned q) {
#if CUDART_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __half2 pair = __nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1);
    return __half22float2(pair);
#else
    return make_float2(e2m1(q), e2m1(q >> 4));
#endif
}

__device__ __forceinline__ int packedCol(int k) {
    return (k & ~30) | ((k & 6) << 2) | ((k & 24) >> 2);
}

// Out-of-range weight groups are rare. Reconstruct the original eight
// BF16 values in each lane before taking the regular reference path.
__device__ inline Vec8 unpackDown(const BF *src, int i, const short *fix) {
    if (fix[0] < 0) return *reinterpret_cast<const Vec8 *>(src + i);
    Vec8 result;
#pragma unroll
    for (int j = 0; j < 8; ++j) result.a[j] = BF(float(reinterpret_cast<const half *>(src)[packedCol(i + j)]) / 128.f);
    for (int j = 1; j <= fix[0]; ++j) {
        int index = fix[2 * j] - i;
        if (index >= 8) break;
#pragma unroll
        for (int c = 0; c < 8; ++c)
            if (index == c) result.a[c] = __ushort_as_bfloat16(fix[2 * j + 1]);
    }
    return result;
}

// Pass the per-row inputs and accumulators by reference. Flattening even
// the one-row case changes register allocation in the SM75 grouped W2 path.
template <int Dim, int Rows, bool Swizzled = false, bool Unroll = false>
__device__ inline void expertRows(const unsigned char *weight, const unsigned char *scale,
                                  const BF *const (&input)[Rows], int row, float (&sum)[Rows],
                                  const short *fix = nullptr) {
    int lane = threadIdx.x & 31;
    // Short verification batches can issue more independent FP4 loads.
    // Keep the per-lane FMA order and the warp reduction unchanged.
    #pragma unroll (Unroll ? Dim / 256 : 2)
    for (int i = lane * 8; i < Dim; i += 256) {
        unsigned packed = *reinterpret_cast<const unsigned *>(weight + (row * Dim + i) / 2);
        float factor = __uint_as_float(unsigned(scale[(row * Dim + i) / 32]) << 23);
        Vec8 x[Rows];
        float part[Rows] = {};
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            if constexpr (Swizzled)
                x[t] = unpackDown(input[t], i, fix);
            else
                x[t] = *reinterpret_cast<const Vec8 *>(input[t] + i);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#if CUDART_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            __half2 pair = __nv_cvt_fp4x2_to_halfraw2(packed >> (8 * j), __NV_E2M1);
            float2 v = __half22float2(pair);
#else
            // E2M1 magnitudes map exactly to FP16 with a zero low byte.
            // One PRMT decodes four magnitudes. Reattach both sign bits,
            // including negative zero, then widen exactly before the FMA.
            unsigned indices = packed >> (16 * (j / 2));
            unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, indices & 0x7777u);
            unsigned pair = __byte_perm(0u, mag, (j & 1) ? 0x7060 : 0x5040);
            unsigned bits = packed >> (8 * j);
            unsigned signs = ((bits << 12) & 0x8000u) | ((bits << 24) & 0x80000000u);
            float2 v = __half22float2(__half2(__half2_raw{static_cast<unsigned short>(pair | signs),
                                                          static_cast<unsigned short>((pair | signs) >> 16)}));
#endif
#pragma unroll
            for (int t = 0; t < Rows; ++t) {
                part[t] = fmaf(float(x[t].a[j * 2]), v.x, part[t]);
                part[t] = fmaf(float(x[t].a[j * 2 + 1]), v.y, part[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < Rows; ++t) sum[t] = fmaf(part[t], factor, sum[t]);
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) sum[t] = warpSum(sum[t]);
}

template <int Dim>
__device__ inline float expertDot(const unsigned char *weight, const unsigned char *scale, const BF *input, int row) {
    const BF *inputs[] = {input};
    float sum[1] = {};
    expertRows<Dim, 1>(weight, scale, inputs, row, sum);
    return sum[0];
}

template<bool Activate, bool Split = false>
__global__ void PrepareDown(Work batch, const BF *norm) {
    const Work w = batch.row(blockIdx.z);
    if (blockIdx.x || !norm) {
        int i = (blockIdx.x - int(norm != nullptr)) * blockDim.x + threadIdx.x;
        // Prefill GEMMs use contiguous rows. Decode reserves the largest
        // possible FFN width for each request in the shared workspace.
        BF *data = Activate && !Split && norm ? batch.sharedUp + blockIdx.z * ExpertDim : w.sharedUp;
        float x = float(data[i]);
        if constexpr (Activate) x = float(clampRelu2(x));
        data[i] = activation8(x);
        return;
    }
    float value[3], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = threadIdx.x + 256 * j;
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < Selected; ++k) sum += w.weights[k] * float(w.expertDown[k * Latent + i]);
        value[j] = rounded(sum);
        ss += value[j] * value[j];
    }
    float inv = rsqrtf(blockSum(ss) / Latent + Eps);
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = threadIdx.x + 256 * j;
        w.latent[i] = BF(value[j] * inv * float(norm[i]));
    }
}

} // namespace fastnano
