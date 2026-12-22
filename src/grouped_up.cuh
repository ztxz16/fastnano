#pragma once

#include "jobs.cuh"

namespace fastnano {

// Half a warp computes two adjacent W1 outputs. Each thread takes the
// two consecutive eight-value chunks previously assigned to two lanes
// of expertRows. They have the same scale, but separate FP32 partials.
template<int Rows>
__device__ __forceinline__ void upPair(Work w, const Expert &rec, Job job) {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    static_assert(Latent % 256 == 0);
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 16 * 2;
    int lane = threadIdx.x % 16;
    const BF *input[Rows];
    float sums[2 * Rows][2] = {};
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        int id = (unsigned(job.first) >> (t < job.count ? 8 * t : 0)) & 255;
        input[t] = w.latent + id / Selected * Latent;
    }
    #pragma unroll
    for (int k = 16 * lane; k < Latent; k += 256) {
        uint2 weights[2];
        float scales[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int offset = (row + r) * Latent + k;
            weights[r] = *reinterpret_cast<const uint2 *>(rec.w1 + offset / 2);
            scales[r] = __uint_as_float(unsigned(rec.s1[offset / 32]) << 23);
        }
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            Vec8 x[Rows];
            float part[2 * Rows] = {};
            #pragma unroll
            for (int t = 0; t < Rows; ++t)
                x[t] = *reinterpret_cast<const Vec8 *>(input[t] + k + 8 * z);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    unsigned q = (z ? weights[r].y : weights[r].x) >> (8 * j);
                    float2 v = expertPair(q);
                    #pragma unroll
                    for (int t = 0; t < Rows; ++t) {
                        float &p = part[2 * t + r];
                        p = fmaf(float(x[t].a[2 * j]), v.x, p);
                        p = fmaf(float(x[t].a[2 * j + 1]), v.y, p);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 2 * Rows; ++i)
                sums[i][z] = fmaf(part[i], scales[i % 2], sums[i][z]);
        }
    }

    // Distances 8, 4, 2, 1 here reproduce 16, 8, 4, 2 in warpSum.
    // As soon as the remaining lanes can own distinct results, exchange
    // only the discarded half of the tile. Add the original neighbors last.
    #pragma unroll
    for (int d = 8; d; d >>= 1) {
        #pragma unroll
        for (int i = 0; i < (d > Rows ? 2 * Rows : d); ++i) {
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                float a = sums[i][z];
                if (d > Rows) sums[i][z] = a + __shfl_xor_sync(-1u, a, d);
                else {
                    float b = sums[i + d][z];
                    float other = __shfl_xor_sync(-1u, lane & d ? a : b, d);
                    sums[i][z] = (lane & d ? b : a) + other;
                }
            }
        }
    }
    if (lane < 2 * job.count) {
        int id = (unsigned(job.first) >> (8 * (lane / 2))) & 255;
        w.expertUp[id * ExpertDim + row + lane % 2] = clampRelu2(sums[0][0] + sums[0][1]);
    }
}

__global__ __launch_bounds__(128, 7) void GroupedUp(Work w, const Expert *records) {
    int count = *w.numJobs;
    for (int i = blockIdx.y; i < count; i += gridDim.y) {
        Job job = w.jobs[i];
        const auto &rec = records[job.expert];
        if (job.count == 1) upPair<1>(w, rec, job);
        else if (job.count == 2) upPair<2>(w, rec, job);
        else upPair<4>(w, rec, job);
    }
}

} // namespace fastnano
