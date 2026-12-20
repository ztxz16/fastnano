#pragma once
#include "device.cuh"

namespace fastnano {

// Store weight-only GEMV input as BF16, with the same E4M3 rounding as the checkpoint.
__global__ void ConvertMX8(BF *w, const float *scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = fp8(float(w[i]), scale[i / 32]);
}

// The previous branch's residual write and the next branch's two reads share the
// same three streams. In particular the router reads the PRE-mixer shortcut.
template <bool Embed, bool Quant, bool IndexNorm>
__global__ void WideRead(Work batch, Connection prev, Connection read, Connection shortcut,
                         const BF *embedding, const BF *qw, const BF *qb, bool addExtra) {
    const Work w = batch.row(blockIdx.z);
    constexpr int N = 768;
    float x[Hidden / N], y[Hidden / N];
    float ss = 0, sy = 0;
    int id = Embed ? w.tokens[*w.position + blockIdx.z] : 0;
    float keep[Streams], write[Streams], readA[Streams], readB[Streams];
    #pragma unroll
    for (int s = 0; s < Streams; ++s) {
        if (!Embed) {
            keep[s] = fmaf(-.1f, sigmoid(-float(prev.retain[s])), 1.f);
            write[s] = 2.f * sigmoid(float(prev.write[s]));
        }
        readA[s] = rounded(sigmoid(float(read.read[s])));
        if (shortcut.read) readB[s] = rounded(sigmoid(float(shortcut.read[s])));
    }
    #pragma unroll
    for (int t = 0; t < Hidden / N; ++t) {
        int i = t * N + threadIdx.x;
        float u = Embed ? 0.f : float(w.update[i]) + (addExtra ? float(w.extra[i]) : 0.f);
        float a = 0, b = 0;
        #pragma unroll
        for (int s = 0; s < Streams; ++s) {
            BF &r = w.residual[s * Hidden + i];
            if (Embed) {
                r = id < 0 ? (*w.images)[size_t(-id - 1) * Hidden + i] : embedding[id * Hidden + i];
            } else {
                r = BF(fmaf(u, write[s], float(r) * keep[s]));
            }
            a = fmaf(readA[s], float(r), a);
            if (shortcut.read) b = fmaf(readB[s], float(r), b);
        }
        x[t] = rounded(a);
        ss += x[t] * x[t];
        if (shortcut.read) {
            y[t] = rounded(b);
            sy += y[t] * y[t];
        }
    }
    float inv = rsqrtf(blockSum(ss) / Hidden + Eps);
    float invY = shortcut.read ? rsqrtf(blockSum(sy) / Hidden + Eps) : 0.f;
    float sum = 0.f;
    #pragma unroll
    for (int t = 0; t < Hidden / N; ++t) {
        int i = t * N + threadIdx.x;
        x[t] = rounded(x[t] * inv * float(read.norm[i]));
        if (IndexNorm) {
            sum += x[t];
            w.shortcut[Hidden + i] = BF(x[t]);
        }
        w.input[i] = Quant ? activation8(x[t]) : BF(x[t]);
        if (shortcut.read) w.shortcut[i] = BF(y[t] * invY * float(shortcut.norm[i]));
    }
    if (IndexNorm) {
        float mean = blockSum(sum) / Hidden;
        ss = 0;
        for (float &v : x) {
            v -= mean;
            ss += v * v;
        }
        float norm = rsqrtf(blockSum(ss) / Hidden + 1.e-6f);
        #pragma unroll
        for (int t = 0; t < Hidden / N; ++t) {
            int i = t * N + threadIdx.x;
            w.indexQ[i] = activation8(rounded(x[t] * norm * float(qw[i]) + float(qb[i])));
        }
    }
    if (!read.write && !threadIdx.x && !blockIdx.z) *w.position += gridDim.z;
}

// Re-encode the already rounded E4M3 inputs for cuBLASLt. A smaller
// power-of-two scale can be used losslessly when a group has headroom.
// The scale plane follows the data in 128-row by 4-block tiles.
inline size_t packedBytes(int rows, int cols) {
    return size_t(rows) * cols + size_t((rows + 127) / 128) * 128 * (cols / 32);
}

__global__ void PackDense(const BF *input, unsigned char *out, int rows, int cols) {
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

#if FASTNANO_SM7X == 75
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
#endif

__device__ inline float vocabValue(unsigned code) {
    unsigned magnitude = (code & 0x7ff) + (PackedRows::MinExponent << 7);
    return __uint_as_float(((code & 0x800) << 20) | (magnitude << 16));
}

__device__ inline void unpackBlock(PackedRows head, PackedRows::Row meta, int b, int lane, float *weight) {
    const unsigned *src = head.data + meta.start(b);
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
}

#if FASTNANO_SM7X == 75
__global__ void ExpandRows(PackedRows packed, int first, BF *dst) {
    int b = threadIdx.x / 32, lane = threadIdx.x & 31;
    float v[8];
    unpackBlock(packed, packed.rows[first + blockIdx.x], b, lane, v);
    Vec8 a;
#pragma unroll
    for (int i = 0; i < 8; ++i) a.a[i] = BF(v[i]);
    reinterpret_cast<Vec8 *>(dst + blockIdx.x * Hidden)[threadIdx.x] = a;
}
#endif

template<int N, class T>
__device__ inline void packedDot(const BF *input, PackedRows head, int row, T *out, int stride) {
    int lane = threadIdx.x & 31;
    auto meta = head.rows[row];
    float sum[N] = {};
    // Larger verification blocks already have enough independent sums.
    #pragma unroll (N >= 8 ? 1 : 4)
    for (int b = 0; b < PackedRows::Blocks; ++b) {
        float weight[8];
        unpackBlock(head, meta, b, lane, weight);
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
        if (!lane) out[j * stride] = T(result);
    }
}

__device__ inline BF convolve4(const BF *f, float a, float b, float c, float d) {
    float y = a * float(f[0]) + b * float(f[1]) + c * float(f[2]) + d * float(f[3]);
    return BF(y * sigmoid(y));
}

template<bool IsGDP>
__global__ void Project(Work w, Layer l, int first = 0) {
    constexpr int rows = IsGDP ? GDP : Sparse;
    int row = first + rowId();
    if (row >= rows) {
        row -= rows;
        if (!l.gateDown || row >= Experts + Latent) return;
        float x = dot<Hidden>(l.gateDown + row * Hidden, w.shortcut);
        if (!(threadIdx.x & 31)) {
            if (row < Experts) w.router[row] = x;
            else w.latent[row - Experts] = BF(x);
        }
        return;
    }
    const BF *input = w.input;
    if (!IsGDP && row >= QKV) {
        input = row < QKV + 4 * Index ? w.indexQ : w.shortcut + Hidden;
    }
    float value = 0.f;
#if FASTNANO_SM7X == 75
    if (IsGDP && l.packedProject.data) packedDot<1>(input, l.packedProject, row, &value, 1);
    else
#endif
        value = dot<Hidden>(l.project + row * Hidden, input);
    float x = rounded(value);
    if (!(threadIdx.x & 31)) {
        if (IsGDP && row < Conv) {
            BF *h = l.history + row * 3;
            w.projected[row] = convolve4(l.filter + row * 4, h[0], h[1], h[2], x);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = BF(x);
        } else w.projected[row] = BF(x);
    }
}

__device__ inline void finishHead(BF *mix, const BF *norm, float a, float b, int lane) {
    float inv = rsqrtf(warpSum(a * a + b * b) / V + Eps);
    mix[lane] = BF(a * inv * float(norm[lane]));
    mix[lane + 32] = BF(b * inv * float(norm[lane + 32]));
}

// Every V row uses the same normalized keys, query and decay. Prepare them
// once per head. The expert workspace can be reused for serial execution.
struct alignas(16) GdpInputs {
    float4 vectors[Steps + 1][K / 4];
    BF values[Steps][V];
    float4 factors;
};
static_assert(Heads * sizeof(GdpInputs) <= Selected * ExpertDim * sizeof(BF));

// Convolution uses the unmodified projections. Compute independent rows in
// parallel, then advance each channel's three-sample history once per chunk.
__device__ inline BF convolved(const BF *p, const Layer &l, int token, int i) {
    const BF *h = l.history + i * 3;
    float a = float(token < 3 ? h[token] : p[i - 3 * GDP]);
    float b = float(token < 2 ? h[token + 1] : p[i - 2 * GDP]);
    float c = float(token < 1 ? h[token + 2] : p[i - GDP]);
    return convolve4(l.filter + i * 4, a, b, c, p[i]);
}

__device__ inline float4 gdpVector(const BF *p, int h, int j, int lane, const Layer *l = nullptr, int token = 0) {
    bool read = j == Steps;
    int base = (read ? h * K : Q + (h * Steps + j) * K) + lane * 4;
    float key[4], ss = 0;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
        key[z] = float(l ? convolved(p, *l, token, base + z) : p[base + z]);
        ss += key[z] * key[z];
    }
    float inv = rsqrtf(warpSum(ss) + 1.e-6f) * (read ? 0.0883883476483f : 1.f);
    return make_float4(key[0] * inv, key[1] * inv, key[2] * inv, key[3] * inv);
}

__device__ inline float gdpDecay(const BF *p, Layer l, int h) {
    float x = float(p[Gated + h]) + float(l.bias[h]);
    return expf(-expf(float(l.aLog[h])) * (x > 20.f ? x : log1pf(expf(x))));
}

__global__ void AdvanceHistory(Work w, Layer l, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Conv) return;
    BF *h = l.history + i * 3;
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        h[j] = n + j < 3 ? h[n + j] : w.projected[(n + j - 3) * GDP + i];
}

__global__ void PrepareGDP(Work w, Layer l) {
    int h = blockIdx.x, token = blockIdx.y;
    int j = threadIdx.x / 32, lane = threadIdx.x % 32;
    const BF *p = w.projected + token * GDP;
    auto &out = reinterpret_cast<GdpInputs *>(w.expertUp)[h * gridDim.y + token];
    out.vectors[j][lane] = gdpVector(p, h, j, lane, &l, token);
    if (j < Steps) {
        #pragma unroll
        for (int z = lane; z < V; z += 32)
            out.values[j][z] = convolved(p, l, token, Q + Keys + (h * Steps + j) * V + z);
    }
    if (!lane) {
        if (j == Steps) out.factors.w = gdpDecay(p, l, h);
        else {
            float beta = sigmoid(float(p[Gated + Heads + h * Steps + j]));
            if (j == 0) out.factors.x = beta;
            if (j == 1) out.factors.y = beta;
            if (j == 2) out.factors.z = beta;
        }
    }
}

// A z slice owns one lane. Rollback slots use the configured depth
// regardless of the current verification width.
struct DecodeState {
    float *state[4];
    BF *history[4];
    int pitch;
};

constexpr int RowsPerBlock = 4;
template<bool Verify>
__global__ void DeltaProduct(Work batch, Layer l, int count, const __grid_constant__ DecodeState lanes = {}, float *saved = nullptr) {
    int seq = blockIdx.z, first = seq * count;
    int h = blockIdx.x;
    if (h == Heads) {
        route(batch.row(first), l.routerBias);
        return;
    }
    __shared__ float local[V];
    constexpr int Rows = Verify ? 1 : 4;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int firstRow = (Verify ? blockIdx.y * RowsPerBlock : 0) + warp;
    float state[Rows][4];
    float *stateBase = lanes.state[seq] ? lanes.state[seq] : l.state;
    float *base = stateBase + h * V * K + firstRow * K + lane * 4;
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float4 a = *reinterpret_cast<float4 *>(base + i * 16 * K);
        state[i][0] = a.x;
        state[i][1] = a.y;
        state[i][2] = a.z;
        state[i][3] = a.w;
    }
    for (int token = 0; token < count; ++token) {
        const BF *p = batch.projected + (first + token) * GDP;
        float *gated = Verify ? batch.parts + ((first + token) * Heads + h) * V : local;
        float decay = gdpDecay(p, l, h);
        #pragma unroll
        for (auto &v : state) {
            #pragma unroll
            for (float &u : v) u *= decay;
        }
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            bool read = j == Steps;
            float4 v = gdpVector(p, h, j, lane);
            float key[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                int r = firstRow + i * 16;
                float dot = 0;
                #pragma unroll
                for (int z = 0; z < 4; ++z) dot += state[i][z] * key[z];
                dot = warpSum(dot);
                if (read) {
                    float gate = float(p[Conv + h * V + r]);
                    if (!lane) gated[r] = rounded(dot) * gate * sigmoid(gate);
                } else {
                    float beta = sigmoid(float(p[Gated + Heads + h * Steps + j]));
                    float delta = (float(p[Q + Keys + (h * Steps + j) * V + r]) - dot) * beta;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) state[i][z] += key[z] * delta;
                }
            }
        }
        if constexpr (Verify) {
            // The final state is committed in place on full acceptance.
            if (token + 1 < count) {
                auto offset = ((seq * lanes.pitch + token) * Heads + h) * V * K + firstRow * K + lane * 4;
                *reinterpret_cast<float4 *>(saved + offset) =
                    make_float4(state[0][0], state[0][1], state[0][2], state[0][3]);
            }
        } else {
            __syncthreads();
            if (!warp) finishHead(batch.mix + (first + token) * Queries + h * V, l.oNorm + h * V, gated[lane], gated[lane + 32], lane);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        *reinterpret_cast<float4 *>(base + i * 16 * K) =
            make_float4(state[i][0], state[i][1], state[i][2], state[i][3]);
    }
}

// Each eight-lane group updates one value row. Fold the two high
// butterfly stages locally, retaining the FP32 reduction order of Decode.
// Prefetch two tokens for small batches. With four sequences, saving
// one row of registers per thread lets more warps run concurrently.
constexpr int GdpLanes = 8, GdpGroups = 32 / GdpLanes;
static_assert(Steps == 3 && K == 128 && RowsPerBlock * GdpLanes == 32);
struct GdpRow {
    float4 vectors[Steps + 1][GdpGroups], factors;
    float values[Steps];

    __device__ void load(const GdpInputs &src, int lane, int r) {
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            #pragma unroll
            for (int i = 0; i < GdpGroups; ++i) vectors[j][i] = src.vectors[j][lane + i * GdpLanes];
            if (j < Steps) values[j] = float(src.values[j][r]);
        }
        factors = src.factors;
    }
};

// Each z slice scans a separate sequence. GdpInputs are head-major
// within a sequence, while outputs stay token-major across the batch.
struct GdpBatch {
    struct Span { float *state; int first, count; } spans[4];
};

template<int Ahead = 2>
__global__ void RecurrentGDP(const __grid_constant__ Work w, const __grid_constant__ Layer l, int count,
                             const __grid_constant__ GdpBatch batch = {}) {
    // Keep the large argument structs in parameter memory. Mutating the
    // per-lane pointers in those structs forces a local copy per thread.
    auto *stateBase = l.state;
    auto *output = w.parts;
    auto *inputs = reinterpret_cast<const GdpInputs *>(w.expertUp);
    if (gridDim.z > 1) {
        auto span = batch.spans[blockIdx.z];
        stateBase = span.state;
        inputs += span.first * Heads;
        output += span.first * Heads * V;
        count = span.count;
    }
    int h = blockIdx.x, r = blockIdx.y * RowsPerBlock + threadIdx.x / GdpLanes;
    int lane = threadIdx.x % GdpLanes;
    float4 *base = reinterpret_cast<float4 *>(stateBase + (h * V + r) * K) + lane;
    float4 state[GdpGroups];
    #pragma unroll
    for (int i = 0; i < GdpGroups; ++i) state[i] = base[i * GdpLanes];
    const auto *seq = inputs + h * count;
    GdpRow next[Ahead];
    next[0].load(seq[0], lane, r);
    if constexpr (Ahead == 2) next[1].load(seq[min(1, count - 1)], lane, r);
    #pragma unroll 2
    for (int token = 0; token < count; ++token) {
        GdpRow cur = next[0];
        if constexpr (Ahead == 2) next[0] = next[1];
        next[Ahead - 1].load(seq[min(token + Ahead, count - 1)], lane, r);
        #pragma unroll
        for (auto &v : state) {
            v.x *= cur.factors.w;
            v.y *= cur.factors.w;
            v.z *= cur.factors.w;
            v.w *= cur.factors.w;
        }
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            float part[GdpGroups];
            #pragma unroll
            for (int i = 0; i < GdpGroups; ++i) {
                float4 key = cur.vectors[j][i];
                float x = __fmul_rn(state[i].x, key.x);
                x = __fmaf_rn(state[i].y, key.y, x);
                x = __fmaf_rn(state[i].z, key.z, x);
                part[i] = __fmaf_rn(state[i].w, key.w, x);
            }
            float dot = (part[0] + part[2]) + (part[1] + part[3]);
            #pragma unroll
            for (int d = GdpLanes / 2; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
            if (j == Steps) {
                if (!lane) output[(token * Heads + h) * V + r] = rounded(dot);
            } else {
                float beta = j == 0 ? cur.factors.x : j == 1 ? cur.factors.y : cur.factors.z;
                float delta = (cur.values[j] - dot) * beta;
                #pragma unroll
                for (int i = 0; i < GdpGroups; ++i) {
                    float4 key = cur.vectors[j][i];
                    state[i].x += key.x * delta;
                    state[i].y += key.y * delta;
                    state[i].z += key.z * delta;
                    state[i].w += key.w * delta;
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < GdpGroups; ++i) base[i * GdpLanes] = state[i];
}

// Move the gate off the recurrent dependency chain. The MTP verifier
// already applied it while saving intermediate states for rollback.
template<bool ApplyGate = false>
__global__ void NormalizeHeads(Work w, const BF *norm) {
    int h = rowId(), token = blockIdx.y, lane = threadIdx.x & 31;
    float x[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int t = h * V + i * 32 + lane;
        x[i] = w.parts[token * Heads * V + t];
        if constexpr (ApplyGate) {
            float gate = float(w.projected[token * GDP + Conv + t]);
            x[i] = __fmul_rn(x[i], gate) * sigmoid(gate);
        }
    }
    finishHead(w.mix + token * Queries + h * V, norm + h * V, x[0], x[1], lane);
}

} // namespace fastnano
