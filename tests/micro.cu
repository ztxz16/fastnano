// Exercise production dispatch without loading a checkpoint. Synthetic inputs
// have known outputs. Use the full tests for tails, odd strides and accuracy.
#include "attention.h"
#include "jobs.cuh"
#include "storage.cuh"
#ifdef FASTNANO_SM7X
#include "matrix.h"
#endif
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastnano;

template<class T>
static T *upload(Storage &gpu, const T *src, size_t count) {
    T *dst = gpu.make<T>(count);
    check(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}

static BF *fill(Storage &gpu, size_t count, float value) {
    return upload(gpu, std::vector<BF>(count, BF(value)).data(), count);
}

template<class F, class Expected>
static void measure(cudaStream_t s, const char *name, F run, BF *output, int count, Expected expected) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    // Match the sealed engine's graph dispatch. Keep host allocations
    // and diagnostic output outside the timed region.
    run();
    check(cudaStreamSynchronize(s));
    constexpr int repeats = 20;
    seal();
    run();
    check(cudaMemsetAsync(output, 0, count * sizeof(BF), s));
    check(cudaEventRecord(start, s));
    for (int i = 0; i < repeats; ++i) run();
    check(cudaGetLastError());
    check(cudaEventRecord(end, s));
    check(cudaEventSynchronize(end));
    unseal();
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
    std::vector<BF> result(count);
    check(cudaMemcpy(result.data(), output, count * sizeof(BF), cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
        if (float(result[i]) != expected(i))
            throw std::runtime_error(std::string(name) + " output mismatch at " + std::to_string(i));
    std::printf("%-24s %8.2f us\n", name, 1000.f * ms / repeats);
}

static void attention(cudaStream_t s) {
    constexpr int pos = 4096, n = ProjectionRows, capacity = pos + n;
    Storage gpu;
    Work w{};
    w.position = upload(gpu, &pos, 1);
    w.capacity = capacity;
    w.projected = fill(gpu, n * GDP, 0.125f);
    w.mix = gpu.make<BF>(n * Queries);
    w.indices = gpu.make<int>(n * Top);
    w.scores = gpu.make<unsigned>(n * capacity);
    w.parts = gpu.make<float>(n * AttnHeads * Splits * (Head + 2));
    w.expertUp = gpu.make<BF>(n * Selected * ExpertDim);
    Layer l{};
    l.hot = capacity;
    l.kvStride = 2 * Head;
    l.kv = fill(gpu, capacity * l.kvStride, 0.125f) + (capacity - 1) * l.kvStride;
    // Only odd positions win. All selected values are exactly 1/8.
    std::vector<BF> index(capacity * Index, BF(0.f));
    for (int i = 1; i < pos; i += 2) index[i * Index] = BF(1.f);
    l.index = upload(gpu, index.data(), index.size());
    l.indexKNorm = fill(gpu, Index, 1.f);
    l.indexKBias = fill(gpu, Index, 0.f);
    auto test = [&](const char *name, int rows, bool prefill) {
        measure(s, name, [&] { sparseAttention(w, l, rows, pos + rows, s, prefill); },
                w.mix, rows * Queries, [](int) { return 0.125f; });
        std::vector<int> ids(rows * Top);
        check(cudaMemcpy(ids.data(), w.indices, ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows * Top; ++i)
            require(ids[i] == 2 * (i % Top) + 1, "attention selected the wrong position");
    };
    test("attention 4 x 4K", 4, false);
    test("attention 64 x 4K", n, true);
}

static void experts(cudaStream_t s) {
    constexpr int n = 64, routes = n * Selected;
    Storage gpu;
    Work w{};
    std::vector<Job> jobs;
    int order[routes];
    for (int e = 0; e < Selected; ++e) {
        for (int i = 0; i < n; ++i) order[e * n + i] = i * Selected + e;
        for (int i = 0; i < n; i += TensorGroup)
            jobs.push_back({e, std::min(n - i, TensorGroup), e * n + i});
    }
    int count = int(jobs.size());
    w.jobs = upload(gpu, jobs.data(), count);
    w.numJobs = upload(gpu, &count, 1);
    w.order = upload(gpu, order, routes);
    w.latent = fill(gpu, n * Latent, 0.125f);
    w.expertUp = gpu.make<BF>(routes * ExpertDim);
    w.expertDown = gpu.make<BF>(routes * Latent);
    w.sharedUp = gpu.make<BF>(n * DenseDim);
    Layer l{};
    l.records = gpu.make<Expert>(Selected);
    l.expertStride = 1;
    for (int i = 0; i < Selected; ++i) {
        auto &r = l.expert(i);
        // E2M1 1.0, E8M0 2^-7. The first projection produces 0.75,
        // the activation rounds to 0.5625. Alternate W2 scales to test routing.
        check(cudaMemsetAsync(r.w1, 0x22, sizeof(r.w1), s));
        check(cudaMemsetAsync(r.w2, 0x22, sizeof(r.w2), s));
        check(cudaMemsetAsync(r.s1, 120, sizeof(r.s1), s));
        check(cudaMemsetAsync(r.s2, 120 + (i & 1), sizeof(r.s2), s));
    }
    measure(s, "MoE 64 x top-10", [&] { tensorExperts<true>(w, l, n, count, s); },
            w.expertDown, routes * Latent, [](int i) { return (i / Latent % Selected) & 1 ? 36.f : 18.f; });
}

#ifdef FASTNANO_SM7X
static void matrix(cudaStream_t s) {
    constexpr int n = 128;
    Storage gpu;
    MatrixEngine engine;
    engine.init(gpu, s);
    auto weight = fill(gpu, Hidden * Hidden, 0.0625f);
    std::vector<BF> rows(n * Hidden);
    for (int i = 0; i < n; ++i) std::fill_n(rows.data() + i * Hidden, Hidden, BF((i + 1) / 1024.f));
    auto input = upload(gpu, rows.data(), rows.size());
    auto out = gpu.make<BF>(n * Hidden);
    engine.prepare(n, Hidden, Hidden);
    measure(s, "projection 128 x 3072", [&] {
        engine.multiply(n, Hidden, Hidden, weight, input, out, Hidden, Hidden);
    }, out, n * Hidden, [](int i) { return float(BF((i / Hidden + 1) * (Hidden / 16384.f))); });
}
#endif

int main() try {
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    attention(s);
    experts(s);
#ifdef FASTNANO_SM7X
    matrix(s);
#endif
    check(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception &e) {
    unseal();
    std::fprintf(stderr, "micro: %s\n", e.what());
    return 1;
}
