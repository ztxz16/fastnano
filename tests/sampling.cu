// Test the fastnano adapter, including request-major q storage and truncation,
// without needing a checkpoint. The target and proposal deliberately disagree.
#include "mtp_sampling.cuh"
#include <cmath>
#include <cstdio>

using namespace fastnano;

static void checkTopAndResidual() {
    Storage gpu;
    Sampler sampler;
    sampler.init(gpu, 3, 4, 17);
    constexpr int rows = 16;
    auto *logits = gpu.make<float>(rows * Vocab);
    std::vector<float> x(rows * Vocab), reference(12 * Vocab);
    for (int r = 0; r < rows; ++r) for (int i = 0; i < Vocab; ++i)
        x[r * Vocab + i] = r % 4 ? float((i * 1237 + r) % 8003) / 128.f : (i % 2 ? -0.f : 0.f);
    check(cudaMemcpy(logits, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    Sampling cfg[] = {{1,20,.95f},{.8f,32,1},{0,0,1},{1,33,1}};
    // A single lane with K > 32 selects the full stable sort for the batch.
    sampler.target(logits, cfg, 4, 4, false, nullptr);
    check(cudaMemcpy(reference.data(), sampler.p, reference.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cfg[3].topK = 1;
    sampler.target(logits, cfg, 4, 4, false, nullptr);
    check(cudaMemcpy(x.data(), sampler.p, reference.size() * sizeof(float), cudaMemcpyDeviceToHost));
    require(std::equal(reference.begin(), reference.end(), x.begin()), "tiled top-k differs from stable sort");

    // The draft only knows the final token. The target assigns all mass
    // to an omitted token. Exact rejection has to restore it at its real ID.
    std::fill_n(x.data(), 2 * Vocab, -INFINITY);
    x[Vocab - 1] = 1.f;
    check(cudaMemcpy(logits, x.data(), Vocab * sizeof(float), cudaMemcpyHostToDevice));
    sampler.propose(logits, sampler.ids, nullptr, cfg, 0, 3, 1, nullptr);
    int proposal;
    check(cudaMemcpy(&proposal, sampler.ids, sizeof(int), cudaMemcpyDeviceToHost));
    require(proposal == Vocab - 1, "masked draft distribution");
    x[Vocab - 1] = -INFINITY;
    x[Vocab / 2] = x[Vocab + 1] = 1.f;
    check(cudaMemcpy(logits, x.data(), 2 * Vocab * sizeof(float), cudaMemcpyHostToDevice));
    int out[2], accepted;
    sampler.verify(logits, out, &accepted, cfg, 1, 1, 3, nullptr);
    require(accepted == 0 && out[0] == Vocab / 2, "target support lost outside draft shortlist");
}

static void verifyLaw() {
    constexpr int batch = 4, width = 2, depth = 3, rows = width + 1;
    constexpr int reps = 2048;
    const Sampling params[batch] = {{1.f, 0, 1.f}, {1.f, 2, .59f}, {.5f, 3, 1.f}, {0.f, 0, 1.f}};
    Storage gpu;
    Sampler sampler;
    sampler.init(gpu, depth, batch, 25072026);
    std::vector<float> q(batch * Vocab, -1000.f), p(batch * rows * Vocab, -1000.f);
    for (int b = 0; b < batch; ++b) {
        int first = b * 17;
        float t = params[b].temperature > 0 ? params[b].temperature : 1.f;
        auto put = [&](float *row, float a, float b, float c) {
            row[first] = t * std::log(a);
            row[first+1] = t * std::log(b);
            row[first+2] = t * std::log(c);
        };
        put(q.data() + b * Vocab, .60f, .30f, .10f);
        auto target = p.data() + b * rows * Vocab;
        // In lane 1 the nucleus keeps only token zero after top-k filtering.
        if (b == 1) put(target, .50f, .30f, .20f);
        else put(target, .15f, .45f, .40f);
        // The second proposal is always rejected on token 0 or 1.
        target[Vocab + first + 2] = 0.f;
        target[2 * Vocab + first + 3] = 0.f;
    }
    auto *draft = gpu.make<float>(q.size());
    auto *target = gpu.make<float>(p.size());
    check(cudaMemcpy(draft, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(target, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int hist[batch][3]{}, kept[batch]{}, bonus[batch]{}, corrections[batch]{};
    int *tokens = gpu.make<int>(batch);
    for (int i = -1; i < reps; ++i) {
        for (int step = 0; step < width; ++step) {
            sampler.propose(draft, tokens, nullptr, params, step, depth, batch, s);
            check(cudaMemcpy2DAsync(sampler.ids + step, depth * sizeof(int), tokens, sizeof(int),
                                    sizeof(int), batch, cudaMemcpyDeviceToDevice, s));
        }
        int out[batch * rows], accepted[batch];
        sampler.verify(target, out, accepted, params, batch, width, depth, s);
        if(i<0) { seal(); continue; }
        for (int b = 0; b < batch; ++b) {
            int first = b * 17, token = out[b * rows] - first;
            require(token >= 0 && token < 3, "cross-lane sample or out-of-support token");
            ++hist[b][token];
            if (accepted[b] == 0) {
                if (b == 0 || b == 2) {
                    require(token != 0, "rejected token sampled from p instead of the residual");
                    corrections[b] += token == 1;
                }
                continue;
            }
            ++kept[b];
            require(out[b * rows + 1] == first + 2, "incorrect second target");
            if (accepted[b] == width) {
                ++bonus[b];
                require(out[b * rows + width] == first + 3, "incorrect bonus");
            }
        }
    }
    unseal();
    check(cudaStreamDestroy(s));
    for (int b = 0; b < batch; ++b) {
        std::printf("lane %d samples %d %d %d accepted %d bonus %d\n",
                    b, hist[b][0], hist[b][1], hist[b][2], kept[b], bonus[b]);
        require(bonus[b] > 0 && bonus[b] < kept[b], "missing rejection or bonus");
        if (b == 1 || b == 3) {
            require(hist[b][b == 1 ? 0 : 1] == reps, "incorrect top-k/top-p or greedy mask");
        } else {
            require(std::abs(kept[b] / double(reps) - .55) < .06, "incorrect acceptance probability");
            require(std::abs(corrections[b] / double(reps - kept[b]) - 1./3) < .08, "incorrect residual");
            for (int k = 0; k < 3; ++k) {
                const double expected[] = {.15, .45, .40};
                require(std::abs(hist[b][k] / double(reps) - expected[k]) < .055, "biased target sample");
            }
        }
    }
}

int main() {
    int count = 0;
    try {
        auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
        check(status);
        if (!count) return 77;
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        if (prop.major < 7) return 77;
        checkTopAndResidual();
        verifyLaw();
        std::puts("PASS fastnano GPU rejection sampling");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
