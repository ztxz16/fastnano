#pragma once
#include <cstddef>
#include <cstdint>

namespace fastnano {
struct Config {
    const char *directory = nullptr;
    int device = 0, maxTokens = 8192, batch = 1;
    int slots = 512, residentTokens = 0, prefillTokens = 4096;
    size_t budget = 0, hostBytes = SIZE_MAX;
    bool prefix = false;
    int records = 0;
    size_t prefixBytes = 0;
    int pipeline = -1, mtp = 0, tensor = -1, backend = 0; // auto, P2P, NCCL
    int readers = 24;
    uint64_t seed = 0;
    int visionRows = 0;
};
struct Sampling {
    float temperature = 0;
    int topK = 0;
    float topP = 1;
};
struct Prompt {
    const int *ids;
    int count;
    Sampling sampling{};
    int lane = -1; // choose an idle lane, or supply a specific idle lane
    int token = -1, reused = 0;
};
struct Stats {
    uint64_t hits, misses, gpuBytes, hostBytes, slots, reused, baseSlots, elastic, backend; // 0 off, 1 P2P, 2 NCCL, 3 host
};
// Larger batches use ordinary decode or adaptive greedy verification.
inline constexpr int MaxUniformDraftBatch = 4;
inline constexpr int MaxDecodeBatch = 64;
struct DraftStats {
    uint64_t drafted, accepted, batches[MaxDecodeBatch][4]; // [batch-1][maximum draft width], 0 is ordinary decode
};
class Engine;
Engine *open(const Config &);
void close(Engine *);
void warm(Engine *);
void release(Engine *, int lane);
// Prefer a free lane with a matching device snapshot. Does not reserve the lane.
int idleLane(Engine *, const int *ids, int count);
Stats stats(Engine *);
DraftStats draftStats(Engine *);
// Host-side scheduler state. Does not synchronize the GPU or read device counters.
struct LaneStats { int64_t active, retained; };
LaneStats laneStats(Engine *);
// Negative token -(i+1) reads row i of the device image embeddings.
int step(Engine *, int lane, const int *ids = nullptr, int count = 1, bool fresh = false,
         const Sampling *sampling = nullptr, const void *images = nullptr, int imageRows = 0,
         float *logits = nullptr, unsigned short *trace = nullptr);
// Start a compatible prefix of 1-4 text requests. Returns the number started.
// Each completed entry receives its lane, first token and prefix hit length.
int prefill(Engine *, Prompt *prompts, int count);
// Allow Decode between groups of layers of one incoming prompt. On false,
// keep the prompt unchanged and resume it before starting any other Prefill.
// release(m, prompt.lane) cancels a suspended prompt.
bool prefillSlice(Engine *, Prompt &prompt);
// Maximum group for batch() and adaptive greedy speculate(). Prefill stays at four.
int decodeWidth(const Engine *);
// Lanes must be unique, ascending, active. Speculation returns the maximum
// draft width. Read counts[j] tokens at out + j * (width + 1) per request.
// batch() also supports sampling at decodeWidth(). Only sampled or
// fixed-width speculate() calls are limited to MaxUniformDraftBatch.
void batch(Engine *, int count, const int *lanes, int *out, const Sampling *sampling = nullptr);
int speculate(Engine *, int count, const int *lanes, int limit, float minP, int *out, int *counts,
              const Sampling *sampling = nullptr);
void seal();
void unseal();
bool sealed();
} // namespace fastnano
