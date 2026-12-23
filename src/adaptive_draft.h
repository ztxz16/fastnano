#pragma once
#include "fastnano.h"
#include "shape.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace fastnano {

// Adaptive greedy verification shares a small target pass across requests.
// Keep a prefix per lane. Additional rows get more expensive as the batch
// grows, so rank by the probability of reaching the end of that prefix.
class BatchDraft {
public:
    static constexpr int SmallLanes = 6;
    static constexpr int RegularLanes = 48;
    static constexpr int laneLimit(int workspace) {
        return workspace >= MaxVerifyRows ? MaxDecodeBatch : RegularLanes;
    }
    // Above four lanes only one extra row per request can be verified.
    static constexpr int pitch(int batch, int depth) { return batch > MaxUniformDraftBatch ? 1 : depth; }
    static constexpr int maxRows(int batch) {
        if (batch <= SmallLanes) return batch > MaxUniformDraftBatch ? 9 : 8;
        // Keep the largest verification grids on full 16-row tiles.
        // Allocate 17..31 proposals for 49..63 requests, 32 for 64.
        if (batch > RegularLanes) return batch == MaxDecodeBatch ? MaxVerifyRows : WideVerifyRows;
        if (batch > 24) return batch + 16;
        return batch + std::min({batch, batch <= 14 ? 8 : 12, 32 - batch});
    }
    static constexpr int rollbackRows(int lanes, int depth) {
        if (!depth) return 0;
        // Uniform verification uses depth slots per lane. Small selective
        // batches address slots by lane, wide batches by proposal rank.
        int rows = std::max(std::min(lanes, MaxUniformDraftBatch) * depth, std::min(lanes, SmallLanes));
        // Account for shrinking batches. 49 lanes need more slots than 63.
        for (int n = SmallLanes + 1; n <= lanes; ++n) rows = std::max(rows, maxRows(n) - n);
        return rows;
    }
    static constexpr int maxDepth(int batch) { return batch > MaxUniformDraftBatch ? 1 : 2; }
private:
    int lanes, remaining;
    float score[MaxDecodeBatch]{};
public:
    int lengths[MaxDecodeBatch]{};
    int width = 0;

    explicit BatchDraft(int batch) : lanes(batch), remaining(maxRows(batch) - batch) {}

    bool extend(int step, const float *peaks, const int *accepted = nullptr) {
        // A fixed row count on wide batches lets different winning lanes
        // reuse the same graph. Small batches can vary the prefix length.
        const float cutoff = lanes > SmallLanes ? 0.f : lanes > MaxUniformDraftBatch ? 0.60f :
                             (step ? 0.50f : 0.45f) + (lanes - 3) * 0.09f;
        // Prefer a lagging lane for similar peaks. Bound the bonus when
        // requests enter at different times, independently of prompt length.
        const int lead = accepted ? *std::max_element(accepted, accepted + lanes) : 0;
        for (int i = 0; i < lanes; ++i) {
            score[i] = step ? score[i] * peaks[i] : peaks[i];
            if (accepted) score[i] += std::min(lead - accepted[i], 16) / 64.f;
        }

        float best = 0;
        while (remaining > 0) {
            int lane = -1;
            for (int i = 0; i < lanes; ++i) {
                if (lengths[i] != step) continue;
                if (lane < 0 || score[i] > score[lane]) lane = i;
            }
            // Keep the strongest first proposal even if all peaks are low.
            if (lane < 0 || (width && score[lane] < cutoff)) break;
            best = std::max(best, score[lane]);
            ++lengths[lane];
            --remaining;
            width = step + 1;
        }
        // A second full draft pass pays off only for confident small batches.
        return step + 1 < maxDepth(lanes) && remaining > 0 && best >= 0.90f;
    }
};

// One owner per execution shape (model, draft algorithm and live batch size).
// The caller supplies wall times in milliseconds. No device or sampler state
// is owned here. A window counts proposals, excluding the mandatory target row.
class AdaptiveDraftWindow {
    static constexpr double fallbackSlope = 0.05;
    static constexpr double residualAgeDecay = 0.996;
    static constexpr int maxResidualAge = 512;
    static constexpr double continuationAgeDecay = 0.975;
    static constexpr int maxContinuationAge = 256;
    static constexpr int warmupSamples = 3;
    static constexpr int numBins = 6;

    // Keep all cold observations in absolute milliseconds. Different widths
    // can finish warming up in a different order from their first appearance.
    struct Warmup {
        int samples = 0;
        int highStreak = 0;
        bool Known() const { return samples >= warmupSamples; }
        void Record(double elapsed, double &fastest) {
            fastest = samples ? std::min(fastest, elapsed) : elapsed;
            ++samples;
        }
        bool Transient(bool high) {
            highStreak = high ? std::min(highStreak + 1, 4) : 0;
            return high && highStreak < 4;
        }
    };

    struct Cost : Warmup {
        double value = 0;
        void Update(double elapsed) {
            if (!(elapsed > 0) || !std::isfinite(elapsed)) return;
            if (!Known()) return Record(elapsed, value);
            if (Transient(elapsed > 2 * value)) return;
            value += 0.15 * (std::min(elapsed, 2 * value) - value);
        }
    };

    // Model verification cost as baseline + slope * (w - 1) + residual[w].
    // The shared baseline tracks context/attention regime shifts across all
    // widths; consecutive width transitions learn the local slope free of
    // context confounding; per-width residuals capture genuine non-monotonic
    // shape cliffs while decaying gently toward zero when unobserved so noisy
    // initial samples or regime shifts never permanently lock out a width.
    struct VerificationCost : Warmup {
        double residual = 0;
        double fastest = 0;
        int last = 0;
    };

    // The peak is a feature of q, not the probability of the sampled token.
    // Estimate P(accept | position, peak) only where the verifier reached that
    // position. In particular, an untested suffix is not a set of rejections.
    struct Estimate {
        double successes = 0, trials = 0;
        void Update(bool accepted) {
            successes = 0.95 * successes + double(accepted);
            trials = 0.95 * trials + 1;
        }
        double Predict(double prior) const {
            return (successes + 4 * prior) / (trials + 4);
        }
    };

    // Continuation probabilities are only observed on width >= 2 rounds. Decay
    // unobserved continuation cells gently toward the live pooled acceptance
    // rate of the same confidence bin so prose rejections cannot permanently
    // deadlock sequential MTP at width 1 once high-acceptance code resumes.
    struct ContinuationEstimate : Estimate {
        int last = 0;
        void UpdateAt(bool accepted, int now) {
            const int age = now - last;
            if (age > 0 && trials > 0) {
                const double factor = std::pow(continuationAgeDecay, std::min(age, maxContinuationAge));
                successes *= factor;
                trials *= factor;
            }
            last = now;
            Update(accepted);
        }
        double PredictAt(double prior, int now) const {
            const int age = now - last;
            if (age <= 0 || trials <= 0) return Predict(prior);
            const double factor = std::pow(continuationAgeDecay, std::min(age, maxContinuationAge));
            return (successes * factor + 4 * prior) / (trials * factor + 4);
        }
    };

    using ConfidenceBins = std::array<Estimate, numBins>;
    struct Position {
        // A collapsed sampling distribution is much more reliable than just a
        // large top-1 mass. Keep it separate when the task changes mid-stream.
        ConfidenceBins bins;
        static int Bin(double peak) {
            if (peak >= 0.999) return 5;
            if (peak >= 0.9) return 4;
            return int(peak * 4);
        }
    };

    // Pooled acceptance calibrates unseen suffix positions and stale
    // continuation cells without overriding higher conditional acceptance
    // learned at deep positions reached on long runs.
    ConfidenceBins pooled;
    std::array<ContinuationEstimate, numBins> continuation;
    VerificationCost verify[4]{};
    Position positions[3]{};
    int maxDepth = 0, live = 0;
    Cost firstDraft, nextDraft;
    double costBaseline = 0;
    double costSlope = 0;
    int prevWidth = 0;
    double prevElapsed = 0;
    int round = 0;
    double lastTime = 0, expected = 0, spent = 0;
    double survival[4]{};

    double EffectiveResidual(int width) const {
        const auto &v = verify[width];
        if (!v.Known()) return 0;
        const int age = round - v.last;
        if (age <= 0) return v.residual;
        return v.residual * std::pow(residualAgeDecay, std::min(age, maxResidualAge));
    }

    double VerifyCost(int width) const {
        if (!(costBaseline > 0)) return 1 + fallbackSlope * (width - 1);
        return std::max(1e-3, costBaseline + costSlope * (width - 1) + EffectiveResidual(width));
    }

    void UpdateSlope(int width, double elapsed) {
        if (prevWidth <= 0 || width == prevWidth) return;
        const double slope = std::clamp((elapsed - prevElapsed) / (width - prevWidth),
                                        0.0, 0.25 * costBaseline);
        costSlope += 0.05 * (slope - costSlope);
    }

    template<class Peak>
    bool Extend(int index, Peak peak, double &added, double &next) {
        added = 0;
        next = 0;
        for (int lane = 0; lane < int(live); ++lane) {
            const double p = peak(lane);
            if (!(p >= 0 && p <= 1)) return false;
            const int bin = Position::Bin(p);
            const double base = pooled[bin].Predict(p);
            survival[lane] *= positions[index].bins[bin].Predict(base);
            added += survival[lane];
            next += survival[lane] * continuation[bin].PredictAt(base, round);
        }
        return true;
    }

    bool ShouldContinue(int index, int limit, double tokens, double next, double added,
                        double bestStop, double baseSpent, double stepCost) const {
        if (index + 1 >= limit || added <= 0) return false;
        const double survivalRate = next / added;
        double projected = tokens;
        for (int w = index + 2; w <= limit; ++w) {
            projected += next;
            const double elapsed = VerifyCost(w) + baseSpent + (w - index - 1) * stepCost;
            if (projected > bestStop * elapsed) return true;
            next *= survivalRate;
        }
        return false;
    }

public:
    enum class Action { Discard, Finish, Continue };

    int Limit() const { return maxDepth; }
    void Reset(int limit) {
        limit = std::max(0, limit);
        if (limit == Limit()) return;
        *this = AdaptiveDraftWindow();
        maxDepth = limit;
    }

    void ObserveTime(int width, double elapsed) {
        if (width < 1 || width > Limit() || !(elapsed > 0) || !std::isfinite(elapsed)) return;
        ++round;
        auto &entry = verify[width];
        if (!entry.Known()) {
            entry.Record(elapsed, entry.fastest);
            if (!entry.Known()) return;
            if (!(costBaseline > 0)) {
                costBaseline = std::max(1e-3, entry.fastest / (1 + fallbackSlope * (width - 1)));
                costSlope = fallbackSlope * costBaseline;
            } else if (std::abs(entry.fastest - VerifyCost(width)) < 0.25 * costBaseline) {
                UpdateSlope(width, entry.fastest);
            }
            entry.last = round;
            entry.residual = entry.fastest - (costBaseline + costSlope * (width - 1));
            prevWidth = width;
            prevElapsed = entry.fastest;
            return;
        }
        const double predicted = VerifyCost(width);
        // Reject secondary graph captures (e.g. short->indexed QSA transition)
        // and transient stalls; adapt if a large latency shift persists.
        if (entry.Transient(elapsed > 1.5 * predicted)) {
            prevWidth = 0;
            return;
        }
        const double bounded = std::clamp(elapsed, 0.5 * predicted, 1.5 * predicted);
        UpdateSlope(width, bounded);
        entry.residual = EffectiveResidual(width);
        entry.last = round;
        const double error = bounded - VerifyCost(width);
        costBaseline = std::max(1e-3, costBaseline + 0.15 * error);
        entry.residual += 0.10 * error;
        prevWidth = width;
        prevElapsed = bounded;
    }

    void ObservePrefix(const std::array<float, 3> &peaks, int width, int accepted) {
        const int count = std::min({Limit(), width, accepted + 1, int(peaks.size())});
        for (int i = 0; i < count; ++i) {
            const double p = peaks[i];
            if (!(p >= 0 && p <= 1)) continue;
            const int bin = Position::Bin(p);
            const bool hit = i < accepted;
            pooled[bin].Update(hit);
            positions[i].bins[bin].Update(hit);
            if (i + 1 < count) continuation[bin].UpdateAt(i + 1 < accepted, round);
        }
    }

    void BeginSequence(int batch, double now) {
        live = batch;
        std::fill_n(survival, batch, 1.);
        expected = live;
        lastTime = now;
        spent = 0;
    }

    // Only q at this position and earlier is visible. Never undo an earlier
    // decision after seeing a later distribution conditioned on that draw.
    Action Step(int index, const float *peaks, double now, int limit) {
        if (index < 0 || index >= Limit() || !live) return Action::Discard;
        if (!peaks) return Action::Finish;
        auto &cost = index ? nextDraft : firstDraft;
        cost.Update(now - lastTime);
        lastTime = now;
        spent += cost.value;
        double added = 0, next = 0;
        if (!Extend(index, [&](int lane) { return peaks[lane]; }, added, next))
            return Action::Finish;
        const double current = VerifyCost(index + 1) + spent;
        // This proposal has already been computed. Only extra verification
        // time is still avoidable. Always keep a valid one-proposal prefix.
        const double keep = (expected + added) / current;
        const double drop = index ? expected / (VerifyCost(index) + spent) : 0;
        const Action stop = index && drop >= keep ? Action::Discard : Action::Finish;
        expected += added;
        // The first continuation may capture a graph. Pricing every future
        // step at that one cold sample can prevent a second observation forever.
        // Use the first step as a ceiling only until continuations warm up.
        const double step = nextDraft.Known() ? nextDraft.value :
            (nextDraft.value > 0 ? std::min(firstDraft.value, nextDraft.value) : firstDraft.value);
        if (ShouldContinue(index, limit, expected, next, added, std::max(keep, drop), spent, step))
            return Action::Continue;
        return stop;
    }
};

} // namespace fastnano
