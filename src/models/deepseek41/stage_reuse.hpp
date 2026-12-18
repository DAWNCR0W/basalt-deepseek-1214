#pragma once

#include "models/deepseek41/prefill_plan.hpp"

#include <limits>

namespace basalt::models::deepseek41::prefillp {

constexpr int kOrdinaryStageCount = 2;
static_assert(kOrdinaryStageCount < kAheadSlots);

enum class StagePath { Idle, Ordinary, Ahead };

class StagePathState {
public:
    template <typename Fence>
    bool enter(StagePath next, Fence fence) {
        if (error_) return false;
        if (path_ == next) return true;
        if (path_ != StagePath::Idle) {
            fail(fence());
            if (error_) return false;
        }
        path_ = next;
        return true;
    }

    void fail(int error) {
        if (!error_) error_ = error;
    }
    int error() const { return error_; }

private:
    StagePath path_ = StagePath::Idle;
    int error_ = 0;
};

inline bool reuse_ahead_stages(int cards, int slots, const Dims& d) {
    static const bool enabled = [] {
        const char* value = std::getenv("BASALT_DEEPSEEK_PP_REUSE_STAGES");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled && cards == 1 && slots == 1 && d.stq_dq_bytes == 0;
}

constexpr int borrowed_ahead_stages(bool reuse) {
    return reuse ? kOrdinaryStageCount : 0;
}

inline uint64_t stage_reuse_bytes(const Dims& d) {
    return kOrdinaryStageCount * d.expert_blob_bytes * kStageExperts;
}

// Only the live prompt workspace gets this credit. Startup expert homes still use the original reserve.
inline uint64_t live_ahead_bytes(const Dims& d, int chunk, int tokens, bool reuse) {
    const uint64_t stock = chunk_bytes(d, chunk, tokens) - workspace_bytes(d, chunk);
    return reuse && stock ? stock - stage_reuse_bytes(d) : stock;
}

inline Fit plan_chunk_with_stage_reuse(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens,
                                      int cap, bool reuse) {
    if (reuse && d.stq_dq_bytes == 0 && (int64_t) tokens * d.n_used >= ahead_pairs()) {
        // The existing planner can inspect the same budget with the borrowed stage bytes credited back.
        // Any resulting candidate without a read-ahead ring must still fit the uncredited budget.
        const uint64_t cap_bytes = std::numeric_limits<uint64_t>::max();
        const uint64_t credit = std::min(stage_reuse_bytes(d), cap_bytes - free_bytes);
        const Fit fit = plan_chunk(d, free_bytes + credit, margin, tokens, cap);
        if (fit.chunk > 0 && (int64_t) std::min(fit.chunk, tokens) * d.n_used >= ahead_pairs()) return fit;
    }
    return plan_chunk(d, free_bytes, margin, tokens, cap);
}

}  // namespace basalt::models::deepseek41::prefillp
