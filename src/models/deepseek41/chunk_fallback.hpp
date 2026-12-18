#pragma once

#include "models/deepseek41/stage_reuse.hpp"

namespace basalt::models::deepseek41::prefillp {

constexpr int kIntermediateChunk = 28672;
static_assert(kIntermediateChunk % kGridChunk == 0);

constexpr bool allow_intermediate_chunk(bool requested, int cards, int slots, int cap, int home) {
    return requested && cards == 1 && slots == 1 && cap == kExperimentalChunk && home == kExperimentalHomeChunk;
}

inline bool intermediate_chunk_enabled(int cards, int slots, int cap, int home) {
    static const bool enabled = [] {
        const char* value = std::getenv("BASALT_DEEPSEEK_PP_FALLBACK_28K");
        return value && std::strcmp(value, "1") == 0;
    }();
    return allow_intermediate_chunk(enabled, cards, slots, cap, home);
}

inline int next_live_chunk(int cap, bool intermediate) {
    if (intermediate && cap == kExperimentalChunk) return kIntermediateChunk;
    if (intermediate && cap == kIntermediateChunk) return kExperimentalHomeChunk;
    return next_chunk(cap);
}

inline Fit plan_live_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int cap, bool reuse,
                           bool intermediate) {
    if (intermediate && cap >= kIntermediateChunk) {
        for (int candidate = cap; candidate >= kIntermediateChunk; candidate = next_live_chunk(candidate, true)) {
            if (next_live_chunk(candidate, true) >= tokens) continue;
            const uint64_t need = workspace_bytes(d, candidate) + live_ahead_bytes(d, candidate, tokens, reuse);
            if (free_bytes >= margin && need <= free_bytes - margin) return {candidate, {}};
        }
        cap = kExperimentalHomeChunk;
    }
    return plan_chunk_with_stage_reuse(d, free_bytes, margin, tokens, cap, reuse);
}

}  // namespace basalt::models::deepseek41::prefillp
