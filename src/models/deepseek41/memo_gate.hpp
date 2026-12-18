#pragma once

#include <cstdint>

namespace basalt::models::deepseek41 {

inline constexpr uint64_t kPromptMemoBytes = 4ull << 30;
inline constexpr uint64_t kPromptMemoFloor = 4ull << 30;

struct PromptMemoGate {
    bool direct;
    int cards, slots, first_layer, active_layers, total_layers, rows, home_rows;
    uint64_t available_bytes;

    constexpr const char* rejection() const {
        if (!direct) return "direct-reader-unavailable";
        if (cards != 1 || slots != 1) return "requires-one-gpu-and-one-slot";
        if (first_layer != 0 || active_layers <= 0 || active_layers > total_layers) return "invalid-active-prefix";
        if (home_rows <= 0 || rows < home_rows) return "below-home-chunk";
        if (available_bytes < kPromptMemoBytes + kPromptMemoFloor) return "insufficient-available-ram";
        return nullptr;
    }
};

}  // namespace basalt::models::deepseek41
