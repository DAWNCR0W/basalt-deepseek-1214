// src/core/expert_tier_internal.hpp - the copy counts the routed-expert tiers' files share.
#pragma once

#include "ds_route_trace.hpp"
#include "basalt/core/expert_forecast.hpp"
#include "basalt/core/expert_exchange.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <numeric>
namespace basalt::core { namespace {

// A GPU copy need not also occupy a DRAM slot when a complete backing file is present.
// Only admit this policy for the single-card, uniform-within-layer, disk-backed cache.
// Never take a RAM source used by the active lookup or by an outstanding copy.
inline int ds_exclusive() {
    static const int mode = [] {
        const char* v = std::getenv("BASALT_DEEPSEEK_CACHE_EXCLUSIVE");
        return !v ? 0 : std::strcmp(v, "1") == 0 ? 1 : std::strcmp(v, "2") == 0 ? 2 : 0;
    }();
    return mode;
}

// In file mode the host addresses of outstanding SSD reads are not ready.
// Fetch only the resident subset, overlapping the other transfers with disk.
inline int ds_ram_fetch() {
    static const int mode = [] {
        const char* v = std::getenv("BASALT_DEEPSEEK_RAM_FETCH");
        return !v ? 0 : std::strcmp(v, "1") == 0 ? 1 : std::strcmp(v, "2") == 0 ? 2 :
                         std::strcmp(v, "3") == 0 ? 3 :
                         (v[0]>='4' && v[0]<='9' && !v[1] ? v[0]-'0' : 0);
    }();
    return mode;
}
} }
#include <cstddef>

namespace basalt::core {

constexpr size_t kMaxPending = 128;              // copies claimed a window
constexpr size_t kEvents = 2 * kMaxPending;      // a window's and the last one's copies

}  // namespace basalt::core
