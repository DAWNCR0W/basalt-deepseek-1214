#pragma once

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::deepseek41::image_file {

inline constexpr uint64_t kProjectorBytes = 972208288;

// Embedded sections are aligned after the model header. Only the companion starts at byte zero.
inline bool external(const core::FileRange& range) {
    return !range.empty() && range.offset == 0 && range.bytes == kProjectorBytes;
}

// The caller controls the model path. No path is taken from model metadata.
inline bool bind(const std::string& path, bool enabled, bool compatible, core::FileRange& range, std::string& err) {
    if (!enabled || !range.empty()) return true;
    if (!compatible) {
        err = "this pack has no embedded vision projector";
        return false;
    }
    core::FileRange file(path + ".mmproj.gguf");
    if (file.size() != kProjectorBytes) {
        err = "missing or wrong-sized BF16 vision companion " + file.path;
        return false;
    }
    file.bytes = kProjectorBytes;
    range = std::move(file);
    return true;
}

// The encoder runs between windows. It lends the expert copies and frees its workspace before
// prompt prefill. Keep the context, margin and module budgets separate from this overlap.
// The cap includes the BF16 weights and the largest supported patch grid and attention matrix.
inline constexpr uint64_t kEncodeBudget = 2ull << 30;
constexpr uint64_t extra_bytes(uint64_t prompt_room, uint64_t context_bytes) {
    const uint64_t scratch = prompt_room > context_bytes ? prompt_room - context_bytes : 0;
    return kEncodeBudget - std::min(scratch, kEncodeBudget);
}

}  // namespace basalt::models::deepseek41::image_file
