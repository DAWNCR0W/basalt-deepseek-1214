// src/models/deepseek41/tc7_peer.hpp - placement constraints for variable-width expert packs.
#pragma once

#include "basalt/program/gpu_select.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

inline bool tc7_peer_supported(bool compatible, program::GpuMode mode, size_t cards, int sessions, bool vision) {
    return compatible && mode == program::GpuMode::Peer && cards == 2 && sessions == 1 && !vision;
}

// The tier lookup has already remapped each distinct expert to its physical slot.
// Expand those ids in router order, including repeated rows and dropped routes.
inline void peer_row_ids(const int32_t* physical, const int* index, int rows, int32_t* ids) {
    for (int r = 0; r < rows; ++r) ids[r] = physical[index[r]];
}

}  // namespace basalt::models::deepseek41
