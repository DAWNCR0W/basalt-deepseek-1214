// Shared wire-format primitives for 256-dimensional trellis-coded rows.
// All byte loads are bounded by the validated bit plan of the selected head.
#pragma once
#include <cstdint>

namespace basalt::kernels {
struct TCQHead {
    uint32_t rates[132];
    float levels[8][256];
    float mean[256];
    float inverse[256][256];
    uint32_t offset[132];   // computed at load time
};
struct TCQData {
    float book[4][2048][2];
    uint32_t window, count;
    TCQHead head[192];      // only the populated prefix is copied to VRAM
};

#ifdef __CUDACC__
#define BASALT_TCQ_INLINE __host__ __device__ __forceinline__
#else
#define BASALT_TCQ_INLINE inline
#endif
BASALT_TCQ_INLINE uint32_t tcq_bits(const uint8_t* row, uint32_t bit, uint32_t len) {
    const uint8_t* p = row + 2 + (bit >> 3);
    const uint32_t shift = bit & 7;
    uint32_t word = p[0];
    if (shift + len > 8) word |= uint32_t(p[1]) << 8;
    if (shift + len > 16) word |= uint32_t(p[2]) << 16;
    return (word >> shift) & ((1u << len) - 1u);
}
BASALT_TCQ_INLINE float tcq_value(const TCQData& d, const TCQHead& h, const uint8_t* row, int i) {
    if (i < 8) return h.levels[i][tcq_bits(row, h.offset[i], h.rates[i])];
    const int j = 8 + (i - 8) / 2;
    const uint32_t k = h.rates[j];
    const uint32_t index = tcq_bits(row, h.offset[j] - 7, k + 7);
    return d.book[k - 1][index][i & 1];
}
#undef BASALT_TCQ_INLINE
} // namespace basalt::kernels
