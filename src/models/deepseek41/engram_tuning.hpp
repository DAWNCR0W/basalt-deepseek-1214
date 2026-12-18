// DeepSeek-only controls for the existing exact Engram disk reader.
#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace basalt::models::deepseek41::engramt {

struct Options {
    uint32_t inflight = 256;
    uint32_t cache_rows = 1u << 20;
    bool explicit_settings = false;
};

inline bool statistics_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("BASALT_DEEPSEEK_PLE_STATS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

template <size_t N>
bool parse_value(const char* value, const std::array<uint32_t, N>& allowed, uint32_t& result) {
    if (!value || value[0] == '\0') return true;
    for (const uint32_t candidate : allowed) {
        if (std::to_string(candidate) == value) {
            result = candidate;
            return true;
        }
    }
    return false;
}

/// PleReader stores one row and one uint32 tag per way, plus a uint8 pointer for eight ways per set.
inline uint64_t cache_bytes(uint32_t rows, uint32_t row_bytes) {
    return (uint64_t) rows * ((uint64_t) row_bytes + 4) + rows / 8;
}

inline bool parse(const char* inflight, const char* cache_rows, uint32_t row_bytes, Options& opts, std::string& err) {
    static constexpr std::array<uint32_t, 4> allowed_inflight{128, 256, 512, 1024};
    static constexpr std::array<uint32_t, 6> allowed_cache{0, 262144, 524288, 1048576, 2097152, 4194304};
    opts = {};
    if (!parse_value(inflight, allowed_inflight, opts.inflight)) {
        err = "BASALT_DEEPSEEK_PLE_INFLIGHT must be 128, 256, 512, or 1024";
        return false;
    }
    if (!parse_value(cache_rows, allowed_cache, opts.cache_rows)) {
        err = "BASALT_DEEPSEEK_PLE_CACHE_ROWS must be 0, 262144, 524288, 1048576, 2097152, or 4194304";
        return false;
    }
    if (cache_rows && cache_rows[0] && cache_bytes(opts.cache_rows, row_bytes) > (768ull << 20)) {
        err = "BASALT_DEEPSEEK_PLE_CACHE_ROWS exceeds 768 MiB for this model's Engram row width";
        return false;
    }
    opts.explicit_settings = (inflight && inflight[0]) || (cache_rows && cache_rows[0]);
    return true;
}

}  // namespace basalt::models::deepseek41::engramt
