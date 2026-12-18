#pragma once

#include "models/deepseek41/engram_tuning.hpp"

namespace basalt::models::deepseek41::engramt {

inline bool parse_extended(const char* inflight, const char* cache_rows, uint32_t row_bytes, Options& opts,
                           std::string& err) {
    static constexpr std::array<uint32_t, 6> allowed{128, 256, 512, 1024, 2048, 4096};
    uint32_t depth = 0;
    if (!parse_value(inflight, allowed, depth)) {
        err = "BASALT_DEEPSEEK_PLE_INFLIGHT must be 128, 256, 512, 1024, 2048, or 4096";
        return false;
    }
    if (!parse(nullptr, cache_rows, row_bytes, opts, err)) return false;
    if (depth != 0) {
        opts.inflight = depth;
        opts.explicit_settings = true;
    }
    return true;
}

}  // namespace basalt::models::deepseek41::engramt
