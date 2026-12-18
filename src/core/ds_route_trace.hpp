#pragma once
// Optional router calibration data: stage, layer and raw expert indices, no text or tokens.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <mutex>
namespace basalt::core {
inline void ds_route_trace(int kind, int layer, int n, const int32_t *ids) {
    static FILE* fp = []() -> FILE* {
        const char* p = std::getenv("BASALT_DEEPSEEK_ROUTE_TRACE");
        return p && *p ? std::fopen(p, "wb") : nullptr;
    }();
    if (!fp || n < 1) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> guard(mu);
    const int32_t hdr[3] = { kind, layer, n };
    std::fwrite(hdr, sizeof(int32_t), 3, fp);
    std::fwrite(ids, sizeof(int32_t), (size_t)n, fp);
    if (layer == 39) std::fflush(fp);
}
}
