// Per-head decoder for the variable-width Engram. The payload holds an
// 8-bit head, 8-bit scale, eight scalar codes, then 124 overlapping codes.
#pragma once
#include "basalt/kernels/engram_tcq.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace basalt::models::deepseek41 {
inline constexpr int kEngramTCQ = 0x425307;

class TCQCodec {
    std::shared_ptr<const kernels::TCQData> data_;
    static uint32_t word(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
    static bool sane(float v) { return std::isfinite(v) && std::abs(v) <= 1.0e10f; }
public:
    static constexpr const char* kSection = "engram.tcq.v1";
    static constexpr size_t kWireHead = offsetof(kernels::TCQHead, offset);
    static constexpr size_t kWireBytes = 16 + sizeof(kernels::TCQData::book) + 48 * kWireHead;
    static constexpr uint32_t kWindow = 50, kAdaptiveWindow = 64;
    static constexpr size_t kIndexedBytes = kWireBytes + 144*kWireHead;
    static constexpr const char* kIndexSection = "engram.ranks.v1";
    uint32_t window() const { return data_ ? data_->window : 0; }
    static constexpr uint32_t width(size_t h) {
        return h % 24 < 8 ? 50 : h % 24 < 16 ? 34 : 30;
    }
    bool active() const { return data_ != nullptr; }
    const void* data() const { return data_.get(); }
    size_t device_bytes() const { return data_ ? offsetof(kernels::TCQData, head)+sizeof(kernels::TCQHead)*data_->count : 0; }

    bool load(const std::vector<uint8_t>& blob, const std::vector<uint64_t>& widths = {}) {
        static_assert(kWireHead == 271888 && kWireBytes == 13116176);
        const bool adaptive=!widths.empty();
        const uint32_t count=adaptive?192:48, win=adaptive?kAdaptiveWindow:kWindow;
        if (active() || (adaptive && widths.size()!=count) ||
            blob.size() != (adaptive?kIndexedBytes:kWireBytes) ||
            std::memcmp(blob.data(), adaptive?"DS41ACQ7":"DS41TCQ7", 8) ||
            word(blob.data()+8) != count || word(blob.data()+12) != win) return false;
        auto d = std::make_shared<kernels::TCQData>();
        d->count=count;
        d->window=win;
        const uint8_t* p = blob.data() + 16;
        std::memcpy(d->book, p, sizeof(d->book));
        p += sizeof(d->book);
        for (const auto& rate : d->book)
            for (const auto& pair : rate) for (float v : pair) if (!sane(v)) return false;
        for (unsigned i = 0; i < count; ++i, p += kWireHead) {
            auto& h = d->head[i];
            std::memcpy(&h, p, kWireHead);
            unsigned bits = 0;
            for (int j = 0; j < 132; ++j) {
                const unsigned k = h.rates[j];
                if (!k || k > (j < 8 ? 8u : 4u)) return false;
                h.offset[j] = bits;
                bits += k;
            }
            const uint64_t bytes=adaptive ? widths[i] : width(i);
            if (bytes<20 || bytes>win || bits!=(bytes-2)*8 || h.offset[8]<7) return false;
            for (float v : h.mean) if (!sane(v)) return false;
            for (const auto& row : h.levels) for (float v : row) if (!sane(v)) return false;
            for (const auto& row : h.inverse) for (float v : row) if (!sane(v)) return false;
        }
        data_ = std::move(d);
        return true;
    }

    void decode(const uint8_t* row, float* dst) const {
        alignas(64) float sum[256] = {};
        if (row[0] >= data_->count) { std::fill_n(dst, 256, 0.f); return; }
        const auto& d = *data_;
        const auto& h = d.head[row[0]];
        const float gain = float(row[1]) * (1.f / 112.f);
        for (int i = 0; i < 256; ++i) {
            const float q = kernels::tcq_value(d, h, row, i);
            for (int j = 0; j < 256; ++j) sum[j] += q * h.inverse[i][j];
        }
        for (int j = 0; j < 256; ++j) dst[j] = h.mean[j] + gain * sum[j];
    }
};
} // namespace basalt::models::deepseek41
