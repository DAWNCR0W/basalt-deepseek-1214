// Mixed-precision Engram rows. Optional Q5_K overrides on a Q3_K or TCQ table.
// The upper bit selects the immutable Q5_K bank. All other references are
// absolute row numbers in the transient, compacted cold window.
#pragma once
#include "engram_rows.hpp"
#include "engram_tcq.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class EngramHQ {
public:
    static constexpr uint32_t kHot = 0x80000000u;
    static constexpr uint32_t kMaxRows = 8388608;
    TCQCodec codec;
    static constexpr size_t kHeader = 16, kEntry = 180;
    static constexpr size_t kMaxBytes = kHeader + kMaxRows * kEntry;
    static constexpr const char* kSection = "engram.q5k.v1";
    bool active() const { return !weights_.empty(); }
    // Large hot tables are read-only. A mapped fast path is valid only for
    // a single device. Its lifetime is bounded by the prefill session.
    bool mapped_prefill() const {
        if (bytes() < (1ull<<30)) return false;
        const char* v = std::getenv("BASALT_DEEPSEEK_MAP_Q5");
        return v && std::strcmp(v,"1")==0;
    }
    size_t bytes() const { return weights_.size(); }
    const uint8_t* data() const { return weights_.data(); }

    bool load(const std::vector<uint8_t>& blob, uint64_t rows, uint64_t expected) {
        if (active() || blob.size() < kHeader || blob.size() > kMaxBytes ||
            std::memcmp(blob.data(), "DS41HQ5A", 8) != 0 || word(blob.data()+12) != rows)
            return false;
        const uint32_t count = word(blob.data()+8);
        if (!count || count != expected || count > kMaxRows || count > rows ||
            blob.size() != kHeader + (size_t) count * kEntry)
            return false;
        size_t n = 16;
        while (n < count * 2) n *= 2;
        std::vector<uint64_t> dict(n,0);
        std::vector<uint8_t> packed((size_t)count * 176);
        uint32_t last = 0;
        for (uint32_t j=0;j<count;++j) {
            const uint8_t* entry = blob.data() + kHeader + (size_t)j * kEntry;
            const uint32_t id = word(entry);
            // Each block starts with two finite binary16 scales.
            if (id >= rows || (j && id <= last) || (entry[5] & 0x7c) == 0x7c || (entry[7] & 0x7c) == 0x7c)
                return false;
            size_t slot = hash(id) & (n-1);
            int probes=0;
            while (dict[slot]) {
                if (++probes >= 256) return false;
                slot = (slot+1) & (n-1);
            }
            dict[slot] = ((uint64_t) id << 32) | (j | kHot);
            std::memcpy(packed.data() + (size_t)j * 176, entry+4, 176);
            last=id;
        }
        weights_.swap(packed);
        keys_.swap(dict);
        return true;
    }

    // Stable in-place compaction. A collision can cost an extra read, never
    // an incorrect row. The source row is consumed before overwriting it.
    size_t plan(uint32_t* rows, size_t count, uint32_t* order, uint32_t base=0) const {
        const size_t mask = keys_.size()-1;
        const bool merge = count >= 4096;
        size_t slots=0;
        if (merge) {
            slots=4096;
            while (slots < count && slots < (1u<<20)) slots*=2;
        }
        std::vector<uint64_t> seen(slots,0);
        size_t used=0;
        for (size_t i=0;i<count;++i) {
            const uint32_t id=rows[i];
            const uint32_t h=hash(id);
            size_t at=h & mask;
            uint64_t entry;
            while ((entry=keys_[at]) && (uint32_t)(entry>>32) != id) at=(at+1)&mask;
            if (entry) {order[i]=(uint32_t)entry;continue;}
            const auto index=base+(uint32_t)used;
            if (merge) {
                uint64_t& v=seen[h & (slots-1)];
                if (v && (uint32_t)(v>>32)==id) {
                    order[i]=(uint32_t)v-1;
                    continue;
                }
                v=((uint64_t)id<<32)|(index+1);
            }
            rows[used++]=id;
            order[i]=index;
        }
        return used;
    }

    void expand(uint32_t source,const uint8_t* cold,float* dst) const {
        if (source & kHot)
            dequantize_q5_K(weights_.data() + (size_t)(source & ~kHot)*176, dst);
        else if (codec.active())
            codec.decode(cold + (size_t)source * codec.window(), dst);
        else
            dequantize_q3_K(cold + (size_t)source*110,dst);
    }
private:
    static uint32_t word(const uint8_t* p) { uint32_t u; std::memcpy(&u,p,4); return u; }
    static uint32_t hash(uint32_t row) {
        const uint64_t x = (uint64_t)row * 0x9e3779b97f4a7c15ull;
        return (uint32_t)(x >> 32);
    }
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> weights_;
};
} // namespace basalt::models::deepseek41
