// include/basalt/ngram/ple_reader.hpp - the n-gram table read straight from the SSD.
//
// The table is 320,001,536 rows of 90 bytes (IQ4_NL, 26.8 GiB) or 160 (FP8 E4M3, 51.2 GB) and is never held in the
// process's memory: every row comes from a 4 KiB read (platform::DirectFile, opened as a file mapped elsewhere, since
// the table is a section of the model file). A token needs 16 rows on 16 different pages, and all 16 depend
// on the token itself, so the only time to hide them is the embedding plus layer 0. Hence the split API:
//
//     Ticket t = reader.issue(rows, n, out_raw);    // as soon as the token id is known
//     ...                                           // embedding, layer 0
//     reader.collect(t);                            // before layer 1 reads the rows
//
// `issue` also serves prefill: pass all 16 x N rows of a chunk; pages are deduplicated, read one page per request
// in a scattered order and kept at most `max_inflight` deep, so a chunk's reads can run while the previous chunk
// computes.
//
// THE ROW CACHE IS NOT THE TABLE. It keeps rows this process has already fetched (90 bytes each, bounded,
// clock eviction). Within one long prompt a fraction of rows recur. Capacity 0 disables it.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif
#include <string>
#include <vector>

namespace basalt::ngram {

inline constexpr uint32_t ROW_BYTES = 90;          ///< an IQ4_NL row; `open` takes the table's own size
inline constexpr uint32_t PAGE = 4096;

// Consecutive groups may store different record widths. The read window is the
// maximum width. The on-disk table must pad its last record to that width.
// Decoders only consume the meaningful prefix of each window.
class RowLayout {
    struct Run { uint64_t first, offset; uint32_t width; };
    std::vector<Run> runs_;
    uint64_t rows_ = 0, payload_ = 0;
    uint32_t max_ = 0;
    // Two bit planes for each group of 64 consecutive rows. Low/high select
    // among four widths specific to the head. Reconstruct the base once,
    // then use three popcounts per read, even at the last partial block.
    struct Group { uint64_t base, lo, hi; };
    struct Band {
        uint64_t first, group;
        uint32_t widths[4];
        uint32_t bytes(uint64_t lo, uint64_t hi, unsigned n) const {
            const uint64_t mask = n == 64 ? UINT64_MAX : (uint64_t(1) << n) - 1;
            const unsigned a = count(lo & mask), b = count(hi & mask), both = count(lo & hi & mask);
            return widths[0] * (n + both - a - b) + widths[1] * (a - both) +
                   widths[2] * (b - both) + widths[3] * both;
        }
        static unsigned count(uint64_t x) {
#if defined(_MSC_VER) && defined(_M_X64)
            return (unsigned)__popcnt64(x);
#elif defined(__GNUC__) || defined(__clang__)
            return (unsigned)__builtin_popcountll(x);
#else
            unsigned n=0; while (x) { x &= x-1; ++n; } return n;
#endif
        }
    };
    std::shared_ptr<const std::vector<Group>> groups_;
    std::vector<Band> bands_;
    uint32_t tail_ = 0;
public:
    uint64_t index_bytes() const { return groups_ ? uint64_t(groups_->size())*sizeof(Group) : 0; }
    bool indexed(const std::vector<uint64_t>& counts, const std::vector<uint64_t>& widths,
                 const std::vector<uint8_t>& index, uint32_t window, uint64_t total) {
        if (rows_ || groups_ || counts.empty() || widths.size()!=4*counts.size() || !window || window>PAGE) return false;
        uint64_t size=0, span=0;
        for (uint64_t n : counts) {
            if (!n || n>UINT32_MAX-size) return false;
            size+=n;
            span+=(n+63)/64;
        }
        if (total!=size || index.size()!=span*16) return false;
        auto g=std::make_shared<std::vector<Group>>();
        g->reserve((size_t)span);
        std::vector<Band> levels;
        uint64_t cursor=0, first=0;
        uint32_t last=0;
        for (size_t h=0;h<counts.size();++h) {
            Band b={first,g->size(),{}};
            for (size_t j=0;j<4;++j) {
                const uint64_t w=widths[h+counts.size()*j];
                if (!w || w>window) return false;
                b.widths[j]=uint32_t(w);
            }
            for (uint64_t i=0;i<counts[h];i+=64) {
                unsigned n=counts[h]-i<64 ? unsigned(counts[h]-i) : 64;
                const uint8_t* at=index.data()+g->size()*16;
                Group record{cursor,0,0};
                std::memcpy(&record.lo,at,8);
                std::memcpy(&record.hi,at+8,8);
                if (n<64 && (record.lo>>n || record.hi>>n)) return false;
                cursor+=b.bytes(record.lo,record.hi,n);
                last=b.widths[((record.lo>>(n-1))&1u) | (((record.hi>>(n-1))&1u)<<1)];
                g->push_back(record);
            }
            levels.push_back(b);
            first+=counts[h];
        }
        if (g->size()!=span || !last) return false;
        bands_=std::move(levels); groups_=std::move(g);
        rows_=total; payload_=cursor; max_=window; tail_=last;
        return true;
    }
private:
    uint64_t indexed_offset(uint32_t id) const {
        size_t k=size_t(id)*bands_.size()/rows_;
        while (k && bands_[k].first>id) --k;
        while (k+1<bands_.size() && id>=bands_[k+1].first) ++k;
        const Band& b=bands_[k];
        const uint32_t position=id-uint32_t(b.first);
        const Group& block=(*groups_)[b.group+(position>>6)];
        return block.base+b.bytes(block.lo,block.hi,position&63);
    }
public:
    bool add(uint64_t count, uint32_t width) {
        if (groups_ || !count || !width || width > PAGE || count > UINT32_MAX - rows_) return false;
        if (runs_.empty() || width != runs_.back().width)
            runs_.push_back({rows_, payload_, width});
        rows_ += count;
        payload_ += count * width;
        if (width > max_) max_ = width;
        return true;
    }
    bool valid(uint64_t count, uint32_t width) const {
        return (runs_.empty() && !groups_) || (count == rows_ && width == max_);
    }
    uint64_t span(uint64_t count, uint32_t width) const {
        if (groups_) return payload_+max_-tail_;
        return runs_.empty() ? count * width : payload_ + max_ - runs_.back().width;
    }
    uint64_t offset(uint32_t id, uint32_t width) const {
        if (groups_) return id < rows_ ? indexed_offset(id) : payload_;
        if (runs_.empty()) return (uint64_t) id * width;
        size_t k = 0;
        while (k + 1 < runs_.size() && id >= runs_[k + 1].first) ++k;
        const auto& r = runs_[k];
        return r.offset + (id - r.first) * r.width;
    }
};

struct ReaderStats {
    uint64_t requests = 0;        ///< rows asked for
    uint64_t cache_hits = 0;      ///< rows served from the row cache
    uint64_t dedup_rows = 0;      ///< rows that shared a page already being read in the same ticket
    uint64_t reads = 0;           ///< SSD read requests issued
    uint64_t bytes = 0;           ///< bytes read from the SSD
    double wait_us = 0;           ///< time `collect` spent blocked
    double submit_us = 0;         ///< time spent inside the read submission call (non-zero = it blocks)
    double read_us_sum = 0;       ///< sum of per-read latencies (issue to completion)
    uint64_t late_injected = 0;   ///< reads delayed by fault injection
    uint64_t keepalive_reads = 0; ///< pages read only to keep the SSD awake (not in `reads`, `bytes` or latencies)
    double keepalive_us_max = 0;  ///< the slowest of them
    std::vector<float> read_us;   ///< last <= 65,536 read latencies, for percentiles
    double percentile(double q) const;
};

class PleReader {
public:
    struct Ticket {
        uint32_t id = 0;
    };

    PleReader();
    ~PleReader();
    PleReader(const PleReader&) = delete;
    PleReader& operator=(const PleReader&) = delete;

    /// `table_offset` is the byte offset of row 0 in the file and `n_rows` the row count; both come from a
    /// validated GGUF parse (PleTable::open checks the table exactly fills the file from there).
    /// A worker thread submits and reaps reads, so `issue` costs the caller no ReadFile calls.
    /// `row_bytes`: one row's size in the file (90 IQ4_NL, 160 FP8), at most one page.
    bool open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
              uint64_t cache_rows, std::string& err, uint32_t row_bytes = ROW_BYTES, const RowLayout& layout = {});
    /// Rows of a table held whole in memory (`--ple-io ram`) instead of per-lookup SSD reads: `rows` is the table,
    /// `n_rows` rows of `row_bytes`, which the opener keeps in memory until close() and fills before the first
    /// issue() (core::RamTable takes the memory and queues the fill in the start's one pass).
    bool open_ram(const uint8_t* rows, uint64_t n_rows, std::string& err, uint32_t row_bytes, const RowLayout& layout = {});
    uint32_t row_bytes() const;
    void close();
    bool is_open() const;
    /// Bytes of the table `open_ram` reads from memory (0 in direct mode or when closed).
    uint64_t ram_bytes() const;

    /// Start fetching `n` rows; row i's raw bytes land at `out_raw + row_bytes * i`. `out_raw` must stay valid
    /// until `collect` returns. Out-of-range rows produce zero bytes (the mmap path's behaviour).
    Ticket issue(const uint32_t* rows, size_t n, uint8_t* out_raw);

    /// Block until every row of the ticket is in `out_raw`. Returns false on an I/O error (message in `err`).
    bool collect(Ticket t, std::string& err);
    /// Whether every row of the ticket has landed, without waiting: `collect` would return at once. True for a ticket
    /// the reader does not know and while a read has failed, so the `collect` that follows reports either.
    bool ready(Ticket t) const;

    /// Keep the SSD awake while the table is in use (call after `open`): when no read has
    /// gone out for `period_ms`, the worker reads one page of the table, until `window_s` after the last `issue`
    /// (after this call when there has been none).
    /// Some SSDs drop into a low-power state after a short idle time and stall the next reads, which in
    /// decode happens after a few rounds whose rows all came from the row cache. 0 turns it off (the reader's
    /// default; generate turns it on, see SSD_KEEPALIVE). A keep-alive read that fails turns it off.
    void set_keepalive(double period_ms, double window_s);

    /// Starts the keep-alive window again from now (no effect when it is off), so a long load that outlasted
    /// the window from `set_keepalive` still finds the SSD awake at the first request.
    void rearm_keepalive();

    /// Fault injection for tests: every read completes no earlier than
    /// `delay_us` after it was issued. 0 disables.
    void set_injected_delay_us(double delay_us);

    /// Read with no ticket in flight (the worker updates these while reads are outstanding; with the keep-alive
    /// on it may also be counting a keep-alive read - `snapshot` takes a consistent copy).
    const ReaderStats& stats() const;
    ReaderStats snapshot() const;
    void reset_stats();
    uint64_t cache_capacity() const;
    uint64_t cache_size() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Asks the OS to start bringing `rows[0..count)` of a mapped table `[base, base + n_rows * row_bytes)` into memory in
/// bounded batches, so scattered row reads do not fault one page at a time. Out-of-range rows are skipped.
void prefetch_mapped_rows(const uint8_t* base, uint64_t n_rows, uint32_t row_bytes, const uint32_t* rows, size_t count);

}  // namespace basalt::ngram
