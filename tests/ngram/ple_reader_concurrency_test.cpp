// tests/ngram/ple_reader_concurrency_test.cpp - CPU test for PleReader's direct mode under concurrent callers:
// several threads issue and collect window-shaped and prompt-shaped tickets while the worker submits and reaps
// reads (with the keep-alive and injected delays mixed in). Every row must equal its single-row read and the
// table's own bytes, every ticket must be collected exactly once, and closing with tickets in flight must return.
#include "basalt/ngram/ple_reader.hpp"
#include "../../src/ngram/ple_reader_deep_queue.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;

namespace {

int g_fail = 0;
std::mutex g_fail_mu;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::lock_guard<std::mutex> g_lk(g_fail_mu);                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kHeader = 192;   // misaligned offset so rows straddle 4 KiB pages
constexpr uint32_t kRows = 300000;
constexpr int kHeads = 16;
constexpr int kMinTickets = 8;   // per hammer thread, whatever the host's scheduling

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    if (rb >= 4) std::memcpy(out, &row, 4);
}

bool make_table(const std::filesystem::path& path, uint32_t rows, uint32_t rb, size_t header = kHeader) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(header, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), (std::streamsize) rb);
    }
    return (bool) f;
}

bool rows_match(const std::vector<uint32_t>& rows, const uint8_t* got, uint32_t rb, const char* what) {
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= kRows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), got + i * rb, rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

struct Pending {
    ng::PleReader::Ticket t;
    std::vector<uint32_t> rows;
    std::vector<uint8_t> out;
};

// A window's tokens (16 rows each), a few neighbours and duplicates, and now and then an out-of-range row.
std::vector<uint32_t> window_rows(std::mt19937_64& rng, size_t tokens) {
    std::vector<uint32_t> rows(tokens * kHeads);
    for (auto& r : rows) {
        const uint64_t x = rng();
        r = (x & 63) == 0 ? kRows + (uint32_t) (x >> 40) % 7 : (uint32_t) ((x >> 8) % kRows);
    }
    if (rows.size() > 3) rows[rows.size() - 1] = rows[0];
    return rows;
}

// Threads that each keep up to three tickets in flight and collect them in a random order, for `secs` and at least
// kMinTickets tickets each: a thread the host starts after `secs` still issues its share, so every call reads, and
// a later call's thread `w` (the same seed) asks again for the rows an earlier one cached. Returns the number of
// tickets collected; `ids` receives every ticket id seen, so a duplicate shows.
uint64_t hammer(ng::PleReader& rd, uint32_t rb, int threads, double secs, std::set<uint32_t>& ids, const char* what) {
    std::atomic<bool> stop{secs <= 0};   // 0 s: the timer has ended before any thread runs
    std::atomic<uint64_t> issued{0}, collected{0};
    std::mutex ids_mu;
    std::vector<std::thread> ts;
    for (int w = 0; w < threads; ++w) {
        ts.emplace_back([&, w] {
            std::mt19937_64 rng(1000 + (uint64_t) w);
            std::vector<Pending> live;
            std::vector<uint32_t> mine;
            auto collect_one = [&](size_t k) {
                Pending p = std::move(live[k]);
                live.erase(live.begin() + (ptrdiff_t) k);
                std::string err;
                if (!rd.collect(p.t, err)) { CHECK(false, "%s: collect: %s", what, err.c_str()); return; }
                std::string again;
                CHECK(!rd.collect(p.t, again), "%s: ticket %u collected twice", what, p.t.id);
                rows_match(p.rows, p.out.data(), rb, what);
                mine.push_back(p.t.id);
                ++collected;
            };
            for (int k = 0; k < kMinTickets || !stop.load(std::memory_order_relaxed); ++k) {
                Pending p;
                // mostly decode windows (1..8 tokens), sometimes a prompt chunk much larger than the in-flight window
                const size_t tokens = (rng() % 16) == 0 ? 64 + rng() % 128 : 1 + rng() % 8;
                p.rows = window_rows(rng, tokens);
                p.out.assign(p.rows.size() * rb, 0xCC);
                p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
                ++issued;
                live.push_back(std::move(p));
                if (live.size() >= 1 + rng() % 3) collect_one(rng() % live.size());
            }
            while (!live.empty()) collect_one(live.size() - 1);
            std::lock_guard<std::mutex> lk(ids_mu);
            for (uint32_t id : mine) {
                CHECK(ids.insert(id).second, "%s: ticket id %u handed out twice", what, id);
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop.store(true);
    for (auto& t : ts) t.join();
    CHECK(issued.load() == collected.load(), "%s: %llu tickets issued, %llu collected", what,
          (unsigned long long) issued.load(), (unsigned long long) collected.load());
    return collected.load();
}

int run(const std::filesystem::path& dir, uint32_t rb) {
    const std::filesystem::path path = dir / ("table_" + std::to_string(rb) + ".bin");
    if (rb == 110) {
        // Cross both sides of the compact planner threshold. Include the final
        // partial page and every possible Q3_K row offset modulo 4096.
        if (!make_table(path, kRows, rb, 4096)) return 2;
        ng::PleReader rd;
        std::string err;
        if (!ng::open_ple_tuned(rd, path.string(), 4096, kRows, 512, 1 << 14, err, rb, 6, true)) {
            std::fprintf(stderr, "Q3_K tuned: %s\n", err.c_str());
            return 2;
        }
        for (unsigned size : {8193u, 4095u, 4096u, 65536u}) {
            std::vector<uint32_t> rows(size);
            for (uint32_t i = 0; i < size; ++i) rows[i] = (uint32_t) (((uint64_t) i * 13007 + size) % kRows);
            rows[0] = rows[1] = kRows - 1;
            rows[2] = kRows;
            rows[3] = 0;
            std::vector<uint8_t> out(size * rb, 0x55);
            const auto t = rd.issue(rows.data(), rows.size(), out.data());
            CHECK(rd.collect(t, err), "Q3_K tuned collect: %s", err.c_str());
            rows_match(rows, out.data(), rb, "Q3_K tuned");
        }
    }
    if (!make_table(path, kRows, rb)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); return 2; }
    std::mt19937_64 rng(7);

    // A window as one request, as one request per token and one per row: the same bytes.
    for (uint64_t cache : {0ull, 1ull << 14}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 64, cache, err, rb), "open: %s", err.c_str());
        for (int it = 0; it < 50; ++it) {
            const size_t T = 1 + rng() % 16;
            const std::vector<uint32_t> rows = window_rows(rng, T);
            std::vector<uint8_t> whole(rows.size() * rb, 0x11), per_token(rows.size() * rb, 0x22), per_row(rows.size() * rb, 0x33);
            const auto tw = rd.issue(rows.data(), rows.size(), whole.data());
            std::vector<ng::PleReader::Ticket> tt, tr;
            for (size_t t = 0; t < T; ++t) tt.push_back(rd.issue(rows.data() + t * kHeads, kHeads, per_token.data() + t * kHeads * rb));
            for (size_t i = 0; i < rows.size(); ++i) tr.push_back(rd.issue(&rows[i], 1, per_row.data() + i * rb));
            CHECK(rd.collect(tw, err), "whole: %s", err.c_str());
            for (auto t : tt) CHECK(rd.collect(t, err), "per token: %s", err.c_str());
            for (auto t : tr) CHECK(rd.collect(t, err), "per row: %s", err.c_str());
            rows_match(rows, per_row.data(), rb, "per row");
            CHECK(whole == per_row, "a window read as one request differs from its rows read one by one");
            CHECK(per_token == per_row, "a window read token by token differs from its rows read one by one");
        }
    }

    // Concurrent callers, the worker and the keep-alive; then injected delays below and above the collect spin.
    std::set<uint32_t> ids;
    uint64_t total = 0;
    for (uint32_t inflight : {8u, 256u}) {
        for (uint64_t cache : {0ull, 1ull << 14}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path.string(), kHeader, kRows, inflight, cache, err, rb), "open: %s", err.c_str());
            rd.set_keepalive(1.0, 5.0);
            ids.clear();
            total += hammer(rd, rb, 4, 0.0, ids, "timer ended first");
            CHECK(rd.snapshot().reads > 0, "the hammer issued nothing when its timer ended first");
            ids.clear();
            total += hammer(rd, rb, 4, 0.4, ids, "concurrent");
            rd.set_injected_delay_us(300);
            ids.clear();
            total += hammer(rd, rb, 4, 0.3, ids, "delay 0.3 ms");
            rd.set_injected_delay_us(4000);
            ids.clear();
            total += hammer(rd, rb, 3, 0.3, ids, "delay 4 ms");
            rd.set_injected_delay_us(0);
            // the hammer's random rows need not repeat in a short run on a slow host: read one window twice
            if (cache > 0) {
                std::vector<uint32_t> rows(kHeads);
                for (int i = 0; i < kHeads; ++i) rows[i] = 1000u + 7u * (uint32_t) i;
                std::vector<uint8_t> out(rows.size() * rb);
                for (int pass = 0; pass < 2; ++pass) {
                    const auto t = rd.issue(rows.data(), rows.size(), out.data());
                    CHECK(rd.collect(t, err), "repeat window: %s", err.c_str());
                    rows_match(rows, out.data(), rb, "repeat window");
                }
            }
            const ng::ReaderStats s = rd.snapshot();
            CHECK(s.reads > 0, "no SSD read went out");
            if (cache > 0) CHECK(s.cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }

    // Closing with tickets in flight (reads held back, nobody collecting) returns, and the reader opens again.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "open: %s", err.c_str());
        rd.set_keepalive(1.0, 5.0);
        rd.set_injected_delay_us(20000);
        std::vector<Pending> live(6);
        for (auto& p : live) {
            p.rows = window_rows(rng, 1 + rng() % 40);
            p.out.assign(p.rows.size() * rb, 0);
            p.t = rd.issue(p.rows.data(), p.rows.size(), p.out.data());
        }
        const auto t0 = std::chrono::steady_clock::now();
        rd.close();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 5000, "close with tickets in flight took %.0f ms", ms);
        CHECK(!rd.is_open(), "closed reader reports open");
        CHECK(rd.open(path.string(), kHeader, kRows, 16, 0, err, rb), "reopen: %s", err.c_str());
        std::vector<uint32_t> rows = window_rows(rng, 4);
        std::vector<uint8_t> out(rows.size() * rb);
        const auto t = rd.issue(rows.data(), rows.size(), out.data());
        CHECK(rd.collect(t, err), "after reopen: %s", err.c_str());
        rows_match(rows, out.data(), rb, "after reopen");
    }
    std::filesystem::remove(path);
    std::printf("ple_reader concurrency (row_bytes=%u): %llu tickets, %s\n", rb, (unsigned long long) total,
                g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

int variable_width(const std::filesystem::path& dir) {
    const auto path = dir / "variable.bin";
    ng::RowLayout layout;
    constexpr uint32_t len = 2519, rb = 50;
    std::vector<uint32_t> starts;
    std::vector<uint8_t> file(4096, 0);
    std::mt19937 rng(408);
    if (layout.add(1, 0) || layout.add(0, 50) || layout.add(1, 4097)) return 2;
    for (auto width : {50u, 34u, 30u, 50u, 34u, 30u}) {
        if (!layout.add(len, width)) return 2;
        for (unsigned i = 0; i < len; ++i) {
            starts.push_back((uint32_t)file.size());
            for (unsigned k = 0; k < width; ++k) file.push_back((uint8_t)rng());
        }
    }
    file.resize(file.size() + 20);
    const unsigned n = (unsigned)starts.size();
    if (layout.valid(n, 49) || layout.valid(n-1, rb) || layout.span(n, rb) != file.size() - 4096) return 2;
    {
        std::ofstream f(path, std::ios::binary);
        if (!f.write((const char*)file.data(), file.size())) return 2;
    }
    std::string err;
    for (int kind = 0; kind < 3; ++kind) {
        ng::PleReader reader;
        const bool ok = kind == 0 ? reader.open_ram(file.data()+4096, n, err, rb, layout) :
                        kind == 1 ? reader.open(path.string(), 4096, n, 256, 4096, err, rb, layout) :
                        ng::open_ple_tuned(reader, path.string(), 4096, n, 512, 1 << 14, err, rb, 6, true, layout);
        if (!ok || (!kind && reader.ram_bytes() != file.size() - 4096)) {
            std::fprintf(stderr, "variable-width open %d failed: %s\n", kind, err.c_str());
            return 2;
        }
        for (uint32_t size : {n, 8193u, 45u}) {
            std::vector<uint32_t> rows(size);
            for (unsigned j = 0; j < size; ++j) rows[j] = size == n ? j : rng() % n;
            if (size != n) {
                rows[0] = rows[1] = n - 1;
                rows[2] = n;
                rows[3] = 0;
                rows[4] = UINT32_MAX;
            }
            std::vector<uint8_t> out(size * rb, 0x55);
            const auto ticket = reader.issue(rows.data(), size, out.data());
            if (!reader.collect(ticket, err)) return 2;
            const uint8_t zero[rb] = {};
            for (unsigned j = 0; j < size; ++j) {
                const auto id = rows[j];
                const auto* expected = id >= n ? zero : &file[starts[id]];
                if (std::memcmp(expected, out.data()+j*rb, rb)) {
                    std::fprintf(stderr, "variable-width mismatch %d at %u\n", kind, id);
                    return 1;
                }
            }
        }
    }
    std::printf("variable-width table: RAM and both SSD paths passed\n");
    return 0;
}

}  // namespace

int main() {
    const auto tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("basalt_ple_conc_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create temp dir %s: %s\n", dir.string().c_str(), ec.message().c_str());
        return 2;
    }
    int rc = variable_width(dir);
    if (!rc) rc = run(dir, ng::ROW_BYTES);
    if (rc == 0) rc = run(dir, 110);   // Q3_K, including rows at offsets 2 mod 4
    if (rc == 0) rc = run(dir, 176);   // a row size that straddles pages more often
    std::filesystem::remove_all(dir, ec);
    return rc;
}
