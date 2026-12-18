// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"
#include "basalt/core/model_format.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#if defined(_WIN32) && defined(_MSC_VER)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma comment(lib,"Synchronization.lib")
#endif

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 1u << 20;    // one unbuffered read
constexpr int kDepth = 32;               // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

uint64_t clock_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 0 keeps the conventional predicate and its mutex. Other modes wait
// directly for a change in the contiguous byte count. Recheck the atomic on
// every wake, including a timeout, spurious or early return.
static int prefix_signal() {
#if defined(_WIN32) && defined(_MSC_VER)
    static const int value=[](){
        const char* v=std::getenv("BASALT_DEEPSEEK_PREFIX_SIGNAL");
        return v && *v>='1' && *v<='3' && !v[1] ? *v-'0' : 0;
    }();
    return value;
#else
    return 0;
#endif
}
static void publish_position(std::atomic<uint64_t>& position,uint64_t ready) {
    position.store(ready,std::memory_order_release);
#if defined(_WIN32) && defined(_MSC_VER)
    if (prefix_signal()) WakeByAddressAll(&position);
#endif
}

bool flag(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

bool issue_timing_enabled() {
    static const bool enabled = flag("BASALT_DEEPSEEK_EXPERT_ISSUE_TIMING");
    return enabled;
}

struct BatchTiming {
    uint64_t batches = 0, pieces = 0, issue_delay_ns = 0, max_issue_delay_ns = 0, slow_pieces = 0;
    uint64_t wake_ns = 0, first_issue_ns = 0, completion_ns = 0, issue_span_ns = 0;
    uint64_t host_waits = 0, host_wait_ns = 0;

    void record(uint64_t queued, uint64_t worker, uint64_t done, const platform::IssueTiming& issued) {
        ++batches;
        pieces += issued.pieces;
        issue_delay_ns += issued.dispatch_ns;
        max_issue_delay_ns = std::max(max_issue_delay_ns, issued.max_dispatch_ns);
        slow_pieces += issued.slow_pieces;
        wake_ns += worker - queued;
        if (issued.pieces) {
            first_issue_ns += issued.first_issue_ns - queued;
            completion_ns += done - issued.first_issue_ns;
            issue_span_ns += issued.last_issue_ns - issued.first_issue_ns;
        }
    }

    void report(bool inline_issue) const {
        const double per_piece = pieces ? 0.001 / (double) pieces : 0.0;
        const double per_batch = batches ? 0.001 / (double) batches : 0.0;
        const double per_wait = host_waits ? 0.001 / (double) host_waits : 0.0;
        basalt::log::info("basalt", "expert issue timing %s: %llu batches, %llu pieces, worker wake %.2f us/batch, "
                          "submit-to-issue %.2f us/piece max %.2f us (%llu >=100 us), "
                          "enqueue-to-first-issue %.2f us/batch, first-to-last-issue %.2f us/batch, "
                          "first-issue-to-drain %.2f us/batch, host wait %.2f us (%llu waits)",
                          inline_issue ? "inline" : "queued", (unsigned long long) batches, (unsigned long long) pieces,
                          (double) wake_ns * per_batch, (double) issue_delay_ns * per_piece,
                          (double) max_issue_delay_ns * 0.001, (unsigned long long) slow_pieces,
                          (double) first_issue_ns * per_batch, (double) issue_span_ns * per_batch,
                          (double) completion_ns * per_batch, (double) host_wait_ns * per_wait,
                          (unsigned long long) host_waits);
    }
};

uint32_t buffered_piece_bytes() {
    static const uint32_t bytes = []() -> uint32_t {
        const char* value = std::getenv("BASALT_DEEPSEEK_EXPERT_READ_MIB");
        if (!value || !value[0] || value[1] != '\0') return 0;
        switch (value[0]) {
        case '1': case '2': case '4': case '8': return (uint32_t) (value[0] - '0') << 20;
        default: return 0;
        }
    }();
    return bytes;
}

struct SidecarRange {
    uint64_t base = 0;
    uint64_t bytes = 0;
    uint32_t piece = kPiece;
    uint64_t data_start = kAlign;
    int split = 0;
    bool inline_issue = false, measure_issue = false;
    uint64_t queued_ns = 0;
    BatchTiming timing;
    uint64_t batches = 0;
    uint64_t in_place = 0;
    uint64_t copied = 0;
    uint64_t buffered = 0;

    bool includes(uint64_t at, uint64_t length) const {
        return at >= base && at - base <= bytes && length <= bytes - (at - base);
    }
};

struct SidecarHeader {
    char magic[8];
    uint64_t pack_bytes;
    uint64_t base;
    uint64_t bytes;
    uint8_t sha256[32];
};
static_assert(sizeof(SidecarHeader) == 64);

const char* sidecar_path() {
    if (flag("BASALT_DEEPSEEK_EMBEDDED_EXPERTS")) return "@pack";
    static const char* const path = std::getenv("BASALT_DEEPSEEK_DIRECT_EXPERT_SIDECAR");
    return path && *path ? path : nullptr;
}

std::mutex sidecar_mutex;
std::unordered_map<const FileReads*, SidecarRange> sidecar_ranges;

bool sidecar_tuning(platform::DirectFile& direct, int model_fd, SidecarRange& range, std::string& err) {
    if (const char* chunk = std::getenv("BASALT_DEEPSEEK_EXPERT_DIRECT_READ_KIB"); chunk && *chunk) {
        bool found = false;
        for (uint32_t kib : {128u, 256u, 384u, 512u, 768u, 1024u, 1536u, 2048u, 4096u}) {
            if (std::to_string(kib) == chunk) {
                range.piece = kib << 10;
                found = true;
                break;
            }
        }
        if (!found) {
            err = "standalone expert piece size must be 128, 256, 384, 512, 768, 1024, 1536, 2048 or 4096 KiB";
            return false;
        }
    }
    const char* selected = std::getenv("BASALT_DEEPSEEK_EXPERT_DIRECT_ALIGN");
    if (!selected || !*selected || std::strcmp(selected, "4096") == 0) return true;
    if (std::strcmp(selected, "2048") != 0) {
        err = "standalone expert I/O alignment must be 2048 or 4096";
        return false;
    }
    if (!direct.enable_2048_alignment(err)) return false;
    if (const char* v=std::getenv("BASALT_DEEPSEEK_EXPERT_SPLIT");
        v && v[0]>='1' && v[0]<='6' && !v[1]) {
        range.split=v[0]-'0';
        basalt::log::info("basalt","sector-aware read scheduling mode %d",range.split);
    }
    constexpr uint32_t n = 2048;
    alignas(kAlign) uint8_t dst[kAlign]{};
    alignas(kAlign) std::array<uint8_t, n> expected{};
    platform::Completion complete;
    // Check a misaligned-to-4KiB source and destination on the actual unbuffered handle before admitting a batch.
    // A successful GetQueuedCompletionStatusEx associates its calling
    // thread with this file's completion port. With a port concurrency of
    // one, doing this on the decode thread starves the real worker until
    // decode goes to sleep. Only the probe consumes completions here, and
    // it exits before the persistent reader starts.
    const auto probe = [&] {
        bool ok=false;
        auto read = [&]() noexcept {
            try {
                ok = direct.submit(range.data_start+n,dst+n,n,0,err) && direct.wait(&complete,1,-1)==1;
            } catch (...) {
                ok = false;
            }
        };
#if defined(_WIN32)
        try {
            std::thread opener(read);
            opener.join();
        } catch (const std::exception&) {return false;}
#else
        read();
#endif
        return ok;
    };
    if (range.bytes < kAlign || !platform::pread_all(model_fd, expected.data(), n, range.base + n) ||
        !probe() ||
        !complete.ok || complete.tag != 0 || complete.bytes != n || std::memcmp(expected.data(), dst + n, n) != 0) {
        err = "the standalone expert file did not pass the 2048-byte unbuffered read probe";
        return false;
    }
    return true;
}

bool validate_sidecar(const std::string& pack, int fd, const std::string& path, SidecarRange& range) {
    FileHeader model = {};
    uint64_t pack_bytes = 0, sidecar_bytes = 0;
    // The split companion's only entry and the header fit into one aligned read.
    // Do not leave a cached NTFS handle on that file between decode windows.
    if (pack == path && flag("BASALT_DEEPSEEK_EXPERT_NO_CACHE") && pack.ends_with(".basalt.experts")) {
        alignas(kAlign) uint8_t head[kAlign]{};
        SectionEntry table{};
        static_assert(sizeof model + sizeof table <= kAlign);
        if (!platform::file_size(pack, pack_bytes) || !platform::pread_all(fd, head, kAlign, 0)) return false;
        std::memcpy(&model, head, sizeof model);
        std::memcpy(&table, head + sizeof model, sizeof table);
        if (std::memcmp(model.magic, kModelMagic, sizeof model.magic) != 0 || (model.version != kModelVersion && model.version != kModelVersionV2) || model.extra_parts != 0 ||
            model.n_sections != 1 || model.file_bytes != pack_bytes ||
            std::memcmp(table.name, "experts", sizeof "experts") != 0 || table.offset % kAlign ||
            table.offset < kAlign || table.offset >= pack_bytes || table.bytes != pack_bytes - table.offset ||
            table.bytes % kAlign != 0) return false;
        range = {table.offset, table.bytes};
        range.data_start = table.offset;
        return true;
    }
    if (!platform::file_size(pack, pack_bytes) || !platform::file_size(path, sidecar_bytes) ||
        !platform::pread_all(fd, &model, sizeof model, 0) ||
        std::memcmp(model.magic, kModelMagic, sizeof model.magic) != 0 || (model.version != kModelVersion && model.version != kModelVersionV2) || model.extra_parts != 0 ||
        model.file_bytes != pack_bytes || model.n_sections > kMaxSections) return false;

    std::vector<SectionEntry> sections(model.n_sections);
    if (!platform::pread_all(fd, sections.data(), sizeof(SectionEntry) * sections.size(), sizeof model)) return false;
    const auto expert = std::find_if(sections.begin(), sections.end(), [](const SectionEntry& entry) {
        return std::memcmp(entry.name, "experts", sizeof "experts") == 0;
    });
    if (expert == sections.end() || expert->offset % kAlign != 0 || expert->offset >= pack_bytes ||
        expert->bytes == 0 || expert->bytes > pack_bytes - expert->offset) return false;
    const uint64_t padded = (expert->bytes + kAlign - 1) / kAlign * kAlign;
    if (path == pack) {
        if (padded > pack_bytes - expert->offset) return false;
        range = {expert->offset, padded};
        range.data_start = range.base;
        return true;
    }
    if (sidecar_bytes != kAlign + padded) return false;

    const int side_fd = platform::open_fd_utf8(path);
    if (side_fd < 0) return false;
    SidecarHeader side = {};
    const bool header_ok = platform::pread_all(side_fd, &side, sizeof side, 0) &&
        std::memcmp(side.magic, "BEXPERT1", sizeof side.magic) == 0 && side.pack_bytes == pack_bytes &&
        side.base == expert->offset && side.bytes == expert->bytes &&
        std::memcmp(side.sha256, expert->sha256, sizeof side.sha256) == 0;
    std::array<uint8_t, kAlign> original{}, copy{};
    const uint64_t sample = std::min<uint64_t>(expert->bytes, kAlign);
    const auto matches = [&](uint64_t offset) {
        return platform::pread_all(fd, original.data(), sample, expert->offset + offset) &&
               platform::pread_all(side_fd, copy.data(), sample, kAlign + offset) &&
               std::memcmp(original.data(), copy.data(), (size_t) sample) == 0;
    };
    const bool valid = header_ok && matches(0) && matches(expert->bytes - sample);
    platform::close_fd(side_fd);
    if (valid) range = {expert->offset, padded};
    return valid;
}

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
    if (sidecar_path()) {
        std::lock_guard<std::mutex> lock(sidecar_mutex);
        const auto state = sidecar_ranges.find(this);
        if (state != sidecar_ranges.end() && state->second.measure_issue && state->second.timing.batches)
            state->second.timing.report(state->second.inline_issue);
        sidecar_ranges.erase(this);
    }
}

bool FileReads::open(const std::string& path, int fd, std::string& err) {
    fd_ = fd;
    std::string why;
    const char* isolated = sidecar_path();
    const bool inline_issue = flag("BASALT_DEEPSEEK_EXPERT_INLINE_ISSUE");
    const bool measure_issue = issue_timing_enabled();
    if ((inline_issue || measure_issue) && !isolated) {
        err = "expert issue tuning requires the validated unbuffered sidecar";
        return false;
    }
    size_t stage_stride = kStage;
    if (isolated) {
        SidecarRange range;
        const bool embedded = std::strcmp(isolated, "@pack") == 0;
        const std::string source = embedded ? path : std::string(isolated);
        if (!validate_sidecar(path, fd, source, range)) {
            err = "the direct expert sidecar does not match the model pack";
            return false;
        }
        if (!direct_.open(source, why, kReaders, /*mapped_elsewhere=*/false) || !direct_.bypasses_cache()) {
            err = "cannot open the independent expert sidecar without buffering: " + why;
            return false;
        }
        if (!sidecar_tuning(direct_, fd_, range, err)) return false;
        if ((inline_issue || measure_issue) && !direct_.configure_standalone_issue(inline_issue, measure_issue, err)) return false;
        range.inline_issue = inline_issue;
        range.measure_issue = measure_issue;
        stage_stride = range.piece + kAlign;
        {
            std::lock_guard<std::mutex> lock(sidecar_mutex);
            sidecar_ranges.emplace(this, range);
        }
        basalt::log::info("basalt", "expert file I/O: validated unbuffered experts (%s, %.2f GiB)", embedded ? "embedded" : "standalone",
                          (double) range.bytes / (1024.0 * 1024.0 * 1024.0));
        basalt::log::info("basalt", "standalone expert reads: %u-byte alignment, %u KiB per piece, depth %d",
                          direct_.request_alignment(), range.piece >> 10, kDepth);
        if (inline_issue || measure_issue)
            basalt::log::info("basalt", "standalone expert issue: %s, dispatch timing %s",
                              inline_issue ? "inline" : "queued", measure_issue ? "on" : "off");
    } else {
        direct_.open(path, why, kReaders, /*mapped_elsewhere=*/true);
    }
    if (direct_.is_open()) {
        const uint32_t buffered = direct_.bypasses_cache() ? 0 : buffered_piece_bytes();
        if (buffered) {
            basalt::log::info("basalt", "expert file I/O: buffered reads land directly in the RAM slots (%u MiB pieces)", buffered >> 20);
        } else {
            stage_ = (uint8_t*) platform::alloc_aligned(stage_stride * kDepth, kAlign);
            if (stage_ == nullptr) {
                err = "cannot allocate the file read buffers";
                return false;
            }
        }
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    static const bool stream = [] {
        const char* value = std::getenv("BASALT_DEEPSEEK_STREAM_MISS");
        return value && (*value=='1' || *value=='2' || *value=='3') && value[1]=='\0';
    }();
    stream_bytes_ = 0;
    if (stream && blobs.size() <= 6 && !blobs.empty()) {
        for (const auto& b : blobs) stream_bytes_ += b.bytes;
        published_.store(0,std::memory_order_relaxed);
    }
    if (issue_timing_enabled()) {
        const uint64_t queued = clock_ns();
        std::lock_guard<std::mutex> lock(sidecar_mutex);
        const auto state = sidecar_ranges.find(this);
        if (state != sidecar_ranges.end()) state->second.queued_ns = queued;
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_ = blobs;
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

// Let Windows schedule the completion path while cold rows are in flight.
// Advancing an ordered prefix and arming the wait are serialized on mu_.
// The driver's subsequent wait() is still mandatory, including on failure.
bool FileReads::wait_prefix(uint64_t target, bool lead) {
    if (target>stream_bytes_ || !started_) return false;
    const auto ready = [&]{return published_.load(std::memory_order_acquire)>=target;};
    // Only the driving thread can spin at the first boundary in each
    // blob. The CPU workers sleep if they outrun the NVMe.
    static const unsigned spin_us = []() -> unsigned {
        if (const char* v = std::getenv("BASALT_DEEPSEEK_MISS_SPIN_US"))
            for (unsigned t : {50u, 125u, 500u, 1250u, 2500u})
                if (std::to_string(t)==v) return t;
        return 0;
    }();
    if (lead && spin_us && !ready()) {
        const auto stop = clock_ns() + spin_us * 1000u;
        do {
            for (int i=0;i<64 && !ready();++i) platform::cpu_relax();
        } while (!ready() && clock_ns()<stop);
    }
#if defined(_WIN32) && defined(_MSC_VER)
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    static_assert(sizeof(published_)==sizeof(uint64_t));
    if (const int mode=prefix_signal();mode && !ready()) {
        const auto stop=clock_ns()+48000000ull;
        unsigned rounds=0;
        for (;;) {
            auto seen=published_.load(std::memory_order_acquire);
            if (seen>=target) return seen!=UINT64_MAX;
            if (clock_ns()>=stop) return false;
            if (mode==2 && ++rounds<8) {
                for(int i=0;i<192;++i) platform::cpu_relax();
                continue;
            }
            if (mode==3 && !lead && ++rounds<24) {
                for(int i=0;i<192;++i) platform::cpu_relax();
                continue;
            }
            rounds=0;
            if (!WaitOnAddress(&published_,&seen,sizeof(seen),2) && GetLastError()!=ERROR_TIMEOUT)
                return false;
        }
    }
#endif
    if (!ready()) {
        std::unique_lock<std::mutex> lk(mu_);
        ++prefix_sleepers_;
        const bool ok=cv_.wait_for(lk,std::chrono::milliseconds(48),ready);
        --prefix_sleepers_;
        if (!ok) return false;
    }
    return published_.load(std::memory_order_acquire)!=UINT64_MAX;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    const uint64_t wait_begin = issue_timing_enabled() ? clock_ns() : 0;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    if (wait_begin) {
        const uint64_t elapsed = clock_ns() - wait_begin;
        std::lock_guard<std::mutex> lock(sidecar_mutex);
        const auto state = sidecar_ranges.find(this);
        if (state != sidecar_ranges.end()) {
            ++state->second.timing.host_waits;
            state->second.timing.host_wait_ns += elapsed;
        }
    }
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        if (stream_bytes_) publish_position(published_,ok ? stream_bytes_ : UINT64_MAX);
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) ok = platform::pread_all(fd_, b.dst, b.bytes, b.off) && ok;
    return ok;
}

// Each blob in aligned pieces; a landed piece's wanted bytes are copied to their place and its buffer takes the next piece.
// A piece the unbuffered read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    const uint64_t reader_started = issue_timing_enabled() ? clock_ns() : 0;
    pieces_.clear();
    SidecarRange side;
    if (sidecar_path()) {
        std::lock_guard<std::mutex> lock(sidecar_mutex);
        const auto state = sidecar_ranges.find(this);
        if (state != sidecar_ranges.end()) side = state->second;
    }
    const uint32_t buffered = direct_.bypasses_cache() ? 0 : buffered_piece_bytes();
    const uint64_t a = direct_.request_alignment();
    const uint64_t piece_bytes = side.piece;
    const size_t stride = piece_bytes + kAlign;
    const auto prepared = [buffered](const Blob& b)->uint32_t {
        return (!buffered && b.tail && b.tail_bytes < b.bytes) ? b.tail_bytes : 0;
    };
    bool hinted = false;
    for (const Blob& b : blobs) {
        if (buffered) {
            for (uint64_t i = 0; i < b.bytes; i += buffered) {
                const uint32_t n = (uint32_t) std::min<uint64_t>(b.bytes - i, buffered);
                pieces_.push_back({b.off + i, n, 0, n, b.dst + i, true});
            }
            continue;
        }
        const uint32_t suffix=prepared(b);
        const uint64_t end = b.off + b.bytes - suffix;
        // Probe-validated 2 KiB direct I/O. Keep the long middle of the
        // expert at physical page boundaries even for an odd starting LBA.
        // Only the endpoints differ. DMA lengths and host offsets continue
        // to meet the handle's alignment. The CPU sees an ordered prefix.
        const int split=side.bytes && a==2048 && side.includes(b.off,b.bytes) &&
            !(b.off%a) && !(end%a) && !(reinterpret_cast<uintptr_t>(b.dst)%a) ? side.split : 0;
        const uint64_t quantum=split==3 && (side.base%kAlign)==(side.data_start%kAlign) ? kAlign : a;
        for (uint64_t at = b.off / quantum * quantum; at < end; ) {
            uint64_t span=piece_bytes;
            if (split && split!=3) {
                const uint64_t source=side.data_start+(at-side.base);
                if (split==2) span-=(reinterpret_cast<uintptr_t>(b.dst)+(at-b.off))%kAlign;
                else if (split==6 && at==b.off) span-=source%(128u<<10);
                else if ((split==4 || split==5) && at==b.off) span=(128u<<10)-source%kAlign;
                else span-=source%kAlign;
                if (split==5 && end-at>span && end-at-span<(128u<<10) && span>(128u<<10))
                    span-=128u<<10;
            }
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + span, end);
            const uint64_t stop = (hi + quantum - 1) / quantum * quantum;
            uint8_t* dst = b.dst + (lo - b.off);
            const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % a) == 0;
            pieces_.push_back({at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct});
            at=stop;
        }
        if (suffix) {
            pieces_.back().prepared=suffix;
            hinted=true;
        }
    }
    bool ok = true;
    uint64_t in_place_bytes = 0, copied_bytes = 0, buffered_bytes = 0;
    // Completions can be out of order. A cache-copy fallback leaves a hole
    // until run() confirms the entire batch. Never infer readiness from the
    // sum of completed requests or expose unverified rows to CPU workers.
    size_t prefix_piece = 0;
    uint64_t prefix_bytes = 0;
    if (stream_bytes_) completed_.assign(pieces_.size(),0);
    const auto by_cache = [&](const Piece& p) {
        ok = platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip) && ok;
        buffered_bytes += p.copy;
    };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    std::string err;
    const auto submit = [&](int buf) {
        while (next < pieces_.size()) {
            const size_t i = next++;
            const Piece& pc = pieces_[i];
            uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * stride;
            const bool eligible = !side.bytes || side.includes(pc.at, pc.length);
            const uint64_t at = side.bytes && eligible ? side.data_start + (pc.at - side.base) : pc.at;
            if (eligible && direct_.submit(at, into, pc.length, (uint64_t) buf, err)) {
                piece_of[buf] = (int) i;
                active[buf] = true;
                ++in_flight;
                return;
            }
            by_cache(pieces_[i]);
        }
    };
    for (int buf = 0; buf < kDepth; ++buf) submit(buf);
    // Issue the regular reads first. This thread has not yet consumed or
    // published any completion, so no CPU task can observe a partial copy.
    if (hinted)
        for (const auto& b:blobs)
            if (const uint32_t n=prepared(b)) std::memcpy(b.dst+b.bytes-n,b.tail,n);
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            if (!done[c].ok || done[c].bytes < p.skip + p.copy) by_cache(p);
            else if (p.direct) in_place_bytes += p.copy;
            else {
                std::memcpy(p.dst, stage_ + (size_t) buf * stride + p.skip, p.copy);
                copied_bytes += p.copy;
            }
            if (stream_bytes_ && ok) {
                completed_[(size_t)piece_of[buf]] = 1;
                if ((size_t)piece_of[buf] == prefix_piece) {
                    while (prefix_piece < completed_.size() && completed_[prefix_piece]) {
                        const Piece& ready = pieces_[prefix_piece++];
                        prefix_bytes += ready.copy + ready.prepared;
                    }
                    publish_position(published_,prefix_bytes);
                    if (!prefix_signal()) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (prefix_sleepers_) cv_.notify_all();
                    }
                }
            }
            submit(buf);
        }
    }
    if (side.bytes) {
        const uint64_t finished = side.measure_issue ? clock_ns() : 0;
        const auto issued = side.measure_issue ? direct_.take_issue_timing() : platform::IssueTiming{};
        std::lock_guard<std::mutex> lock(sidecar_mutex);
        const auto state = sidecar_ranges.find(this);
        if (state != sidecar_ranges.end()) {
            auto& totals = state->second;
            totals.in_place += in_place_bytes;
            totals.copied += copied_bytes;
            totals.buffered += buffered_bytes;
            if (++totals.batches % 512 == 0)
                basalt::log::info("basalt", "standalone expert I/O totals: %llu batches, %llu direct bytes, %llu copied bytes, %llu buffered bytes",
                                  (unsigned long long) totals.batches, (unsigned long long) totals.in_place,
                                  (unsigned long long) totals.copied, (unsigned long long) totals.buffered);
            if (side.measure_issue && side.queued_ns) {
                const bool first = totals.timing.batches == 0;
                totals.timing.record(side.queued_ns, reader_started, finished, issued);
                if (first || totals.timing.batches % 512 == 0) totals.timing.report(totals.inline_issue);
            }
        }
    }
    return ok;
}

}  // namespace basalt::core
