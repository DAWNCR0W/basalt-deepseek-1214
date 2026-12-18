// include/basalt/platform/direct_file.hpp - unbuffered asynchronous file reads.
//
// The n-gram table (26.8 GiB) stays on the SSD and out of the process's memory. A memory map cannot promise that;
// a positional read can. Linux reads it with O_DIRECT preads issued from a thread pool (submit only queues), so
// many reads are in flight and the OS file cache never holds it. Windows reads the same file with overlapped reads
// completed through an I/O completion port, with FILE_FLAG_NO_BUFFERING unless `open` is told the file is mapped
// elsewhere; the queue of reads is the same either way.
//
// Contract of every read: offset, length and buffer address are multiples of `alignment()` (4096 here).
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::platform {

struct Completion {
    uint64_t tag = 0;      ///< the caller's tag from `submit`
    uint32_t bytes = 0;    ///< bytes transferred (short only at end of file)
    bool ok = false;
};

struct IssueTiming {
    uint64_t pieces = 0, dispatch_ns = 0, max_dispatch_ns = 0, slow_pieces = 0;
    uint64_t first_issue_ns = 0, last_issue_ns = 0;
};

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads. On Linux, if the file system rejects
    /// `O_DIRECT` with `EINVAL` (such as `tmpfs`, `FUSE`, or some `ZFS`/`overlayfs` mounts), `open` falls back to
    /// buffered reads and `bypasses_cache()` returns false.
    /// `mapped_elsewhere`: the process also maps the file or reads it through the file cache. Windows then reads it
    /// through the file cache too, because NTFS runs the unbuffered reads of a file that has a mapped view or cached
    /// reads one at a time; Linux still prefers `O_DIRECT` when the file system supports it. The alignment contract
    /// does not change.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false);
    void close();
    bool is_open() const;
    /// Whether the open file is read around the file cache. False for `mapped_elsewhere` on Windows, or when Linux
    /// fell back to buffered reads after `O_DIRECT` returned `EINVAL`.
    bool bypasses_cache() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }
    /// Relax only this open Windows reader's request alignment, after querying the file and its storage.
    bool enable_2048_alignment(std::string& err);
    uint32_t request_alignment() const;

    /// Set while idle, before the private standalone reader starts issuing work.
    bool configure_standalone_issue(bool inline_issue, bool measure, std::string& err);
    /// Returns and clears timings for requests that reached the issue path.
    IssueTiming take_issue_timing();

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);
#if defined(_WIN32)
    struct PageRead {
        uint64_t offset;
        void* buffer;
        uint32_t tag;
    };
    // Optional for a single consumer issuing many aligned 4 KiB pages.
    // On false no requests were accepted. The caller may fall back to submit.
    bool enable_pages(uint32_t depth, int step);
    bool submit_pages(const PageRead* pages, uint32_t n);
#endif

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace basalt::platform
