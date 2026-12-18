#pragma once

#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace basalt::models::deepseek41 {

class PrefillDirectExperts {
public:
    struct Counts {
        uint64_t direct_reads, direct_bytes, original_reads, original_bytes;
    };

    PrefillDirectExperts() = default;
    PrefillDirectExperts(const PrefillDirectExperts&) = delete;
    PrefillDirectExperts& operator=(const PrefillDirectExperts&) = delete;

    ~PrefillDirectExperts() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#endif
    }

    bool open(const std::string& pack, int original_fd, const std::string& sidecar,
              uint64_t expected_offset, uint64_t expected_bytes, std::string& error) {
        fd_ = original_fd;
        base_ = expected_offset;
        bytes_ = expected_bytes;
#ifdef _WIN32
        embedded_ = sidecar == "@pack";
        uint64_t length = 0;
        if (embedded_ ? (!platform::file_size(pack, length) || !bytes_ || base_ >= length ||
                         bytes_ > length - base_ || base_ % kAlignment) : !matches_model(pack, sidecar)) {
            error = "standalone experts do not match the original range and pack samples";
            return false;
        }
        handle_ = CreateFileW(platform::to_wide_path(embedded_ ? pack : sidecar).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                              nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            error = "cannot open standalone experts unbuffered (Win32 " + std::to_string(GetLastError()) + ")";
            return false;
        }
        FILE_STORAGE_INFO storage{};
        FILE_ALIGNMENT_INFO address{};
        if (!GetFileInformationByHandleEx(handle_, FileStorageInfo, &storage, sizeof(storage)) ||
            !GetFileInformationByHandleEx(handle_, FileAlignmentInfo, &address, sizeof(address)) ||
            !storage.LogicalBytesPerSector || kAlignment % storage.LogicalBytesPerSector ||
            (address.AlignmentRequirement & (kAlignment - 1)) != address.AlignmentRequirement) {
            error = "standalone experts do not report compatible 2 KiB read alignment";
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
            return false;
        }
        return true;
#else
        (void) pack;
        (void) sidecar;
        error = "unbuffered prompt expert sidecar is a Windows pilot";
        return false;
#endif
    }

    bool read(uint64_t at, size_t length, uint8_t* destination) {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE && length && at >= base_ && at - base_ <= bytes_ &&
            length <= bytes_ - (at - base_) &&
            ((at | (uint64_t) length | (uintptr_t) destination) & (kAlignment - 1)) == 0 &&
            direct(embedded_ ? at : kPrefix + (at - base_), length, destination)) {
            direct_reads_.fetch_add(1, std::memory_order_relaxed);
            direct_bytes_.fetch_add(length, std::memory_order_relaxed);
            return true;
        }
#endif
        original_reads_.fetch_add(1, std::memory_order_relaxed);
        original_bytes_.fetch_add(length, std::memory_order_relaxed);
        return platform::pread_all(fd_, destination, length, at);
    }

    Counts counts() const {
        return {direct_reads_.load(std::memory_order_relaxed), direct_bytes_.load(std::memory_order_relaxed),
                original_reads_.load(std::memory_order_relaxed), original_bytes_.load(std::memory_order_relaxed)};
    }

private:
#ifdef _WIN32
    static constexpr uint64_t kPrefix = 4096;
    static constexpr uint64_t kAlignment = 2048;
    static constexpr size_t kPiece = 512u << 10;
    static constexpr unsigned kSlots = 4;

    struct Header {
        char magic[8];
        uint64_t pack_bytes, base, bytes;
        uint8_t digest[32];
    };
    static_assert(sizeof(Header) == 64);

    bool matches_model(const std::string& pack, const std::string& sidecar) const {
        core::FileHeader model{};
        uint64_t actual = 0, side_bytes = 0;
        if (!platform::file_size(pack, actual) || !platform::file_size(sidecar, side_bytes) ||
            !platform::pread_all(fd_, &model, sizeof(model), 0) ||
            std::memcmp(model.magic, core::kModelMagic, sizeof(model.magic)) || (model.version != core::kModelVersion && model.version != core::kModelVersionV2) || model.extra_parts != 0 ||
            model.file_bytes != actual || !model.n_sections || model.n_sections > core::kMaxSections ||
            base_ % core::kSectionAlign || !bytes_ || base_ >= actual || bytes_ > actual - base_ ||
            side_bytes != kPrefix + (bytes_ + kPrefix - 1) / kPrefix * kPrefix) return false;
        core::SectionEntry expert{};
        bool present = false;
        for (uint32_t i = 0; i < model.n_sections; ++i) {
            core::SectionEntry entry{};
            if (!platform::pread_all(fd_, &entry, sizeof(entry), sizeof(model) + i * sizeof(entry))) return false;
            if (std::memcmp(entry.name, "experts", sizeof("experts"))) continue;
            if (present || entry.offset != base_ || entry.bytes != bytes_) return false;
            expert = entry;
            present = true;
        }
        if (!present) return false;
        const int check_fd = platform::open_fd_utf8(sidecar);
        if (check_fd < 0) return false;
        Header header{};
        std::array<uint8_t, kPrefix> expected{}, found{};
        const size_t length = (size_t) std::min(bytes_, kPrefix);
        const auto same = [&](uint64_t offset) {
            return platform::pread_all(fd_, expected.data(), length, base_ + offset) &&
                   platform::pread_all(check_fd, found.data(), length, kPrefix + offset) &&
                   std::memcmp(expected.data(), found.data(), length) == 0;
        };
        const bool ok = platform::pread_all(check_fd, &header, sizeof(header), 0) &&
                        std::memcmp(header.magic, "BEXPERT1", sizeof(header.magic)) == 0 &&
                        header.pack_bytes == actual && header.base == base_ && header.bytes == bytes_ &&
                        std::memcmp(header.digest, expert.sha256, sizeof(header.digest)) == 0 &&
                        same(0) && same(bytes_ - length);
        platform::close_fd(check_fd);
        return ok;
    }

    struct WorkerEvents {
        std::array<HANDLE, kSlots> handles{};
        WorkerEvents() { for (HANDLE& event : handles) event = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
        ~WorkerEvents() { for (HANDLE event : handles) if (event) CloseHandle(event); }
    };

    bool direct(uint64_t offset, size_t bytes, uint8_t* dst) const {
        thread_local WorkerEvents worker;
        for (HANDLE event : worker.handles) if (!event) return false;
        std::array<OVERLAPPED, kSlots> ops{};
        std::array<DWORD, kSlots> sizes{};
        std::array<bool, kSlots> active{};
        size_t next = 0;
        bool ok = true;
        const auto issue = [&](unsigned slot) {
            if (!ok || next == bytes) return;
            const uint64_t at = offset + next;
            auto& op = ops[slot];
            op = {};
            op.hEvent = worker.handles[slot];
            if (!ResetEvent(op.hEvent)) { ok = false; return; }
            op.Offset = (DWORD) at;
            op.OffsetHigh = (DWORD) (at >> 32);
            sizes[slot] = (DWORD) std::min(kPiece, bytes - next);
            if (!ReadFile(handle_, dst + next, sizes[slot], nullptr, &op) && GetLastError() != ERROR_IO_PENDING) {
                ok = false;
                return;
            }
            next += sizes[slot];
            active[slot] = true;
        };
        for (unsigned slot = 0; slot < kSlots; ++slot) issue(slot);
        for (unsigned slot = 0; active[slot]; slot = (slot + 1) % kSlots) {
            DWORD got = 0;
            if (!GetOverlappedResult(handle_, &ops[slot], &got, TRUE) || got != sizes[slot]) ok = false;
            active[slot] = false;
            issue(slot);
        }
        // Retire every already-issued operation before the caller can write the original fallback into this slot.
        for (unsigned slot = 0; slot < kSlots; ++slot) {
            if (!active[slot]) continue;
            DWORD got = 0;
            if (!GetOverlappedResult(handle_, &ops[slot], &got, TRUE) || got != sizes[slot]) ok = false;
        }
        return ok && next == bytes;
    }

    HANDLE handle_ = INVALID_HANDLE_VALUE;
#endif
    bool embedded_ = false;
    int fd_ = -1;
    uint64_t base_ = 0, bytes_ = 0;
    std::atomic<uint64_t> direct_reads_{0}, direct_bytes_{0}, original_reads_{0}, original_bytes_{0};
};

}  // namespace basalt::models::deepseek41
