#pragma once

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace basalt::models::deepseek41 {

// Metadata is immutable after the planner admits the first chunk. Only a completed full range is published.
class PrefillExpertMemo {
public:
    struct Counts {
        uint64_t fills, fill_bytes, hits, hit_bytes, bypass, bypass_bytes;
    };

    PrefillExpertMemo(uint64_t budget, int layers) : quota_(budget / (uint64_t) layers) {}
    uint64_t released() const { return released_.load(std::memory_order_relaxed); }
    // The decode tier and GPU staging buffers are not disposable. Only retire
    // complete memo entries whose contents are still present on disk. An entry
    // being read or filled cannot be freed until it is Ready again.
    void relieve(bool force = false) {
        const uint64_t high = (6ull << 30);
        const uint64_t low = (5ull << 30);
        const uint64_t free = platform::available_memory();
        if (!force && free >= low) return;
        if (trimming_.test_and_set(std::memory_order_acquire)) return;
        const uint64_t need = force ? planned_ : (high-free);
        uint64_t total=0;
        // Retire a stripe across layers, retaining some overlap for the rest
        // of the prompt. A later low-memory signal visits every remaining entry.
        for (size_t pass=0;pass<5 && total<need;++pass) {
            for (size_t i=pass;i<entries_.size() && total<need;i+=5) {
                auto& e=*entries_[i];
                State expected=State::Ready;
                if (e.state.compare_exchange_strong(expected,State::Unavailable,std::memory_order_acq_rel)) {
                    e.data.reset();
                    total+=e.bytes;
                }
            }
        }
        released_.fetch_add(total,std::memory_order_relaxed);
        trimming_.clear(std::memory_order_release);
    }

    uint64_t planned() const { return planned_; }
    size_t entries() const { return entries_.size(); }
    bool contains(uint64_t offset) const {
        const auto i = std::lower_bound(entries_.begin(), entries_.end(), offset,
            [](const auto& e, uint64_t a) { return e->offset < a; });
        return i != entries_.end() && (*i)->offset == offset;
    }

    void layer() { room_ = quota_; }

    void admit(uint64_t offset, uint64_t bytes) {
        if (!bytes || bytes > room_ || (!entries_.empty() && offset <= entries_.back()->offset)) return;
        entries_.push_back(std::make_unique<Entry>(offset, bytes));
        room_ -= bytes;
        planned_ += bytes;
    }

    template<class Load>
    bool read(uint64_t offset, size_t bytes, uint8_t* dst, Load load) {
        if (!(samples_.fetch_add(1,std::memory_order_relaxed)&63)) relieve();
        const auto found = std::lower_bound(entries_.begin(), entries_.end(), offset,
                                            [](const auto& entry, uint64_t key) { return entry->offset < key; });
        if (found == entries_.end() || (*found)->offset != offset || (*found)->bytes != bytes)
            return original(offset, bytes, dst, load);
        auto& entry = **found;
        State state = entry.state.load(std::memory_order_acquire);
        if (state == State::Ready) {
            if (entry.state.compare_exchange_strong(state,State::Reading,std::memory_order_acq_rel)) {
                copy_hit(entry, dst);
                entry.state.store(State::Ready,std::memory_order_release);
                return true;
            }
            return original(offset,bytes,dst,load);
        }
        if (state != State::Empty || !entry.state.compare_exchange_strong(state, State::Loading, std::memory_order_acq_rel)) {
            return original(offset, bytes, dst, load);
        }
        // Other applications may have claimed RAM since planning. Fall back to a
        // direct read into the existing ring without allocating a new memo entry.
        if (platform::available_memory() < (5ull << 30) + bytes + (128ull << 20)) {
            entry.state.store(State::Unavailable, std::memory_order_release);
            return original(offset, bytes, dst, load);
        }
        entry.data.reset(platform::alloc_aligned(bytes, 4096));
        if (!entry.data) {
            entry.state.store(State::Unavailable, std::memory_order_release);
            return original(offset, bytes, dst, load);
        }
        auto* ptr = static_cast<uint8_t*>(entry.data.get());
        if (!load(offset, bytes, ptr)) {
            entry.data.reset();
            entry.state.store(State::Empty, std::memory_order_release);
            return false;
        }
        std::memcpy(dst, ptr, bytes);
        fills_.fetch_add(1, std::memory_order_relaxed);
        fill_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        entry.state.store(State::Ready, std::memory_order_release);
        return true;
    }

    Counts counts() const {
        return {fills_.load(std::memory_order_relaxed), fill_bytes_.load(std::memory_order_relaxed),
                hits_.load(std::memory_order_relaxed), hit_bytes_.load(std::memory_order_relaxed),
                bypass_.load(std::memory_order_relaxed), bypass_bytes_.load(std::memory_order_relaxed)};
    }

private:
    enum class State { Empty, Loading, Ready, Reading, Unavailable };

    struct Entry {
        Entry(uint64_t at, uint64_t size) : offset(at), bytes(size) {}
        const uint64_t offset, bytes;
        std::unique_ptr<void, decltype(&platform::free_aligned)> data{nullptr, platform::free_aligned};
        std::atomic<State> state{State::Empty};
    };

    bool copy_hit(const Entry& entry, uint8_t* dst) {
        std::memcpy(dst, entry.data.get(), (size_t) entry.bytes);
        hits_.fetch_add(1, std::memory_order_relaxed);
        hit_bytes_.fetch_add(entry.bytes, std::memory_order_relaxed);
        return true;
    }

    template<class Load>
    bool original(uint64_t offset, size_t bytes, uint8_t* dst, Load& load) {
        bypass_.fetch_add(1, std::memory_order_relaxed);
        bypass_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        return load(offset, bytes, dst);
    }

    const uint64_t quota_;
    std::atomic_flag trimming_=ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> released_{0},samples_{0};
    uint64_t room_ = 0, planned_ = 0;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::atomic<uint64_t> fills_{0}, fill_bytes_{0}, hits_{0}, hit_bytes_{0}, bypass_{0}, bypass_bytes_{0};
};

}  // namespace basalt::models::deepseek41
