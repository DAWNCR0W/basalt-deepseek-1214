// Read a prompt's file experts into an existing pinned ring and publish contiguous completions.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

class ProgressiveExpertReads {
public:
    struct Piece {
        uint64_t offset;
        uint64_t bytes;
    };
    struct Stats {
        uint64_t bytes = 0;
        int64_t blobs = 0;
        int64_t busy_us = 0;
        int64_t wait_us = 0;
    };
    enum class State { Pending, Ready, Failed };
    using Reader = std::function<bool(const Piece&, uint8_t*)>;

    ProgressiveExpertReads() = default;
    ProgressiveExpertReads(const ProgressiveExpertReads&) = delete;
    ProgressiveExpertReads& operator=(const ProgressiveExpertReads&) = delete;

    ~ProgressiveExpertReads() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            shutdown_ = true;
        }
        work_.notify_all();
        for (std::thread& thread : workers_) thread.join();
    }

    bool open(int workers) {
        if (workers < 1) return false;
        try {
            for (int i = 0; i < workers; ++i) workers_.emplace_back(&ProgressiveExpertReads::worker, this);
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                shutdown_ = true;
            }
            work_.notify_all();
            for (std::thread& thread : workers_) thread.join();
            workers_.clear();
            return false;
        }
        return true;
    }

    void start(std::vector<Piece> pieces, uint8_t* ring, int64_t slots, size_t stride, Reader reader, bool profile) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            pieces_ = std::move(pieces);
            reader_ = std::move(reader);
            ring_ = ring;
            slots_ = slots;
            stride_ = stride;
            complete_.assign((size_t) slots, 0);
            next_ = ready_ = released_ = 0;
            failed_ = false;
            stats_ = {};
            profile_ = profile;
            active_ = true;
        }
        work_.notify_all();
    }

    Stats stop() {
        std::unique_lock<std::mutex> lock(mu_);
        active_ = false;
        work_.notify_all();
        ready_cv_.notify_all();
        ready_cv_.wait(lock, [&] { return inflight_ == 0; });
        return stats_;
    }

    void release(int64_t upto) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            released_ = upto;
        }
        work_.notify_all();
    }

    State ready(int64_t wanted, bool wait) {
        std::unique_lock<std::mutex> lock(mu_);
        if (wait && active_ && !failed_ && ready_ <= wanted) {
            const auto start = profile_ ? Clock::now() : Clock::time_point{};
            ready_cv_.wait(lock, [&] { return !active_ || failed_ || ready_ > wanted; });
            if (profile_) stats_.wait_us += elapsed_us(start);
        }
        return !active_ || failed_ ? State::Failed : ready_ > wanted ? State::Ready : State::Pending;
    }

private:
    using Clock = std::chrono::steady_clock;

    static int64_t elapsed_us(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            work_.wait(lock, [&] {
                return shutdown_ || (active_ && !failed_ && next_ < (int64_t) pieces_.size() && next_ < released_ + slots_);
            });
            if (shutdown_) return;
            const int64_t seq = next_++;
            const Piece piece = pieces_[(size_t) seq];
            const size_t slot = (size_t) (seq % slots_);
            uint8_t* destination = ring_ + slot * stride_;
            const bool profile = profile_;
            const auto start = profile ? Clock::now() : Clock::time_point{};
            ++inflight_;
            lock.unlock();
            const bool ok = reader_(piece, destination);
            const int64_t busy = profile ? elapsed_us(start) : 0;
            lock.lock();
            const int64_t former_ready = ready_;
            --inflight_;
            if (ok) {
                if (profile) {
                    stats_.bytes += piece.bytes;
                    ++stats_.blobs;
                    stats_.busy_us += busy;
                }
                complete_[slot] = 1;
                while (ready_ < next_ && complete_[(size_t) (ready_ % slots_)]) {
                    complete_[(size_t) (ready_ % slots_)] = 0;
                    ++ready_;
                }
            } else {
                failed_ = true;
            }
            if (ready_ != former_ready || !ok || (!active_ && inflight_ == 0)) ready_cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable work_, ready_cv_;
    std::vector<std::thread> workers_;
    std::vector<Piece> pieces_;
    std::vector<uint8_t> complete_;
    Reader reader_;
    Stats stats_;
    uint8_t* ring_ = nullptr;
    size_t stride_ = 0;
    int64_t slots_ = 0, next_ = 0, ready_ = 0, released_ = 0;
    int inflight_ = 0;
    bool active_ = false, failed_ = false, shutdown_ = false, profile_ = false;
};

}  // namespace basalt::models::deepseek41
