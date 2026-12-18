// Overlap deferred single-device promotions with later layers. Traces and model data never leave the process.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
namespace basalt::core {
class ExpertExchange {
public:
    struct Op {
        uint8_t *dst, *home;
        const uint8_t *src;
        uint64_t n, out_n;
        cudaEvent_t start, finish;
        int id;
        bool pageable;
    };
    bool open(int mode, size_t events, uint64_t largest) {
        if (events < 8 || largest == 0 || largest > (32ull << 20) || mode < 1 || mode > 4) return false;
        mode_ = mode;
        stride_ = (largest + 4095) & ~uint64_t(4095);
        if (cudaGetDevice(&device_) != cudaSuccess ||
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
        // Mode 1 stages only pageable copies. Mode 2 stages those copies and moves registered
        // spans directly. Modes 3 and 4 submit directly for pageable or all spans, respectively.
        if (mode <= 2 && cudaHostAlloc((void**)&scratch_, 2*stride_, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        try {
            ring_.resize(events + 1);
            busy_ = std::make_unique<std::atomic<bool>[]>(events);
            for (size_t i=0; i<events; ++i) busy_[i].store(false);
            worker_=std::thread([this]{ serve(); });
        } catch (...) { return false; }
        std::unique_lock lock(mu_);
        init_.wait(lock,[this]{return ready_;});
        return !failed();
    }
    ~ExpertExchange() {
        {
            std::lock_guard lock(mu_);
            stop_=true;
        }
        work_.notify_one();
        if (worker_.joinable()) worker_.join();
        if (stream_) {
            (void)cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
        if (scratch_) cudaFreeHost(scratch_);
    }
    // Claim bookkeeping and list mutations stay on the owner. Exactly one event pair
    // belongs to each outstanding move. No reuse until land() has waited on its completion.
    bool send(const Op& op,cudaStream_t main) {
        if ((!op.pageable && (mode_&1)) || failed() || op.n>stride_ || op.out_n>stride_) return false;
        if (cudaEventRecord(op.start,main)!=cudaSuccess) return false;
        {
            std::lock_guard lock(mu_);
            const size_t next=(tail_+1)%ring_.size();
            if(next==head_ || busy_[op.id].load(std::memory_order_relaxed)) return false;
            ring_[tail_]=op;
            busy_[op.id].store(true,std::memory_order_release);
            tail_=next;
            ++sent_;
            if (op.pageable) ++guests_;
        }
        work_.notify_one();
        return true;
    }
    bool await(int id) {
        // The finish event may still refer to a prior use until the worker has submitted it.
        if (busy_[id].load(std::memory_order_acquire))
            busy_[id].wait(true,std::memory_order_acquire);
        return !failed();
    }
    bool failed() const { return bad_.load(std::memory_order_acquire); }
    uint64_t sent() const { return sent_; }
    uint64_t guests() const { return guests_; }
private:
    bool copy(const Op& op) {
        // Use the same private stream for the old and new owner. An outgoing home may
        // reuse the GPU address, never the CPU source (the swap slot is distinct).
        if(cudaStreamWaitEvent(stream_,op.start,0)!=cudaSuccess) return false;
        const bool stage = scratch_ && op.pageable;
        auto* out=stage?scratch_:op.home;
        if (op.home && cudaMemcpyAsync(out,op.dst,op.out_n,cudaMemcpyDeviceToHost,stream_)!=cudaSuccess) return false;
        const uint8_t* in=op.src;
        if(stage) {
            if (op.home) (void)cudaStreamQuery(stream_);
            std::memcpy(scratch_+stride_,op.src,(size_t)op.n);
            in=scratch_+stride_;
            if(op.home && cudaStreamSynchronize(stream_)!=cudaSuccess) return false;
        }
        if(cudaMemcpyAsync(op.dst,in,op.n,cudaMemcpyHostToDevice,stream_)!=cudaSuccess ||
           cudaEventRecord(op.finish,stream_)!=cudaSuccess) return false;
        (void)cudaStreamQuery(stream_);
        if (stage) {
            if(op.home) std::memcpy(op.home,out,(size_t)op.out_n);
            // Only the worker recycles the tiny scratch pair. land() also waits for
            // the CPU copy above before publishing an outgoing slot in the RAM map.
            if(cudaEventSynchronize(op.finish)!=cudaSuccess) return false;
        }
        return true;
    }
    void serve() {
        if(cudaSetDevice(device_)!=cudaSuccess) bad_.store(true);
        {
            std::lock_guard lock(mu_);
            ready_=true;
        }
        init_.notify_one();
        for(;;) {
            Op op{};
            {
                std::unique_lock lock(mu_);
                work_.wait(lock,[this]{return stop_ || head_!=tail_;});
                if(head_==tail_) break;
                op=ring_[head_];
                head_=(head_+1)%ring_.size();
            }
            if(!failed() && !copy(op)) {
                (void)cudaStreamSynchronize(stream_);
                bad_.store(true,std::memory_order_release);
            }
            busy_[op.id].store(false,std::memory_order_release);
            busy_[op.id].notify_one();
        }
        (void)cudaStreamSynchronize(stream_);
    }
    int mode_=0,device_=0;
    uint64_t stride_=0,sent_=0,guests_=0;
    cudaStream_t stream_=nullptr;
    uint8_t* scratch_=nullptr;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable init_,work_;
    std::vector<Op> ring_;
    std::unique_ptr<std::atomic<bool>[]> busy_;
    size_t head_=0,tail_=0;
    bool ready_=false,stop_=false;
    std::atomic<bool> bad_{false};
};
} // namespace basalt::core
