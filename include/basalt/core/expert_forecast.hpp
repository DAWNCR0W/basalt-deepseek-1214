#pragma once
#include "basalt/core/file_reads.hpp"
#include "basalt/core/ds_read_hint.hpp"
#include "basalt/platform/direct_file.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>

namespace basalt::core {
// One-session optional I/O hints. A future layer's router evaluated on a
// current activation may predict part of a file read. It cannot select a
// destination, change residency or stand in for any part of the real router.
// Read BACKWARDS so the demand path can still stream the gate matrix first.
// A cache miss, a stale hint, an incomplete piece or an I/O error simply
// leaves more bytes for that ordinary path to read.
class ExpertForecast {
    static constexpr int Depth = 6, N = 12;
    static constexpr uint32_t Chunk = 512u << 10;
    struct Window {
        uint64_t at = 0, length = 0;
        unsigned pending = 0, complete = 0;
    };
    platform::DirectFile direct_;
    std::array<Window,Depth> lanes_{};
    uint8_t* base_ = nullptr;
    int distance_ = 0, limit_ = 0, mode_ = 0;
    float margin_ = 0;
    int pending_ = 0;
    int horizons_=1;
    std::array<uint16_t,40*384> prior_{};
    std::array<uint64_t,40> proposed_{};
    uint8_t* end(int index) const { return base_ + (size_t)(index+1) * limit_ * Chunk; }

    void poll() {
        platform::Completion ack[Depth*N];
        while (pending_) {
            const int n=direct_.wait(ack,Depth*N,0);
            if (n<=0) break;
            for (int j=0;j<n;++j) {
                const auto& a=ack[j];
                if (a.tag>=Depth*N) continue;
                Window& w=lanes_[(size_t)(a.tag/N)];
                const unsigned bit=1u<<(unsigned)(a.tag%N);
                if (!(w.pending&bit)) continue;
                --pending_;
                w.pending&=~bit;
                if (a.ok && a.bytes==Chunk) w.complete|=bit;
                else ++errors;
            }
        }
    }
public:
    uint64_t bytes=0, used=0, trials=0, found=0, errors=0, late=0, busy=0;

    ~ExpertForecast() {
        direct_.close();
        if (base_) platform::DirectFile::free_aligned(base_);
    }
    int distance() const { return distance_; }
    int horizons() const { return horizons_; }
    bool calibrated() const { return mode_>=3; }
    void rank(int layer,int e,int r) { prior_[layer*384+e]=(uint16_t)r; }
    bool open(const std::string& path, const char* option) {
        if (!option || !*option || !path.ends_with(".basalt.experts")) return false;
        unsigned d=0,m=0,n=0,a=0;
        char trailing=0;
        if (std::sscanf(option,"%u,%u,%u,%u%c",&d,&m,&n,&a,&trailing)!=4 ||
            d<1 || d>=Depth || m>2000 || n>N || a>5 || (a>=3 && (d>3 || m>1000))) return false;
        std::string err;
        distance_=a>=3 ? 1 : (int)d;
        horizons_=a>=3 ? (int)d : 1;
        limit_=(int)n;
        mode_=(int)a;
        margin_=.001f*m;
        if (!limit_) return true;  // prediction overhead control
        if (!direct_.open(path,err,1,false) || !direct_.bypasses_cache() ||
            !direct_.enable_2048_alignment(err) || !direct_.configure_standalone_issue(true,false,err)) return false;
        base_=static_cast<uint8_t*>(platform::DirectFile::alloc_aligned((size_t)Depth*Chunk*n));
        return base_!=nullptr;
    }
    // This only reads the prediction scratch. The six real ids and their
    // weights remain in separate arrays. A tie is resolved in index order.
    template<class IsCold>
    int select(const float* scores, IsCold cold) {
        if (!scores || !base_) return -1;
        int e=-1;
        float best=-1.e30f, top[7]={-1.e30f,-1.e30f,-1.e30f,-1.e30f,-1.e30f,-1.e30f,-1.e30f};
        for (int i=0;i<384;++i) {
            const float v=scores[i];
            if (!(v>top[6]) || !std::isfinite(v)) continue;
            int j=6;
            while (j>0 && top[j-1]<v) { top[j]=top[j-1]; --j; }
            top[j]=v;
            if (v>best && cold(i)) { e=i;best=v; }
        }
        return e>=0 && best>top[6]+margin_ ? e : -1;
    }
    struct Choice {int layer=-1,expert=-1,slices=0;};
    template<class Cold>
    Choice propose(int first,const float* scores,int parallel,uint64_t epoch,Cold cold) {
        Choice choice{};
        if (!base_ || !scores || !calibrated() || first<1 || first>=40) return choice;
        float best=0.f;
        for (int j=0; j<horizons_ && first+j<40; ++j) {
            const int layer=first+j;
            if (proposed_[layer]==epoch+1) continue;
            const int n=basalt::core::hint::slices(mode_,j+1,parallel,limit_);
            if (n<=0) continue;
            auto pred=basalt::core::hint::estimate(scores+j*384,prior_.data()+384*layer,
                 [&](int e) {return cold(layer,e);},layer,j+1);
            if (pred.expert<0 || pred.probability<margin_) continue;
            float value=(pred.probability-.04f*j)*n;
            if (value>best) {
                choice={layer,pred.expert,n};
                best=value;
            }
        }
        if (choice.layer>=0) proposed_[choice.layer]=epoch+1;
        return choice;
    }
    void hint(int layer, uint64_t offset, uint64_t size, int concurrent, int slices=0) {
        if (!base_ || size<=Chunk || offset>=direct_.size() || size>direct_.size()-offset ||
            (offset+size)%direct_.request_alignment()) return;
        if (mode_==2 && !concurrent) return;
        poll();
        int index=layer%Depth;
        Window& w=lanes_[index];
        if (w.pending) { ++busy; return; }
        w={offset,size,0,0};
        int count=(int)std::min<uint64_t>(limit_,(size-1)/Chunk);
        if (calibrated()) count=std::min(count,slices);
        if (!count) return;
        if (mode_==1) count=std::min(count,std::max(1,concurrent+2*(distance_-1)));
        ++trials;
        std::string err;
        for (int j=0;j<count;++j) {
            const uint32_t back=Chunk*(j+1);
            if (!direct_.submit(offset+size-back,end(index)-back,Chunk,(uint64_t)(index*N+j),err)) {
                ++errors; break;
            }
            ++pending_;
            w.pending|=1u<<j;
            bytes+=Chunk;
        }
    }
    // Caller owns the only submission thread. It does not issue more hints
    // while a demand batch can reference these bytes. Outstanding DMA into
    // OTHER parts cannot touch the contiguous, positively confirmed suffix.
    void match(int layer, std::vector<FileReads::Blob>& requests) {
        if (!base_ || requests.empty()) return;
        int index=layer%Depth;
        auto& w=lanes_[index];
        if (!w.length) return;
        for (auto& b:requests) {
            if (b.off!=w.at || b.bytes!=w.length) continue;
            poll();
            ++found;
            int j=0;
            while (j<limit_ && (w.complete & (1u<<j))) ++j;
            if (j) {
                b.tail_bytes=j*Chunk;
                b.tail=end(index)-b.tail_bytes;
                used+=b.tail_bytes;
            } else ++late;
            w.length=0;  // at most one consumer per prediction
            break;
        }
    }
};
} // namespace basalt::core
