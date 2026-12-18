#pragma once
#include "basalt/core/expert_tier.hpp"
#include "prefill_direct_experts.hpp"
#include "prefill_expert_memo.hpp"
#include "progressive_expert_reads.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace basalt::models::deepseek41 {

// Consecutive full chunks well below the sliding-window horizon use only
// the first half of the FFNs. Reuse host slots of the inactive half until
// the final pass needs them again. The immutable file owns both originals.
// The tier is quiescent throughout the lifetime of a long single-slot prompt.
// Entries are detached before use. Only complete, restored bytes get reattached.
class PrefixCache {
    struct Item {
        core::ExpertTier::ColdSlot original;
        uint64_t key = 0, length = 0;
        bool ready = false, dirty = false, restored = false;
        // During the final prefix pass the slot is free for its own
        // original bytes as soon as the last part leaves it.
        bool resident_copy = false, spent = false;
        unsigned parts_left = 0;
        int selected = -1;
        uint64_t source = 0;
        std::mutex lock;
    };
    core::ExpertTier& tier_;
    PrefillDirectExperts& disk_;
    std::vector<std::unique_ptr<Item>> items_;
    // A mixed-precision run may have no equal-size donor in the entire
    // second half. Pack complete prefix reads across adjacent host slots.
    // File I/O still has aligned buffers and reads one intact blob. No tier
    // slot points at these pieces during decode.
    struct Part { Item* owner; size_t at, bytes; };
    struct Record {
        uint64_t key = 0, length = 0;
        bool ready = false;
        std::vector<Part> parts;
        std::mutex lock;
    };
    std::vector<std::unique_ptr<Record>> records_;
    uint64_t capacity_ = 0;
    size_t split_ = 0;
    std::vector<Item*> originals_;
    std::vector<Item*> late_;
    uint64_t late_at_ = 0, late_size_ = 0;
    int selected_count_ = 0, changed_count_ = 0;
    uint64_t bytes_ = 0;
    std::atomic<uint64_t> saved_{0};
    // This queue never changes an expert id. It restores physical bytes to
    // detached storage. The ordinary suffix routing and slot assignment still
    // run unmodified, including any decision to reuse the slot for another id.
    std::mutex qlock_;
    std::condition_variable ready_;
    std::vector<std::thread> workers_;
    std::vector<Item*> pending_;
    size_t cursor_ = 0;
    bool exiting_ = false;
    std::atomic<uint64_t> warm_bytes_{0}, warm_hits_{0}, warm_failed_{0};
    void service() {
        for (;;) {
            Item* q = nullptr;
            {
                std::unique_lock<std::mutex> guard(qlock_);
                ready_.wait(guard,[this]{return exiting_ || cursor_ < pending_.size();});
                if (exiting_) return;
                q = pending_[cursor_++];
            }
            std::lock_guard<std::mutex> g(q->lock);
            if (q->restored || q->selected>=0 || !q->dirty || q->parts_left) continue;
            const auto& o = q->original;
            // A short/failed transfer invalidates the prior prefix bytes.
            // Further prefix consumers must read from the immutable file.
            q->ready = false;
            q->spent = true;
            q->resident_copy = disk_.read(o.offset,(size_t)o.size,o.ptr);
            if (q->resident_copy) warm_bytes_.fetch_add(o.size,std::memory_order_relaxed);
            else warm_failed_.fetch_add(1,std::memory_order_relaxed);
        }
    }
    // Called while holding the item lock. No waiting while holding qlock_.
    void consumed(Item& x) {
        if (!x.parts_left || --x.parts_left) return;
        {
            std::lock_guard<std::mutex> g(qlock_);
            if (exiting_ || workers_.empty()) return;
            pending_.push_back(&x);
        }
        ready_.notify_one();
    }
    void pack(int mode, int n, int count, const std::vector<std::vector<size_t>>& left,
              const std::vector<ProgressiveExpertReads::Piece>& pieces) {
        uint64_t need = 0, end = 0;
        std::vector<uint64_t> sizes(n);
        for (int l=0;l<n;++l) {
            for (size_t i : left[l]) {
                const auto& p=pieces[i];
                if (!p.bytes || (sizes[l] && sizes[l]!=p.bytes)) return;
                sizes[l]=p.bytes;
                need+=p.bytes;
                end=std::max<uint64_t>(end,p.offset+p.bytes);
            }
        }
        // Reserve before detaching any slots. Destruction always restores
        // each original independently, even after a failed first read.
        items_.reserve((size_t)n*count);
        originals_.reserve((size_t)n*count);
        for (int l=2*n-1;l>=n && capacity_<need;--l) {
            for (int i=0;i<count && capacity_<need;++i) {
                auto q=std::make_unique<Item>();
                if (!tier_.detach_cold_slot(l,i,q->original)) continue;
                if (q->original.offset<end || !q->original.size || !q->original.ptr) {
                    tier_.restore_cold_slot(q->original);
                    break;
                }
                capacity_+=q->original.size;
                originals_.push_back(q.get());
                items_.push_back(std::move(q));
            }
        }
        std::sort(originals_.begin(), originals_.end(), [](auto* a, auto* b) {
            return a->original.offset < b->original.offset;
        });
        // Minimize peak remaining read bytes per layer. Lengths are
        // uniform within a layer, but may differ across all 20 layers.
        std::vector<size_t> chosen(n), issued(n);
        std::vector<int> order;
        uint64_t room=capacity_;
        for (;;) {
            int best=-1;
            uint64_t most=0;
            for (int j=0;j<n;++j) {
                const uint64_t remaining=(left[j].size()-chosen[j])*sizes[j];
                if (remaining>most && sizes[j]<=room) { best=j; most=remaining; }
            }
            if (best<0) break;
            ++chosen[best];
            order.push_back(best);
            room-=sizes[best];
        }
        // Earlier FFNs finish first. Group their pieces so the last part
        // of an early slot can be released without waiting for layer 19.
        if (const char* q=std::getenv("BASALT_DEEPSEEK_PP_RESTORE");
            q && q[0]>='1' && q[0]<='4' && !q[1])
            std::sort(order.begin(),order.end());
        size_t at=0, donor=0;
        for (int l:order) {
            const size_t rank=issued[l]++;
            const size_t pos=mode==1 ? left[l].size()-rank-1 :
                                      (rank*left[l].size())/chosen[l];
            const auto& p=pieces[left[l][pos]];
            auto rec=std::make_unique<Record>();
            rec->key=p.offset;
            rec->length=p.bytes;
            size_t size=(size_t)p.bytes;
            while (size) {
                Item* q=items_[donor].get();
                const size_t len=std::min(size,(size_t)q->original.size-at);
                rec->parts.push_back({q,at,len});
                at+=len;
                if (at==q->original.size) { ++donor; at=0; }
                size-=len;
            }
            if (rec->parts.size()>1) ++split_;
            records_.push_back(std::move(rec));
            bytes_+=p.bytes;
        }
        std::sort(records_.begin(),records_.end(),[](const auto& a,const auto& b){
            return a->key<b->key;
        });
    }
    template<typename Load>
    bool cached_read(uint64_t offset, size_t len, uint8_t* dst, Load load) {
        const auto i=std::lower_bound(records_.begin(),records_.end(),offset,
                                      [](const auto& a,uint64_t key){return a->key<key;});
        if (i==records_.end() || (*i)->key!=offset || (*i)->length!=len) return load(offset,len,dst);
        Record& r=**i;
        std::lock_guard<std::mutex> g(r.lock);
        // The first pass loads into a normal aligned ring buffer. It
        // cannot damage other pieces even if the device returns a short read.
        if (!r.ready && !disk_.read(offset,len,dst)) return false;
        std::vector<std::unique_lock<std::mutex>> locks;
        locks.reserve(r.parts.size());
        // Every reader acquires donors in the same order, a tail writer
        // owns only one donor. Never reuse a restored part.
        for (const auto& part:r.parts) {
            locks.emplace_back(part.owner->lock);
            if (part.owner->restored || part.owner->spent) {
                locks.clear();
                return !r.ready || load(offset,len,dst);
            }
        }
        for (const auto& part:r.parts) {
            auto* host=part.owner->original.ptr+part.at;
            if (r.ready) std::memcpy(dst,host,part.bytes);
            else {
                part.owner->dirty=true;
                std::memcpy(host,dst,part.bytes);
            }
            consumed(*part.owner);
            dst+=part.bytes;
        }
        if (r.ready) saved_.fetch_add(len,std::memory_order_relaxed);
        r.ready=true;
        return true;
    }
public:
    PrefixCache(core::ExpertTier& tier, PrefillDirectExperts& disk) : tier_(tier), disk_(disk) {}
    // Start before the last prefix workers issue any reads. Join only
    // after those producers have stopped. Never publish from a worker.
    void start_restore(int count) {
        if (count<1 || count>4 || items_.empty() || !workers_.empty() || exiting_) return;
        for (auto& q:items_) q->parts_left = records_.empty() ? 1u : 0u;
        for (auto& q:records_) for (auto& p:q->parts) ++p.owner->parts_left;
        pending_.reserve(items_.size());
        try {
            for (int i=0;i<count;++i) workers_.emplace_back([this]{service();});
        } catch (...) {
            stop_restore();
            for (auto& q:items_) q->parts_left=0;
        }
    }
    void stop_restore() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> g(qlock_);
            exiting_=true;
        }
        ready_.notify_all();
        for (auto& worker:workers_) worker.join();
        workers_.clear();
        pending_.clear();
    }
    uint64_t prepared() const {return warm_bytes_.load(std::memory_order_relaxed);}
    uint64_t reused() const {return warm_hits_.load(std::memory_order_relaxed);}
    uint64_t failures() const {return warm_failed_.load(std::memory_order_relaxed);}
    // Use a copy only for the exact bytes that were requested. No demand
    // read can be skipped for a reassigned slot or an incomplete transfer.
    bool use_prepared(uint64_t at,uint64_t len,uint8_t* dst) {
        if (!dst || !len || len!=late_size_ || at<late_at_ || (at-late_at_)%len) return false;
        const uint64_t i=(at-late_at_)/len;
        if (i>=late_.size() || !late_[i]) return false;
        Item& q=*late_[i];
        std::lock_guard<std::mutex> guard(q.lock);
        if (!q.resident_copy || q.restored || q.selected>=0 ||
            q.original.offset!=at || q.original.size!=len) return false;
        std::memcpy(dst,q.original.ptr,(size_t)len);
        warm_hits_.fetch_add(len,std::memory_order_relaxed);
        return true;
    }
    // Called after the prefix workers and their last copies have drained. A
    // long prompt uses only its last sliding-window rows at the late FFNs.
    // Associate each detached slot with at most one file job from its OWN
    // layer. Prefer the exact former occupant. For an unused occupant we
    // can keep another routed expert in the same slot instead of issuing
    // another cold read. Nothing is published until finish().
    bool plan_tail(int layer, uint64_t start, uint64_t len,
                   const std::vector<ProgressiveExpertReads::Piece>& jobs,
                   const std::vector<std::vector<int32_t>>& by) {
        if (layer < 20 || layer >= 40 || len == 0 || jobs.empty() || by.size()!=384) return false;
        std::vector<bool> need(384,false);
        for (const auto& j:jobs) {
            if (j.offset<start || j.bytes!=len || (j.offset-start)%len) return false;
            const uint64_t i=(j.offset-start)/len;
            if (i>=384 || need[i] || by[i].empty()) return false;
            need[i]=true;
        }
        late_.assign(384,nullptr);
        late_at_=start; late_size_=len;
        std::vector<Item*> spare;
        for (auto* q:originals_) {
            const auto& o=q->original;
            if (o.layer!=layer) continue;
            if (o.id<0 || o.id>=384 || o.size!=len || o.offset!=start+(uint64_t)o.id*len ||
                q->selected>=0 || q->restored) return false;
            if (need[o.id]) late_[o.id]=q;
            else if (q->dirty) spare.push_back(q);
        }
        std::vector<int> candidates;
        for (int i=0;i<384;++i) if (need[i] && !late_[i]) candidates.push_back(i);
        std::sort(candidates.begin(),candidates.end(),[&](int a,int b) {
            if (by[a].size()!=by[b].size()) return by[a].size()>by[b].size();
            return a<b;
        });
        for (size_t k=0;k<std::min(candidates.size(),spare.size());++k)
            late_[candidates[k]]=spare[k];
        return true;
    }
    // Each id uniquely owns one job. plan_tail's map is read-only until all
    // workers have joined. The caller has successfully read exactly len bytes.
    bool copy_tail(uint64_t at, uint64_t len, const uint8_t* data, bool check) {
        if (!data || !len || len!=late_size_ || at<late_at_ || (at-late_at_)%len) return false;
        const uint64_t i=(at-late_at_)/len;
        if (i>=late_.size()) return false;
        Item* q=late_[i];
        if (!q) return true;
        std::lock_guard<std::mutex> guard(q->lock);
        if (q->restored || q->selected>=0 || q->original.size!=len) return false;
        q->dirty=true;
        const bool same=q->resident_copy && q->original.offset==at;
        q->resident_copy=false;
        if (!same) std::memcpy(q->original.ptr,data,(size_t)len);
        if (check) {
            std::vector<uint8_t> reread((size_t)len);
            if (!disk_.read(at,(size_t)len,reread.data()) ||
                std::memcmp(reread.data(),q->original.ptr,(size_t)len)!=0) return false;
        }
        q->selected=(int)i; q->source=at;
        q->restored=true; q->dirty=false;
        return true;
    }
    void plan(int n, int expert_count, const std::vector<int64_t>& first,
              const std::vector<ProgressiveExpertReads::Piece>& pieces, const PrefillExpertMemo* memo) {
        if (!items_.empty() || first.size() != (size_t)n + 1 || first[n] != (int64_t)pieces.size()) return;
        items_.reserve(pieces.size());
        originals_.reserve(pieces.size());
        // A mixed precision layout need not pair equal sizes in mirrored layers.
        // Assign one intact blob per available slot, never spanning two slots.
        // Prefer the tightest fit, breaking ties in favour of layers with more
        // disk work remaining. The final pass always restores the full donor.
        if (pieces.empty()) return;
        std::vector<std::vector<size_t>> left((size_t)n);
        for (int layer = 0; layer < n; ++layer) {
            left[layer].reserve((size_t)(first[layer + 1]-first[layer]));
            for (int64_t i = first[layer]; i < first[layer+1]; ++i)
                if (!memo || !memo->contains(pieces[(size_t)i].offset))
                    left[layer].push_back((size_t)i);
        }
        if (const char* mode=std::getenv("BASALT_DEEPSEEK_PP_PACK_PREFIX");
            n==20 && expert_count==384 && mode && (*mode=='1' || *mode=='2') && !mode[1]) {
            pack(*mode-'0',n,expert_count,left,pieces);
            return;
        }
        for (int src = 2*n-1; src >= n; --src) {
            int id = 0;
            while (id < expert_count && items_.size() < pieces.size()) {
                auto q = std::make_unique<Item>();
                while (id < expert_count && !tier_.detach_cold_slot(src, id++, q->original)) {}
                if (!q->original.ptr) break;
                int layer = -1;
                uint64_t fit = 0;
                for (int l = 0; l < n; ++l) {
                    if (left[l].empty()) continue;
                    const auto size = pieces[left[l].back()].bytes;
                    if (size && size <= q->original.size && (size > fit ||
                        (size == fit && layer >= 0 && left[l].size() > left[layer].size()))) {
                        layer = l;
                        fit = size;
                    }
                }
                if (layer < 0 || q->original.offset <= pieces.back().offset) {
                    tier_.restore_cold_slot(q->original);
                    break;
                }
                const auto& p = pieces[left[layer].back()];
                left[layer].pop_back();
                q->key = p.offset;
                q->length = p.bytes;
                bytes_ += p.bytes;
                originals_.push_back(q.get());
                items_.push_back(std::move(q));
            }
        }
        std::sort(items_.begin(), items_.end(), [](const auto& a,const auto& b) {
            return a->key < b->key;
        });
        std::sort(originals_.begin(), originals_.end(), [](auto* a, auto* b) {
            return a->original.offset < b->original.offset;
        });
    }
    template<typename Load>
    bool read(uint64_t offset, size_t len, uint8_t* dst, Load load) {
        if (items_.empty()) return load(offset, len, dst);
        if (!records_.empty() && offset<=records_.back()->key)
            return cached_read(offset,len,dst,load);
        if (records_.empty() && !capacity_ && offset <= items_.back()->key) {
            auto i = std::lower_bound(items_.begin(), items_.end(), offset,
                        [](const auto& q, uint64_t key) { return q->key < key; });
            if (i == items_.end() || (*i)->key != offset || (*i)->length != len)
                return load(offset, len, dst);
            Item& x = **i;
            std::lock_guard<std::mutex> g(x.lock);
            if (x.restored || x.spent) return load(offset, len, dst);
            if (!x.ready) {
                x.dirty = true;
                if (!disk_.read(offset, len, x.original.ptr)) return false;
                x.ready = true;
            } else saved_.fetch_add(len, std::memory_order_relaxed);
            std::memcpy(dst, x.original.ptr, len);
            consumed(x);
            return true;
        }
        if (!load(offset, len, dst)) return false;
        // The last pass reads the detached experts by their usual file paths.
        // Repopulate the tier as these reads pass through the host ring.
        if (offset >= originals_.front()->original.offset) {
            auto i = std::lower_bound(originals_.begin(), originals_.end(), offset,
                        [](const auto* q, uint64_t key) { return q->original.offset < key; });
            if (i != originals_.end() && (*i)->original.offset == offset && (*i)->original.size == len) {
                Item& x = **i;
                std::lock_guard<std::mutex> g(x.lock);
                if (x.selected >= 0) return true;
                x.resident_copy=false;
                std::memcpy(x.original.ptr, dst, len);
                x.restored = true;
                x.dirty = false;
            }
        }
        return true;
    }
    // Called only after all workers have joined. A cancelled prompt may not
    // have executed the final pass. A failed restore leaves a safe file miss.
    int finish(int& cold) {
        stop_restore();
        int failed = 0;
        cold = 0;
        for (auto& q : items_) {
            auto o = q->original;
            if (q->selected >= 0 && q->restored && !q->dirty) {
                ++selected_count_;
                changed_count_+=o.id!=q->selected;
                o.id=q->selected;
                o.offset=q->source;
            }
            if (q->dirty && !q->resident_copy) {
                ++cold;
                if (!disk_.read(o.offset, (size_t)o.size, o.ptr)) { ++failed; continue; }
            }
            if (!tier_.restore_cold_slot(o)) ++failed;
        }
        records_.clear();
        items_.clear();
        originals_.clear();
        late_.clear();
        return failed;
    }
    uint64_t saved() const { return saved_.load(std::memory_order_relaxed); }
    uint64_t bytes() const { return bytes_; }
    uint64_t capacity() const { return capacity_; }
    size_t split() const { return split_; }
    size_t cached() const { return records_.size(); }
    size_t size() const { return items_.size(); }
    int tail_count() const { return selected_count_; }
    int changed_count() const { return changed_count_; }
    ~PrefixCache() {
        if (!items_.empty()) { int cold; (void)finish(cold); }
    }
};
} // namespace basalt::models::deepseek41
