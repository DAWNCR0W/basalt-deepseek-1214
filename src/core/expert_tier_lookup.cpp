// src/core/expert_tier_lookup.cpp - the routed-expert tiers' work of a token: the landing of the copies in flight, the
// lookup of a layer's picks, the CPU rows, and the claims, fetches and promotions of copies.
#include "basalt/core/expert_tier.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::discardable_replica(int l,int e) const {
    const size_t ix=(size_t)l*n_expert_+e;
    const int slot=res_[ix];
    if (slot<0 || ram_idx_[ix]<0 || slot<base_slots() || ext_per_layer_<=0 ||
        slot<base_slots()+ext_offset(l) || slot>=base_slots()+ext_offset(l)+ext_count(l) ||
        (size_t)slot>=owner_.size() || busy_[(size_t)slot] || owner_[(size_t)slot]!=e) return false;
    return ram_idx_[ix]!=spare_[(size_t)l] && ram_idx_[ix]<=layer_cover_[(size_t)l];
}

// All device copies have landed. Make the short-prompt starting set as wide
// as the union of RAM and device storage, using the same rule as read_misses.
// This runs once at attach, never while an inference stream can use the RAM.
bool ExpertTier::seed_distinct(std::string& err) {
    if (n_layers_!=40 || n_expert_!=384 || s_.top_k!=6 || !hazard_ || homes_.main<=0 ||
        ds_exclusive()!=1 || !reads_.is_open() || !reads_.unbuffered() || !peers_.empty() ||
        !base_cap_.empty() || any_per_expert() || !std::getenv("BASALT_DEEPSEEK_EMBEDDED_EXPERTS")) return true;
    const auto setting=[](const char* name) {
        if (const char* v=std::getenv(name))
            for (int k:{4,8,12,16,20,24,28,32,40,48,64,80,96,112,128,144,160}) if (std::to_string(k)==v) return k;
        return 0;
    };
    recycle_count_=setting("BASALT_DEEPSEEK_PP_RECYCLE");
    const int cap=setting("BASALT_DEEPSEEK_SEED_DISTINCT");
    if (!cap || ext_per_layer_<=0) return true;
    settle();
    if (!pending_.empty() || !queue_.empty() || reads_.busy()) return true;
    int places=0;
    std::vector<FileReads::Blob> reads;
    for(int l=0;l<n_layers_;++l) {
        if (!ram_compact_.empty() && ram_compact_[(size_t)l]) continue;
        const auto base=(size_t)l*n_expert_;
        std::vector<int> supply,need;
        for(int k=0;k<n_expert_;++k) {
            const int e=ranked(l,k);
            if(s_.layers[l].fixed(e))continue;
            if (discardable_replica(l,e)) supply.push_back(e);
            else if (res_[base+e]<0 && !pinned(l,e)) need.push_back(e);
        }
        const auto n=std::min({supply.size(),need.size(),(size_t)cap});
        for (size_t i=0;i<n;i+=6) {
            reads.clear();
            const auto stop=std::min(n,i+6);
            for (size_t k=i;k<stop;++k) {
                const auto src=need[k],old=supply[k];
                const auto bytes=blob_bytes_at(l,src);
                if (bytes!=blob_bytes_at(l,old) || bytes!=s_.layers[(size_t)l].blob_bytes ||
                    !discardable_replica(l,old) || !ram_ptr(l,old)) {
                    err="bad seed cache assignment";return false;
                }
                reads.push_back({blob_off_at(l,src),bytes,ram_ptr(l,old)});
            }
            reads_.start(reads);
            if (!reads_.wait(err)) return false;
            for (size_t k=i;k<stop;++k) {
                ram_idx_[base+need[k]]=ram_idx_[base+supply[k]];
                ram_idx_[base+supply[k]]=-1;
                ++places;
            }
        }
    }
    basalt::log::info(s_.area.c_str(),"exclusive startup retained %d additional experts",places);
    return true;
}
const uint8_t* ExpertTier::blob_of(int layer, int e) const {
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    if (r >= 0) return ram_ptr(layer, e);
    return file_.data() ? file_.data() + blob_off_at(layer, e) : nullptr;
}

const uint8_t* ExpertTier::slot_ptr(int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot < nb) return cache_.device_slot(phys_.empty() ? slot : phys_[(size_t) slot]);
    return ext_.device_slot((int32_t) (slot - nb));
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    res_[in] = p.slot;
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    if (p.out >= 0) {   // the home that left has its RAM place, and the one that came gives its own up
        ram_idx_[(size_t) p.layer * n_expert_ + p.out] = p.place;
        spare_[(size_t) p.layer] = ram_idx_[in];
        ram_idx_[in] = -1;
    }
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
    core::PeerExperts* p = peer_for(m.layer);   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    ram_idx_[base + m.out] = m.place;
    spare_[(size_t) m.layer] = ram_idx_[base + m.in];
    ram_idx_[base + m.in] = -1;
}

// A layer's copies were claimed after its last lookup and before anything else reads its places: they land together,
// in the order they were claimed, before its next lookup.
void ExpertTier::land(int layer) {
    issue(layer, 0);
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (p.layer != layer) {
            pending_[keep++] = p;
            continue;
        }
        if (exchange_ && !exchange_->await(p.event)) continue;
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    std::string err;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer) {
            peer_moves_[keep++] = m;
            continue;
        }
        peer_for(m.layer)->read_until(m.in_mark, err);
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    issue(-1, kAllPieces);
    for (const Pending& p : pending_) {
        if (exchange_ && !exchange_->await(p.event)) continue;
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land_all layer %d sync: %s", p.layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    std::string err;
    for (const auto& p : peers_) p->read_wait(err);
    for (const PeerMove& m : peer_moves_) apply(m);
    peer_moves_.clear();
}

void ExpertTier::settle() {
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    land_all();
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 3>{
             {{"copy", copy_stream_}, {"out", out_stream_}, {"fetch", fetch_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier settle %s sync: %s", name, cudaGetErrorString(ce));
    }
}

void ExpertTier::begin_token(int n_tokens) {
    if (!retention_.empty() && core::policy::crosses(token_, (uint64_t)n_tokens, retain_half_))
        for (auto& v : retention_) v.freq >>= 1;
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) s_.victim_half_life))
        for (uint16_t& u : looks_) u >>= 1;
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    std::fill(looks_.begin(), looks_.end(), (uint16_t) 0);
    refill_pending_=false;
    std::fill(refill_score_.begin(),refill_score_.end(),0.f);
}

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    land(layer);
    if (exchange_ && exchange_->failed()) { err=s_.name+": asynchronous expert copy failed";return false; }
    const uint64_t now = ++tick_;
    basalt::core::ds_route_trace(1, layer, k, ids);
    lk.k = k;
    lk.direct = 0;
    if (reads_.is_open() && !read_misses(layer, ids, k, lk.reading, err)) return false;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.fetched[i] = false;
        lk.dropped[i] = e == -1 && route_tail_skip_ > 0;
        if (lk.dropped[i]) {
            lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
            continue;
        }
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        if(const auto* data=s_.layers[layer].fixed(e)) {
            lk.dev[i]=data;
            lk.host[i]=nullptr;
            lk.peer[i]=nullptr;
            ++hits_;continue;
        }
        const size_t idx = (size_t) layer * n_expert_ + e;
        stamp_[idx] = now;
        if (hazard_) hazard_->touch(hazard_state_[idx], hazard_time(layer));
        if (demand_) demand_->touch(demand_state_[idx], token_);
        if (!retention_.empty()) {
            auto& v = retention_[idx];
            v.gap = v.last ? token_ - v.last : ~uint64_t(0);
            v.last = token_;
            if (v.freq < 255) ++v.freq;
        }
        map_.note(layer, e);
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        const int32_t s = res_[idx];
        lk.peer[i] = nullptr;
        if (s >= 0) {
            lk.dev[i] = slot_ptr(s);
            lk.host[i] = nullptr;
            ++hits_;
        } else if (!peers_.empty() && (lk.peer[i] = peer_for(layer)->slot_ptr(layer, e))) {
            lk.dev[i] = nullptr;
            lk.host[i] = nullptr;
            ++peer_hits_;
        } else {
            lk.dev[i] = nullptr;
            lk.host[i] = blob_of(layer, e);
            if (!lk.host[i]) { err = s_.name + ": no backing for an expert"; return false; }
            lk.again[i] = s_.admit_uses > 0 ? core::policy::count_use(uses_[idx], s_.admit_uses)
                                            : core::policy::repeat_miss(last_miss_[idx], token_, core::policy::kPromoteWindow);
            ++(core::policy::file_lookup(pinned(layer, e), lk.reading[i]) ? file_hits_ : ram_hits_);
            last_miss_[idx] = token_ + 1;
            ++cpu_;
        }
    }
    return true;
}

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = device_;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<CardSlots> out{{dev, slots(), (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes())}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l)
        n += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                 ? ram_compact_span_[(size_t) l]
                 : (uint64_t) (layer_cover_[(size_t)l] + 1) * s_.layers[(size_t) l].blob_bytes;
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    pair_home.clear();
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            const Source s = locate(l, e);
            pair_home.push_back((uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File));
        }
    map_.take(lookups);
}

int ExpertTier::forecast_distance() const {
    return forecast_ ? forecast_->distance() : 0;
}
int ExpertTier::forecast_horizons() const {
    return forecast_ && forecast_->calibrated() ? forecast_->horizons() : 0;
}
void ExpertTier::forecast(int layer,const float* scores,int concurrent) {
    if (!forecast_ || layer<0 || layer>=n_layers_ || reads_.busy()) return;
    float physical[384];
    const auto& q=s_.layers[layer];
    if(!q.physical.empty()) {
        if(forecast_->calibrated()||!scores)return;
        for(int i=0;i<384;++i) physical[q.physical[i]]=scores[i];
        scores=physical;
    }
    if (forecast_->calibrated()) {
        auto c=forecast_->propose(layer,scores,concurrent,token_,[&](int l,int e){
            const size_t ix=(size_t)l*n_expert_+e;
            return res_[ix]<0 && ram_idx_[ix]<0;
        });
        if (c.expert>=0) forecast_->hint(c.layer,blob_off_at(c.layer,c.expert),blob_bytes_at(c.layer,c.expert),
                                         concurrent,c.slices);
        return;
    }
    int e=forecast_->select(scores,[&](int i) {
        if(q.fixed(i))return false;
        const size_t ix=(size_t)layer*n_expert_+i;
        return res_[ix]<0 && ram_idx_[ix]<0;
    });
    if (e>=0) forecast_->hint(layer,blob_off_at(layer,e),blob_bytes_at(layer,e),concurrent);
}
ExpertTier::Source ExpertTier::locate(int layer, int e) const {
    Source r;
    if(const auto* data=s_.layers[layer].fixed(e)){r.dev=data;return r;}
    const int32_t s = res_[(size_t) layer * n_expert_ + e];
    if (s >= 0) {
        r.dev = slot_ptr(s);
        return r;
    }
    if (!peers_.empty()) r.peer = peer_for(layer)->slot_ptr(layer, e);
    if (!r.peer && pinned(layer, e)) r.pinned = blob_of(layer, e);
    return r;
}

bool ExpertTier::detach_cold_slot(int layer, int e, ColdSlot& out) {
    if (!reads_.is_open() || !peers_.empty() || !pending_.empty() || !queue_.empty() ||
        layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_ || has_per_expert(layer) ||
        (!ram_compact_.empty() && ram_compact_[(size_t) layer]) || !pinned(layer, e)) return false;
    const size_t ix = (size_t) layer * n_expert_ + e;
    const int32_t r = ram_idx_[ix];
    if (res_[ix] >= 0 || r == spare_[(size_t) layer] || r > layer_cover_[(size_t) layer]) return false;
    out = {layer, e, r, blob_off_at(layer, e), blob_bytes_at(layer, e), ram_ptr(layer, e)};
    ram_idx_[ix] = -1;
    return true;
}

bool ExpertTier::restore_cold_slot(const ColdSlot& s) {
    if (s.layer < 0 || s.layer >= n_layers_ || s.id < 0 || s.id >= n_expert_ ||
        s.slot < 0 || s.slot > layer_cover_[(size_t) s.layer] ||
        s.slot == spare_[(size_t) s.layer] || s.size != blob_bytes_at(s.layer, s.id) ||
        s.offset != blob_off_at(s.layer, s.id) ||
        s.ptr != ram_[(size_t) s.layer] + (size_t) s.slot * s.size) return false;
    const size_t base = (size_t) s.layer * n_expert_;
    if (ram_idx_[base + s.id] >= 0) return false;
    for (int q = 0; q < n_expert_; ++q)
        if (ram_idx_[base + q] == s.slot) return false;
    ram_idx_[base + s.id] = s.slot;
    return true;
}

// True, already computed prompt rows can prime the cache predictor before
// the first decode. Each score vector stays paired with its real six IDs.
void ExpertTier::observe_evidence(int layer,const int32_t* ids,const float* scores,int available) {
    if (!reuse_ || !reuse_->learned() || !evidence_rows_ || available<=0 || available>evidence_rows_ ||
        (unsigned)layer>=40u || n_layers_!=40 || n_expert_!=384 || s_.top_k!=6 || !scores || !ids) return;
    const uint64_t start=reuse_->rows();
    for (int i=0;i<available;++i)
        reuse_->update(layer,scores+(size_t)i*384,ids+(size_t)i*6);
    evidence_seen_+=reuse_->rows()-start;
    // The portable HTTP host can shut down before destruction of the tier.
    // Emit the cumulative prompt count at both possible Flash cut points.
    if (layer==19 || layer==39)
        basalt::log::info(s_.area.c_str(),"prompt cache samples %llu",(unsigned long long)evidence_seen_);
    if (reuse_->rows()-start!=(uint64_t)available || !evidence_blend_ || !refill_window_ || !refill_pending_) return;
    const size_t base=(size_t)layer*384;
    const float mix=evidence_blend_==1?.35f:(evidence_blend_==2?.70f:1.f);
    for (int i=0;i<384;++i) {
        float& y=refill_score_[base+i];
        if (!(y>0.f)) continue;
        const float z=std::min(9.f,std::max(-12.f,reuse_->host(base+i)));
        y=std::exp((1.f-mix)*std::log(y)+mix*z);
    }
}

void ExpertTier::observe_prompt(int layer, const int32_t* ids, int rows, int k) {
    if ((!prompt_history_ && !refill_window_) || !hazard_ || n_layers_ != 40 || n_expert_ != 384 || k != 6 ||
        (unsigned)layer >= 40u || !ids || rows<=0) return;
    const size_t base=(size_t)layer*n_expert_;
    if (refill_window_) {
        int count[384]{};
        const int n=std::min(refill_window_,rows);
        for(int t=rows-n;t<rows;++t) for (int j=0;j<k;++j) {
            const int e=ids[(size_t)t*k+j];
            if ((unsigned)e>=384u) return;
            ++count[e];
        }
        for (int r=0;r<n_expert_;++r) {
            const int e=ranked(layer,r);
            const float x=1.f+96.f*(float)count[e]/n;
            refill_score_[base+e]=(refill_power_==1 ? x : (refill_power_==2 ? x*x : x*x*x))/(r+8.f);
        }
        refill_pending_=true;
    }
    if (!prompt_history_) return;
    // Optional evidence for the decode placement counters, from an already executed
    // prompt suffix. Only counts change here. Neither selected IDs nor weights move.
    struct PrefillUsage {
        int divisor=0,weight=0;
        PrefillUsage(){
            int d=0,w=0;
            char rest=0;
            const char* p=std::getenv("BASALT_DEEPSEEK_PREFILL_USAGE");
            if (p && std::sscanf(p,"%d,%d%c",&d,&w,&rest)==2 && d>=0 && d<=16 && w>=0 && w<=40) {
                divisor=d; weight=w;
            }
        }
    };
    static const PrefillUsage policy;
    std::array<int,384> counts{};
    const bool learn=(policy.divisor || policy.weight) && reads_.is_open() && peers_.empty() &&
                     uses_.size()==384*40 && looks_.size()==384*40;
    for (int i=std::max(0,rows-prompt_history_); i<rows; ++i) {
        const uint64_t t=token_+(++prompt_clock_[layer]);
        for(int j=0; j<k; ++j) {
            const int e=ids[(size_t)i*k+j];
            if ((unsigned)e<384u) {
                hazard_->touch(hazard_state_[base+e],t);
                if (learn)++counts[e];
            }
        }
    }
    if (learn) {
        const int threshold=s_.admit_uses>0?s_.admit_uses:core::policy::kPromoteUses;
        for(int e=0;e<384;++e){
            const int q=std::min(counts[e],120),d=policy.divisor;
            if(d)looks_[base+e]=(uint16_t)(d==1?q:std::min(5,(q+d-1)/d));
            if(policy.weight && threshold>1)
                uses_[base+e]=(uint16_t)std::min(threshold-1,int(uses_[base+e])+(q*policy.weight+3)/4);
        }
    }
}

void ExpertTier::prompt_admissions(int layer, const int32_t* ids, int rows, int k, int maximum, std::vector<int>& victims) {
    victims.clear();
    if (maximum <= 0 || rows > 4096 || rows <= 0 || !reads_.is_open() || reads_.busy() ||
        !peers_.empty() || !pending_.empty() || !queue_.empty() || n_expert_ != 384 || k != 6 ||
        layer < 0 || layer >= n_layers_ || has_per_expert(layer) ||
        (!ram_compact_.empty() && ram_compact_[(size_t)layer])) return;
    const size_t base = (size_t)layer * n_expert_;
    int score[384]{};
    for (int i = 0; i < rows*k; ++i) {
        const int q = ids[i];
        if (q < 0 || q >= 384) return;
        const int age = rows - i/k;
        score[q] += 1 + (age <= 64 ? 2 : 0) + (age <= 16 ? 2 : 0);
    }
    std::vector<std::pair<int,int>> take;
    std::vector<int> give;
    for (int r = n_expert_ - 1; r >= 0; --r) {
        const int q = ranked(layer,r);
        if(s_.layers[layer].fixed(q))continue;
        if (!score[q]) {
            if (pinned(layer,q) && res_[base+q] < 0) give.push_back(q);
        } else if (res_[base+q] < 0 && !pinned(layer,q)) {
            take.emplace_back(-64 * score[q] + r/6, q);
        }
    }
    std::sort(take.begin(), take.end());
    if (hazard_ && prompt_history_) {
        const uint64_t t=hazard_time(layer)+1;
        std::stable_sort(give.begin(),give.end(),[&](int a,int b){
            const float x=hazard_->score(hazard_state_[base+a],t);
            const float y=hazard_->score(hazard_state_[base+b],t);
            return x==y ? stamp_[base+a]<stamp_[base+b] : x<y;
        });
    } else {
        std::stable_sort(give.begin(), give.end(), [&](int a, int b){return stamp_[base+a] < stamp_[base+b];});
    }
    // In this short-prompt path locate() always uses a valid device copy
    // first. The RAM version below cannot be the source of an in-flight copy.
    if (recycle_count_ && !take.empty() && ext_per_layer_>0) {
        std::vector<int> copies;
        for (int r=0;r<n_expert_;++r) {
            const int e=ranked(layer,r);
            if (discardable_replica(layer,e)) copies.push_back(e);
        }
        std::stable_sort(copies.begin(),copies.end(),[&](int a,int b) {return score[a]>score[b];});
        if ((int)copies.size()>recycle_count_) copies.resize((size_t)recycle_count_);
        give.insert(give.begin(),copies.begin(),copies.end());
    }
    const size_t n = std::min({(size_t)maximum,take.size(),give.size()});
    if (n == 0) return;
    victims.assign(384,-1);
    for (size_t i=0; i<n; ++i) victims[(size_t)take[i].second] = give[i];
}

bool ExpertTier::admit_prompt_copy(int layer, int e, int replaced, const uint8_t* data, uint64_t bytes) {
    if (!data || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_ ||
        replaced < 0 || replaced >= n_expert_ || !pending_.empty() || !queue_.empty() || reads_.busy() ||
        !pinned(layer,replaced) || pinned(layer,e) || bytes != blob_bytes_at(layer,e) ||
        bytes != blob_bytes_at(layer,replaced)) return false;
    const size_t base = (size_t)layer * n_expert_;
    if (res_[base+e] >= 0 || (res_[base+replaced]>=0 &&
        (!recycle_count_ || !discardable_replica(layer,replaced)))) return false;
    const int index = ram_idx_[base+replaced];
    if (index < 0 || index > layer_cover_[(size_t)layer] || index == spare_[(size_t)layer]) return false;
    std::memcpy(ram_ptr(layer,replaced), data, (size_t)bytes);
    ram_idx_[base+replaced] = -1;
    ram_idx_[base+e] = index;
    stamp_[base+e] = ++tick_;
    const uint64_t use = std::max<uint64_t>(1,token_);
    if (hazard_ && !prompt_history_) hazard_->touch(hazard_state_[base+e],use);
    if (demand_) demand_->touch(demand_state_[base+e],use);
    if (!retention_.empty()) {
        auto& p = retention_[base+e];
        p.gap = p.last ? use - p.last : ~uint64_t(0);
        p.last = use;
        if (p.freq < 255) ++p.freq;
    }
    return true;
}

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || homes_.file > 0) return blob_of(layer, e);
    return nullptr;
}

bool ExpertTier::all_on_main() const {
    if (n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty()) return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (slots() < (int64_t) total || res_.size() < total) return false;
    for (size_t i = 0; i < total; ++i)
        if (res_[i] < 0) return false;
    return true;
}

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, nullptr, nullptr, nullptr, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
        cpu_jobs_[n].blob = lk.host[i];
        cpu_jobs_[n].nt = 1;
        cpu_jobs_[n].nact[0] = act_;
        cpu_jobs_[n].out[0] = rows + (size_t) i * (size_t) s_.n_embd;
        ++n;
    }
    if (!n) {
        cpu_batch_active_ = false;
        return;
    }
    kernels::cpu::native_quant_act(f, x, act_);
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
}

void ExpertTier::start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading) {
    int start[kMaxK + 1], tok[kMaxK * kMaxWindow], row[kMaxK * kMaxWindow];
    int e = 0;
    for (int i = 0; i < lk.k; ++i) {
        start[i] = e;
        for (int j = 0; j < use[i].nt; ++j, ++e) {
            tok[e] = use[i].tok[j];
            row[e] = use[i].row[j];
        }
    }
    start[lk.k] = e;
    start_cpu_rows(layer, x, lk, start, tok, row, rows, reading);
}

void ExpertTier::start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, start, tok, row, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    bool quantized[kMaxRows] = {};
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % kernels::cpu::MAXT == 0) {   // a job takes MAXT rows: the expert's next rows start another
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                ++n;
            }
            kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
            const int t = tok[j];
            if (!quantized[t]) {
                kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                quantized[t] = true;
            }
            jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
            jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
            ++jb.nt;
        }
    }
    cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n);
}

// v8: a layer whose experts have types of their own.  Experts that share the same activation format and kernel family
// (e.g. all PAIR1 bitrates on an STQ layer) run together in ONE asynchronous pool batch via per-job `ExpertJobMulti::fmt`,
// eliminating synchronous host waits between bitrates so CPU work fully overlaps GPU execution.
void ExpertTier::cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                   float* rows, bool reading) {
    const size_t n_embd = (size_t) s_.n_embd;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool done[kMaxK] = {};
    cpu_batch_active_ = false;
    auto is_exl3_fam = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    for (int i0 = 0; i0 < lk.k; ++i0) {
        if (done[i0] || lk.dev[i0] || lk.peer[i0] || lk.dropped[i0] || lk.reading[i0] != reading) continue;
        // Only if a layer genuinely mixes incompatible activation formats (e.g. GGUF + STQ) do we finish the previous batch.
        if (cpu_batch_active_) {
            cpu_batch_active_ = false;
            pool_->finish_split_multi_native();
        }
        const kernels::cpu::NativeFmt& f = fmt_at_[base + (size_t) lk.experts[i0]];
        const bool fam0 = is_exl3_fam(f.gu_type);
        bool quantized[kMaxRows] = {};
        int n = 0;
        for (int i = i0; i < lk.k; ++i) {
            if (done[i] || lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
            const kernels::cpu::NativeFmt& fi = fmt_at_[base + (size_t) lk.experts[i]];
            if (fi.gu_act != f.gu_act || is_exl3_fam(fi.gu_type) != fam0) continue;
            done[i] = true;
            if (start == nullptr) {
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                cpu_jobs_[n].fmt = &fi;
                cpu_jobs_[n].nt = 1;
                cpu_jobs_[n].nact[0] = act_;
                cpu_jobs_[n].out[0] = rows + (size_t) i * n_embd;
                ++n;
                continue;
            }
            for (int j = start[i]; j < start[i + 1]; ++j) {
                if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                    if (n == kMaxJobs) break;
                    cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                    cpu_jobs_[n].blob = lk.host[i];
                    cpu_jobs_[n].fmt = &fi;
                    ++n;
                }
                kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
                const int t = tok[j];
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
                jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
                ++jb.nt;
            }
        }
        if (start == nullptr && n > 0) kernels::cpu::native_quant_act(f, x, act_);
        if (n > 0) cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
    }
}

void ExpertTier::finish_cpu() {
    const bool had_cpu = cpu_batch_active_;
    if (cpu_batch_active_) {
        cpu_batch_active_ = false;
        pool_->finish_split_multi_native();
    }
    if (!fetch_active_.exchange(false, std::memory_order_acquire) || !had_cpu) return;
    const cudaError_t q = fetch_main_ ? cudaEventQuery(fetch_ev_) : cudaSuccess;   // never a sync: the bus may still be copying
    const bool peer_busy = fetch_peer_ && fetch_peer_->fetch_busy();
    if (q == cudaSuccess || q == cudaErrorNotReady) {
        // the CPU share just joined: either PCIe link still busy says the bus share was too big, both idle says it was small.
        // Only a layer that ran a CPU batch beside the bus measures anything: with every miss on the bus the query says
        // busy no matter how the split performs.
        const bool bus_busy = (q == cudaErrorNotReady) || peer_busy;
        const int reg = core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed));
        const float cur = bus_share_[reg].load(std::memory_order_relaxed);
        const uint32_t obs = bus_obs_[reg].fetch_add(1, std::memory_order_relaxed);
        bus_share_[reg].store(core::policy::update_bus_share(cur, bus_busy, obs), std::memory_order_relaxed);
    }
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    float best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const size_t base = (size_t) layer * n_expert_;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (!looks_.empty()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const float lk = empty ? 0.f : (float)looks_[base + o]+(reuse_ ? reuse_->device(base+o) : 0.f);
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_looks = lk;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st;
                best_cap = cap;
                best_empty = empty;
                slot = (int32_t) s;
            }
        }
    };
    if (homes_.main == 0 || (homes_too && spare_[(size_t) layer] >= 0))
        scan(base_lo_[(size_t) layer], live_n(layer));
    if (ext_per_layer_) scan(base_slots() + ext_offset(layer), ext_count(layer));
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0 || spare_[(size_t) layer] < 0) return false;
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    uint64_t oldest = ~0ull;
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const uint64_t st = stamp_[base + peer_owner_[(size_t) s]];
        if (st != tick_ && st < oldest) {   // not in use by this very lookup
            oldest = st;
            slot = (int32_t) s;
        }
    }
    uint64_t on_main = ~0ull;
    oldest_slot(layer, /*homes_too=*/true, on_main);
    // the second card computes an expert ~3.6x slower than the main card: a promotion goes there only when what it
    // replaces has gone unused well longer than the main card's oldest
    if (slot < 0 || oldest + core::policy::kPeerMoveAge >= on_main) return false;
    const int32_t place = spare_[(size_t) layer];
    spare_[(size_t) layer] = -1;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : slot_stride;
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, layer, (int) (slot - (int64_t) layer * homes_.peer));
    peer_moves_.push_back({layer, e, out_e, local, place, ram_[(size_t) layer] + (size_t) place * slot_stride, src,
                           in_bytes, out_bytes});
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later) {
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const bool fixed_home = homes_.main > 0 && slot < base_slots();
    if (fixed_home && spare_[(size_t) layer] < 0) return -1;   // compact RAM has no swap spare; homes stay pinned
    const int32_t o = owner_[(size_t) slot];
    // For an evicted extension entry that has given up its DRAM slot, preserve the bytes in
    // the per-layer swap slot if available. Otherwise its copy on disk remains authoritative.
    const bool home = fixed_home ||
        (ds_exclusive() == 1 && o >= 0 && slot >= base_slots() && reads_.is_open() && !pinned(layer, o) &&
         spare_[(size_t) layer] >= 0 && pinned(layer, e) && peers_.empty() && !has_per_expert(layer));
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : slot_stride;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    int32_t place = -1;
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len; off += piece)
            cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    if (home) {   // the home's bytes first: the stream keeps the order
        place = spare_[(size_t) layer];
        spare_[(size_t) layer] = -1;
    }
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place}, dst, src,
                 home ? ram_[(size_t) layer] + (size_t) place * slot_stride : nullptr, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(ram_[(size_t) layer] + (size_t) place * slot_stride, dst, home_bytes, cudaMemcpyDeviceToHost);
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    if (exchange_ && !queue_.empty() && window_tokens_.load(std::memory_order_relaxed)==1) {
        size_t left=0;
        for(const auto& q:queue_) {
            bool sent=false;
            const size_t l=(size_t)q.p.layer, ev=(size_t)q.p.event;
            if (!q.off && !q.home_off && l<ram_pins_.size() && !has_per_expert((int)l)) {
                const auto lo=reinterpret_cast<uintptr_t>(ram_[l]);
                const uint64_t bound=ram_pins_[l].registered_bytes;
                const auto guest=[&](const uint8_t* p,uint64_t n) {
                    return n>bound || reinterpret_cast<uintptr_t>(p)-lo>bound-n;
                };
                const bool pageable=guest(q.src,q.bytes) || (q.home_to && guest(q.home_to,q.home_bytes));
                sent=exchange_->send({q.dst,q.home_to,q.src,q.bytes,q.home_bytes,
                                      out_events_[ev],events_[ev],(int)ev,pageable},main);
            }
            if (sent) pending_.push_back(q.p);
            else queue_[left++]=q;
        }
        queue_.resize(left);
    }
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = left && cudaEventRecord(gap_ev_, main) == cudaSuccess;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto piece = [&](PeerMove& m) {
        if (m.out_off < m.out_bytes) {
            peer_for(m.layer)->slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off));
            m.out_off += P;
            return;
        }
        peer_for(m.layer)->slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off));
        m.in_off += P;
        if (m.in_off >= m.in_bytes) m.in_mark = peer_for(m.layer)->mark_in();   // that card's own mark
    };
    for (PeerMove& m : peer_moves_)
        if (m.layer == layer)
            while (m.in_off < m.in_bytes) piece(m);
    for (size_t i = 0; i < peer_moves_.size() && pieces > 0; ++i)
        for (PeerMove& m = peer_moves_[i]; m.in_off < m.in_bytes && pieces > 0; --pieces) piece(m);
}

void ExpertTier::issue(int layer, int pieces) {
    if (gap_marked_) {
        cudaStreamWaitEvent(copy_stream_, gap_ev_, 0);
        cudaStreamWaitEvent(out_stream_, gap_ev_, 0);
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (layer_card_[(size_t) m.layer] == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) issue_peer(layer, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
    if (queue_.empty()) return;
    const uint64_t P = core::policy::kPieceBytes;
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. The home's bytes go out on a stream of their own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes) return;
        cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.home_bytes - q.home_off, cudaMemcpyDeviceToHost, out_stream_);
        cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_);   // out already; the pieces in overwrite it
        q.home_off = q.home_bytes;
        cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_);
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0);
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) cudaMemsetAsync(q.dst, 0, 4, copy_stream_);   // the copy overwrites it
        cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_);
        q.off += len;
        if (q.off >= q.bytes) {
            cudaEventRecord(events_[(size_t) q.p.event], copy_stream_);
            pending_.push_back(q.p);
        }
        return n;
    };
    // the layer's own copies whole: its lookup is next
    for (Queued& q : queue_)
        if (q.p.layer == layer) drain(q, std::numeric_limits<int>::max());
    for (size_t i = 0; i < queue_.size() && pieces > 0; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    (void) cudaStreamQuery(out_stream_);   // submit the promotions' copies now, not at the next query
    (void) cudaStreamQuery(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    cudaStreamWaitEvent(copy_stream_, ev, 0);
    cudaStreamWaitEvent(out_stream_, ev, 0);
    if (far) peer_for(layer)->copies_after(ev);
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use) { return fetch_impl(layer, lk, use, nullptr); }

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start) { return fetch_impl(layer, lk, nullptr, start); }

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start) {
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    const bool disk = reads_.is_open();
    const int mode = disk && peers_.empty() && !has_per_expert(layer) ? ds_ram_fetch() : 0;
    if (s_.diag_tier_frozen || (disk && !mode)) return 0;
    // Batch lookup entries are unique experts. Map only already registered,
    // stable RAM entries, never an in-flight disk read. A repeated expert
    // remains on the CPU if its rows can share one pass over the data.
    if (mode>=4 && start && !use && !lk.direct && lk.k>0 && lk.k<=30 && layer>=0 &&
        layer<n_layers_ && (size_t)layer<ram_views_.size() && ram_views_[layer]) {
        static const int pct=[]{
            const char* p=std::getenv("BASALT_DEEPSEEK_BATCH_MAP");
            if(p)for(int i=5;i<=100;i+=5)if(std::to_string(i)==p)return i;
            return 0;
        }();
        const auto& el=s_.layers[(size_t)layer];
        const int rows=window_tokens_.load(std::memory_order_relaxed);
        if(!pct || rows<2 || rows>5 || start[lk.k]!=rows*6 || el.gu_type<52 || el.gu_type>59 ||
           el.d_type<52 || el.d_type>59 || el.has_per_expert() || s_.n_embd!=5120)return 0;
        const auto lo=(uintptr_t)ram_[layer];
        const auto len=ram_pins_[layer].registered_bytes;
        int available[30],count=0,host=0,io=0;
        for(int i=0;i<lk.k;++i) {
            if(lk.reading[i]) {++io;continue;}
            if(lk.dev[i]||lk.peer[i]||lk.dropped[i]||lk.fetched[i]||!lk.host[i])continue;
            ++host;
            if(start[i+1]!=start[i]+1 || !pinned(layer,lk.experts[i]) || (uintptr_t)lk.host[i]<lo) continue;
            const uint64_t off=(uintptr_t)lk.host[i]-lo;
            if(off<=len && el.blob_bytes<=len-off && !((uintptr_t)(ram_views_[layer]+off)&15))
                available[count++]=i;
        }
        static const bool with_disk=std::getenv("BASALT_DEEPSEEK_BATCH_MAP_IO")!=nullptr;
        if(io && !with_disk)return 0;
        int take=std::min(count,(host*pct+50)/100);
        if(pct>=25 && count>0 && host==1) take=1;
        static const int split=[]{
            const char* v=std::getenv("BASALT_DEEPSEEK_BATCH_SPLIT");
            if(v)for(int n=1;n<=6;++n)if(std::to_string(n)==v)return n;
            return 0;
        }();
        if(split){
            // Balance PCIe against CPU execution independently per layer.
            // Repeated experts remain one CPU job, preserving the reused data.
            const int n=host;
            const int target=split==1?(n/2):split==2?((n+1)/2):split==3?((n*3+1)/5):
                          split==4?((n*3+2)/5):split==5?std::max(1,(n*3+1)/5):std::max(1,n/2);
            take=std::min(count,target);
        }
        for(int j=0;j<take;++j) {
            const int i=available[count-j-1];
            lk.dev[i]=ram_views_[layer]+((uintptr_t)lk.host[i]-lo);
            lk.direct|=uint32_t(1)<<i;
            lk.host[i]=nullptr;
            --cpu_;
            ++fetched_;
        }
        return 0;
    }
    if (mode>=4) {
        // A lookup has already protected the input slots of the layer. Do not
        // use a row being filled, a peer, any speculative window, or a partial
        // registration. The next visit to this layer is ordered by token commit.
        if (start || use || !disk || lk.k!=6 || window_tokens_.load(std::memory_order_relaxed)!=1 ||
            layer<0 || layer>=n_layers_ || (size_t)layer>=ram_views_.size() || !ram_views_[layer]) return 0;
        const auto& el=s_.layers[(size_t)layer];
        if (el.gu_type<52 || el.gu_type>59 || el.d_type<52 || el.d_type>59 ||
            el.has_per_expert() || s_.n_embd!=5120) return 0;
        const auto lo=(uintptr_t)ram_[layer];
        const auto len=ram_pins_[layer].registered_bytes;
        int list[6]={},seen=0,reading=0;
        for (int j=0;j<6;++j) {
            if (lk.reading[j]) { ++reading; continue; }
            if (lk.dev[j] || lk.peer[j] || lk.dropped[j] || lk.fetched[j] || !lk.host[j] ||
                !pinned(layer,lk.experts[j]) || (uintptr_t)lk.host[j]<lo) continue;
            const uint64_t off=(uintptr_t)lk.host[j]-lo;
            if (off>len || el.blob_bytes>len-off || ((uintptr_t)(ram_views_[layer]+off)&15)!=0) continue;
            list[seen++]=j;
        }
        if (!seen) return 0;
        if (mode==5 && reading) return 0;
        if (mode==6 && reading) return 0;
        if (mode==8 && reading) return 0;
        if (mode==9 && reading) return 0;
        const int resident=seen;
        int offload=mode==5?std::max(1,(resident+1)/2):
                          mode==8?std::max(1,resident-1):
                          mode==9?std::min(2,resident):resident;
        if(mode==8) {
            static const int balance=[] {
                auto* v=std::getenv("BASALT_DEEPSEEK_TG_BALANCE");
                return v && *v>='1' && *v<='4' && !v[1]?*v-'0':0;
            }();
            if(balance){
                int total=0;
                for(int j=0;j<6;++j)
                    total+=!lk.dev[j] && !lk.peer[j] && !lk.dropped[j] && !lk.fetched[j] && lk.host[j];
                static constexpr int wanted[4][7]={{0,1,1,2,3,3,4},{0,1,2,2,3,4,4},
                                                   {0,1,1,2,2,3,3},{0,1,2,3,3,4,5}};
                offload=std::min(resident,wanted[balance-1][total]);
            }
        }
        for (int j=seen-1;j>=0;--j) {
            const int k=list[j];
            if (mode==7 && reading) continue;
            if (seen-j>offload) break;
            lk.dev[k]=ram_views_[layer]+((uintptr_t)lk.host[k]-lo);
            lk.direct|=uint32_t(1)<<k;
            lk.host[k]=nullptr;
            --cpu_;
            ++fetched_;
            if (mode==6) break;
        }
        return 0; // direct rows join the regular CUDA graph without a transfer event
    }
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    int np = 0, nf = 0;
    // Without scratch, only an expert that earned a permanent slot goes over the bus; with non-evicting fetch scratch,
    // every pinned RAM miss is eligible (hot ones claim a permanent slot, cold ones stage in scratch without thrashing LRU).
    const auto eligible = [&](int i) {
        return !lk.dropped[i] && (!disk || (!lk.reading[i] && lk.host[i])) && pinned(layer, lk.experts[i]) &&
               (use_scratch || s_.admit_uses == 0 || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i)
        if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i]) ++(eligible(i) ? np : nf);
    // Learn the PCIe-bus vs. CPU split dynamically in both single-link (one/split) and dual-link (peer) modes so the
    // machine's real PCIe bandwidth(s) and CPU memory throughput stay balanced across narrow and wide windows.
    const int win_tok = window_tokens_.load(std::memory_order_relaxed);
    const int regime = core::policy::bus_regime(win_tok);
    // On admit_uses == 0 tiers, narrow/medium windows (T <= 3: conv/prose) warm permanent VRAM slots first and use
    // fetch_scratch only as overflow when claim() returns < 0; wide speculative bursts (T >= 4: struct) gate
    // permanent admission behind earns_slot() so burst misses stream through scratch without thrashing warm LRU.
    const bool protect_lru = s_.admit_uses > 0 || win_tok >= 4;
    // Single-miss PCIe fetches in short windows (m == 1, T <= 3) stream through non-evicting fetch_scratch
    // on cold first misses so they offload the CPU without evicting warm VRAM slots; repeat misses still admit.
    const bool single_miss_scratch = use_scratch && np == 1 && nf == 0 && win_tok < 4;
    int left = core::policy::adaptive_bus_count(np, nf, bus_share_[regime].load(std::memory_order_relaxed));
    if (mode == 2) left = np;
    if (mode == 3) left = std::min(np, nf > 0 ? 2 : 1);
    // A layer that sends every pinned miss over the bus pairs no CPU batch with it, so finish_cpu learns nothing and the
    // share freezes. Every 32nd such layer keeps its smallest miss on the CPU (near-zero overhead) to re-probe the split.
    if (nf == 0 && np >= 2 && left >= np && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 31u) == 0) left = np - 1;
    // A second card fetches a link-weighted share of the bus's misses over its own link into a scratch slot and computes
    // them there (half on symmetric links; proportionally less/more on asymmetric PCIe topologies). Their main card slots
    // are claimed all the same (when they earn one), filled behind the window's work as a promotion is.
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = pc ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    const auto earns_slot = [&](int i) -> bool {
        if (s_.admit_uses > 0 && !lk.again[i]) return false;
        if (s_.admit_margin > 0 && !looks_.empty()) {
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/false, best, need);
            if (vs < 0 || best == tick_) return false;
            const int32_t vo = owner_[(size_t) vs];
            const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
            // Only protect warm slots (lv > 0): untouched slots after prompt/clear_looks() must warm immediately.
            if (lv > 0 && (int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return false;
        }
        return true;
    };
    // Pick eligible RAM misses to fetch over PCIe. Prioritize experts shared by more tokens (one PCIe transfer serves
    // all of them on the GPU), then misses that earn a permanent VRAM slot; on mixed-rate v8 layers where CPU compute
    // time is nearly bitrate-independent while PCIe transfer scales linearly with blob size, prefer sending smaller
    // cold scratch misses over PCIe and leaving larger cold blobs for the CPU.
    int order[kMaxK];
    int n_ord = 0;
    bool ord_earns[kMaxK] = {};
    uint64_t ord_bytes[kMaxK] = {};
    const bool per_exp = has_per_expert(layer);
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i)) continue;   // pinned sources only
        order[n_ord++] = i;
        if (per_exp) {
            ord_earns[i] = use_scratch && protect_lru && earns_slot(i);
            ord_bytes[i] = blob_bytes_at(layer, lk.experts[i]);
        }
    }
    if (n_ord > 1) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start ? start[a + 1] - start[a] : 1;
            const int nb = use ? use[b].nt : start ? start[b + 1] - start[b] : 1;
            if (na != nb) return na > nb;
            if (per_exp) {
                if (ord_earns[a] != ord_earns[b]) return ord_earns[a];
                if (ord_bytes[a] != ord_bytes[b]) return ord_bytes[a] < ord_bytes[b];
            }
            return lk.again[a] && !lk.again[b];
        });
    }
    int started = 0;
    int far_started = 0;
    const int bank = fetch_scratch_bank_;
    uint64_t scratch_off = 0;
    bool waited_scratch = false;
    for (int idx = 0; idx < n_ord && left > 0; ++idx) {
        const int i = order[idx];
        --left;
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const bool admit = !use_scratch
                               ? true
                               : (single_miss_scratch ? (lk.again[i] && earns_slot(i))
                                                      : (!protect_lru || earns_slot(i)));
        if (far > 0 && pc->scratch_fits(e_bytes)) {
            if (admit) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], e_bytes);
            if (!lk.peer[i]) continue;
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            if (admit) slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, /*whole=*/true);
            if (slot >= 0) {
                lk.dev[i] = slot_ptr(slot);
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch) {
                const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
                if (scratch_off + aligned > fetch_scratch_bank_bytes_) continue;
                if (!waited_scratch && fetch_scratch_released_[bank]) {
                    cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
                    fetch_scratch_released_[bank] = false;
                    waited_scratch = true;
                }
                uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
                cudaMemcpyAsync(dst, lk.host[i], e_bytes, cudaMemcpyHostToDevice, fetch_stream_);
                scratch_off += aligned;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                ++started;
            } else {
                continue;
            }
        }
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
    }
    fetch_scratch_used_ = scratch_off > 0;
    if (started) {
        cudaEventRecord(fetch_ev_, fetch_stream_);
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
    }
    if (started > 0 || far_started > 0) {
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    return started;
}

void ExpertTier::await_fetch(cudaStream_t main) { cudaStreamWaitEvent(main, fetch_ev_, 0); }

void ExpertTier::release_fetch(cudaStream_t main) {
    if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
    const int bank = fetch_scratch_bank_;
    fetch_scratch_used_ = false;
    if (fetch_done_ev_[bank])
        fetch_scratch_released_[bank] = cudaEventRecord(fetch_done_ev_[bank], main) == cudaSuccess;
    if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    // Reading a registered RAM row directly on the card must not suppress
    // ordinary hot-copy admission. Rebuild a local RAM view for the policy;
    // the graph keeps its device plan and both users only read the weights.
    if (lk.direct) {
        Lookup source=lk;
        source.direct=0;
        for (int j=0;j<lk.k && j<32;++j) if (lk.direct & (1u<<j)) {
            if (pinned(layer,lk.experts[j])) {
                source.host[j]=ram_ptr(layer,lk.experts[j]);
                if (source.host[j]) source.dev[j]=nullptr;
            }
        }
        promote(layer,source);
        return;
    }
    if (s_.diag_tier_frozen) return;
    // A single spare landing slot can only guarantee one reversible move
    // per layer. Rank all six eligible sources before claiming the slot.
    // The forward computation and expert ids for this layer are complete.
    static const int utility_margin=[] {
        if (const char* v=std::getenv("BASALT_DEEPSEEK_ADMIT_CHOICE"))
            for(int x=1;x<=32;++x)if(std::to_string(x)==v)return x;
        return 0;
    }();
    static const int batch_admission=[] {
        const char* v=std::getenv("BASALT_DEEPSEEK_BATCH_ADMIT");
        if(v)for(int n=0;n<=64;++n)if(std::to_string(n)==v)return n;
        return -1;
    }();
    const int wrows=window_tokens_.load(std::memory_order_relaxed);
    const bool batch_choice=wrows>=2 && wrows<=5 && lk.k<=30 && lk.k>=6 && batch_admission>=0;
    const int margin=batch_choice ? batch_admission:utility_margin;
    if(batch_choice && !batch_admission)return;
    if (margin && ((lk.k==6 && wrows==1) || batch_choice) && s_.admit_uses>0 && !looks_.empty() && peers_.empty() &&
        n_layers_==40 && n_expert_==384 && reuse_ && reuse_->learned() && !has_per_expert(layer) &&
        reads_.is_open() && ds_exclusive()==1) {
        static const bool noted=[&] {
            basalt::log::info(s_.area.c_str(),"one-candidate admission margin %d",utility_margin);
            return true;
        }();
        (void)noted;
        const size_t base=(size_t)layer*n_expert_;
        const auto score=[&](int e){return float(looks_[base+e])+reuse_->device(base+e);};
        float high=-1.e30f;
        int pick=-1;
        for(int i=0;i<lk.k;++i) {
            if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !lk.again[i] || !pinned(layer,lk.experts[i])) continue;
            const float s=score(lk.experts[i]);
            if(s>high){high=s;pick=i;}
        }
        if(pick<0)return;
        uint64_t age=~uint64_t(0);
        const int32_t slot=oldest_slot(layer,true,age,blob_bytes_at(layer,lk.experts[pick]));
        if(slot<0 || age==tick_)return;
        const int victim=owner_[(size_t)slot];
        if(victim<0 || high>=score(victim)+float(margin))
            claim(layer,lk.experts[pick],lk.host[pick],copy_stream_,true,false,true);
        return;
    }
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i])) continue;   // pinned sources only
        // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
        const auto ix=(size_t)layer*n_expert_+lk.experts[i];
        const bool by_count=reads_.is_open() && s_.admit_uses==0 ?
            core::policy::count_use(uses_[ix]) : lk.again[i];
        // Promote repeatedly accessed experts before the slow interval expires.
        // f is a count decayed to half weight every 20 decode positions.
        static const float hot=[] {
            if (const char* p=std::getenv("BASALT_DEEPSEEK_ADMIT_RECENT")) {
                for (int n=15;n<=60;++n) if (std::to_string(n)==p) return .1f*(float)n;
            }
            return 0.f;
        }();
        if (!by_count && !(hot>0.f && lk.k==6 && hazard_ && hazard_state_[ix].f>=hot)) continue;
        if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its victim
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
            if (vs < 0 || best == tick_) {
                // Keep peer promotions reachable when the main card has no evictable slot; without peers nothing can claim.
                if (peers_.empty()) continue;
            } else {
                const int32_t vo = owner_[(size_t) vs];
                const size_t base=(size_t) layer * n_expert_;
                const auto count=[&](int id) {return (float)looks_[base + id]+(reuse_?reuse_->device(base+id):0.f);};
                const float lv = vo >= 0 ? count(vo) : 0.f;
                if ((vo>=0 || !reuse_ || !reuse_->learned()) && count(lk.experts[i]) < lv + s_.admit_margin) continue;
            }
        }
        if (!move_to_peer(layer, lk.experts[i], lk.host[i]))
            claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
    }
}

std::vector<int32_t> ExpertTier::refill_order(int layer) const {
    std::vector<int32_t> out;
    if (!refill_pending_ || (unsigned)layer>=40u || refill_score_.empty()) return out;
    const auto base=(size_t)layer*n_expert_;
    if (refill_score_[base]==0.f) return out;
    for (int e=0;e<n_expert_;++e)
        if (pinned(layer,e) && res_[base+e]<0) out.push_back(e);
    std::stable_sort(out.begin(),out.end(),[&](int a,int b) {
        return refill_score_[base+a]>refill_score_[base+b];
    });
    return out;
}

// Only duplicates whose authoritative RAM copy remains readable may change.
// Called under the one-slot prompt fence with no overlap with expert execution.
void ExpertTier::short_refill() {
    if (!short_refill_pending() || !reads_.is_open() || !peers_.empty() || !base_cap_.empty() ||
        ext_per_layer_<=0 || !copy_stream_ || prompt_ext_limit_>=0) return;
    settle();
    struct Copy {int layer,src,slot;};
    std::vector<Copy> moved;
    int errors=0;
    for (int l=0;l<n_layers_;++l) {
        const auto base=(size_t)l*n_expert_;
        const auto q=refill_order(l);
        if (q.empty()) continue;
        std::vector<int> dest;
        for (int64_t s=base_slots()+ext_offset(l), stop=s+ext_count(l);s<stop;++s) {
            const int old=owner_[(size_t)s];
            if (old>=0 && !busy_[(size_t)s] && pinned(l,old) && res_[base+old]==s)
                dest.push_back((int)s);
        }
        const auto utility=[&](int s) {return refill_score_[base+owner_[(size_t)s]];};
        std::stable_sort(dest.begin(),dest.end(),[&](int a,int b) {return utility(a)<utility(b);});
        const size_t n=std::min({q.size(),dest.size(),(size_t)refill_swaps_});
        for (size_t i=0;i<n;++i) {
            const int e=q[i],slot=dest[i];
            if (refill_score_[base+e] <= 1.10f*utility(slot)) break;
            const auto bytes=blob_bytes_at(l,e);
            if (bytes>slot_cap(l,slot) || !blob_of(l,e)) continue;
            res_[base+owner_[(size_t)slot]]=-1;
            owner_[(size_t)slot]=-1;
            const auto ce=cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(slot)),blob_of(l,e),bytes,
                                          cudaMemcpyHostToDevice,copy_stream_);
            if (ce==cudaSuccess) moved.push_back({l,e,slot});
            else ++errors;
        }
    }
    if (cudaStreamSynchronize(copy_stream_)==cudaSuccess) {
        for (auto p:moved) {
            const size_t id=(size_t)p.layer*n_expert_+p.src;
            owner_[(size_t)p.slot]=p.src; res_[id]=p.slot; stamp_[id]=++tick_;
        }
    } else ++errors;
    if (errors) basalt::log::error(s_.area.c_str(),"prompt refill failed for %d operations",errors);
    basalt::log::info(s_.area.c_str(),"prompt refill placed %d RAM duplicates",(int)moved.size());
    refill_pending_=false;
}

}  // namespace basalt::core
