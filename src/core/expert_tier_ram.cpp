// src/core/expert_tier_ram.cpp - the routed-expert tiers' RAM copies and route tables, the slot classes of a layer and
#include "expert_tier_internal.hpp"
// the seeding of the base slots.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    cover_ = homes_.ram;
    layer_cover_.assign((size_t)n_layers_, cover_);
    // Move capacity between layers using an offline calibration. Respect both the actual
    // RAM byte budget and the padded allocation budget, even with a lower startup budget.
    if (const char* encoded = std::getenv("BASALT_DEEPSEEK_RAM_SHIFT");
        encoded && *encoded && cover_ >= 48 && n_layers_ == 40 && homes_.file > 0 &&
        peers_.empty() && homes_.peer == 0 && !any_per_expert()) {
        auto planned = layer_cover_;
        bool valid = true;
        uint64_t limit = 0, padded_limit = 0, bytes = 0, padded = 0;
        for (int l = 0; l < n_layers_; ++l) {
            char* tail = nullptr;
            const long shift = std::strtol(encoded, &tail, 10);
            if (tail == encoded || shift < -96 || shift > 96 || *tail != (l + 1 == n_layers_ ? '\0' : ',')) {
                valid = false;
                break;
            }
            encoded = tail + 1;
            const int main_here = homes_.main ? (int)base_n(l) : 0;
            const int cap = std::max(48, n_expert_ - main_here - 1);
            const int count = std::clamp(cover_ + (int)shift, 48, cap);
            planned[(size_t)l] = count;
            const uint64_t size = s_.layers[(size_t)l].blob_bytes;
            limit += (cover_ + 1) * size;
            padded_limit += core::ram_padded((cover_ + 1) * size);
            bytes += (count + 1) * size;
            padded += core::ram_padded((count + 1) * size);
        }
        // Reduce only above the old uniform level. At the old level the budgets must fit.
        while (valid && (bytes > limit || padded > padded_limit)) {
            auto it = std::max_element(planned.begin(), planned.end());
            if (*it <= cover_) { valid = false; break; }
            const uint64_t size = s_.layers[(size_t)(it - planned.begin())].blob_bytes;
            padded -= core::ram_padded((*it + 1) * size) - core::ram_padded(*it * size);
            bytes -= size;
            --*it;
        }
        if (valid) {
            layer_cover_.swap(planned);
            const auto [lo,hi] = std::minmax_element(layer_cover_.begin(), layer_cover_.end());
            basalt::log::info(s_.area.c_str(), "calibrated layer RAM: %d..%d slots, %.3f GiB, original budget %.3f GiB",
                              *lo, *hi, (double)bytes / (1ull<<30), (double)limit / (1ull<<30));
        } else {
            basalt::log::warn(s_.area.c_str(), "invalid RAM shift vector, using uniform RAM");
        }
    }
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    spare_.assign((size_t) n_layers_, -1);
    last_miss_.assign((size_t) n_layers_ * n_expert_, 0);
    std::vector<int32_t> device_home;   // [layer * n_expert + e] the slot of a home on either card, or -1
    if (homes_.main > 0 || homes_.peer > 0) device_home.assign((size_t) n_layers_ * n_expert_, -1);
    if (!peers_.empty()) {   // peer_owner_ keeps the global slot l * homes_.peer + n; each card numbers its own from 0
        peer_owner_.assign((size_t) n_layers_ * homes_.peer, -1);
        for (size_t c = 0; c < peers_.size(); ++c) {
            std::vector<int64_t> sizes;
            for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
                const int lead = homes_.main > 0 ? homes_.main : std::min((int) base_n(l), homes_.ram);
                for (int s = 0; s < homes_.peer; ++s) {
                    const int64_t sz = (peer_compact_ && has_per_expert(l))
                                           ? (int64_t) blob_bytes_at(l, ranked(l, lead + s))
                                           : (int64_t) s_.layers[(size_t) l].blob_bytes;
                    sizes.push_back(sz);
                }
            }
            if (!peers_[c]->open_slots(sizes, err)) return false;
            // scratch slots for the misses the card fetches over its own link, in what its homes leave above its reserve
            const uint64_t prefill_keep = c < peer_init_room_.size() ? peer_prefill_keep(peer_init_room_[c]) : 0;
            const uint64_t keep = ((uint64_t) s_.peer_reserve_mib << 20) + prefill_keep, room = peers_[c]->room();
            const uint64_t slot = (max_blob + 255) / 256 * 256;
            const int n = room > keep ? (int) std::min<uint64_t>(core::policy::kPeerFetchSlots, (room - keep) / slot) : 0;
            std::string se;
            if (n > 0 && !peers_[c]->open_scratch(n, max_blob, se))
                basalt::log::warn(s_.area.c_str(), "second card GPU %d fetches no misses over its link: %s",
                                  peers_[c]->device(), se.c_str());
        }
    }
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<int> held;
        auto placement = homes_;
        if (placement.main > 0 && placement.main != base_n(l)) {
            placement.file += placement.main - (int)base_n(l);
            placement.main = (int)base_n(l);
        }
        if(const auto& q=s_.layers[l];q.fixed_ptr) {
            const int available=q.fixed_first-placement.main-placement.peer;
            if(available<=0){err=s_.name+": insufficient cold slots";return false;}
            layer_cover_[l]=std::min(layer_cover_[l],available);
        }
        placement.ram = layer_cover_[(size_t)l];
        placement.file += cover_ - placement.ram;
        if (placement.file < 0 || placement.main + placement.peer + placement.ram + placement.file != n_expert_) {
            err = s_.name + ": invalid layer home count";
            return false;
        }
        int n_main = 0, n_peer = 0;
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            const size_t idx = (size_t) l * n_expert_ + e;
            switch (core::policy::place_of_rank(placement, homes_.main > 0 ? 0 : (int) base_n(l), r)) {
                case core::policy::Place::Main: {
                    int32_t slot = -1;
                    if (base_cap_.empty()) {
                        slot = (int32_t) (base_lo_[(size_t) l] + n_main++);
                    } else {
                        const uint64_t need = blob_bytes_at(l, e);
                        uint64_t best_cap = ~0ull;
                        const int64_t lo = base_lo_[(size_t) l], hi = lo + base_n(l);
                        for (int64_t s = lo; s < hi; ++s) {
                            if (owner_[(size_t) s] >= 0) continue;
                            const uint64_t cap = slot_cap(l, (int32_t) s);
                            if (cap >= need && cap < best_cap) {
                                best_cap = cap;
                                slot = (int32_t) s;
                            }
                        }
                        if (slot < 0) {
                            err = s_.name + ": no main-card slot fits expert " + std::to_string(e) + " in layer " +
                                  std::to_string(l);
                            return false;
                        }
                        ++n_main;
                    }
                    res_[idx] = slot;
                    owner_[(size_t) slot] = e;
                    device_home[idx] = slot;
                    break;
                }
                case core::policy::Place::Peer: {
                    const int32_t slot = (int32_t) ((int64_t) l * homes_.peer + n_peer);   // global
                    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, l, n_peer++);
                    peer_for(l)->admit(l, e, local);
                    peer_owner_[(size_t) slot] = e;
                    device_home[idx] = local;   // the load sink finds the card from the layer
                    break;
                }
                case core::policy::Place::Ram: held.push_back(e); break;
                case core::policy::Place::File: break;
            }
        }
        if (held.size() != (size_t)placement.ram) {
            err = s_.name + ": inconsistent RAM placement size";
            return false;
        }
        // The GPU may read a fully registered RAM expert directly. When the
        // decode extension duplicates the leading ranks, prefer registering
        // the frequently used middle of the rank range. No blob or expert
        // id is changed, only the mapping to host allocation offsets.
        static const int policy=[]{
            const char* v=std::getenv("BASALT_DEEPSEEK_RAM_ORDER");
            if(v)for(int i=1;i<=5;++i)if(std::to_string(i)==v)return i;
            return 0;
        }();
        if(policy && s_.layers[l].fixed_ptr && n_layers_==40 && n_expert_==384 &&
            !has_per_expert(l) && placement.peer==0 && held.size()>128) {
            int target=64;
            if(const char* v=std::getenv("BASALT_DEEPSEEK_GPU_SHIFT")){
                for(int i=0;i<=l;++i){
                    char* end=nullptr;
                    long value=std::strtol(v,&end,10);
                    if(end==v || value< -96 || value>128)break;
                    if(i==l){target=std::clamp(64+int(value),0,144);break;}
                    if(*end!=',')break;
                    v=end+1;
                }
            }
            const int skip=(policy==1?0:policy==2?target:policy==3?target*3/4:policy==4?target/2:target*9/10);
            std::rotate(held.begin(),held.begin()+std::min(skip,int(held.size()-1)),held.end());
            for(size_t off=0;off<held.size();off+=8)
                std::sort(held.begin()+off,held.begin()+std::min(held.size(),off+8));
        } else std::sort(held.begin(), held.end());
        for (size_t i = 0; i < held.size(); ++i) ram_idx_[(size_t) l * n_expert_ + held[i]] = (int32_t) i;
    }
    if (cover_ <= 0 && device_home.empty()) return true;
    ram_compact_.assign((size_t) n_layers_, 0);
    ram_compact_span_.assign((size_t) n_layers_, 0);
    ram_compact_off_.assign((size_t) n_layers_ * n_expert_, 0);
    if (cover_ > 0) {
        for (int l = 0; l < n_layers_; ++l) {
            // When all RAM-homed experts of a v8 layer stay pinned in RAM with zero file spill,
            // pack them contiguously at their exact sizes (0 spare needed, saving ~35-45% RAM).
            // With homes_.main > 0, spare_[l] = -1 keeps GPU homes pinned while ext_ copies remain dynamic LRU.
            if (has_per_expert(l) && homes_.file == 0) {
                ram_compact_[(size_t) l] = 1;
                spare_[(size_t) l] = -1;
                uint64_t off = 0;
                for (int e = 0; e < n_expert_; ++e) {
                    const size_t idx = (size_t) l * n_expert_ + (size_t) e;
                    if (ram_idx_[idx] >= 0) {
                        ram_compact_off_[idx] = off;
                        off += blob_bytes_at(l, e);
                    }
                }
                ram_compact_span_[(size_t) l] = off;
            } else {
                spare_[(size_t) l] = layer_cover_[(size_t)l];   // one more RAM place per layer takes the experts on the move
            }
        }
    }
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, each with its swap spare (or exact compact bytes when ram_compact_[l])
    ram_allocations_.resize((size_t) n_layers_);
    uint64_t ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t span = ram_compact_[(size_t) l]
                                  ? ram_compact_span_[(size_t) l]
                                  : s_.layers[(size_t) l].blob_bytes * (uint64_t) (layer_cover_[(size_t)l] + 1);
        ram_total += core::ram_padded(span);
    }
    const bool huge = !core::pin_reaches_cma(ram_total);   // (see pin_reaches_cma)
    const auto allocation_start = std::chrono::steady_clock::now();
#ifdef _WIN32
    if (const char* policy=std::getenv("BASALT_DEEPSEEK_RAM_POLICY"); policy && cover_>0 && homes_.file>0 &&
        n_layers_==40 && n_expert_==384 && s_.top_k==6 && peers_.empty() && ram_compact_.size()==40 &&
        std::none_of(ram_compact_.begin(),ram_compact_.end(),[](auto v){return v!=0;})) {
        if (!std::strcmp(policy,"late")) ram_policy_=1;
        if (!std::strcmp(policy,"ordinary")) ram_policy_=2;
        if (!std::strcmp(policy,"prefix")) ram_policy_=3;
    }
#endif
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        if (cover_ <= 0) continue;
        const uint64_t span = ram_compact_[(size_t) l] ? ram_compact_span_[(size_t) l] : el.blob_bytes * (uint64_t) (layer_cover_[(size_t)l] + 1);
        if (!ram_allocations_[(size_t) l].allocate(span, ram_policy_==0, huge)) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = ram_allocations_[(size_t) l].data();
    }
    if (ram_policy_ || std::getenv("BASALT_DEEPSEEK_LOAD_TIMING"))
        basalt::log::info(s_.area.c_str(), "RAM policy %d: allocation %.4f s",ram_policy_,
                          std::chrono::duration<double>(std::chrono::steady_clock::now()-allocation_start).count());
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    int main_device = 0;
    if (cudaGetDevice(&main_device) != cudaSuccess) main_device = 0;
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * n_expert_ + (size_t) e;
            core::LoadItem it;
            it.file = experts_file;
            it.off = blob_off_at(l, e);
            it.bytes = blob_bytes_at(l, e);
            if (ram_idx_[idx] >= 0) {
                it.host = ram_ptr(l, e);
                plan.add(it);
                it.host = nullptr;
            }
            if (!device_home.empty() && device_home[idx] >= 0) {
                const int32_t home = device_home[idx];
                if (res_[idx] >= 0) {
                    it.dev = const_cast<uint8_t*>(slot_ptr(home));
                    it.device = main_device;
                } else {
                    it.dev = peer_for(l)->slot_ptr(home);
                    it.device = peer_for(l)->device();
                }
                plan.add(it);
            }
        }
    }
    return true;
}

bool ExpertTier::attach(std::string& err) {
    if (const char* opt=std::getenv("BASALT_DEEPSEEK_SWAP_WORKER");
        opt && opt[0]>='1' && opt[0]<='4' && opt[1]=='\0' && reads_.unbuffered() && peers_.empty() &&
        n_layers_==40 && n_expert_==384 && s_.top_k==6 && hazard_ && ds_exclusive()==1) {
        uint64_t max_bytes=0;
        for (int l=0;l<n_layers_;++l) max_bytes=std::max<uint64_t>(max_bytes,s_.layers[(size_t)l].blob_bytes);
        auto h=std::make_unique<ExpertExchange>();
        if (h->open(opt[0]-'0',events_.size(),max_bytes)) {
            exchange_=std::move(h);
            basalt::log::info(s_.area.c_str(),"deferred copy worker mode %s",opt);
        } else basalt::log::warn(s_.area.c_str(),"using default promotion streams");
    }
    if (!land_ram(err)) return false;
    if (homes_.main == 0) seed_copies(0, /*base_shares=*/true);
    promoted_ = 0;
    if (!plan_ext(err) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    if (!seed_distinct(err)) return false;
    open_fetch_scratch();
    return true;
}

// Non-evicting flat byte-packed PCIe fetch scratch, allocated only from headroom left free AFTER base/ext VRAM slots
// are placed so it never evicts a permanent slot per layer. Before the first prompt loads prefill/cuBLAS modules,
// keeps free_floor_ + 192 MiB untouched; after reclaim() (modules already resident), keeps free_floor_ + 64 MiB.
// Double-buffered (2 banks + 2 events) when each bank can hold at least 4 max-size blobs; falls back to 1 bank (or off)
// rather than activating a tiny bank that would starve wide-window fetches.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr) return;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    const uint64_t keep = free_floor_ + headroom;
    if (free_b <= keep) return;
    const uint64_t avail = free_b - keep;
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    if (want_bank < max_blob) return;
    const uint64_t min_bank = std::min<uint64_t>(want_bank, uint64_t{4} * max_blob);
    int banks = 0;
    uint64_t bank_bytes = 0;
    if (avail >= 2 * want_bank) {
        banks = 2;
        bank_bytes = want_bank;
    } else if (s_.admit_uses == 0 && avail >= 2 * min_bank) {
        banks = 2;
        bank_bytes = (avail / 2) & ~uint64_t(255u);
    } else if (avail >= want_bank) {
        banks = 1;
        bank_bytes = want_bank;
    } else if (avail >= min_bank) {
        banks = 1;
        bank_bytes = avail & ~uint64_t(255u);
    } else {
        return;
    }
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < banks; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    if (ev_ok && cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

void ExpertTier::close_fetch_scratch() {
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e) != nullptr);
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    const bool guarded=s_.recent_rank2 && !s_.route_tail_skip && !s_.route_prior &&
                       n_layers_==40 && n_expert_==384 && s_.top_k==6 && s_.n_embd==5120;
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f && !guarded) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    if (guarded) {
        recent_rank2_.assign(n,0.f);
        basalt::log::info(s_.area.c_str(),"M141 rank2 active: approximate decode, six experts, 15 unaffected layers");
    }
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                int32_t v;
                if (recent_rank2()) {
                    static constexpr float slopes[40]={
        21.28087675f,21.50785806f,18.80090593f,11.27284167f,11.65247988f,
        11.13150443f,10.18227463f,7.04615896f,7.59119673f,8.77345805f,
        8.45127196f,6.57746495f,6.51353320f,6.39496695f,4.51810467f,
        4.44897256f,3.98772315f,5.18984795f,4.15683993f,4.28551786f,
        2.95540461f,4.09867121f,3.87890418f,4.16834617f,4.28258843f,
        4.10224107f,4.02832024f,4.74355810f,4.65126373f,4.58899633f,
        5.00558875f,4.53376358f,4.31779288f,4.37514005f,4.37157841f,
        3.23411290f,4.49512739f,3.42417468f,4.63906860f,5.02911610f
    };
                    static constexpr float tiers[8]={0.f,0.f,0.f,.2f,.5f,1.2f,1.6f,2.4f};
                    const bool local=held(layer,e) || (!ram_idx_.empty() && ram_idx_[ne*layer+e]>=0);
                    const float pressure=recent_rank2_[ne*layer+e];
                    const float cost=tiers[layer/5]/(1.f+.5f*pressure);
                    const float discount=local?0.f:-cost/slopes[layer];
                    std::memcpy(&v,&discount,sizeof(v));
                } else v=held(layer,e) ? 0 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        const auto pin_start = std::chrono::steady_clock::now();
        if (ram_policy_>=2) {
            // Unregistered ranges are ordinary host sources just like those which exceed the driver's
            // non-local memory budget. The exchange worker stages such copies through its pinned buffers.
            if (ram_policy_==3) {
                std::vector<uint8_t*> address;
                std::vector<uint64_t> lengths;
                for (size_t i=0;i<20;++i) {
                    address.push_back(ram_allocations_[i].data());
                    lengths.push_back(ram_allocations_[i].bytes());
                }
                ram_pins_=core::pin_ram_spans(address,lengths,ds_ram_fetch()>=4);
            }
            const size_t start=ram_pins_.size();
            ram_pins_.resize(ram_allocations_.size());
            for (size_t i=start;i<ram_pins_.size();++i)ram_pins_[i].lock_note="none (ordinary)";
        } else {
            int percent=0;
            if (const char* r=std::getenv("BASALT_DEEPSEEK_MAP_PERCENT"))
                for (int n:{45,50,55,57,60,62,63,64,65,66,67,68,70,72,75,80,85,90})
                    if (std::to_string(n)==r) percent=n;
            if (ram_policy_==1 && ds_ram_fetch()>=4 && percent && n_layers_==40 && n_expert_==384 &&
                peers_.empty() && ram_allocations_.size()==40) {
                // Retain normal per-adapter safeguards and fall back to CPU
                // for each slot whose entire span is not registered.
                std::vector<uint8_t*> addresses;
                std::vector<uint64_t> lengths;
                for (size_t j=0;j<ram_allocations_.size();++j) {
                    auto& a=ram_allocations_[j];
                    const uint64_t blob=s_.layers[j].blob_bytes;
                    // Never register part of a slot: CUDA rejects copies
                    // spanning the registered/pageable boundary on Windows.
                    const uint64_t page=platform::system_page_size();
                    const uint64_t align=blob && page ? page / std::gcd(page,blob) : 1;
                    const uint64_t slots=blob && page ? (a.bytes()/blob*percent/100)/align*align : 0;
                    const uint64_t prefix=slots*blob;
                    addresses.push_back(prefix && !a.allocation_pinned() ? a.data() : nullptr);
                    lengths.push_back(prefix);
                }
                ram_pins_=core::pin_ram_spans(addresses,lengths,true,/*exact=*/true);
            } else ram_pins_=core::pin_ram_spans(ram_allocations_, /*mapped=*/ds_ram_fetch()>=4);
        }
        ram_views_.clear();
        if (ds_ram_fetch()>=4 && n_expert_==384 && n_layers_==40 && s_.top_k==6 && peers_.empty()) {
            ram_views_.assign(ram_pins_.size(),nullptr);
            int ready=0;
            for (size_t j=0; j<ram_views_.size() && j<ram_.size(); ++j) {
                const auto& pin=ram_pins_[j];
                if (!ram_[j] || !pin.registered_bytes || pin.sliced || pin.allocation_backed) continue;
                cudaPointerAttributes a{};
                const auto ce=cudaPointerGetAttributes(&a,ram_[j]);
                if (ce!=cudaSuccess) {
                    (void)cudaGetLastError();
                    continue;
                }
                if (a.type!=cudaMemoryTypeHost || !a.devicePointer || a.hostPointer!=ram_[j]) continue;
                ram_views_[j]=static_cast<const uint8_t*>(a.devicePointer);
                ++ready;
            }
            basalt::log::info(s_.area.c_str(),"TC7 direct expert aliases on %d layers",ready);
        }
        if (ram_policy_ || std::getenv("BASALT_DEEPSEEK_LOAD_TIMING")) {
            uint64_t bytes=0;
            for (const auto& p:ram_pins_)bytes+=p.registered_bytes;
            basalt::log::info(s_.area.c_str(), "RAM policy %d: registration %.4f s, %llu bytes",ram_policy_,
                              std::chrono::duration<double>(std::chrono::steady_clock::now()-pin_start).count(),(unsigned long long)bytes);
        }
        if (host_pinned)
            basalt::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            basalt::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // what the load left in the page cache goes
    platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    uint64_t loaded_bytes = 0;
    for (int l = 0; l < n_layers_; ++l)
        loaded_bytes += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                            ? ram_compact_span_[(size_t) l]
                            : s_.layers[(size_t) l].blob_bytes * (uint64_t) layer_cover_[(size_t)l];
    basalt::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

// The routing order from the profile file: per layer, the order its pairs come in.  A tier that owns a SLICE of the
// model's layers (ExpertTierSpec::profile_*, a gpu-mode split card) reads the full profile and keeps the ranking of
// its own layers - the same slice core::build_expert_rank applies in the CPU unit tests.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    if (path.empty()) return true;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    return core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err);
}

uint64_t ExpertTier::slot_cap(int layer, int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot >= 0 && slot < nb) {
        if ((size_t) slot < base_cap_.size()) return base_cap_[(size_t) slot];
        return s_.layers[(size_t) layer].blob_bytes;
    }
    if (slot >= nb && (size_t) (slot - nb) < ext_cap_.size()) return ext_cap_[(size_t) (slot - nb)];
    return s_.layers[(size_t) layer].blob_bytes;
}

std::vector<int64_t> ExpertTier::base_counts_for(int64_t per_layer, bool allow_weighted) const {
    const bool weighted = allow_weighted && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    return weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), n_expert_)
                    : std::vector<int64_t>((size_t) n_layers_, per_layer);
}

void ExpertTier::plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    std::vector<uint64_t> szs;
    for (int e = 0; e < n_expert_; ++e) {
        const uint64_t b = (blob_bytes_at(layer, e) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(n_expert_, N);
    const int64_t K2 = std::min<int64_t>(n_expert_, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    // Walk largest-to-smallest capacity classes using cumulative upper tails (> szs[i - 1]) so Hall's condition holds
    // for both the top-N profile prefix and the top-100 density (with +1 slack, floor 2 on the largest class when
    // N < n_expert_ for domain shift).
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < n_expert_) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

bool ExpertTier::any_per_expert() const {
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l)) return true;
    return false;
}

int64_t ExpertTier::fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                                     bool allow_weighted) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && tiered_base_bytes(n_expert_, allow_weighted) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_base_bytes(mid, allow_weighted) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// The ext_ arena's classes mirror plan_layer_classes, but over the experts beyond the permanently pinned homes_.main:
// ext_ is the dynamic LRU cache for [rank_off, n_expert_), so its Hall condition counts only those ranks.
void ExpertTier::plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    const int64_t rank_off = (homes_.main > 0 && homes_.file == 0) ? homes_.main : 0;
    const int64_t avail = std::max<int64_t>(0, n_expert_ - rank_off);
    std::vector<uint64_t> szs;
    for (int64_t r = rank_off; r < n_expert_; ++r) {
        const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(avail, N);
    const int64_t K2 = std::min<int64_t>(avail, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) (rank_off + r))) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < avail) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

uint64_t ExpertTier::tiered_ext_bytes(int64_t ext_per_layer) const {
    std::vector<SlotClass> cls;
    uint64_t total = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l) {
        plan_ext_classes(l, ext_per_layer, cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

int64_t ExpertTier::fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t avail_b = free_b - (room_reserve + floor_b);
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - per_layer_);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_ext_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::tiered_base_bytes(int64_t per_layer, bool allow_weighted) const {
    const std::vector<int64_t> counts = base_counts_for(per_layer, allow_weighted);
    std::vector<SlotClass> cls;
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        plan_layer_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    std::vector<int64_t> n = base_counts_for(per_layer, homes_.main == 0);
    // The first twenty layers see every full-context chunk. The suffix only
    // sees the last sliding window. Move a finite byte budget between homes
    // while keeping the decode extension independently budgeted. No prompt can
    // shrink the arena that owns these bytes. All users go through base_lo_.
    if (const char* p = std::getenv("BASALT_DEEPSEEK_HOME_SHIFT");
        p && *p && n_layers_ == 40 && n_expert_ == 384 && s_.top_k == 6 && s_.n_embd == 5120 &&
        s_.n_ff >= 1280 && s_.n_ff <= 1792 && homes_.main == per_layer && per_layer >= 12 &&
        per_layer <= 96 && homes_.ram >= 48 && homes_.file > 0 && !homes_.peer &&
        peers_.empty() && !any_per_expert() && !exact_per_layer_ && cap_per_layer_ < 0) {
        auto proposed = n;
        int64_t cost = 0;
        bool valid = true;
        for (int l = 0; l < n_layers_; ++l) {
            const auto& layer = s_.layers[(size_t)l];
            char* stop = nullptr;
            const long d = std::strtol(p, &stop, 10);
            if (p == stop || d < -80 || d > 80 || *stop != (l + 1 == n_layers_ ? '\0' : ',') ||
                per_layer + d < s_.top_k || per_layer + d + homes_.ram >= n_expert_ ||
                layer.gu_type < GGML_TYPE_BS_TS0 || layer.gu_type > GGML_TYPE_BS_TL3 ||
                layer.d_type < GGML_TYPE_BS_TS0 || layer.d_type > GGML_TYPE_BS_TL3 ||
                layer.blob_bytes == 0 || layer.blob_bytes > (16u<<20) || layer.blob_bytes%256) {
                valid = false;
                break;
            }
            proposed[(size_t)l] = per_layer + d;
            cost += (int64_t)d * (int64_t)layer.blob_bytes;
            p = stop + 1;
        }
        if (valid && cost <= 0) {
            n.swap(proposed);
            const auto ends = std::minmax_element(n.begin(), n.end());
            basalt::log::info(s_.area.c_str(), "prompt home range %lld..%lld, VRAM delta %lld bytes",
                              (long long)*ends.first,(long long)*ends.second,(long long)cost);
        } else {
            basalt::log::warn(s_.area.c_str(), "disabled invalid compact prompt placement");
        }
    }
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

// Copies the most routed RAM tier experts the main card does not hold yet into `n` slots of each layer.
void ExpertTier::seed_copies(int64_t n_each, bool base_shares) {
    const int64_t nb = base_slots();
    const bool sized = !base_cap_.empty() || !ext_cap_.empty();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : (ext_lo_.empty() ? n_each : ext_count(l));
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_offset(l);
        auto has_empty_for = [&](int e) {
            const uint64_t need = blob_bytes_at(l, e);
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_count(l); ++s)
                if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
            return false;
        };
        for (int64_t r = 0, placed = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            if (!pinned(l, e) || res_[(size_t) l * n_expert_ + e] >= 0) continue;
            if (sized && !has_empty_for(e)) continue;
            ++tick_;
            if (claim(l, e, blob_of(l, e), copy_stream_) < 0) {
                if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
                    basalt::log::error(s_.area.c_str(), "tier seed copy sync: %s", cudaGetErrorString(ce));
                land_all();
                ++tick_;
                if (claim(l, e, blob_of(l, e), copy_stream_) < 0) {
                    if (sized) continue;
                    return;
                }
            }
            ++placed;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier seed sync: %s", cudaGetErrorString(ce));
    land_all();
}

}  // namespace basalt::core
