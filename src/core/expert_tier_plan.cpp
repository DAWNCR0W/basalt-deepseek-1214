// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
#include "expert_tier_internal.hpp"
// gives back, the regrowth, and the report.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::recall(int layer, int64_t lo, int64_t n) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    std::vector<int32_t>& r = recall_[(size_t) layer];
    for (int64_t s = lo; s < lo + n; ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0 && std::find(r.begin(), r.end(), o) == r.end()) r.push_back(o);
    }
    const size_t base = (size_t) layer * n_expert_;
    std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
}

bool ExpertTier::recalled() const {
    for (const auto& r : recall_)
        if (!r.empty()) return true;
    return false;
}

void ExpertTier::restore(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    cudaDeviceSynchronize();   // a slot arena opened or mapped again is zeroed off the copy stream: the copies go after it
    const int64_t nb = base_slots(), promoted = promoted_;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_offset(l);
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_count(l); ++s) empty += owner_[(size_t) s] < 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_count(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            ++tick_;
            if (claim(l, e, blob_of(l, e), copy_stream_) < 0) {
                if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
                    basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
                land_all();
                ++tick_;
                if (claim(l, e, blob_of(l, e), copy_stream_) < 0) return false;
            }
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty() && ext_cap_.empty()) {
            if (ranked_too && refill_pending_ && empty>0) {
                for (int e:refill_order(l)) {
                    if (empty<=0 || !place(e)) break;
                }
                r.erase(std::remove_if(r.begin(),r.end(),held),r.end());
            }
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // With multi-class VRAM slots, a larger expert may find no empty fitting slot while smaller empty slots remain:
            // never let restore() evict an already-resident expert — only place when an empty fitting slot exists.
            const auto has_empty_for = [&](int e) {
                const uint64_t need = blob_bytes_at(l, e);
                for (int64_t s = lo; s < lo + live_n(l); ++s)
                    if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
                for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_count(l); ++s)
                    if (owner_[(size_t) s] < 0 && slot_cap(l, (int32_t) s) >= need) return true;
                return false;
            };
            std::vector<int32_t> keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if (empty <= 0 || !has_empty_for(e) || !place(e)) keep_rem.push_back(e);
            }
            r = std::move(keep_rem);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k) {
                const int e = ranked(l, k);
                if (pinned(l, e) && !held(e) && has_empty_for(e)) (void) place(e);
            }
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    land_all();
    promoted_ = promoted;
}

bool ExpertTier::trim_extension_for_prompt(uint64_t target_free) {
    if (ext_per_layer_ <= 0 || !ext_.segmented() || prompt_ext_limit_ >= 0 ||
        !peers_.empty() || any_per_expert() || homes_.main <= 0) return false;
    uint64_t free_b=0, total_b=0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= target_free) return true;
    const int64_t mapped=ext_.mapped_bytes(), seg=ext_.segment_bytes();
    if (seg<=0 || (uint64_t)mapped<=target_free-free_b) return false;
    const int64_t keep=(mapped-(int64_t)(target_free-free_b))/seg*seg;
    if (keep<=0) return false;
    const int64_t live=ext_.slots_after_shrink(keep), full=ext_offset(n_layers_);
    if (live<=0 || live>=full || ext_.slots()!=full) return false;
    settle();
    const int64_t nb=base_slots();
    // Extension slots are consecutive, in layer order. They are copies with
    // immutable backing. Erase the reverse map before releasing any memory.
    for(int l=0;l<n_layers_;++l) {
        const int64_t first=std::max(live,ext_offset(l)), end=ext_offset(l+1);
        if(first>=end) continue;
        recall(l,nb+first,end-first);
        for(int64_t s=nb+first;s<nb+end;++s) {
            const int32_t o=owner_[(size_t)s];
            if(o>=0) res_[(size_t)l*n_expert_+o]=-1;
        }
    }
    prompt_ext_limit_=live;
    owner_.resize((size_t)slot_total());
    busy_.resize((size_t)slot_total());
    if (!ext_.shrink(keep,why) || ext_.slots()!=live) {
        basalt::log::warn(s_.area.c_str(),"VRAM prompt retention failed: %s",why.c_str());
        shrink();
        return false;
    }
    basalt::log::info(s_.area.c_str(),"prompt retains %lld of %lld extension slots, lent %.2f GiB",
                      (long long)live,(long long)full,(double)(mapped-ext_.mapped_bytes())/(1ull<<30));
    return true;
}
void ExpertTier::shrink() {
    if (ext_per_layer_ == 0) return;
    settle();
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + ext_offset(l), ext_count(l));
    for (int l = 0; l < n_layers_; ++l) {
        for (int64_t s=nb+ext_offset(l); s<nb+ext_offset(l+1); ++s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0) res_[(size_t) l * n_expert_ + o] = -1;
        }
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_lo_.clear();
    prompt_ext_limit_ = -1;
    ext_cap_.clear();
    ext_per_layer_ = 0;
}

void ExpertTier::lend_all() {
    shrink();
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    for (int l = 0; l < n_layers_; ++l) recall(l, base_lo_[(size_t) l], live_n(l));
    std::fill(res_.begin(), res_.end(), -1);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    close_fetch_scratch();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        base_cap_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (nb > 0) {
        std::vector<uint64_t> caps((size_t) nb, 0);
        std::vector<SlotClass> cls;
        struct SlotTag {
            uint64_t cap;
            int64_t j;
            int64_t m;
        };
        std::vector<SlotTag> tags;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_layer_classes(l, N, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            // Interleave all capacity classes at rational positions j / m (largest cap first on ties, so slot 0 is
            // always max capacity) to preserve every class's ratio proportionally under VMM tail shrinking.
            tags.clear();
            tags.reserve((size_t) N);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < N; ++k) caps[(size_t) (base_lo_[(size_t) l] + k)] = tags[(size_t) k].cap;
        }
        if (any_tiered) base_cap_ = std::move(caps);
    }
    const bool seg = s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported();
    if (seg) {
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int la = layer_of[(size_t) a], lb = layer_of[(size_t) b];
            const int64_t x = (2 * k_of[(size_t) a] + 1) * base_n(lb), y = (2 * k_of[(size_t) b] + 1) * base_n(la);
            return x != y ? x < y : la < lb;
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int32_t s : order)
        slot_bytes.push_back((int64_t) (any_tiered ? base_cap_[(size_t) s] : s_.layers[(size_t) layer_of[(size_t) s]].blob_bytes));
    cache_.set_segment_bytes(seg ? (int64_t) s_.lend_segment : 0);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + ext_offset(l); ext_per_layer_ && s < nb + ext_offset(l+1); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            std::fill(hot.begin(), hot.end(), 0);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) d] >= 0) res_[base + owner_[(size_t) d]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr((int32_t) d)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) d] = e;
                res_[base + e] = (int32_t) d;
                owner_[(size_t) src] = -1;
                ++d;
            }
        } else if (kept > 0) {
            // Multi-class capacity-safe keep:
            // Step 1: pick the hottest feasible subset matching [lo, lo + kept)'s capacity multiset (tightest fit).
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = lo; s < lo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::fill(hot.begin(), hot.end(), 0);
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) {
                        pick = c;
                        break;
                    }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < lo || src >= lo + kept) outside_hot.push_back(src);
            }
            // Step 2: place outside hot experts (largest first) via tightest free kept slot or exact BFS augmenting
            // chain executed backwards on copy_stream_ (guaranteed feasible by Berge's Lemma).
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            auto move_slot = [&](int32_t src, int32_t dst) {
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) dst] >= 0) res_[base + owner_[(size_t) dst]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) dst] = e;
                res_[base + e] = dst;
                owner_[(size_t) src] = -1;
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(lo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (lo + i));
                    if (c >= sz && c < direct_cap) {
                        direct = i;
                        direct_cap = c;
                    }
                }
                if (direct >= 0) {
                    move_slot(src, (int32_t) (lo + direct));
                    continue;
                }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (lo + i)) >= sz) {
                        parent[(size_t) i] = -1;
                        q.push_back(i);
                    }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (lo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (lo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(lo + v)) {
                            sink = v;
                            break;
                        }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur = sink;
                    while (parent[(size_t) cur] >= 0) {
                        const int64_t prev = parent[(size_t) cur];
                        move_slot((int32_t) (lo + prev), (int32_t) (lo + cur));
                        cur = prev;
                    }
                    move_slot(src, (int32_t) (lo + cur));
                }
            }
        }
        // the rest past the kept slots leave the card
        recall(l, lo + kept, live_n(l) - kept);
        if (ext_per_layer_) recall(l, nb + ext_offset(l), ext_count(l));
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + ext_offset(l); ext_per_layer_ && s < nb + ext_offset(l+1); ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

bool ExpertTier::lend(uint64_t bytes) {
    if (!partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    if (free_b >= bytes + free_floor_) return true;
    const uint64_t miss = bytes + free_floor_ - free_b;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes();
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    keep_hottest(keep);
    shrink();
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent) {
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        const bool all = free_b >= free_floor_ + (uint64_t) lent;
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent) restore(false);
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b;
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = tiered_copies
        ? fit_tiered_slots(free_b, reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent) restore(false);
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
            : uniform_ext;
    }
    // Late-module budget of 512 MiB instead of 896 for the temporary
    // extension only. This may reclaim a single 40-blob group from the
    // headroom above a one-session short prompt. Never shrink the main
    // workspace, KV cache, explicit VRAM floor or a user-selected tier.
    if (const char* q=std::getenv("BASALT_DEEPSEEK_SLOT_GROW");
        q && q[0]=='1' && !q[1] && ext_n_>0 && cap_per_layer_<0 && exact_per_layer_<=0 &&
        n_layers_==40 && n_expert_==384 && s_.top_k==6 && homes_.main>0 && homes_.file>0 &&
        !any_per_expert() && peers_.empty() && modules_==(896ull<<20) &&
        one_each_>=(318ull<<20) && one_each_<=(369ull<<20) && per_layer_>=16 && per_layer_<=40 &&
        free_floor_==0 && free_b>=(10ull<<30) && total_b>=(30ull<<30)) {
        const int64_t room = core::policy::grow_slots(free_b, reserve_+(512ull<<20), free_floor_,
                                                       one_each_, per_layer_, n_expert_, cap_per_layer_);
        if(room>ext_n_) {
            ++ext_n_;
            basalt::log::info(s_.area.c_str(),"one more temporary GPU expert per layer, %.1f MiB",
                              (double)one_each_/1048576.);
        }
    }
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow();
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    set_free_floor(mib);
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
    }
    grow();
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

void ExpertTier::grow() {
    if (prompt_ext_limit_ >= 0) {
        settle();
        std::string note;
        uint64_t free_b=0,total_b=0;
        const uint64_t need=(uint64_t)std::max<int64_t>(0,ext_.full_bytes()-ext_.mapped_bytes());
        if (core::device_memory(-1,free_b,total_b,note) && free_b>=need+free_floor_ &&
            ext_.grow(INT64_MAX,note)) {
            prompt_ext_limit_=-1;
            if(ext_.slots()!=ext_offset(n_layers_)) {
                // Keep only the known mapped prefix on unexpected driver state.
                prompt_ext_limit_=(int64_t)owner_.size()-base_slots();
            } else {
                owner_.resize((size_t)slot_total(),-1);
                busy_.resize((size_t)slot_total(),0);
                restore(true);
                basalt::log::info(s_.area.c_str(),"prompt extension restored: %lld slots",(long long)ext_.slots());
                return;
            }
        }
        basalt::log::warn(s_.area.c_str(),"restoring conventional extension after prompt: %s",note.c_str());
        shrink();
    }
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid()) return;
    const int64_t n = ext_n_;
    std::vector<int64_t> limits;
    // Distribute only the temporary decode extension. Base VRAM, prompt
    // capacity, exact-slot cache settings, and RAM homes stay independent.
    if (const char* p=std::getenv("BASALT_DEEPSEEK_GPU_SHIFT");
        p && *p && n_layers_==40 && n_expert_==384 && !exact_per_layer_ && homes_.file>0 &&
        reads_.is_open() && peers_.empty() && !any_per_expert() && homes_.main>0) {
        limits.assign((size_t)n_layers_+1,0);
        int64_t cost=0;
        int low=n_expert_, high=0;
        bool ok=true;
        for (int l=0; l<n_layers_; ++l) {
            char* stop=nullptr;
            long d=std::strtol(p,&stop,10);
            if (p==stop || d < -96 || d > 128 || *stop!=(l+1==n_layers_?'\0':',') ||
                n+d < 2 || n+d+base_n(l)>n_expert_) {ok=false; break;}
            p=stop+1;
            limits[(size_t)l+1]=limits[(size_t)l]+n+d;
            cost+=d*(int64_t)((s_.layers[(size_t)l].blob_bytes+255)/256*256);
            low=std::min(low,(int)(n+d+base_n(l)));
            high=std::max(high,(int)(n+d+base_n(l)));
        }
        // A profile trained on the previous encodings can overspend by a few
        // slots after the same experts are re-encoded with TC7. Trim only
        // positive shifts, never spend above the calculated uniform budget.
        if (ok && cost>0 && std::all_of(s_.layers.begin(),s_.layers.end(),[](const auto& l) {
                    return l.gu_type>=GGML_TYPE_BS_TC0 && l.gu_type<=GGML_TYPE_BS_TL3 &&
                           l.d_type>=GGML_TYPE_BS_TC0 && l.d_type<=GGML_TYPE_BS_TL3;
                })) {
            while (cost>0) {
                int cut=-1;
                int64_t largest=n;
                for (int l=0;l<n_layers_;++l) {
                    const int64_t slots=limits[l+1]-limits[l];
                    if (slots>largest && slots>2) { cut=l;largest=slots; }
                }
                if (cut<0) break;
                cost-=(int64_t)((s_.layers[(size_t)cut].blob_bytes+255)/256*256);
                for (int k=cut+1;k<=n_layers_;++k) --limits[(size_t)k];
            }
            low=n_expert_;high=0;
            for (int l=0;l<n_layers_;++l) {
                const int total=(int)(base_n(l)+limits[l+1]-limits[l]);
                low=std::min(low,total);
                high=std::max(high,total);
            }
        }
        if (!ok || cost>0 || limits.back()<=0) {
            limits.clear();
            basalt::log::warn(s_.area.c_str(),"using uniform decode extension within available VRAM");
        } else {
            basalt::log::info(s_.area.c_str(),"decode extension: %d..%d total experts, VRAM delta %lld bytes",
                              low,high,(long long)cost);
        }
    }
    std::vector<int64_t> slot_bytes;
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) {
                    slot_bytes.push_back((int64_t) sc.cap);
                    caps.push_back(sc.cap);
                }
        }
    } else {
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t cnt=limits.empty()?n:(limits[(size_t)l+1]-limits[(size_t)l]);
        for (int64_t s = 0; s < cnt; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    }
    std::string err;
    const char* partial=std::getenv("BASALT_DEEPSEEK_PP_KEEP_GPU");
    const bool segment=partial && std::strcmp(partial,"1")==0 && n_layers_==40 && n_expert_==384 &&
                       homes_.main>0 && peers_.empty() && !any_per_expert() && core::vmm::supported();
    ext_.set_segment_bytes(segment ? (256ll<<20) : 0);
    bool opened=ext_.open_sized(slot_bytes, n_layers_, n_expert_, err);
    if (!opened && segment) {
        ext_.close();
        ext_.set_segment_bytes(0);
        err.clear();
        opened=ext_.open_sized(slot_bytes, n_layers_, n_expert_, err);
    }
    if (!opened) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_lo_.swap(limits);
    ext_per_layer_ = n;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    cudaDeviceSynchronize();   // the arena's zeroing is not ordered against the copy stream
    if (recalled()) {   // what a shrink or lend took off the card goes back first
        restore(true);
        return;
    }
    const int64_t promoted = promoted_;
    seed_copies(n);
    promoted_ = promoted;
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    if (!await_reads(err)) return false;
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    const size_t base = (size_t) layer * n_expert_;
    blobs_.clear();
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        const int e = ids[i];
        if (el.fixed(e)) continue;
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e))) {
            for (int j = 0; j < i; ++j) reading[i] = reading[i] || (reading[j] && ids[j] == e);
            continue;
        }
        int v = -1;
        if (ds_exclusive() && ext_per_layer_ > 0 && peers_.empty() && !has_per_expert(layer)) {
            // land(layer) has synchronized all earlier swaps and inbound copies.
            // Prefer a hot duplicate: it is least likely to be the next VRAM victim.
            for (int q = 0; q < n_expert_; ++q) {
                if (ram_idx_[base + q] < 0 || res_[base + q] < base_slots() || busy_[(size_t) res_[base + q]]) continue;
                if (v >= 0 && stamp_[base + q] <= stamp_[base + v]) continue;
                bool used = false;
                for (int z = 0; z < k; ++z) used = used || ids[z] == q;
                if (!used) v = q;
            }
        }
        if (v < 0 && (hazard_ || demand_)) {
            float best = 1e30f;
            for (int q=0; q<n_expert_; ++q) {
                if (ram_idx_[base + q] < 0) continue;
                float val;
                if (reuse_ && reuse_->learned() && reuse_->rows()) val=reuse_->host(base+q);
                else if (hazard_) val=hazard_->score(hazard_state_[base+q],hazard_time(layer)) +
                                     (reuse_ ? reuse_->host(base+q) : 0.f);
                else val=demand_->score(demand_state_[base + q], token_);
                if (val > best || (val == best && v >= 0 && stamp_[base + v] <= stamp_[base + q])) continue;
                if (std::find(ids,ids+k,q) == ids+k) {best = val; v=q;}
            }
        }
        if (v < 0 && !retention_.empty() && !has_per_expert(layer)) {
            // Recent frequency can preserve a recurring expert for a few more
            // steps. The profile is just a bounded prior. No router scores change.
            uint64_t best = ~uint64_t(0);
            for (int q = 0; q < n_expert_; ++q) {
                if (ram_idx_[base + q] < 0) continue;
                const auto& t = retention_[base + q];
                const int f = t.freq;
                const unsigned bonus = f<2 ? 0 : f<3 ? 2 : f<5 ? 4 : f<9 ? 6 :
                                       f<17 ? 8 : f<33 ? 10 : f<65 ? 12 : f<129 ? 14 : 16;
                const uint64_t rec = (t.last && t.gap < 2ull * retain_repeat_) ? 2ull * retain_repeat_ - t.gap : 0;
                const uint64_t val = 2*t.last + retain_freq_*bonus + t.prior*retain_prior_ + rec;
                if (val > best || (val == best && v >= 0 && stamp_[base + v] <= stamp_[base + q])) continue;
                bool active = false;
                for (int j = 0; j < k; ++j) active = active || ids[j] == q;
                if (!active) { best = val; v = q; }
            }
        }
        if (v < 0) v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k);
        if (v < 0) {
            if (!file_.data()) {
                std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(s_.path, &err);
                if (!mf) return false;
                file_ = std::move(*mf);
                platform::ram_guard_reclaim_view(file_.data(), file_.size());
                basalt::log::info(s_.area.c_str(), "Expert lookup exceeds RAM slots. Enabling mapped fallback.");
            }
            continue;
        }
        ram_idx_[base + e] = ram_idx_[base + v];
        ram_idx_[base + v] = -1;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e),
                          ram_[(size_t) layer] + (size_t) ram_idx_[base + e] * el.blob_bytes});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    if (forecast_) forecast_->match(layer,blobs_);
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) { return reads_.wait(err); }

bool ExpertTier::finish_streamed_cpu(int layer, const float* x, const Lookup& lk, float* rows, std::string& err,
                                    const int* offsets,const int* token,const int* destination) {
    const bool window = offsets && token && destination;
    const auto complete = [&](float* out) {
        if (window) start_cpu_rows(layer,x,lk,offsets,token,destination,out,true);
        else start_cpu(layer,x,lk,out,true);
        finish_cpu();
    };
    const auto ordinary = [&] {
        if (!await_reads(err)) return false;
        complete(rows);
        return true;
    };
    static const int mode = [] {
        const char* option = std::getenv("BASALT_DEEPSEEK_STREAM_MISS");
        return option && option[0] >= '1' && option[0] <= '3' && !option[1] ? option[0]-'0' : 0;
    }();
    const auto* prefix = reads_.completion_prefix();
    static const bool windows = [] {
        const char* q=std::getenv("BASALT_DEEPSEEK_WINDOW_STREAM");
        return q && q[0]=='1' && !q[1];
    }();
    constexpr int max_out = 6 * kernels::cpu::MAXT;
    if (!mode || !prefix || !pool_ || n_expert_ != 384 || blobs_.empty() || !peers_.empty() ||
        (window ? (!windows || lk.k<6 || lk.k>max_out) : lk.k!=6) ||
        layer < 0 || (size_t)layer >= fmt_.size() || has_per_expert(layer)) return ordinary();
    const int entries=window ? offsets[lk.k] : 6;
    if (window) {
        if (offsets[0]!=0 || entries>max_out || entries<6 || entries%6) return ordinary();
        for (int j=0;j<lk.k;++j)
            if (offsets[j+1]<=offsets[j] || offsets[j+1]>entries ||
                offsets[j+1]-offsets[j]>kernels::cpu::MAXT) return ordinary();
        uint64_t seen=0;
        for(int i=0;i<entries;++i) {
            int out=destination[i];
            if (out<0 || out>=entries || token[i]!=out/6 || (seen & (1ull<<out))) return ordinary();
            seen|=1ull<<out;
        }
    }
    const auto& f = fmt_[(size_t)layer];
    if (f.tail || f.n_embd != 5120 || f.n_ff < 768 || f.n_ff > 2304 || f.n_ff%256 || f.bytes != f.down_off + f.d_row * f.n_embd ||
        f.down_off != f.up_off + f.up_row * f.n_ff || f.up_off != f.gu_row * f.n_ff) return ordinary();
    int rows_at[max_out] = {};
    size_t count = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (!lk.reading[i]) continue;
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || count >= blobs_.size() ||
            blobs_[count].dst != lk.host[i] || blobs_[count].bytes != f.bytes) return ordinary();
        rows_at[count++] = i;
    }
    if (count != blobs_.size()) return ordinary();
    static const bool check = std::getenv("BASALT_DEEPSEEK_VALIDATE_MISS") != nullptr;
    static const bool trace = std::getenv("BASALT_DEEPSEEK_TRACE_MISS") != nullptr;
    static thread_local int nm = 0;
    const bool dbg = trace && ++nm < 46;
    auto marker = [&](const char* label,int j=-1) {
        if (dbg) basalt::log::info("basalt stream", "n %d layer %d j %d status %s, %llu of %llu B",nm,layer,j,label,
                         (unsigned long long)prefix->load(std::memory_order_acquire),(unsigned long long)(count*f.bytes));
    };
    std::atomic<bool> retry(false);
    marker("starting");
    static thread_local uint64_t checked = 0, early = 0, retries = 0;
    bool began_early[max_out] = {};
    // One expert at a time, in file issue order. Mode 1 starts at the end
    // of each blob. Modes 2/3 additionally overlap the down / up reads.
    bool quantized[kernels::cpu::MAXT]={};
    if (!window) kernels::cpu::native_quant_act(f,x,act_);
    for (size_t j = 0; j < count; ++j) {
        const auto& blob = blobs_[j];
        const uint64_t base = j * f.bytes;
        const uint64_t begin = base + (mode == 3 ? f.up_off + f.up_row : mode == 2 ? f.down_off : f.bytes);
        if (begin > base + blob.bytes) return ordinary();
        marker("wait",int(j));
        if (!reads_.wait_prefix(begin,true)) {
            if (check) ++retries;
            marker("retry on lead",int(j));
            return ordinary();
        }
        if (check) began_early[j] = prefix->load(std::memory_order_acquire) < base + f.bytes;
        auto& job = cpu_jobs_[0];
        job = kernels::cpu::ExpertJobMulti{};
        job.blob = blob.dst;
        const int i=rows_at[j];
        if (!window) {
            job.nt = 1;
            job.nact[0] = act_;
            job.out[0] = rows + (size_t) i * f.n_embd;
        } else {
            // Keep the exact activation type, input order and output slots
            // of this expert's ordinary window job. A verified draft may
            // reuse one expert for several rows.
            for (int r=offsets[i];r<offsets[i+1];++r) {
                const int t=token[r];
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f,x+(size_t)t*f.n_embd,act_+(size_t)t*act_stride_);
                    quantized[t]=true;
                }
                job.nact[job.nt]=act_+(size_t)t*act_stride_;
                job.out[job.nt]=rows+(size_t)destination[r]*f.n_embd;
                ++job.nt;
            }
        }
        if (mode > 1) {
            job.read_prefix = prefix;
            job.batch_offset = base;
            job.retry_after_read = &retry;
            job.wait_state=&reads_;
            job.wait_until=[](void* r,uint64_t end) {return static_cast<FileReads*>(r)->wait_prefix(end);};
        }
        marker("enqueue",int(j));
        cpu_batch_active_ = pool_->start_split_multi_native(f,&job,1);
        marker("join",int(j));
        finish_cpu();
        marker("joined",int(j));
        if (retry.load(std::memory_order_acquire)) {
            if (check) ++retries;
            marker("retry on rows",int(j));
            return ordinary();
        }
    }
    // The reader remains authoritative even if CPU work completed first.
    if (!await_reads(err)) return false;
    marker("all read");
    if (check) {
        // Re-evaluate the original, fully materialized batch using the same
        // activation, format, clamping and CPU pool. Require identical words.
        static thread_local std::vector<float> baseline;
        baseline.resize((size_t)entries * f.n_embd);
        complete(baseline.data());
        marker("computed reference");
        for (size_t j = 0; j < count; ++j) {
            const int i=rows_at[j];
            const int nr=window ? offsets[i+1]-offsets[i] : 1;
            static thread_local uint64_t batches=0,multi=0;
            for (int b=0;b<nr;++b) {
                const int row=window ? destination[offsets[i]+b] : i;
                const size_t pos = (size_t)row * f.n_embd;
                if (std::memcmp(rows+pos, baseline.data()+pos, (size_t)f.n_embd*sizeof(float)) != 0) {
                    err = "deepseek41: streamed row mismatch at layer " + std::to_string(layer);
                    return false;
                }
                if (window) {
                    if (nr>1) ++multi;
                    if ((++batches%256)==0)
                        basalt::log::info("basalt deepseek41","verified %llu window rows, %llu shared an expert",
                            (unsigned long long)batches,(unsigned long long)multi);
                }
            }
            if (began_early[j]) ++early;
            if ((++checked % 256) == 0)
                basalt::log::info("basalt deepseek41","verified %llu streamed rows, %llu overlapped their own reads, %llu fallback batches",
                                  (unsigned long long)checked,(unsigned long long)early,(unsigned long long)retries);
        }
    }
    marker("exiting");
    return true;
}

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) {
        closed += (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (prompt_ext_limit_>=0) closed+=(uint64_t)std::max<int64_t>(0,ext_.full_bytes()-ext_.mapped_bytes());
    if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

void ExpertTier::report(const char* tag) const {
    if (forecast_) {
        const auto& x=*forecast_;
        basalt::log::info(s_.area.c_str(),"read forecast %s: %llu trials %llu matched %llu late %llu busy %llu errors, %llu of %llu bytes used",
                         tag,(unsigned long long)x.trials,(unsigned long long)x.found,(unsigned long long)x.late,
                         (unsigned long long)x.busy,(unsigned long long)x.errors,(unsigned long long)x.used,(unsigned long long)x.bytes);
    }
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    if (reuse_) basalt::log::info(s_.area.c_str(),"cache score samples %llu",(unsigned long long)reuse_->rows());
    if (evidence_rows_) basalt::log::info(s_.area.c_str(),"prompt cache samples %llu",(unsigned long long)evidence_seen_);
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into the RAM tier (%s)", tag, (long long) read_,
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace basalt::core
