// src/models/deepseek41/prefill_ffn_ahead.cpp - PrefillFfnImpl peer share, expert read-ahead and the prefetch loop.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/ggml/ggml.h"

namespace basalt::models::deepseek41 {

// The second card that computes layer `tl`'s peer experts in --gpu-mode peer, or null without one.
StqPeerPrefill* PrefillFfnImpl::stq_peer_for(int tl) const {
    if (stq_peers_.empty() || !tier_) return nullptr;
    if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
    const int idx = tier_->peer_card_index(tl);
    if (idx < 0 || (size_t) idx >= stq_peers_.size()) return nullptr;
    return stq_peers_[(size_t) idx].get();
}

prefill::PeerShare* PrefillFfnImpl::active_share(int tl) const {
    if (tier_)
        if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
    return split_share_;
}

// A layer's formats and its clamped SwiGLU, for the second card.
prefill::PeerShare::Layer PrefillFfnImpl::share_layer(int il) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.routed_ff(il));
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = staged_stride(el);
    sl.gu_stride = sl.stride;
    sl.down_off = L.down_off;
    sl.d_stride = sl.stride;
    sl.zero_copy = (el.gu_type != GGML_TYPE_NVFP4 && el.d_type != GGML_TYPE_NVFP4 &&
                    basalt::prefill::mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                    basalt::prefill::mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0);
        const int n_ff = g_.routed_ff(il);
    const float limit = g_.clamp_exp[(size_t) il];
    sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
        const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
        swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
    };
    return sl;
}

// Starts the second card on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
// fill the layer's rows from `at` on (or reduce into `rows_ + at * n_embd`, setting `peer_acc`). Returns end in `end`.
bool PrefillFfnImpl::start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                                const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h,
                                const float*& peer_acc, void* stream, std::string& err) {
    peer_acc = nullptr;
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) {
        err = "deepseek41: missing peer share";
        return false;
    }
    std::vector<std::vector<int32_t>> tok(peer.size()), pair_idx(peer.size());
    std::vector<prefill::PeerShare::Expert> ex;
    end = at;
    for (size_t i = 0; i < peer.size(); ++i) {
        const int e = peer[i];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        for (int32_t p : by[(size_t) e]) {
            tok[i].push_back(p / K);
            pair_idx[i].push_back(p);
            map_h[(size_t) p] = (int32_t) end++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        x1.tok = tok[i].data();
        x1.pair = pair_idx[i].data();
        x1.n = (int) tok[i].size();
        ex.push_back(x1);
    }
    float* const dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = dst;
    if (!sh->run(share_layer(il), x, T, ex, dst, stream, err, w ? &red : nullptr)) return false;
    if (red.active) {
        peer_acc = dst;
        for (size_t i = 0; i < peer.size(); ++i)
            for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = -1;
    }
    return true;
}

// Orders layer `tl`'s peer experts identically for `prepare_peer` and `routed_ahead`: up to `kPreStage` RAM experts
// lead so `prepare_peer` hides their host-to-device transfer during pre-route attention, and the remaining RAM experts
// interleave evenly among zero-copy peer-resident experts so staging overlaps compute without stalling `s_prod`.
std::vector<int> PrefillFfnImpl::peer_order(int tl) const {
    std::vector<int> ram, home;
    for (int e = g_.n_expert - 1; e >= 0; --e) {
        if (!on_peer_[(size_t) tl][(size_t) e]) continue;
        if (tier_->locate(tl, e).peer) home.push_back(e);
        else ram.push_back(e);
    }
    constexpr size_t kPreStage = 12;   // 2 stage buffers x 6 launch_experts
    std::vector<int> out;
    out.reserve(ram.size() + home.size());
    const size_t lead = std::min(ram.size(), kPreStage);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead;
    const size_t nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (ptrdiff_t) lead, ram.end());
    } else {
        size_t ri = 0, hi = 0;
        while (ri < rem_ram || hi < nh) {
            // Emit whichever list is further behind its proportional share.
            if (hi == nh || (ri < rem_ram && (ri + 1) * nh <= (hi + 1) * rem_ram)) out.push_back(ram[lead + ri++]);
            else out.push_back(home[hi++]);
        }
    }
    return out;
}

// The second card's experts of layer `il` in a long chunk start their staging before its routing.
void PrefillFfnImpl::prepare_peer(int il) {
    const int tl = il - tier_lo_;   // the tier's and this card's own layer index
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) return;
    const std::vector<int> order = peer_order(tl);
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(order.size());
    for (int e : order) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        ex.push_back(x1);
    }
    if (!ex.empty()) sh->prepare(share_layer(il), ex);
}

// Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
// long chunk (`use_lead` true) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
int PrefillFfnImpl::peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
               int tokens, bool use_lead) const {
    const DevTensor* qb = m_.tensor(tier_lo_ + layer, "attn_q_b.weight");
    const double pre_cycles = use_lead ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                               : prefillp::kPreRouteCycles)
                                       : 0.0;
    if (tier_ && tier_->share_for(layer))
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, pre_cycles);
    if (!split_share_) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
    const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * pre_cycles / split_rates_.sm_hz0 : 0.0;
    const double in_row =
        (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const double out_cap = (tokens > 0 && split_share_->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, (double) el.blob_bytes, in_row,
                              out_row, lead, -1.0, act_bytes, out_cap);
}

bool PrefillFfnImpl::share_buffers(std::string& err) {
    if (hrows_) return true;
    (void) err;
    const PromptHost& host = m_.prompt_host();
    hx_ = host.hx;
    hrows_ = host.hrows;
    act_ = host.act;
    return true;
}

// Takes out of `used` what the second card and the CPU compute, and starts them; the main card's bus carries the rest.
bool PrefillFfnImpl::plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err) {
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        if ((int64_t) T * K >= prefillp::ahead_pairs()) return true;
    if (!g_.routed_by_layer.empty() && tier_->peer()) return true;
    int pinned = 0;
    for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
    if (pinned == 0 && !tier_->peer()) return true;
    if (!share_buffers(err)) return false;
    const size_t n = (size_t) g_.n_embd;
    std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
    int rows = 0;
    // the CPU's: one-row experts, then two-row ones, while the bus would still carry as many experts as it has rows.
    // When a split-mode PeerShare helper GPU is already running in parallel on its own PCIe link, skip the slower CPU
    // fallback once T >= 512 so neither GPU stalls waiting on cpu_thread.join().
    const bool skip_cpu = split_share_ != nullptr && T >= 512;
    std::vector<int32_t> tok_row((size_t) T, -1);
    for (int c = 1; !skip_cpu && c <= kCpuRows; ++c) {
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
            if (s.cpu_rows + c > pinned - (int) s.jobs.size() - 1 || rows + c > prefillp::kShareRows) break;
            kernels::cpu::ExpertJobMulti j;
            j.blob = src.pinned;
            j.nt = c;
            for (int i = 0; i < c; ++i) {
                const int32_t p = by[(size_t) e][(size_t) i], t = p / K;
                if (tok_row[(size_t) t] < 0) {
                    tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                    s.act_tokens.push_back(t);
                }
                j.nact[i] = act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
                j.out[i] = hrows_ + (size_t) rows * n;
                s.pair.push_back(p);
                ++rows;
            }
            s.jobs.push_back(j);
            stays[(size_t) e] = 1;
            s.cpu_rows += c;
        }
    }
    // the second card's: its own experts, and the RAM ones it reads over its own link where that prices lower
    std::vector<int> peer;
    if (active_share(tl)) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer) {
                peer.push_back(e);
                peer_rows += c;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += c;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());   // the main card walks ids upward, the second card takes from the top
        std::vector<int64_t> ram_rows;
        for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
        const int take = peer_count(tl, ram_rows, main_rows, main_bytes, peer_rows, T, /*use_lead=*/false);
        peer.insert(peer.end(), ram.begin(), ram.begin() + take);
        for (int e : peer) stays[(size_t) e] = 1;
    }
    if (rows == 0 && peer.empty()) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
    int64_t at = 0;
    for (int e : used) at += (int64_t) by[(size_t) e].size();
    if (!peer.empty()) {
        if (!start_peer(il, T, x, w, by, peer, at, at, map_h, s.peer_acc, stream, err)) return false;
        s.peer = true;
        s.layer = tl;
        s.peer_share = active_share(tl);
        s.peer_stream = stream;
    }
    s.cpu_at = at;
    for (size_t i = 0; i < s.pair.size(); ++i) map_h[(size_t) s.pair[i]] = (int32_t) (at + (int64_t) i);
    if (rows == 0) return true;
    if (cudaMemcpyAsync(hx_, x, (size_t) T * n * 4, cudaMemcpyDeviceToHost, ids_st_) != cudaSuccess ||
        cudaStreamSynchronize(ids_st_) != cudaSuccess) {
        err = "deepseek41: reading a short read's activations failed";
        return false;
    }
    s.cpu_thread = std::thread([this, tl, &s] {
        const kernels::cpu::NativeFmt& f = tier_->fmt(tl);
        for (size_t i = 0; i < s.act_tokens.size(); ++i)
            kernels::cpu::native_quant_act(f, hx_ + (size_t) s.act_tokens[i] * g_.n_embd, act_ + i * kernels::cpu::kNativeActBytes);
        tier_->pool()->run_split_multi_native(f, s.jobs.data(), (int) s.jobs.size());
    });
    return true;
}

// The rows of the CPU and the second card join the others'.
bool PrefillFfnImpl::finish_share(Share& s, void* stream, std::string& err) {
    s.join();
    if (s.peer) {
        s.peer = false;
        if (!active_share(s.layer)->join(stream, err)) return false;
    }
    if (s.pair.empty()) return true;
    const size_t rows = s.pair.size(), n = (size_t) g_.n_embd;
    cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, hrows_, rows * n * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    return true;
}

// Which experts of each layer the second card computes in a long chunk: its own, and the RAM ones it reads over its
// own link where that prices lower, at the layer's tokens with every expert taking an even share of the rows (the
// groups are staged before the routing is known). The card's layers, in its order: l is the tier's index too.
void PrefillFfnImpl::plan_peer() {
    const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
    on_peer_.assign((size_t) nl, std::vector<uint8_t>((size_t) NE, 0));
    if (!has_share()) return;
    for (int l = 0; l < run_layers_; ++l) {
        const int64_t each = (int64_t) layer_tokens_[(size_t) l] * K / NE;
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = NE - 1; e >= 0; --e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.peer) {
                on_peer_[(size_t) l][(size_t) e] = 1;
                peer_rows += each;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += each;
                if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
            }
        }
        const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows,
                                    layer_tokens_[(size_t) l], /*use_lead=*/true);
        for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = 1;
    }
}

// Brings the experts only the file holds, in the order the products take them, a ring's worth ahead of them into
// the pinned ring. Piece `seq` of that order sits in ring slot seq % ring_pieces_; a slot is read again once the copy
// out of it is done. The card's layers, in its order: l is the tier's index too.
bool PrefillFfnImpl::start_ahead(cudaStream_t compute) {
    const int nl = run_layers_;
    plan_peer();
    pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
    pf_list_.assign((size_t) nl, {});
    pf_base_.assign((size_t) nl + 1, 0);
        pf_wait_us_ = 0;
        pf_file_bytes_ = 0;
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev || src.pinned || src.peer) continue;
            pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
            pf_list_[(size_t) l].push_back(e);
        }
            const size_t count = pf_list_[(size_t) l].size();
            pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) count;
            if (pf_profile_) pf_file_bytes_ += count * m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
    }
    pf_on_ = false;
    const PromptHost& host = m_.prompt_host();
    ring_ = host.ring;
    ring_pieces_ = host.ring_pieces;
    if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;   // a launch's pieces must fit at once
    if (!ahead_buffers()) return false;
        if (!enter_stage_path(StagePath::Ahead, compute)) return false;
        const cudaError_t copied = cudaStreamSynchronize(copy_);
        if (reuse_ahead_stages_ && copied != cudaSuccess) {
            stage_path_.fail((int) copied);
            return false;
        }
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = consumed_ = 0;
    if (pf_base_.back() > 0) {
            if (pf_use_progressive_ && !pf_pool_) {
                auto candidate = std::make_unique<ProgressiveExpertReads>();
                if (candidate->open(progressive_workers())) pf_pool_ = std::move(candidate);
                else {
                    pf_use_progressive_ = false;
                    basalt::log::warn("basalt deepseek41", "progressive expert prefetch worker start failed; using the stock reader");
                }
            }
        pf_on_ = true;
            if (pf_pool_) {
                if (!pp_direct_checked_) {
                    pp_direct_checked_ = true;
                    if (env_enabled("BASALT_DEEPSEEK_PP_DIRECT_EXPERTS")) {
                        const char* path = env_enabled("BASALT_DEEPSEEK_EMBEDDED_EXPERTS")
                                             ? "@pack" : std::getenv("BASALT_DEEPSEEK_DIRECT_EXPERT_SIDECAR");
                        const auto& source = m_.pack().experts_range;
                        auto reader = std::make_unique<PrefillDirectExperts>();
                        std::string why = "the standalone expert path is unset";
                        if (path && *path && reader->open(source.path, m_.experts_fd(), path,
                                                          source.offset, source.bytes, why)) {
                            pp_direct_ = std::move(reader);
                            basalt::log::info("basalt deepseek41", "prompt experts use unbuffered range reads");
                        } else {
                            basalt::log::warn("basalt deepseek41", "prompt expert sidecar unavailable: %s", why.c_str());
                        }
                    }
                }
                bool memo_candidate = false;
                const bool memo_enabled = env_enabled("BASALT_DEEPSEEK_PP_MEMO_4G");
                // Cache only chunks that stop before the final layers. Filling a new
                // memo on the last chunk consumes RAM without saving a future read.
                if (memo_enabled && !pp_memo_checked_ && nl < g_.n_layers && (size_t)nl == layer_tokens_.size()) {
                    const int cards = m_.cards(), slots = m_.prompt_lanes();
                    const char* memo_cap = std::getenv("BASALT_DEEPSEEK_PP_MEMO_GIB");
                    const bool dynamic = memo_cap && std::strcmp(memo_cap,"auto") == 0;
                    const PromptMemoGate gate{
                        pp_direct_ != nullptr, cards, slots, tier_lo_, nl, (int) g_.n_layers,
                        layer_tokens_.empty() ? 0 : layer_tokens_.front(),
                        dynamic ? 8192 : prefillp::home_chunk(cards, slots, m_.context()), platform::available_memory(),
                    };
                    const char* reason = gate.rejection();
                    if (dynamic && gate.rows >= gate.home_rows && gate.direct && gate.cards == 1 &&
                        gate.slots == 1 && gate.first_layer == 0 && nl * 2 == g_.n_layers &&
                        gate.available_bytes >= (6ull << 30)) reason = nullptr;
                    if (!pp_memo_gate_reported_) {
                        basalt::log::info("basalt deepseek41",
                                          "prompt expert memo gate: %s, direct %d, cards %d, slots %d, first layer %d, "
                                          "active layers %d/%d, rows %d, home %d, available %.3f GiB",
                                          reason ? reason : "eligible", (int) gate.direct, gate.cards, gate.slots,
                                          gate.first_layer, gate.active_layers, gate.total_layers, gate.rows,
                                          gate.home_rows, (double) gate.available_bytes / (1ull << 30));
                        pp_memo_gate_reported_ = true;
                    }
                    if (!reason) {
                        pp_memo_checked_ = true;
                        memo_candidate = true;
                        uint64_t limit = kPromptMemoBytes;
                        if (dynamic) {
                            const uint64_t keep=(5ull<<30)+(640ull<<20);
                            limit = std::min<uint64_t>(12ull<<30,gate.available_bytes>keep ? gate.available_bytes-keep : 0);
                        } else if (memo_cap) {
                            const uint64_t request = std::strcmp(memo_cap,"8") == 0 ? 8ull << 30 :
                                                     std::strcmp(memo_cap,"6") == 0 ? 6ull << 30 : limit;
                            // Allow the extension only when five GiB of host headroom will remain.
                            if (gate.available_bytes >= (9ull << 30))
                                limit = std::min<uint64_t>(request, gate.available_bytes - (5ull << 30));
                        }
                        pp_memo_ = std::make_unique<PrefillExpertMemo>(limit, gate.active_layers);
                    }
                }
                std::vector<ProgressiveExpertReads::Piece> pieces;
                pieces.reserve((size_t) pf_base_.back());
                uint64_t plan = 14695981039346656037ull;
                for (int l = 0; l < nl; ++l) {
                    const ExpertLayer& layer = m_.pack().experts[(size_t) (tier_lo_ + l)];
                    const uint64_t offset = m_.pack().experts_range.offset + layer.offset;
                    if (memo_candidate && pp_memo_) pp_memo_->layer();
                    for (int e : pf_list_[(size_t) l]) {
                        const uint64_t at = offset + (uint64_t) e * layer.blob_bytes;
                        pieces.push_back({at, layer.blob_bytes});
                        if (pp_memo_) {
                            plan = (plan ^ at) * 1099511628211ull;
                            plan = (plan ^ layer.blob_bytes) * 1099511628211ull;
                            if (memo_candidate) pp_memo_->admit(at, layer.blob_bytes);
                        }
                    }
                }
                pp_memo_fingerprint_ = plan;
                const char* rounds=std::getenv("BASALT_DEEPSEEK_PP_PREFIX_ROUNDS");
                const int min_chunks=rounds && std::strcmp(rounds,"2")==0 ? 2 : 3;
                if (!prefix_cache_ && pp_direct_ && nl * 2 == g_.n_layers && tier_lo_ == 0 &&
                    m_.cards() == 1 && m_.prompt_lanes() == 1 && !layer_tokens_.empty() &&
                    (layer_tiles_ > 1 || layer_tokens_[0] >= 16384) && prefix_left_ >= int64_t(min_chunks) * layer_tokens_[0] &&
                    env_enabled("BASALT_DEEPSEEK_PP_PREFIX_CACHE")) {
                    prefix_cache_ = std::make_unique<PrefixCache>(*tier_, *pp_direct_);
                    prefix_cache_->plan(nl, (int) g_.n_expert, pf_base_, pieces, pp_memo_.get());
                    if (prefix_cache_->capacity())
                        basalt::log::info("basalt deepseek41","prompt packing: %zu complete rows (%zu split over slots), %llu / %llu bytes",
                                          prefix_cache_->cached(),prefix_cache_->split(),(unsigned long long)prefix_cache_->bytes(),
                                          (unsigned long long)prefix_cache_->capacity());
                    basalt::log::info("basalt deepseek41", "prompt cache: %.3f GiB of temporarily inactive host "
                                      "experts, %lld rows to the full layers",
                                      (double) prefix_cache_->bytes() / (1ull << 30), (long long) prefix_left_);
                }
                if (memo_candidate && pp_memo_)
                    basalt::log::info("basalt deepseek41", "prompt expert memo planned: %zu blobs, %.3f GiB",
                                      pp_memo_->entries(), (double) pp_memo_->planned() / (1ull << 30));
                if (prefix_cache_ && refill_tail_ && nl==20 && layer_tokens_.size()==40 &&
                    layer_tiles_==1 && tier_lo_==0 && m_.prompt_lanes()==1 && m_.cards()==1) {
                    const char* q=std::getenv("BASALT_DEEPSEEK_PP_RESTORE");
                    if (q && q[0]>='1' && q[0]<='4' && !q[1]) prefix_cache_->start_restore(q[0]-'0');
                }
                pf_pool_->start(std::move(pieces), ring_, ring_pieces_, slot_,
                                [fd = m_.experts_fd(), direct = pp_direct_.get(), memo = pp_memo_.get(), prefix = prefix_cache_.get()]
                                (const ProgressiveExpertReads::Piece& p, uint8_t* dst) {
                                    const auto load = [fd, direct](uint64_t at, size_t bytes, uint8_t* data) {
                                        return direct ? direct->read(at, bytes, data)
                                                      : platform::pread_all(fd, data, bytes, at);
                                    };
                                    const auto read = [memo, &load](uint64_t at, size_t bytes, uint8_t* data) {
                                        return memo ? memo->read(at, bytes, data, load) : load(at, bytes, data);
                                    };
                                    return prefix ? prefix->read(p.offset, p.bytes, dst, read) : read(p.offset, p.bytes, dst);
                                }, pf_profile_);
            } else {
                pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
            }
    }
    prepare_peer(tier_lo_);
        start_stage_worker();
    return true;
    }

    // Keep the main stream issuing computation when a *future* group is
    // still on disk. Only this thread can mutate the copy cursor, the
    // staging ring and its completion list. The consumer releases the
    // stage after recording D.done. The existing copy_/compute event
    // dependencies remain authoritative for all device accesses.
void PrefillFfnImpl::start_stage_worker() {
        if (!pf_on_ || !pf_pool_ || !pp_direct_ || m_.cards()!=1 || m_.prompt_lanes()!=1 ||
            layer_tiles_!=1 || tier_lo_!=0 || has_stq_ || g_.n_expert!=384 || g_.n_used!=6) return;
        const char* opt = std::getenv("BASALT_DEEPSEEK_PP_ASYNC");
        if (!opt || *opt<'1' || *opt>'6' || opt[1]) return;
        stage_limit_ = std::min<int>(*opt-'0',prefillp::kAheadSlots);
        stage_stop_ = stage_failed_ = false;
        stage_message_.clear();
        stage_published_ = 0;
        stage_granted_ = stage_limit_;
        stage_wait_us_=0;
        const int64_t groups=(int64_t)run_layers_*((g_.n_expert+kStageExperts-1)/kStageExperts);
        try {
            stage_worker_=std::thread([this,groups]{
                try {
                    core::OnDevice here(device_);
                    std::unique_lock<std::mutex> guard(stage_mutex_);
                    while (issued_<groups) {
                        stage_cv_.wait(guard,[&]{return stage_stop_ || issued_<stage_granted_;});
                        if (stage_stop_) return;
                        guard.unlock();
                        std::string msg;
                        const bool posted=issue_next(msg);
                        const auto status=cudaGetLastError();
                        const bool ok=posted && (status==cudaSuccess || status==cudaErrorNotReady);
                        guard.lock();
                        if (!ok) {
                            stage_failed_=true;
                            stage_message_=std::move(msg);
                            stage_cv_.notify_all();
                            return;
                        }
                        stage_published_=issued_;
                        stage_cv_.notify_all();
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> guard(stage_mutex_);
                    stage_failed_=true;
                    stage_cv_.notify_all();
                }
            });
        } catch (...) {
            basalt::log::warn("basalt deepseek41","using inline expert staging");
        }
    }

bool PrefillFfnImpl::wait_for_stage(std::string& err) {
        using Clock=std::chrono::steady_clock;
        auto t=pf_profile_ ? Clock::now() : Clock::time_point{};
        std::unique_lock<std::mutex> guard(stage_mutex_);
        stage_cv_.wait(guard,[&]{return stage_failed_ || stage_published_>consumed_;});
        if (pf_profile_) stage_wait_us_+=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t).count();
        if (!stage_failed_) return true;
        err=stage_message_.empty() ? "deepseek41: background prefill copy failed" : stage_message_;
        return false;
    }
void PrefillFfnImpl::stop_stage_worker() {
        if (!stage_worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> guard(stage_mutex_);
            stage_stop_=true;
        }
        stage_cv_.notify_all();
        stage_worker_.join();
        if (pf_profile_)
            basalt::log::info("basalt deepseek41","background staging: window %d, published %lld groups, consumer wait %.3f ms",
                              stage_limit_,(long long)stage_published_,(double)stage_wait_us_/1e3);
}

// Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
void PrefillFfnImpl::release_done(bool wait_oldest) {
    int64_t upto = -1;
    while (!pf_out_.empty()) {
        const auto [ev, end] = pf_out_.front();
        if (wait_oldest) {
            cudaEventSynchronize(ev);
            wait_oldest = false;
        } else if (cudaEventQuery(ev) != cudaSuccess) {
            break;
        }
        upto = end;
        pf_events_.push_back(ev);
        pf_out_.pop_front();
    }
    if (upto < 0) return;
        if (pf_pool_ && pf_on_) {
            pf_pool_->release(upto);
            return;
        }
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_released_ = upto;
    pf_cv_.notify_all();
}

// Waits until ring piece `seq` is read. While it waits, the slots of finished copies go back to the reader, which may
// be waiting for one.
bool PrefillFfnImpl::wait_ready(int64_t seq, std::string& err) {
        using Clock = std::chrono::steady_clock;
        const auto start = pf_profile_ ? Clock::now() : Clock::time_point{};
        const auto finished = [&](bool ok) {
            if (pf_profile_) pf_wait_us_ += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
            return ok;
        };
        if (pf_pool_) {
            using State = ProgressiveExpertReads::State;
            for (;;) {
                release_done(false);
                const State state = pf_pool_->ready(seq, pf_out_.empty());
                if (state == State::Ready) return finished(true);
                if (state == State::Failed) {
                    err = "deepseek41: short read of an expert blob";
                    return finished(false);
                }
                release_done(true);
            }
        }
    for (;;) {
        release_done(false);
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
            if (pf_failed_) {
                err = "deepseek41: short read of an expert blob";
                    return finished(false);
            }
                if (pf_ready_ > seq) return finished(true);
        }
        release_done(true);
    }
    }

bool PrefillFfnImpl::enter_stage_path(StagePath path, cudaStream_t compute) {
        if (!reuse_ahead_stages_) return true;
        // Both consumers normally wait on the same Stage's copied/done events. Fence a mode change as well:
        // work from an interrupted chunk or an unconsumed prefetched group must finish before the other mode.
        return stage_path_.enter(path, [&]() {
            const cudaError_t computed = cudaStreamSynchronize(compute);
            return (int) (computed == cudaSuccess ? cudaStreamSynchronize(copy_) : computed);
        });
    }

bool PrefillFfnImpl::stage_path_error(std::string& err) const {
        err = std::string("deepseek41: cannot synchronize the shared expert stages: ") +
              cudaGetErrorString((cudaError_t) stage_path_.error());
        return false;
    }

PrefillFfnImpl::Stage& PrefillFfnImpl::ahead_stage(int64_t stage_number) {
        const int slots = prefillp::kAheadSlots + (layer_tiles_ > 1 ? (int)extra_stages_.size() : 0);
        const int index = (int) (stage_number % slots);
        if (index >= prefillp::kAheadSlots) return extra_stages_[(size_t)(index - prefillp::kAheadSlots)];
        return index < prefillp::borrowed_ahead_stages(reuse_ahead_stages_) ? stage_[index] : dstage_[index];
}

bool PrefillFfnImpl::ahead_buffers() {
    if (ahead_ready_) return true;
    const size_t E = (size_t) cap_ * g_.n_used;
    if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
        const int borrowed = prefillp::borrowed_ahead_stages(reuse_ahead_stages_);
        for (int i = borrowed; i < prefillp::kAheadSlots; ++i) {
            Stage& b = dstage_[i];
        if ((!b.blobs && !dev(b.blobs, slot_ * kStageExperts)) ||
            (!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
            (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
            (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
            (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
            (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
            (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
            return false;
    }
    ahead_ready_ = true;
        if (borrowed)
            basalt::log::info("basalt deepseek41", "MMQ read-ahead borrows %d of %d weight stages (%.1f MiB less VRAM)",
                              borrowed, prefillp::kAheadSlots, (double) (slot_ * kStageExperts * borrowed) / (1ull << 20));
    return true;
}

// Starts the copies of the next group of experts (in layer order) into its slot; they depend on no routing. VRAM
// experts execute in place via w_gu/w_dn pointer tables. A peer without an MMQ share supplies staged weights.
bool PrefillFfnImpl::issue_next(std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int l = (int) (issued_ / G), g = (int) (issued_ % G);   // the card's layer, in its order
        Stage& D = ahead_stage(issued_);
        const auto* group=m_.pack().priority(tier_lo_+l);
        const bool fixed=group && group->has(g*kStageExperts);
        const ExpertLayer& el=fixed ? group->layer : m_.pack().experts[(size_t)(tier_lo_+l)];
        const int stage_width=fixed ? group->width : g_.routed_ff(tier_lo_+l);
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, stage_width);
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, stage_width) == 0;
    int64_t last = -1;   // the group's last ring piece
    if (pf_on_)
        for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
            if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
    if (last >= 0 && !wait_ready(last, err)) return false;
        if (cudaEventSynchronize(D.copied)!=cudaSuccess || cudaStreamWaitEvent(copy_, D.done, 0)!=cudaSuccess) {
            err="deepseek41: could not acquire prefill weight buffers";
            return false;
        }
    int nq = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        nq = q + 1;
        if (on_peer_[(size_t) l][(size_t) e]) {
            D.h_w_gu[q] = nullptr;
            D.h_w_dn[q] = nullptr;
            continue;
        }
        uint8_t* dst = D.blobs + staged_stride(el) * (size_t) q;
        const core::ExpertTier::Source src = tier_->locate(l, e);
        if (src.dev && zero_copy) {
            D.h_w_gu[q] = src.dev;
            D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
        } else if (src.dev) {
            cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else if (src.peer && !g_.routed_by_layer.empty()) {
            if (!stage_peer(l, fixed, dst, src.peer, el.blob_bytes, err)) return false;
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else if (src.pinned) {
            cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else {
            const int64_t seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
            cudaMemcpyAsync(dst, ring_ + (size_t) (seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        }
    }
    if (zero_copy && nq > 0) {
        cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
    }
        if (cudaEventRecord(D.copied, copy_)!=cudaSuccess) {
            err="deepseek41: could not publish prefill weight buffers";
            return false;
        }
    if (last >= 0) {
        cudaEvent_t ev = nullptr;
        if (!pf_events_.empty()) {
            ev = pf_events_.back();
            pf_events_.pop_back();
        } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create a ring event";
            return false;
        }
        cudaEventRecord(ev, copy_);
        pf_out_.emplace_back(ev, last + 1);
    }
    ++issued_;
    return true;
}

    // A single large expert in the same staging window and original token
    // order as the MMQ path. Both GEMMs accumulate into FP32. No change to
    // selection, clamping, expert reduction order, KV storage, or decoding.
bool PrefillFfnImpl::whole_tc(const ExpertLayer& el, const kernels::NativeExpertLayout& L, const void* ptr,
                  int layer, const float* x, int64_t pos, int64_t count, cudaStream_t st, std::string& err) {
        constexpr int n=5120,ff=2304;
        const float one=1.f,zero=0.f;
        const size_t elems=n*ff;
        auto* const gu16=reinterpret_cast<uint16_t*>(gu_+kTcRows*2*ff);
        auto* const dn16=gu16+2*elems;
        auto* const xv=reinterpret_cast<uint16_t*>(xq1_);
        auto* const hv=reinterpret_cast<uint16_t*>(xq2_);
        const uint8_t* p=static_cast<const uint8_t*>(ptr);
        if (!p || !blas_ || L.bytes!=el.blob_bytes || L.down_off!=2*L.up_off || count<=0 ||
            pos<0 || pos+count>(int64_t)cap_*6) {
            err="deepseek41: invalid expanded expert";
            return false;
        }
        kernels::iq_dequant_gu_f16(el.gu_type,p,p+L.up_off,ff,n,gu16,st);
        kernels::iq_dequant_f16(el.d_type,p+L.down_off,elems,dn16,st);
        for (int64_t offset=0; offset<count; offset+=kTcRows) {
            const int take=(int)std::min<int64_t>(kTcRows,count-offset);
            gather_f32_to_f16(x,tok_all_+pos+offset,xv,take,n,st);
            if (cublasGemmEx(blas_,CUBLAS_OP_T,CUBLAS_OP_N,2*ff,take,n,&one,gu16,CUDA_R_16F,n,
                             xv,CUDA_R_16F,n,&zero,gu_,CUDA_R_32F,2*ff,CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP)!=CUBLAS_STATUS_SUCCESS) {
                err="deepseek41: expanded gate/up GEMM failed";
                return false;
            }
            swiglu_interleaved_clamped_f16(gu_,hv,take,ff,g_.clamp_exp[(size_t)layer],st);
            if (cublasGemmEx(blas_,CUBLAS_OP_T,CUBLAS_OP_N,n,take,ff,&one,dn16,CUDA_R_16F,ff,
                             hv,CUDA_R_16F,ff,&zero,rows_+(size_t)(pos+offset)*n,CUDA_R_32F,n,
                             CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)!=CUBLAS_STATUS_SUCCESS) {
                err="deepseek41: expanded down GEMM failed";
                return false;
            }
        }
        ++tc_jobs_;
        tc_pairs_+=count;
        return true;
    }
// The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
// layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
// computes its share beside them.
bool PrefillFfnImpl::routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                      std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used, NE = g_.n_expert;
        const int G = (NE + kStageExperts - 1) / kStageExperts;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        // For a replay only the tile's activations and dispatch map change.
        // The last replay releases each group to the *next* layer via D.done.
        const int64_t layer_start = (int64_t) (il - tier_lo_) * G;
        // Poll here too. When the work is GPU-bound, the host read queue may
        // otherwise stand still mid-chunk. Diagnostic pressure is opt-in.
        if (pp_memo_ && !layer_tile_) {
            static const bool force_trim=env_enabled("BASALT_DEEPSEEK_VALIDATE_TRIM");
            pp_memo_->relieve(force_trim && il==16 && !pp_memo_->released());
        }
        const int64_t issue_limit = layer_tile_ + 1 < layer_tiles_ ? layer_start + G : (int64_t) run_layers_ * G;
        if (layer_tile_) {
            if (issued_ != layer_start + G || consumed_ != issued_) {
                err = "deepseek41: layer replay requested before complete staging";
                return false;
            }
            consumed_ = layer_start;
        }
        if (layer_tiles_ > 1 && consumed_ != layer_start) {
            err = "deepseek41: inconsistent stage cursor at a tile boundary";
            return false;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.routed_ff(il));
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        basalt::core::ds_route_trace(0, il, T * K, h_ids_);
        m_.pack().remap_experts(il,h_ids_,T*K);
        prompt_evidence(il,T,K);
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        int32_t* const tok_h = h_tok_[buf];
        std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        // the main card's rows first, expert by expert (the second card's experts take none here); the second card's block
        // after them
        const std::vector<uint8_t>& away = on_peer_[(size_t) (il - tier_lo_)];
        auto here = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
        int32_t tok_n = 0;
        std::vector<int64_t> start((size_t) NE + 1, 0);
        std::vector<int> peer;
        for (int e = 0; e < NE; ++e) {
            if (away[(size_t) e]) {
                peer.push_back(e);   // with or without rows: its staging may have started already
            } else {
                for (int32_t p : by[(size_t) e]) {
                    map_h[(size_t) p] = tok_n;
                    tok_h[tok_n++] = p / K;
                }
            }
            start[(size_t) e + 1] = (int64_t) tok_n;
        }
        if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int64_t end = 0;
        const float* peer_acc=nullptr;
        if (!peer.empty() && !start_peer(il, T, x, w, by, peer, (int64_t) tok_n, end, map_h, peer_acc, st, err)) return false;
        if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.routed_ff(il)) == 0;
        static const int wide_mode=[] {
            const auto* s=std::getenv("BASALT_DEEPSEEK_PP_I128");
            return s && *s>='1' && *s<='3' && !s[1] ? *s-'0' : 0;
        }();
        const int wide=(tok_n>0 && T>=4096 && T<=65536 && fold_ && !reference_ && !tc_min_ && !has_stq_ &&
                        g_.n_embd==5120 && K==6 && g_.n_ff_exp==2304 && g_.n_expert==384 &&
                        g_.routed_ff(il)%256==0 && m_.prompt_lanes()==1 && peer.empty() &&
                        el.gu_type>=GGML_TYPE_BS_TS0 && el.gu_type<=GGML_TYPE_BS_TL3 &&
                        el.d_type>=GGML_TYPE_BS_TS0 && el.d_type<=GGML_TYPE_BS_TL3) ? wide_mode : 0;
        if(wide) {
            static const bool once=[] {
                basalt::log::info("basalt deepseek41","128-activation prompt mode %d",wide_mode);
                return true;
            }();
            (void)once;
        }
        if(wide&1)mmq::quantize_128(x,xq_tok_,T,5120,0.f,false,st);
        else if (tok_n > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);
        const bool tc=tc_min_ && T>=tc_min_ && tok_n>0 && !has_stq_ &&
                      kernels::iq_supported(el.gu_type) && kernels::iq_supported(el.d_type) &&
                      el.gu_type!=kNvfp4 && el.d_type!=kNvfp4;
        if (fold_) {
            if (tc || !peer.empty() || tok_n!=T*6 || T>cap_ || out!=work_+(size_t)cap_*g_.n_embd) {
                err="deepseek41: invalid streaming-sum workspace";
                return false;
            }
            // quantize(x) was the last use of the normalized input. The high
            // plane now holds partial sums and eventually the entire output.
            cudaMemcpyAsync(map_,map_h,(size_t)T*K*4,cudaMemcpyHostToDevice,st);
        }
        if (tc && cublasSetStream(blas_,st)!=CUBLAS_STATUS_SUCCESS) {
            err="deepseek41: cannot place expanded products on the compute stream";
            return false;
        }

        size_t bnd_off = 0;
        for (int g = 0; g < G; ++g) {
            const auto* priority=m_.pack().priority(il);
            const bool wide_group=priority && priority->has(g*kStageExperts);
            const ExpertLayer& wide_layer=wide_group ? priority->layer : el;
            const int group_width=wide_group ? priority->width : g_.routed_ff(il);
            const auto group_layout=wide_group ?
                kernels::native_expert_layout(wide_layer.gu_type,wide_layer.d_type,g_.n_embd,group_width) : L;
            if(wide_group && (group_layout.bytes!=wide_layer.blob_bytes || !tier_ || !zero_copy)){
                err="deepseek41: incompatible resident group";return false;
            }
            if (stage_worker_.joinable()) {
                if (!wait_for_stage(err)) return false;
            } else {
                while (issued_ <= consumed_)
                    if (!issue_next(err)) return false;
            }
            Stage& D = ahead_stage(consumed_);
            const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
            cudaStreamWaitEvent(st, D.copied, 0);
            // sub-ranges of experts of at most max_rows_ rows (one range unless the routing is very skewed); an expert
            // without rows here inside a range takes no tile
            for (int q0 = e0; q0 < e1;) {
                if (here(q0) == 0) {
                    ++q0;
                    continue;
                }
                if (tc && here(q0)>=tc_min_) {
                    if (!whole_tc(wide_layer,group_layout,D.h_w_gu[q0-e0],il,x,start[(size_t)q0],here(q0),st,err)) return false;
                    ++q0;
                    continue;
                }
                int q1 = q0, last = q0;
                int64_t rows = 0, max_rows = 0;
                while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                    if (tc && here(q1)>=tc_min_) break;
                    rows += here(q1);
                    max_rows = std::max<int64_t>(max_rows, here(q1));
                    if (here(q1) > 0) last = q1;
                    ++q1;
                }
                q1 = last + 1;
                // A group that exceeds the cap consists of one expert. Keep
                // that expert staged, and scatter stripes to consecutive rows.
                const int64_t full_rows = rows;
                for (int64_t sub = 0; sub < full_rows; sub += max_rows_) {
                    rows = std::min(max_rows_, full_rows - sub);
                    if (full_rows > max_rows_) max_rows = rows;
                    int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
                    int32_t* const bnd_d = bnd_all_ + bnd_off;
                    for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
                    if (full_rows > max_rows_) bnd_h[1] = (int32_t)rows;
                    cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (q1 - q0 + 1) * 4, cudaMemcpyHostToDevice, st);
                    bnd_off += (size_t) (q1 - q0 + 1);
                    const int32_t* tk = tok_all_ + start[(size_t) q0] + sub;
                    const int32_t* pr = ident_ + start[(size_t) q0] + sub;
                    uint8_t* blobs = D.blobs + staged_stride(wide_layer) * (size_t) (q0 - e0);
                    const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
                    const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
                    mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
                    mmq::Product p;
                    p.w = zero_copy ? nullptr : blobs;
                    p.w_ptrs = w_gu;
                    p.type = wide_layer.gu_type;
                    p.w_rows = 2 * (int64_t) group_width;
                    p.w_cols = g_.n_embd;
                    p.expert_bytes = staged_stride(wide_layer);
                    p.n = q1 - q0;
                    p.xq = xq1_;
                    p.bounds = bnd_d;
                    p.ids = ident_;
                    p.total_rows = rows;
                    p.max_rows = max_rows;
                    p.dst = gu_;
                    p.ld_dst = p.w_rows;
                    static const int order=[](){
                        if(const char* v=std::getenv("BASALT_DEEPSEEK_PP_GRID"))
                            for(int x:{1,2,3,4,5,6})if(std::to_string(x)==v)return x;
                        return 0;
                    }();
                    static const int width=[](){
                        if(const char* v=std::getenv("BASALT_DEEPSEEK_PP_WIDTH"))
                            for(int x:{64,96,112,128})if(std::to_string(x)==v)return x;
                        return 0;
                    }();
                    static const int fast_grid=[] {
                        const char* v=std::getenv("BASALT_DEEPSEEK_PP_EXACT_GRID");
                        if(v && v[0]>='1' && v[0]<='3' && !v[1])return v[0]-'0';
                        return 0;
                    }();
                    const int fast=(fold_ && !reference_ && g_.n_embd==5120 && K==6 &&
                                    g_.n_ff_exp==2304 && g_.n_expert==384 && m_.prompt_lanes()==1 && peer.empty())
                                    ? fast_grid : 0;
                    static const int cutoff=[] {
                        if(const char* p=std::getenv("BASALT_DEEPSEEK_PP_EXPAND"))
                            for(int k:{512,768,1024,1536,2048,3072,4096})
                                if(std::to_string(k)==p)return k;
                        return 0;
                    }();
                    // Quantized TC7 has the same 256-column alignment at
                    // every supported FF width. The staging buffers retain their
                    // full capacity. Never borrow a live part of a projection.
                    static const int narrow_panel=[] {
                        const auto* v=std::getenv("BASALT_DEEPSEEK_COMPACT_PANEL");
                        return v && *v>='1' && *v<='3' && !v[1] ? *v-'0' : 0;
                    }();
                    const bool narrow=group_width<2304 && group_width>=768 &&
                        (group_width%256)==0 && wide_layer.gu_type>=GGML_TYPE_BS_TS0 &&
                        wide_layer.gu_type<=GGML_TYPE_BS_TL3 && wide_layer.d_type>=GGML_TYPE_BS_TS0 &&
                        wide_layer.d_type<=GGML_TYPE_BS_TL3 && rows>0 && rows<=max_rows_ && p.w_rows<=g_.n_embd;
                    const int use_panel=group_width==2304?3:narrow?narrow_panel:0;
                    const bool expand=fast && (use_panel&1) && cutoff && max_rows>=cutoff;
                    const bool down_panel=fast && (use_panel&2) && cutoff && max_rows>=cutoff;
                    int packed=0;
                    mmq::Scratch ws{};
                    if(expand) {
                        const size_t free_begin=(size_t)rows*p.w_rows;
                        ws={reinterpret_cast<int*>(xq2_),mmq::q8_bytes(max_rows_,g_.n_ff_exp)/4,
                            reinterpret_cast<int*>(gu_+free_begin),(size_t)max_rows_*g_.n_embd-free_begin,cutoff,&packed};
                    }
                    if (expand && spare_[0]) attach_panels(ws);
                    if (!order || !mmq::expert_grid(p,bnd_h,order,width,st,fast|((wide&1)?4:0),nullptr,nullptr,
                                                    expand?&ws:nullptr)) ctx_.run(p,st);
                    const mmq::ClampedTails tails = clamped_tails_of(wide_layer, w_gu, blobs, bnd_d, q1 - q0);
                    if(wide&2) mmq::quantize_128(gu_,xq2_,(int)rows,group_width,g_.clamp_exp[(size_t)il],true,st);
                    else mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, wide_layer.d_type, rows, group_width, g_.clamp_exp[(size_t) il], st, &tails);
                    mmq::Product d;
                    d.w = zero_copy ? nullptr : (blobs + group_layout.down_off);
                    d.w_ptrs = w_dn;
                    d.type = wide_layer.d_type;
                    d.w_rows = g_.n_embd;
                    d.w_cols = group_width;
                    d.expert_bytes = staged_stride(wide_layer);
                    d.n = q1 - q0;
                    d.xq = xq2_;
                    d.bounds = bnd_d;
                    d.ids = fold_ ? ident_ : pr;
                    d.total_rows = rows;
                    d.max_rows = max_rows;
                    d.dst = fold_ ? gu_ : rows_;
                    d.ld_dst = g_.n_embd;
                    const int first=(int)(start[(size_t)q0]+sub);
                    const mmq::EdgeRows edge{tk,map_,w,first,out,rows_};
                    bool reduced=false;
                    if(down_panel) {
                        const size_t free_begin=(size_t)rows*d.w_rows;
                        ws={reinterpret_cast<int*>(xq1_),mmq::q8_bytes(max_rows_,g_.n_embd)/4,
                            reinterpret_cast<int*>(gu_+free_begin),(size_t)max_rows_*g_.n_embd-free_begin,cutoff,&packed};
                    }
                    if (down_panel && spare_[0]) attach_panels(ws);
                    if (!order || !mmq::expert_grid(d,bnd_h,order,width,st,fast|((wide&2)?4:0),&edge,&reduced,down_panel?&ws:nullptr)) ctx_.run(d,st);
                    if(packed) {
                        if(spare_[0]) {
                            static const bool large=[] {
                                basalt::log::info("basalt deepseek41","expert panels borrow attention storage");
                                return true;
                            }();
                            (void)large;
                        }
                        static const bool explained=[] {
                            basalt::log::info("basalt deepseek41","whole expert panels without new allocation");
                            return true;
                        }();
                        (void)explained;
                    }
                    if (reduced) {
                        static const bool noted=[] {
                            basalt::log::info("basalt deepseek41","single-owner down projection active");
                            return true;
                        }();
                        (void)noted;
                    }
                    if (fold_) {
                        if (reference_)
                            cudaMemcpyAsync(reference_+(size_t)first*g_.n_embd,gu_,(size_t)rows*g_.n_embd*sizeof(float),
                                            cudaMemcpyDeviceToDevice,st);
                        accumulate_prompt(gu_,tk,map_,w,first,(int)rows,out,rows_,st,reduced);
                    }
                }
                q0 = q1;
            }
            if (cudaEventRecord(D.done, st)!=cudaSuccess) {
                err="deepseek41: failed to release prompt stage";
                return false;
            }
            ++consumed_;
            if (stage_worker_.joinable()) {
                {
                    std::lock_guard<std::mutex> guard(stage_mutex_);
                    stage_granted_=std::min<int64_t>(consumed_+stage_limit_,issue_limit);
                }
                stage_cv_.notify_all();
            } else {
                while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, issue_limit))
                    if (!issue_next(err)) return false;
            }
        }
        if (!peer.empty() && !active_share(il - tier_lo_)->join(st, err)) return false;
        if (!fold_) cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        if (!fold_) weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, peer_acc);
        if (reference_) {
            double report[6]={};
            cudaMemsetAsync(check_,0,sizeof(report),st);
            check_accumulation(reference_,map_,w,out,T,check_,st);
            if (cudaMemcpyAsync(report,check_,sizeof(report),cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
                cudaStreamSynchronize(st)!=cudaSuccess || !(report[0]>0.) || !(report[4]==0.)) {
                err="deepseek41: streaming sum failed the FP64 check";
                return false;
            }
            basalt::log::info("basalt deepseek41","sum verified %d %d %.12g %.12g %.12g %.0f %.0f %.0f",
                il,T,report[0],report[1],report[2],report[3],report[4],report[5]);
        }
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {   // the pinned ring is shared: this card leaves no
            stop_prefetch();                                       // read of it queued for the other card's turn
            cudaStreamSynchronize(copy_);
        }
        return true;
    }

void PrefillFfnImpl::stop_prefetch() {
        stop_stage_worker();
        ProgressiveExpertReads::Stats stats;
        if (pf_pool_ && pf_on_) stats = pf_pool_->stop();
    if (pf_th_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_ = true;
        }
        pf_cv_.notify_all();
        pf_th_.join();
        }
        if (pf_profile_ && pf_on_) {
            basalt::log::info("basalt deepseek41", "prefill expert I/O: %s, planned %.2f GiB, waited %.1f ms to stage groups, "
                              "completed %lld blobs (%.2f GiB), aggregate worker time %.1f ms, reader wait %.1f ms",
                              pf_pool_ ? "progressive" : "stock", (double) pf_file_bytes_ / (1ull << 30),
                              (double) pf_wait_us_ / 1e3, (long long) stats.blobs, (double) stats.bytes / (1ull << 30),
                              (double) stats.busy_us / 1e3, (double) stats.wait_us / 1e3);
        }
        if (pp_direct_ && pf_on_) {
            const auto counts = pp_direct_->counts();
            basalt::log::info("basalt deepseek41", "prompt expert sidecar: %llu direct blobs, %.3f GiB; "
                              "%llu original fallback blobs, %.3f GiB",
                              (unsigned long long) (counts.direct_reads - pp_direct_counts_.direct_reads),
                              (double) (counts.direct_bytes - pp_direct_counts_.direct_bytes) / (1ull << 30),
                              (unsigned long long) (counts.original_reads - pp_direct_counts_.original_reads),
                              (double) (counts.original_bytes - pp_direct_counts_.original_bytes) / (1ull << 30));
            pp_direct_counts_ = counts;
        }
        if (pp_memo_ && pf_on_) {
            const auto counts = pp_memo_->counts();
            basalt::log::info("basalt deepseek41", "prompt expert memo: plan %016llx, %llu hits (%llu bytes), "
                              "%llu fills (%llu bytes), %llu uncached reads (%llu bytes)",
                              (unsigned long long) pp_memo_fingerprint_,
                              (unsigned long long) (counts.hits - pp_memo_counts_.hits),
                              (unsigned long long) (counts.hit_bytes - pp_memo_counts_.hit_bytes),
                              (unsigned long long) (counts.fills - pp_memo_counts_.fills),
                              (unsigned long long) (counts.fill_bytes - pp_memo_counts_.fill_bytes),
                              (unsigned long long) (counts.bypass - pp_memo_counts_.bypass),
                              (unsigned long long) (counts.bypass_bytes - pp_memo_counts_.bypass_bytes));
            pp_memo_counts_ = counts;
            if (platform::available_memory() < kPromptMemoFloor) {
                pp_memo_.reset();
                basalt::log::warn("basalt deepseek41", "prompt expert memo released after available RAM fell below 4 GiB");
            }
    }
    pf_on_ = false;
}

void PrefillFfnImpl::prefetch_loop(int nl) {
    for (int l = 0; l < nl; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const std::vector<int>& list = pf_list_[(size_t) l];
        for (size_t i0 = 0; i0 < list.size();) {
            const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
            int64_t room = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                if (pf_stop_) return;
                room = pf_released_ + ring_pieces_ - s0;
            }
            const size_t i1 = std::min(list.size(), i0 + (size_t) room);
            auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
            std::atomic<bool> ok{true};
            std::atomic<size_t> next{i0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < i1;) {
                    const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes;
                    if (!platform::pread_all(m_.experts_fd(), at(i), el.blob_bytes, off)) ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) (i1 - i0)); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (!ok) pf_failed_ = true;
            pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
            pf_cv_.notify_all();
            i0 = i1;
        }
    }
}

}  // namespace basalt::models::deepseek41
