// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "models/deepseek41/prefill_ffn_internal.hpp"

namespace basalt::models::deepseek41 {

// TC7 stages narrow peer homes on the main card during prefill. They have no file-ring entry.
bool PrefillFfnImpl::stage_peer(int layer, bool wide, uint8_t* dst, const uint8_t* src, size_t bytes, std::string& err) {
    const auto* card = tier_->peer_for(layer);
    if (!card || wide) {
        err = "deepseek41: invalid TC7 peer prefill source";
        return false;
    }
    const auto status = cudaMemcpyPeerAsync(dst, device_, src, card->device(), bytes, copy_);
    if (status == cudaSuccess) return true;
    err = std::string("deepseek41: staging peer expert: ") + cudaGetErrorString(status);
    return false;
}

PrefillFfnImpl::~PrefillFfnImpl() {
    core::OnDevice here(device_);
        if (tc_pairs_ && env_enabled("BASALT_DEEPSEEK_PP_IO_STATS"))
            basalt::log::info("basalt deepseek41","FP16 grouped prompts: %llu experts, %llu rows, threshold %d",
                             (unsigned long long)tc_jobs_,(unsigned long long)tc_pairs_,tc_min_);
        if (warm_copies_)
            basalt::log::info("basalt deepseek41","primed RAM with %llu experts (%.2f GiB) from selected reads",
                              (unsigned long long)warm_copies_, (double)warm_bytes_ / (1ull << 30));
    for (auto& p : stq_peers_)
        if (p) p->close();
    stop_prefetch();
        if (prefix_cache_) {
            const auto count = prefix_cache_->size();
            int cold = 0;
            const int failed = prefix_cache_->finish(cold);
            if (prefix_cache_->prepared() || prefix_cache_->failures())
                basalt::log::info("basalt deepseek41","tail read-ahead: %llu bytes prepared, %llu used, %llu fallback",
                    (unsigned long long)prefix_cache_->prepared(),(unsigned long long)prefix_cache_->reused(),
                    (unsigned long long)prefix_cache_->failures());
            if (prefix_cache_->tail_count())
                basalt::log::info("basalt deepseek41","tail restored %d host slots (%d reassigned), verification %d",
                                  prefix_cache_->tail_count(), prefix_cache_->changed_count(),
                                  env_enabled("BASALT_DEEPSEEK_VALIDATE_TAIL") ? 1:0);
            basalt::log::info("basalt deepseek41", "prompt cache: %.3f GiB repeated reads avoided, "
                              "%llu slots, %d reloaded on close, %d unavailable",
                              (double) prefix_cache_->saved() / (1ull << 30), (unsigned long long) count, cold, failed);
        }
        if (pp_memo_ && pp_memo_->released())
            basalt::log::info("basalt deepseek41","prompt memo returned %.1f MiB before the RAM guard",
                              (double)pp_memo_->released()/1048576.);
    if (copy_) cudaStreamSynchronize(copy_);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
    for (int i = 0; i < 2; ++i) {
        if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
        if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
    }
    if (dq_st_) cudaStreamDestroy(dq_st_);
    if (blas_) cublasDestroy(blas_);
    for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
    for (const auto& o : pf_out_) cudaEventDestroy(o.first);
    for (Stage& b : stage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (Stage& b : dstage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (Stage& b : extra_stages_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventDestroy(h_done_[i]);
    if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
    if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
    if (ids_st_) cudaStreamDestroy(ids_st_);
    if (copy_) cudaStreamDestroy(copy_);
    for (void* p : dev_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

bool PrefillFfnImpl::init(std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    all_stq_ = !m_.pack().experts.empty();
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            continue;
        }
        all_stq_ = false;
            if (!mmq::fits(e.gu_type, 2 * g_.routed_ff()) || !mmq::fits(e.d_type, g_.n_embd)) {
            err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
            return false;
        }
    }
    // the host buffers were allocated with the tier, before it took the free RAM
    tier_tried_ = true;
    tier_ = ops_.expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        return false;
    }
    PromptHost& host = m_.prompt_host();
        reuse_ahead_stages_ = !has_stq_ && prefillp::reuse_ahead_stages(m_.cards(), m_.prompt_lanes(), m_.prompt_dims());
    slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
    const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
        max_rows_ = prefillp::stage_rows(K, cap_, m_.prompt_dims().stage_limit);
    const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
        // Every extra launch consumes a complete R rows on one oversized
        // expert and needs two more boundaries.
        const size_t bnd_cap = 2 * (size_t) g_.n_expert + 2 * (E / R) + 16;
    // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
    // For STQ/EXL3 packs xq1_/xq2_ also double as the FP16 activation buffers for kStqChunkRows rows.
    const size_t xq1_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd),
                                              has_stq_ ? (size_t) kStqChunkRows * n * 2 : 0);
    const size_t xq2_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp),
                                              has_stq_ ? (size_t) kStqChunkRows * ff * 2 : 0);
    bool ok = dev(xq1_, xq1_bytes) && dev(xq2_, xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd)) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
        fold_ = prefillp::fold_rows(m_.prompt_dims(),cap_);
        late_shared_ = prefillp::defer_shared(m_.prompt_dims(),cap_);
        const size_t gu_bytes = R * (fold_ ? n : 2 * ff) * 4;
    ok = ok && dev(gu_, gu_bytes);
        // Heavy experts can amortize expanding one set of GGUF blocks to
        // half weights over a large group. Carve the expanded weights out
        // of the end of the otherwise idle MMQ intermediate. The ordered
        // compute stream also lends the MMQ quantization buffers for X,H.
        if (const char* p=std::getenv("BASALT_DEEPSEEK_PP_GEMM");
            ok && p && *p && !has_stq_ && !fold_ && n==5120 && ff==2304 && g_.routed_ff()==2304 && K==6 &&
            m_.cards()==1 && m_.prompt_lanes()==1 && g_.n_expert==384 && R>=8192 &&
            xq1_bytes>=kTcRows*n*2 && xq2_bytes>=kTcRows*ff*2 &&
            gu_bytes>=kTcRows*2*ff*4+3*n*ff*2) {
            for (int v : {64,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192})
                if (std::to_string(v)==p) tc_min_=v;
            if (tc_min_ && cublasCreate(&blas_)!=CUBLAS_STATUS_SUCCESS) {
                tc_min_=0;
                basalt::log::warn("basalt deepseek41","cuBLAS prompt handle unavailable, keeping MMQ");
            }
        }
        const size_t planes = late_shared_ ? 2 : 3;
        ok = ok && dev(ident_, E * 4) && dev(work_, (fold_ ? planes * cap_ : E) * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
        if (ok) rows_ = work_ + (fold_ && !late_shared_ ? 2ull * cap_ * n : 0);
        if (fold_ && env_enabled("BASALT_DEEPSEEK_VALIDATE_ACCUM")) {
            // Diagnostic only. Keep the unfused rows too, for independent
            // serial reduction and error measurement on real activations.
            ok = ok && dev(reference_, E * n * 4) && dev(check_, 6 * sizeof(double));
        }
        if (ok && fold_)
            basalt::log::info("basalt deepseek41","streaming FP64 sum: %d rows, %.1f MiB saved, verify %d",
                cap_, (5.*cap_-R*(1.-(2.*ff)/n))*n*4./1048576., int(reference_!=nullptr));
    if (has_stq_) {
        stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
        // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM).
        int64_t lo = 0, hi = std::min<int64_t>((int64_t) E, 65535);
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
            else hi = mid - 1;
        }
        stq_v8_max_rows_ = lo;
        ok = ok && dev(tok_all_, E * 4) &&
             dev(stq_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_embd, g_.n_ff_exp)) &&
             dev(stq_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             pin(h_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             dev(stq_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t)) &&
             pin(h_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t));
        for (int i = 0; i < 2; ++i) {
            ok = ok && dev(dq_gu_[i], 2 * ff * n * sizeof(uint16_t)) &&
                 dev(dq_dn_[i], n * ff * sizeof(uint16_t)) &&
                 cudaEventCreateWithFlags(&dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&dq_free_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
    }
    ok = ok && pin(h_ids_, E * 4);
        if (m_.cards()==1 && m_.prompt_lanes()==1 && !has_stq_ && tier_ && K==6 &&
            g_.n_expert==384 && g_.n_layers==40 && tier_->prefix_evidence()>0) {
            const size_t bytes=(size_t)tier_->prefix_evidence()*384*sizeof(float);
            ok = ok && pin(evidence_host_,bytes) && dev(evidence_dev_,bytes);
        }
    for (int i = 0; i < 2; ++i) {
        ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    const size_t stage_cap = all_stq_ ? 1 : (size_t) kStageExperts;
    for (int i = 0; i < 2; ++i) {
        Stage& b = stage_[i];
        b.host = host.stage[i];
        ok = ok && dev(b.blobs, slot_ * stage_cap) && dev(b.tok, R * 4) &&
             dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
             pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "out of memory for the prefill expert buffers";
        return false;
    }
    mmq::iota(ident_, (int64_t) E, nullptr);
    cudaDeviceSynchronize();
    // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
    // for the expert copies queued on the card
    std::vector<std::pair<int, int64_t>> routed, all;
    auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
        if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
    };
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) continue;
            add(routed, e.gu_type, 2 * (int64_t) g_.routed_ff());
        add(routed, e.d_type, g_.n_embd);
    }
    all = routed;
    const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
    for (const auto& [t, rows] : all) mmq::load(t, rows);
    if (tier_->peer_share())   // every second card runs its block's prompt products
        for (const auto& p : tier_->peers()) {
            const core::OnDevice od(p->device());
            for (const auto& [t, rows] : routed) mmq::load(t, rows);
        }
    // --gpu-mode peer: every second card computes the STQ/EXL3 experts of the layers it holds beside the main
    // card. In --gpu-mode split the tier has no peer card, so this stays empty and the single-card path is
    // untouched; a card whose buffers do not fit falls back to the main card staging its experts.
    if (has_stq_ && tier_ && tier_->peer()) {
        uint64_t max_blob = 0;
        for (const ExpertLayer& e : m_.pack().experts) {
            if (!layer_is_exl3(e)) continue;
            for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
        }
        stq_peers_.resize(tier_->peers().size());
        for (size_t c = 0; c < tier_->peers().size(); ++c) {
            StqPeerPrefill::Dims dims;
            dims.main_device = device_;
            dims.peer_device = tier_->peers()[c]->device();
            dims.n_embd = g_.n_embd;
            dims.n_ff = g_.n_ff_exp;
            dims.max_tokens = cap_;
            dims.max_rows = (int64_t) cap_ * g_.n_used;
            dims.max_blob_bytes = max_blob;
            dims.peer_reserve_bytes = tier_->peer_reserve_bytes();
            auto sp = std::make_unique<StqPeerPrefill>();
            std::string pe;
            if (!sp->open(dims, pe)) {
                basalt::log::warn("basalt deepseek41",
                                  "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                                  dims.peer_device, pe.c_str());
                continue;
            }
            stq_peers_[c] = std::move(sp);
        }
    }
    return true;
}

void PrefillFfnImpl::chunk_layers(const std::vector<int>& tokens, int64_t prefix_left) {
    core::OnDevice here(device_);
        // Do not carry an unused early-plan marker into another chunk,
        // including cancellation before the first layer is evaluated.
        early_tokens_=0;
        prefix_left_ = prefix_left;
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    run_layers_ = (int) tokens.size();
    layer_tokens_ = tokens;
        // In a full chunk only the last 2668 rows may reach the late FFNs.
        // Optionally turn those into ordinary, selected-only reads. When the
        // host prefix cache is active, also stream its donor restoration.
        static const bool refill = [] {
            const char* p=std::getenv("BASALT_DEEPSEEK_PP_SELECT_TAIL");
            return p && std::strcmp(p,"2")==0;
        }();
        static const bool select_tail = env_enabled("BASALT_DEEPSEEK_PP_SELECT_TAIL") || refill;
        refill_tail_ = false;
        stable_tail_ = false;
        if (select_tail && m_.cards()==1 && m_.prompt_lanes()==1 && g_.n_expert==384 &&
            !has_stq_ && (!prefix_cache_ || refill) && tokens.size()==40 &&
            tokens.front() >= (env_enabled("BASALT_DEEPSEEK_PP_EARLY_TAIL") ? 2049 : 4096) &&
            tokens[20] > 0 && tokens[20] < 4096 && tokens[20] <= max_rows_ &&
            std::all_of(tokens.begin()+20,tokens.end(),[&](int size){return size>0 && size<=tokens[20];})) {
            run_layers_=20;
            refill_tail_=refill;
            if (refill) {
                const char* v=std::getenv("BASALT_DEEPSEEK_PP_CONE");
                stable_tail_=v && (*v=='2'||*v=='3') && !v[1];
                if(stable_tail_)basalt::log::info("basalt deepseek41","late layer single reduction");
            }
            basalt::log::info("basalt deepseek41","selected late layers for %d rows",tokens[20]);
        }
}

void PrefillFfnImpl::prepare_routed(int il, int T, const int32_t* ids, void* stream) {
        if (stage_path_.error()) return;
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
    cudaEventRecord(ids_ev_in_, st);
    cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
    cudaMemcpyAsync(h_ids_, ids, (size_t) T * (size_t) g_.n_used * 4, cudaMemcpyDeviceToHost, ids_st_);
    cudaEventRecord(ids_ev_out_, ids_st_);
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
        if (il == tier_lo_ && !layer_tile_ && early_tokens_==T && T>0 && ahead_) {
            early_tokens_=0;
            ahead_primed_=true;
            return;
        }
        if (il == tier_lo_ && !layer_tile_) {
        stop_prefetch();
        ahead_ = false;
        ahead_primed_ = true;
            if (!has_stq_ && tier_ && (int64_t) T * g_.n_used >= prefillp::ahead_pairs()) {
                ahead_ = start_ahead(st);
                if (ahead_ && !stage_worker_.joinable()) {
                const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                std::string ignored;
                while (issued_ < target) {
                    if (!issue_next(ignored)) break;
                }
            }
        }
    }
}

bool PrefillFfnImpl::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
            std::string& err) {
        if (stage_path_.error()) return stage_path_error(err);
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_.expert_tier(terr);
        if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    if (layer_is_exl3(el)) {
        ahead_primed_ = false;
        return routed_stq(il, T, x, ids, w, out, st, err);
    }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.routed_ff(il));
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
        if (il == tier_lo_ && !layer_tile_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
        stop_prefetch();
        ahead_ = false;
            if (tier_ && (int64_t) T * K >= prefillp::ahead_pairs()) ahead_ = start_ahead(st);
    }
    ahead_primed_ = false;
        if (ahead_ && il - tier_lo_ >= run_layers_) {
            stop_prefetch();
            if (prefix_cache_) prefix_cache_->stop_restore();
            ahead_ = false;
            if (cudaStreamSynchronize(copy_) != cudaSuccess) {
                err = "deepseek41: cannot hand off the expert ring to the tail";
                return false;
            }
        }
        if (!enter_stage_path(ahead_ ? StagePath::Ahead : StagePath::Ordinary, st)) return stage_path_error(err);
    if (ahead_) return routed_ahead(il, T, x, ids, w, out, st, err);
        if (layer_tiles_ > 1) {
            err = "deepseek41: layer tile staging is unavailable";
            return false;
        }
        // The ordinary path needs all K rows at once. In the smaller
        // workspace a single plane is available above X and the shared result.
        const int ordinary = fold_ ? std::min<int>((int)max_rows_, cap_/K) : (int)max_rows_;
        if (T > ordinary) {
            // The ahead ring could not be allocated. Reuse the ordinary
            // path on bounded subchunks without retrying the ahead plan.
            if (ids_staged_layer_ >= 0) {
                cudaEventSynchronize(ids_ev_out_);
                ids_staged_layer_ = -1;
            }
            const size_t n = (size_t) g_.n_embd;
            for (int i = 0; i < T; i += ordinary) {
                ahead_primed_ = true;
                const int count = std::min(T - i, ordinary);
                if (!routed(il, count, x + i*n, ids + i*K, w + i*K, out + i*n, stream, err)) return false;
            }
            return true;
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
    std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    std::vector<int> used;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!by[(size_t) e].empty()) used.push_back(e);
    Share share;
        const bool late_on_device=refill_tail_ && il >= 20 && il < 40 && g_.n_expert==384;
        if (tier_ && !late_on_device && !plan_share(il, T, x, w, by, used, share, map_h, stream, err)) return false;

        // All selected file experts of one layer form a single contiguous queue. The disk
        // can fill the pinned ring while earlier launches drain over PCIe. A stage releases
        // its prefix only after its H2D event has completed. No speculative routes.
        struct ShortBatch {
            ProgressiveExpertReads* pool = nullptr;
            int64_t next = 0, count = 0, done[2] = {};
            ~ShortBatch() { if (pool) pool->stop(); }
        } short_batch;
        const auto& hst = m_.prompt_host();
        static const int max_warm = [] {
            if (const char* p=std::getenv("BASALT_DEEPSEEK_PP_WARM"))
                for (int n : {4,8,12,16,24,32,48,64}) if (std::to_string(n)==p) return n;
            return 0;
        }();
        std::vector<int> victims;
        if (tier_ && m_.cards() == 1 && hst.ring && hst.ring_pieces >= 2 * kStageExperts &&
            env_enabled("BASALT_DEEPSEEK_PP_SHORT_PIPELINE")) {
            const auto& source = m_.pack().experts_range;
            std::vector<ProgressiveExpertReads::Piece> jobs;
            for (int e : used) {
                const auto a = tier_->locate(il - tier_lo_, e);
                if (!a.dev && !a.pinned && !(a.peer && !g_.routed_by_layer.empty()))
                    jobs.push_back({source.offset + el.offset + (uint64_t)e * el.blob_bytes, el.blob_bytes});
            }
            if (!jobs.empty()) {
                if (max_warm && T <= 4096 && m_.prompt_lanes()==1 && !prefix_cache_ &&
                    layer_tiles_ == 1 && layer_tokens_.size()==(size_t)g_.n_layers)
                    tier_->prompt_admissions(il-tier_lo_,h_ids_,T,K,max_warm,victims);
                if (!short_pool_) {
                    const char* path = env_enabled("BASALT_DEEPSEEK_EMBEDDED_EXPERTS")
                                         ? "@pack" : std::getenv("BASALT_DEEPSEEK_DIRECT_EXPERT_SIDECAR");
                    auto reader = std::make_unique<PrefillDirectExperts>();
                    auto pool = std::make_unique<ProgressiveExpertReads>();
                    if (!path || !*path || !reader->open(source.path, m_.experts_fd(), path, source.offset, source.bytes, err) ||
                        !pool->open(progressive_workers())) {
                        if (err.empty()) err = "deepseek41: cannot prepare the selected expert pipeline";
                        return false;
                    }
                    short_direct_ = std::move(reader);
                    short_pool_ = std::move(pool);
                    basalt::log::info("basalt deepseek41", "selected expert pipeline ready, %d workers", progressive_workers());
                }
                // The ring belongs to the preceding layer until its last DMA returns.
                if (cudaStreamSynchronize(copy_) != cudaSuccess) {
                    err = "deepseek41: selected expert ring still in use";
                    return false;
                }
                short_batch.pool = short_pool_.get();
                short_batch.count = (int64_t) jobs.size();
                PrefixCache* restore = nullptr;
                if (late_on_device && prefix_cache_ && prefix_cache_->plan_tail(il,source.offset+el.offset,el.blob_bytes,jobs,by))
                    restore=prefix_cache_.get();
                const bool verify = restore && env_enabled("BASALT_DEEPSEEK_VALIDATE_TAIL");
                short_batch.pool->start(std::move(jobs), hst.ring, hst.ring_pieces, slot_,
                    [reader = short_direct_.get(),restore,verify](const ProgressiveExpertReads::Piece& p, uint8_t* dst) {
                        return ((restore && restore->use_prepared(p.offset,p.bytes,dst)) ||
                                reader->read(p.offset, (size_t)p.bytes, dst)) &&
                               (!restore || restore->copy_tail(p.offset,p.bytes,dst,verify));
                    }, false);
            }
        }

    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.routed_ff(il)) == 0;
    if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);
        // A selected-only suffix must keep the exact MMQ geometry (including
        // internal zero-length experts) of the corresponding full-layer stage.
        // Changing that geometry can change split-K, the FP32 sum, and routes
        // on later layers. No empty expert is queued for disk reads or DMA.
        if (late_on_device) {
            std::vector<int> shape;
            for (int e=0; e<g_.n_expert; e+=kStageExperts) {
                const int stop=std::min<int>(g_.n_expert,e+kStageExperts);
                for (int lo=e; lo<stop;) {
                    while (lo<stop && by[(size_t)lo].empty()) ++lo;
                    if (lo==stop) break;
                    int hi=lo, last=lo;
                    int64_t nr=0;
                    for (; hi<stop && nr+(int64_t)by[(size_t)hi].size()<=max_rows_; ++hi) {
                        nr+=by[(size_t)hi].size();
                        if (!by[(size_t)hi].empty()) last=hi;
                    }
                    if (nr<=0) {
                        err="deepseek41: the selected tail exceeds its row staging limit";
                        return false;
                    }
                    for (int i=lo; i<=last; ++i) shape.push_back(i);
                    lo=last+1;
                }
            }
            used.swap(shape);
        }

    // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
    int64_t pos = 0;
    size_t bnd_off = 0;
    for (size_t b0 = 0; b0 < used.size();) {
            const auto* priority=m_.pack().priority(il);
            const bool wide_group=priority && priority->has(used[b0]);
            const ExpertLayer& wide_layer=wide_group ? priority->layer : el;
            const int group_width=wide_group ? priority->width : g_.routed_ff(il);
            const auto group_layout=wide_group ?
                kernels::native_expert_layout(wide_layer.gu_type,wide_layer.d_type,g_.n_embd,group_width) : L;
            if(wide_group && (group_layout.bytes!=wide_layer.blob_bytes || !tier_ || !zero_copy)){
                err="deepseek41: incompatible resident group";return false;
            }
        // experts of this launch: up to kStageExperts, up to max_rows_ rows
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
                if(priority && wide_group!=priority->has(used[b0+(size_t)nb]))break;
                if (late_on_device && (used[b0+(size_t)nb]/kStageExperts != used[b0]/kStageExperts ||
                    used[b0+(size_t)nb] != used[b0]+nb)) break;
            const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
            if (nb > 0 && rows + c > max_rows_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ & 1];
            if (cudaEventSynchronize(B.copied) != cudaSuccess) {
                err = "deepseek41: error releasing a short prompt staging slot";
                return false;
            }
            const int si = &B == &stage_[0] ? 0 : 1;
            if (short_batch.pool && short_batch.done[si] != 0) {
                short_batch.pool->release(short_batch.done[si]);
                short_batch.done[si] = 0;
            }
        cudaStreamWaitEvent(copy_, B.done, 0);           // so is its device buffer
        std::vector<int> from_file;
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
                uint8_t* dst = B.blobs + staged_stride(wide_layer) * (size_t) q;
                if (late_on_device && by[(size_t)e].empty()) {
                    B.h_w_gu[q]=B.blobs;
                    B.h_w_dn[q]=B.blobs+group_layout.down_off;
                    continue;
                }
            core::ExpertTier::Source src;
            if (tier_) src = tier_->locate(il - tier_lo_, e);
            if (src.dev && zero_copy) {
                B.h_w_gu[q] = src.dev;
                    B.h_w_dn[q] = (const uint8_t*) src.dev + group_layout.down_off;
            } else if (src.dev) {
                    cudaMemcpyAsync(dst, src.dev, group_layout.bytes, cudaMemcpyDeviceToDevice, copy_);
                B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + group_layout.down_off;
            } else if (src.peer && !g_.routed_by_layer.empty()) {
                if (!stage_peer(il - tier_lo_, wide_group, dst, src.peer, group_layout.bytes, err)) return false;
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + group_layout.down_off;
            } else if (src.pinned) {
                    cudaMemcpyAsync(dst, src.pinned, group_layout.bytes, cudaMemcpyHostToDevice, copy_);
                B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + group_layout.down_off;
            } else {
                from_file.push_back(q);
                B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + group_layout.down_off;
            }
        }
            if (!from_file.empty() && short_batch.pool) {
                const int64_t end = short_batch.next + (int64_t)from_file.size();
                if (end > short_batch.count || short_batch.pool->ready(end - 1, true) != ProgressiveExpertReads::State::Ready) {
                    err = "deepseek41: selected expert read failed";
                    return false;
                }
                for (int q : from_file) {
                    const size_t at = (size_t)(short_batch.next++ % hst.ring_pieces);
                    cudaMemcpyAsync(B.blobs + staged_stride(wide_layer) * (size_t)q, hst.ring + at * slot_,
                                    group_layout.bytes, cudaMemcpyHostToDevice, copy_);
                    if (!victims.empty()) {
                        const int e=used[b0+(size_t)q];
                        if (victims[(size_t)e] >= 0 && tier_->admit_prompt_copy(il-tier_lo_,e,victims[(size_t)e],
                                                                             hst.ring+at*slot_,group_layout.bytes)) {
                            ++warm_copies_;
                            warm_bytes_+=group_layout.bytes;
                        }
                    }
                }
                short_batch.done[si] = end;
            } else if (!from_file.empty()) {
                // The original short/tail path spawned up to seven OS threads per launch
                // and went through cached reads, even with a direct reader on long requests.
                if (env_enabled("BASALT_DEEPSEEK_SHORT_DIRECT")) {
                    if (!small_reader_) {
                        auto reader = std::make_unique<core::FileReads>();
                        if (!reader->open(m_.pack().experts_range.path, m_.experts_fd(), err)) return false;
                        small_reader_ = std::move(reader);
                        basalt::log::info("basalt deepseek41", "short prompt persistent batch reader enabled");
                    }
                    std::vector<core::FileReads::Blob> batch;
                    batch.reserve(from_file.size());
                    for (int q : from_file) {
                        const int e = used[b0 + (size_t)q];
                        const uint64_t off = m_.pack().experts_range.offset + wide_layer.offset + (uint64_t)e * wide_layer.blob_bytes;
                        batch.push_back({off, group_layout.bytes, B.host + slot_ * (size_t)q});
                    }
                    small_reader_->start(batch);
                    if (!small_reader_->wait(err)) return false;
                } else {
            std::atomic<bool> read_ok{true};
            std::atomic<size_t> next{0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < from_file.size();) {
                    const int q = from_file[i];
                    const int e = used[b0 + (size_t) q];
                        const uint64_t off = m_.pack().experts_range.offset + wide_layer.offset + (uint64_t) e * wide_layer.blob_bytes;
                        if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, group_layout.bytes, off)) read_ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) from_file.size()); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            if (!read_ok) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
                }
            for (int q : from_file)
                    cudaMemcpyAsync(B.blobs + staged_stride(wide_layer) * (size_t) q, B.host + slot_ * (size_t) q, group_layout.bytes,
                                cudaMemcpyHostToDevice, copy_);
        }
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.h_w_gu, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            cudaMemcpyAsync(B.w_dn, B.h_w_dn, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(B.copied, copy_);
        int32_t* const tok_h = h_tok_[buf] + pos;
        int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
        int32_t tok_n = 0;
        bnd_h[0] = 0;
        for (int q = 0; q < nb; ++q) {
            for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                map_h[(size_t) p] = (int32_t) (pos + tok_n);
                tok_h[tok_n++] = p / K;
            }
            bnd_h[q + 1] = tok_n;
        }
        cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int32_t* const bnd_d = bnd_all_ + bnd_off;
        cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        bnd_off += (size_t) (nb + 1);
        cudaStreamWaitEvent(st, B.copied, 0);
        mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        mmq::Product p;
        p.w = zero_copy ? nullptr : B.blobs;
        p.w_ptrs = zero_copy ? B.w_gu : nullptr;
            p.type = wide_layer.gu_type;
            p.w_rows = 2 * (int64_t) group_width;
        p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(wide_layer);
        p.n = nb;
        p.xq = xq1_;
        p.bounds = bnd_d;
        p.ids = ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
            p.full_k = stable_tail_ && late_on_device;
        ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(wide_layer, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, wide_layer.d_type, rows, group_width, g_.clamp_exp[(size_t) il], st, &tails);
        mmq::Product d;
            d.w = zero_copy ? nullptr : (B.blobs + group_layout.down_off);
        d.w_ptrs = zero_copy ? B.w_dn : nullptr;
            d.type = wide_layer.d_type;
        d.w_rows = g_.n_embd;
            d.w_cols = group_width;
            d.expert_bytes = staged_stride(wide_layer);
        d.n = nb;
        d.xq = xq2_;
        d.bounds = bnd_d;
        d.ids = ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = rows_;
        d.ld_dst = g_.n_embd;
            d.full_k = stable_tail_ && late_on_device;
        ctx_.run(d, st);
        cudaEventRecord(B.done, st);
        b0 += (size_t) nb;
        pos += rows;
        }
        if (short_batch.pool && short_batch.next != short_batch.count) {
            err = "deepseek41: incomplete short prompt I/O plan";
            return false;
    }
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1)   // the pinned staging is shared: the card's DMA out
        cudaStreamSynchronize(copy_);                         // of it must end before the other card stages into it
    if (!finish_share(share, stream, err)) return false;
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, share.peer_acc);
    return true;
}

bool PrefillFfnImpl::shared(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    core::OnDevice here(device_);
    auto Tn = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
        err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
        return false;
    }
        // The shared products run between attention and expert dispatch.
        // Always reserve the first 2*1024*2304 FP32 words for gate and up.
        auto pack=shared_planes(T,gt,up,late_q8_ ? nullptr : dn,stream);
    float* sg = gu_;
    float* su = gu_ + (size_t) kSharedRows * nf;
    // the three dense products over sub-chunks of kSharedRows tokens
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
            dense(il,gt, nf, n, xq1_, nc, sg, stream,pack,0);
        if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
            dense(il,up, nf, n, xq1_, nc, su, stream,pack,1);
            void* inter = late_q8_ ? shared_tile(t0) : xq2_;
            mmq::swiglu_clamped_quantize(sg, su, inter, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
            if (!late_q8_) dense(il,dn, n, nf, inter, nc, out + (size_t) t0 * n, stream,pack,2);
        }
        return true;
    }

bool PrefillFfnImpl::finish_shared(int il, int T, float* out, void* stream, std::string& err) {
        core::OnDevice here(device_);
        const DevTensor* dn=m_.tensor(il,"ffn_down_shexp.weight");
        if (!late_q8_ || !dn || T>cap_ || out!=work_) {
            err="deepseek41: invalid shared projection workspace";
            return false;
        }
        const int n=g_.n_embd,nf=g_.n_ff_exp;
        // Routed kernels have now released gu_ on the same CUDA stream.
        auto pack=shared_planes(T,nullptr,nullptr,dn,stream);
        for (int t0=0; t0<T; t0+=kSharedRows) {
            const int nc=std::min(kSharedRows,T-t0);
            const int32_t b[2]={0,nc};
            put_words(b,sbnd_,2,stream);
            dense(il,dn,n,nf,shared_tile(t0),nc,out+(size_t)t0*n,stream,pack,2);
    }
    return true;
}

void PrefillFfnImpl::set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) {
    split_share_ = share;
    split_rates_ = rates;
}

bool PrefillFfnImpl::dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) return false;
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
        basalt::prefill::mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
        p.n = 1;
        p.xq = xq1_;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = out + (size_t) t0 * rows;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }
    return true;
}

// y[nc][rows] = x . W^T over bounds {0, nc}
void PrefillFfnImpl::dense(int il, const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream,
               const SharedPlanes& q, int plane) {
        if (nc==1024 && q.w[plane] &&
            basalt::prefill::mmq::shared_dense(q.w[plane],static_cast<const int*>(xq),dst,q.tmp,stream,
                                               plane==2,stable_tail_ && il>=20)) {
            static const bool noted=[]{
                basalt::log::info("basalt deepseek41","shared Q8 projection active");
                return true;
            }();
            (void)noted;
            return;
        }
    basalt::prefill::mmq::Product p;
    p.w = w->ptr;
    p.type = w->type;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = sbnd_;
    p.ids = ident_;
    p.total_rows = nc;
    p.max_rows = nc;
        p.full_k = stable_tail_ && il>=20;
    p.dst = dst;
    p.ld_dst = rows;
    ctx_.run(p, stream);
}

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
