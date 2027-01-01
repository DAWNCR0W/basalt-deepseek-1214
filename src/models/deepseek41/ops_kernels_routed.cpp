// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "models/deepseek41/tc7_peer.hpp"
#include <chrono>
#include <cstdio>


namespace basalt::models::deepseek41 {
namespace {
template<class P,class D>
uint32_t map_order(P* ptr,D* dst,int n,uint32_t mask,bool solo) {
    if(!mask || n<2 || n>30)return mask;
    auto read=[](const char* key) {
        const auto* a=std::getenv(key);
        return a && *a>='1' && *a<='5' && !a[1] ? *a-'0' : 0;
    };
    static const int s=read("BASALT_DEEPSEEK_PAIR_ORDER");
    static const int b=read("BASALT_DEEPSEEK_BATCH_ORDER");
    const int mode=solo?s:b;
    if(!mode)return mask;
    int idx[30],k=0;
    for(int i=0;i<n;++i)if(mask&(1u<<i))idx[k++]=i;
    if(!k || k==n)return mask;
    int next=k;
    for(int i=0;i<n;++i)if(!(mask&(1u<<i)))idx[next++]=i;
    // Send mapped loads early, late, or distribute PCIe traffic across
    // resident CTAs. Keep each destination row and its activation paired.
    uint32_t want=mask & ~((1u<<n)-1);
    for(int j=0;j<k;++j){
        int v=mode==1?j:mode==2?n-k+j:mode==3?j*n/k:mode==4?(j*(n+k))/(2*k):(j*(2*n+k))/(3*k);
        want|=1u<<v;
    }
    if(want==mask)return mask;
    P saved[30];
    D row[30];
    for(int i=0;i<n;++i){saved[i]=ptr[i];row[i]=dst[i];}
    int m=0,t=k;
    for(int i=0;i<n;++i){
        int j=idx[(want&(1u<<i))?m++:t++];
        ptr[i]=saved[j];dst[i]=row[j];
    }
    return want;
}
}  // namespace

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const int32_t* ids, const float* w, float* out, float* shared_out, void* stream,
                          std::string& err, NextHead* next) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
        const auto* priority=m_.pack().priority(il);
        const bool per_expert = el.has_per_expert() || priority;
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
            per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.routed_ff(il));
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    PeerArm armed;
    if (peer && !peer->prepare_for_copy_pump(err)) return false;
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    if (peer) {
        // The wide group is resident on the main card. Only the narrow layout reaches the peer.
        auto limited = priority ? kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.routed_ff(il)) : L;
        if (priority && limited.bytes != el.blob_bytes) {
            err = "deepseek41: TC7 peer layout mismatch";
            return false;
        }
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
        armed.peer = peer;
        if (priority && !peer->submit_pending(err)) return false;
    }
    await_ids(st, T * K);
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
        }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    core::ExpertTier::Lookup lk;
        m_.pack().remap_experts(il,uniq,nu);
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, lk, start);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        int32_t physical[kLookupK];
        if (priority) peer_row_ids(uniq, uidx, T * K, physical);
        if (!peer->raise(tl, priority ? physical : h_ids_, kind, err)) return false;
        if (priority && !peer->submit_pending(err)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false, on_peer = false;
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        put_words(&pl, dev_plan, (int) (sizeof(WindowPlan) / 4), stream);
        WindowPlan* dp = (WindowPlan*) dev_plan;
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                               dp->tok, ng, ne, act_buf, ex_scr_, ex_rows_, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base) -> bool {
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = 32;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
                const bool wide=priority && priority->has(uniq[i0]);
                const int gu_t=wide?priority->layer.gu_type:el.gu_type_of(uniq[i0]);
                const int d_t=wide?priority->layer.d_type:el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                    if(wide!=bool(priority && priority->has(uniq[i])))continue;
                    if(!wide && (el.gu_type_of(uniq[i])!=gu_t || el.d_type_of(uniq[i])!=d_t))continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            const size_t offset=(size_t)(bucket%kMaxPlanBuckets)*kPlanSlotBytes;
            if(offset+sizeof(WindowPlan)>sc_->plan_bytes) {
                err="deepseek41: expert window plan exceeds reserved space";return false;
            }
            void* slot_dev = (uint8_t*) dev_plan_base + offset;
                const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, wide?priority->width:g_.routed_ff(il));
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    // The static TC7 wide group has two known layouts. Pass the plan in
    // CUDA parameters and combine both widths, preserving individual rows.
    const auto window_tc=[&]{
        static const bool enabled=[]{
            const char* v=std::getenv("BASALT_DEEPSEEK_BATCH_TC");
            return v && std::string(v)=="1";
        }();
        if(!enabled||!priority||el.has_per_expert()||n_fetched||peer||T>5||K!=6||T<1||n!=5120)return false;
        const auto low=kernels::native_expert_layout(el.gu_type,el.d_type,n,g_.routed_ff(il));
        const auto& hi=priority->layer;
        const auto high=kernels::native_expert_layout(hi.gu_type,hi.d_type,n,priority->width);
        if(low.bytes!=el.blob_bytes || high.bytes!=hi.blob_bytes)return false;
        kernels::NativeWindowTC plan{};
        int entries=0,cut=0;
        for(int group=0;group<2;++group){
            for(int i=0;i<nu;++i) {
                if(!lk.dev[i] || int(priority->has(uniq[i]))!=group)continue;
                for(int j=start[i];j<start[i+1];++j) {
                    plan.ptr[entries]=(unsigned long long)lk.dev[i];
                    plan.dst[entries]=row[j];
                    if(lk.direct & (uint32_t(1)<<i))plan.mapped|=uint32_t(1)<<entries;
                    ++entries;
                }
            }
            if(group==0)cut=entries;
        }
        plan.mapped=map_order(plan.ptr,plan.dst,cut,plan.mapped,false);
        return entries==0 || kernels::native_expert_window_tc(low,high,g_.clamp_exp[(size_t)il],
                            plan,cut,entries-cut,act_buf,ex_scr_,ex_rows_,stream);
    };
    if(window_tc()) {
        // All GPU rows were submitted together.
    } else if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            tier_->await_fetch(st);
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            tier_->await_fetch(st);
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    if (peer && priority && n_fetched && !peer->submit_pending(err)) return false;
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    WindowRowPtrs rp{};
    for (int r = 0; r < T * K; ++r)
        rp.p[r] = lk.dev[uidx[r]] ? ex_rows_ + (size_t) r * n : lk.dropped[uidx[r]] ? tier_->zero_row() : d_rows_ + (size_t) r * n;
    if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_window(rp, w, T, K, n, out, stream, shared_out, {m_.residual(il),ids});
    // While the CPU is finishing this layer, enqueue the subsequent graph
    // behind the same GPU wait as the weighted sum. The host must clear
    // ids before it signals the wait. Positions are already on the device.
    const bool leading=shared_out && next && next->graph && !peer && jw.armed;
    if (leading){
        if (core::window_sync::timed_graph_launch((cudaGraphExec_t)next->graph,st)!=cudaSuccess) {
            err="deepseek41: batch attention replay failed";
            return false;
        }
        next->issued=true;
        if(next->mode==3)(void)cudaStreamQuery(st);
    }
    // The router's six selected ids have crossed the host barrier.
    // Read the score copy while the CPU experts run. A leading graph
    // remains behind the same commit word until the rows are released.
    if(next && next->scores && sc_->reuse_host && il>=0 && il<40 && K==6 && T>=2 && T<=3) {
        static const int evidence=[]{
            const char* v=std::getenv("BASALT_DEEPSEEK_BATCH_SCORE");
            return v && *v>='1' && *v<='3' ? int(*v-'0'):0;
        }();
        alignas(64) float score[384];
        int32_t active[6];
        static thread_local unsigned step[40]={};
        const int start_at=int(step[il]++%unsigned(T));
        const int total=evidence==2 ? 1 : T;
        for(int rownum=0;rownum<total;++rownum) {
            const int t=evidence==1 ? rownum : (start_at+rownum)%T;
            const float* source=sc_->reuse_host+t*384;
            if(!priority)tier_->observe_scores(tl,source,h_ids_+6*t);
            else {
                std::copy_n(h_ids_+6*t,6,active);
                m_.pack().remap_experts(il,active,6);
                for(int i=0;i<384;++i)score[priority->position[i]]=source[i];
                tier_->observe_scores(tl,score,active);
            }
        }
    }
    // the CPU's share ran while the GPU works; its rows land in their rows
    if (peer && priority) (void) cudaStreamQuery(st);
    if (cpu) join.now();
    if (reading && !tier_->finish_streamed_cpu(tl,h_x_,lk,h_rows_,err,start,tok,row)) return false;
    if(leading)for(int j=0;j<T*K;++j)h_ids_[j]=kIdPending;
    const bool early=leading && next->mode==2;
    if(early)jw.raise();
    if (cpu || reading || lk.direct) tier_->promote(tl, lk);
    if (peer && !peer->finish(nullptr, err)) return false;
    if(!early)jw.raise();
    tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    tier_->pump(-1, 2 + T);
    if(!leading)for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
    sc_->ids_read = false;
    return true;
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
void KernelOps::await_ids(cudaStream_t st, int n_ids) {
    if (sc_->ids_read) {   // a layer that failed left its ids behind
        core::window_sync::host_sync(st);
        return;
    }
    sc_->ids_read = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    const volatile int32_t* ids = h_ids_;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(st);
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const int32_t* ids, const float* w, float* out, float* shared_out, void* stream,
                    std::string& err, NextHead* next) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                       : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.routed_ff(il));
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    PeerArm armed;
    if (peer && !peer->prepare_for_copy_pump(err)) return false;
    const auto* priority = m_.pack().priority(il);
    tier_->pump(tl, 0);
    if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
        armed.peer = peer;
        if (priority && !peer->submit_pending(err)) return false;
    }
    if (shared_out) await_ids(st, K);
    else core::window_sync::host_sync(st);
    core::ExpertTier::Lookup lk;
        int32_t physical[kMaxK];
        if(priority){
            std::copy_n(h_ids_,K,physical);
            m_.pack().remap_experts(il,physical,K);
        }
        if (shared_out && next && next->scores && sc_->reuse_host) {
            if(!priority) tier_->observe_scores(tl,sc_->reuse_host,h_ids_);
            else {
                // The router writes all 384 scores in original coordinates.
                // Retain the scores of resident rows for computing the cut.
                alignas(64) float score[384];
                for(int i=0;i<384;++i)score[priority->position[i]]=sc_->reuse_host[i];
                tier_->observe_scores(tl,score,physical);
            }
        }
        if (!tier_->lookup(tl, priority?physical:h_ids_, K, lk, err)) return false;
    const int n_fetched = tier_->fetch(tl, lk);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
        if (!peer->raise(tl, lk.experts, kind, err)) return false;
        if (priority && !peer->submit_pending(err)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false, on_peer = false;
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        on_peer = on_peer || lk.peer[k];
    }
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_);
        join.tier = tier_.get();
        }

        bool planned_sum=false;
        // Only use idle read intervals. The mapped hint precedes the true ids on
        // the row stream. A speculative transfer can only satisfy a later read
        // with the same physical address, size and confirmed suffix.
        if (shared_out && !reading && sc_->forecast_host) {
            const int lead=tier_->forecast_distance();
            if (lead && tl+lead<40) {
                int parallel=0;
                for (int k=0;k<K;++k) parallel+=!lk.dev[k] && !lk.peer[k] && !lk.dropped[k];
                tier_->forecast(tl+lead,sc_->forecast_host,parallel);
            }
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    if (per_expert) {
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
            if (layer_is_exl3(el)) {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    const kernels::NativeExpertLayout lb =
                        kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng;
                    dst[ng] = k;
                    tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt;
                    d_t_of[ng] = dt;
                    up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng;
                const int off_ng = off_start + ng + 1;
                const int off_dst = off_ng + 1;
                const int off_tok = off_dst + ng;
                const int off_vec = off_tok + ng;
                const int off_dn = off_vec + ng;
                const int off_gui = off_dn + ng;
                const int off_di = off_gui + ng;
                const int total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                g_.clamp_exp[(size_t) il]);
                return;
            }
            bool done[kMaxK] = {};
            int bucket = 0;
            for (int k0 = 0; k0 < K; ++k0) {
                if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                ExpertPlan pl{};
                int m = 0;
                for (int k = k0; k < K; ++k) {
                    if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                    done[k] = true;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                const size_t offset=(size_t)bucket*kPlanSlotBytes;
                void* slot_dev = (uint8_t*) dev_plan_base + offset;
                put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) slot_dev;
                const kernels::NativeExpertLayout lb =
                        kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.routed_ff(il));
                kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                       dp->dst, dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
                ++bucket;
            }
        };
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            tier_->await_fetch(st);
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
            int wider=0;
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
                pl.ng[1]=0;
            int m = 0;
                const int passes=(priority && !fetched)?2:1;
                for(int pass=0;pass<passes;++pass)for (int k=0;k<K;++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if(passes>1 && int(priority->has(lk.experts[k]))!=pass)continue;
                    wider+=pass;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                    if (lk.direct & (1u<<k)) pl.ng[1]|=1<<m;
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const int nhits = make_plan(*h_plan_, false);
            if(priority && h_plan_->ng[1])
                h_plan_->ng[1]=(int)map_order(h_plan_->ptr,h_plan_->dst,nhits-wider,h_plan_->ng[1],true);
            const bool direct=h_plan_->ng[1]!=0;
            static const int plan_mode=[]() {
                const char* s=std::getenv("BASALT_DEEPSEEK_TG_FOLD");
                return s && *s>='1' && *s<='3' && !s[1] ? int(*s-'0') : 0;
            }();
            if (plan_mode && shared_out && !peer && !n_fetched && K==6 && nhits &&
                el.gu_type>=GGML_TYPE_BS_TS0 && el.gu_type<=GGML_TYPE_BS_TL3 &&
                ((nhits==6 && (plan_mode&1)) || (nhits<6 && (plan_mode&2)))) {
                bool valid=true;
                uint32_t mask=0;
                for (int k=0;k<6;++k) {
                    if (lk.dropped[k] || lk.fetched[k] || lk.peer[k]) valid=false;
                    if (lk.dev[k]) mask|=1u<<k;
                }
                if (valid && (bool(cpu||reading)==(nhits<6))) {
                    if (nhits<6) {
                        jw.word=h_join_;
                        jw.value=++sc_->join_seq;
                        jw.armed=true;
                    }
                    h_plan_->sum={ex_rows_,d_rows_,w,shared_out,out,mask,jw.value};
                    planned_sum=true;
                }
            }
        const auto gpu_share = [&] {
                copy_words(d_plan_host_,ex_plan_,int((planned_sum?sizeof(ExpertPlan):offsetof(ExpertPlan,sum))/4),stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
                if(wider){
                    const int cold=nhits-wider;
                    const float lim=g_.clamp_exp[(size_t)il];
                    const auto& hi=priority->layer;
                    const auto lh=kernels::native_expert_layout(hi.gu_type,hi.d_type,g_.n_embd,priority->width);
                    static const int pair_mode=[] {
                        const char* s=std::getenv("BASALT_DEEPSEEK_TG_PAIR");
                        return s && *s>='1' && *s<='3' && !s[1] ? *s-'0' : 0;
                    }();
                    if((pair_mode & (direct?2:1)) && cold &&
                       kernels::native_expert_pair(L,lh,lim,dp->ptr,dp->dst,direct?dp->ng+1:nullptr,
                                                   cold,wider,act_buf,ex_scr_,ex_rows_,stream))return;
                    if(cold && (!direct || !kernels::native_expert_single_mapped(
                           L,lim,dp->ptr,dp->dst,dp->ng+1,cold,act_buf,ex_scr_,ex_rows_,stream)))
                        kernels::native_expert_single_clamped(L,lim,dp->ptr,dp->dst,cold,act_buf,ex_scr_,ex_rows_,stream);
                    kernels::native_expert_single_clamped(lh,lim,dp->ptr+cold,dp->dst+cold,wider,
                                                         act_buf,ex_scr_,ex_rows_,stream);
                    return;
                }
                if (direct && kernels::native_expert_single_mapped(L,g_.clamp_exp[(size_t)il],dp->ptr,dp->dst,dp->ng+1,
                                                                  nhits,act_buf,ex_scr_,ex_rows_,stream)) return;
                if (!kernels::native_expert_single_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->dst,
                                                            nhits, act_buf, ex_scr_, ex_rows_, stream)) {
                    kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                           dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
                }
        };
        if (shared_out && nhits) {
                cudaGraphExec_t& exec = sc_->share_g[(size_t)(il + (int(direct)+2*int(planned_sum)+4*wider)*g_.n_layers) * (kMaxK + 1) + (size_t) nhits];
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's experts";
                    return false;
                }
                gpu_share();
                    if (planned_sum)
                        planned_sum_six(&((ExpertPlan*)ex_plan_)->sum,nhits<6?d_join_:nullptr,g_.n_embd,stream,{m_.residual(il),ids});
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                if (g) cudaGraphDestroy(g);
                if (ci != cudaSuccess) {
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                    return false;
                }
            }
            if (core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            gpu_share();
        }
        if (n_fetched) {
                ExpertPlan plan2{};
            make_plan(plan2, true);
            tier_->await_fetch(st);
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
                if (!kernels::native_expert_single_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->dst,
                                                            n_fetched, act_buf, ex_scr_, ex_rows_, stream)) {
                    kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                           dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
                }
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    if (peer && priority && n_fetched && !peer->submit_pending(err)) return false;
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    RowPtrs rp{};
    for (int k = 0; k < K; ++k)
        rp.p[k] = lk.dev[k] ? ex_rows_ + (size_t) k * g_.n_embd : lk.dropped[k] ? tier_->zero_row() : d_rows_ + (size_t) k * g_.n_embd;
        if (!planned_sum && (cpu || reading || on_peer)) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
        if (!planned_sum) weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out,{m_.residual(il),ids});
        // When the host owns the completion word, the stream cannot
        // overwrite h_x or h_ids until the CPU workers have released them.
        // A queued replay remains strictly behind the ordinary weighted sum.
        const bool issue = shared_out && next && next->graph && jw.armed && !peer;
        const auto replay = [&]() {
            if (core::window_sync::timed_graph_launch((cudaGraphExec_t)next->graph,st)!=cudaSuccess) {
                err="deepseek41: queued attention graph launch failed";
                return false;
            }
            next->issued=true;
            return true;
        };
        if (issue && next->mode!=2) {
            if (!replay()) return false;
            if (next->mode==3) (void)cudaStreamQuery(st);
        }
    // the CPU's share ran while the GPU works; its rows land in the router index's row
    if (peer && priority) (void) cudaStreamQuery(st);
    if (cpu) join.now();
        if (reading && !tier_->finish_streamed_cpu(tl, h_x_, lk, h_rows_, err)) return false;
    if (cpu || reading) tier_->promote(tl, lk);
        else if (lk.direct) tier_->promote(tl,lk);
    if (peer && !peer->finish(nullptr, err)) return false;
        // Reset before releasing the graph. A new head can publish at
        // any point once the release store is visible on the device.
        if (issue) for (int j=0;j<K;++j) h_ids_[j]=kIdPending;
    jw.raise();
        if (issue && next->mode==2 && !replay()) return false;
    tier_->mark_gap(st);
    tier_->pump(-1, 3);
        if (!issue) {
            for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
        }
    sc_->ids_read = false;
    return true;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
    kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
    kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, 1, nf * T, nf * T, stream);
    kernels::native_quantize_q8_1(sh_h_, sh_q2_, nf, T, stream);
    kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace basalt::models::deepseek41
