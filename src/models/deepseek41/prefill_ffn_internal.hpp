// src/models/deepseek41/prefill_ffn_internal.hpp - PrefillFfnImpl, the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: the (token, slot) pairs of the chunk are grouped by expert; each expert's blob is staged once (copied from the
// VRAM tier or the pinned RAM tier, else read from the file) and runs over all its tokens on the MMQ products (gate/up,
// clamped SwiGLU, down). Staging of one launch overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare); in a short chunk
// the CPU also takes RAM experts with few rows. Their rows join the main card's before the weighted sum. Shared: the dense
// matvec over columns of up to eight tokens.
#pragma once

#include "../../core/ds_route_trace.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/log.hpp"
#include "basalt/ggml/ggml.h"
#include "models/deepseek41/prefill_ffn.hpp"
#include "prefill/expert_grid.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/progressive_expert_reads.hpp"
#include "models/deepseek41/stage_reuse.hpp"
#include "prefill_direct_experts.hpp"
#include "prefill_expert_memo.hpp"
#include "prefix_cache.hpp"
#include "memo_gate.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

namespace prefill_ffn_detail {

using prefillp::kStageExperts;
using prefillp::StagePath;
constexpr int kReadThreads = 8;     // concurrent blob reads

inline bool env_enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline int progressive_workers() {
    const char* value = std::getenv("BASALT_DEEPSEEK_PP_WORKERS");
    if (!value || !*value) return kReadThreads;
    char* tail = nullptr;
    const long n = std::strtol(value, &tail, 10);
    return *tail == '\0' && n >= 1 && n <= 16 ? (int) n : kReadThreads;
}
constexpr int kSharedRows = 1024;   // tokens per shared-expert sub-chunk
constexpr int kCpuRows = 8;         // a RAM expert with this few rows in a short chunk may stay on the CPU
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail
constexpr int kStqChunkRows = 2048; // row sub-chunk for STQ/EXL3 FP16 GEMM (fits inside xq1_/xq2_/gu_)
constexpr int kStqFusedRows = 24;   // experts with <= this many rows run fused exl3_expert_grouped (avoids 70 MiB FP16 materialization)

struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

// The scale tails of a launch's experts (NVFP4 only), either via per-expert device pointers or strided staging blobs.
inline basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs,
                                                    const uint8_t* blobs, const int32_t* bounds, int n) {
    basalt::prefill::mmq::ClampedTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

inline ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

}  // namespace prefill_ffn_detail
using namespace prefill_ffn_detail;

class PrefillFfnImpl final : public PrefillFfn {
    struct Stage;
public:
    PrefillFfnImpl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), g_(m.geo()), ops_(ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    // prefill_ffn.cpp
    ~PrefillFfnImpl() override;
    bool init(std::string& err);
    void chunk_layers(const std::vector<int>& tokens, int64_t prefix_left) override;
    float* routed_rows_workspace() override { return work_; }
    // The shared and routed products have no intermediate live across
    // attention. They use gu_ on the very same ordered compute stream.
    int* spare_[3] = {};
    uint64_t spare_n_[3] = {};
    void panel_scratch(int part,int* ptr,uint64_t words) override {
        if (part<0 || part>=3 || !fold_ || has_stq_ || m_.cards()!=1 || m_.prompt_lanes()!=1 ||
            g_.n_embd!=5120 || g_.n_ff_exp!=2304 || g_.n_expert!=384) return;
        spare_[part]=ptr;
        spare_n_[part]=ptr ? words : 0;
    }
    void attach_panels(basalt::prefill::mmq::Scratch& ws) const {
        for(int j=0;j<3;++j){
            ws.spare[j]=spare_[j];
            ws.lengths[j]=spare_n_[j];
        }
    }
    int* projection_scratch(uint64_t bytes) override {
        if (!fold_ || has_stq_ || !gu_ || m_.cards()!=1 || m_.prompt_lanes()!=1 ||
            g_.n_embd!=5120 || g_.n_ff_exp!=2304 || g_.n_expert!=384 ||
            uint64_t(max_rows_)*g_.n_embd*sizeof(float)<bytes) return nullptr;
        return reinterpret_cast<int*>(gu_);
    }

    bool bind_shared_workspace(void* base, size_t bytes) override {
        if (!late_shared_ || !base || g_.n_shared!=1 ||
            bytes < prefill::mmq::q8_bytes(cap_,g_.n_ff_exp)) return false;
        late_q8_ = static_cast<uint8_t*>(base);
        basalt::log::info("basalt deepseek41","shared packed intermediate: %d rows, %.1f MiB scratch",
                          cap_,bytes/1048576.);
        return true;
    }

    // Keep the original per-tile MMQ layout, including the padding to
    // 512 columns. Only the last tile needs a trailing guard.
    void* shared_tile(int offset) {
        const int nf = g_.n_ff_exp;
        const size_t bytes = prefill::mmq::q8_bytes(offset,nf)-prefill::mmq::q8_bytes(0,nf);
        return late_q8_+bytes;
    }

    // Keep all 24 expert groups of one layer until the last tile has read it.
    // The ordinary path uses the first six groups as its ring. Device and host
    // allocations are owned by dev_ and pinned_, including partial failures.
    bool open_layer_stages() override {
        if (has_stq_ || !tier_ || m_.cards() != 1 || m_.prompt_lanes() != 1 ||
            g_.n_expert != 384 || tier_lo_ != 0 || !extra_stages_.empty() ||
            (int64_t)cap_ * g_.n_used < prefillp::ahead_pairs() || !ahead_buffers()) return false;
        const int groups = (g_.n_expert + kStageExperts - 1) / kStageExperts;
        extra_stages_.resize((size_t)(groups - prefillp::kAheadSlots));
        for (Stage& b : extra_stages_) {
            if (!dev(b.blobs, slot_ * kStageExperts) ||
                !dev(b.w_gu, kStageExperts * sizeof(void*)) ||
                !dev(b.w_dn, kStageExperts * sizeof(void*)) ||
                !pin(b.h_w_gu, kStageExperts * sizeof(void*)) ||
                !pin(b.h_w_dn, kStageExperts * sizeof(void*)) ||
                cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess) return false;
        }
        return true;
    }
    void use_layer_tile(int index, int count) override {
        layer_tile_ = index;
        layer_tiles_ = count;
    }

    bool cache_suffix(int il,int T,const float* logits,const float* bias,int gate,void* stream) override {
        evidence_layer_=-1;
        if (!evidence_host_ || T<=0 || !logits || layer_tiles_>1) return true;
        // Use the compute stream before the shared projection recycles the
        // logits buffer. The IDs-out event follows this copy on both paths.
        const int n=std::min(T,tier_->prefix_evidence());
        kernels::router_cache_suffix(logits+(size_t)(T-n)*384,bias,gate,n,evidence_dev_,stream);
        if (cudaGetLastError()!=cudaSuccess ||
            cudaMemcpyAsync(evidence_host_,evidence_dev_,(size_t)n*384*sizeof(float),
                            cudaMemcpyDeviceToHost,(cudaStream_t)stream)!=cudaSuccess) return false;
        evidence_layer_=il;
        evidence_length_=T;
        return true;
    }

    void prompt_evidence(int il,int T,int K) {
        if (!tier_ || m_.cards()!=1 || m_.prompt_lanes()!=1) return;
        tier_->observe_prompt(il-tier_lo_,h_ids_,T,K);
        if (evidence_layer_!=il || evidence_length_!=T || !evidence_host_ || K!=6) return;
        const int n=std::min(T,tier_->prefix_evidence());
        // This is a private D2H staging area. h_ids_ already contains
        // physical positions. Remap only the cache evidence copied with it.
        if (const auto* group=m_.pack().priority(il)){
            alignas(64) float scores[384];
            for(int j=0;j<n;++j){
                auto* row=evidence_host_+size_t(j)*384;
                for(int i=0;i<384;++i)scores[group->position[i]]=row[i];
                std::copy_n(scores,384,row);
            }
        }
        tier_->observe_evidence(il-tier_lo_,h_ids_+(size_t)(T-n)*K,evidence_host_,n);
        evidence_layer_=-1;
    }

    void prefetch_first(int T,void* stream) override {
        if (stage_path_.error() || !tier_ || tier_lo_ || has_stq_ || !pf_use_progressive_ ||
            layer_tile_ || layer_tiles_>1 || m_.cards()!=1 || m_.prompt_lanes()!=1 ||
            g_.n_expert!=384 || g_.n_used!=6 || g_.n_embd!=5120 ||
            T<8192 || T>cap_ || int64_t(T)*g_.n_used<prefillp::ahead_pairs() ||
            layer_tokens_.empty() || layer_tokens_[0]!=T || run_layers_<20) return;
        core::OnDevice here(device_);
        stop_prefetch();
        ahead_=false;
        ahead_primed_=false;
        ahead_=start_ahead((cudaStream_t)stream);
        if(ahead_) {
            early_tokens_=T;
            basalt::log::info("basalt deepseek41","early SSD planning for %d rows",T);
        }
    }
    void prepare_routed(int il, int T, const int32_t* ids, void* stream) override;
    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override;
    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override;
    bool finish_shared(int il, int T, float* out, void* stream, std::string& err) override;
    void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) override;
    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override;
private:
    // prefill_ffn_stq.cpp
    bool routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                    std::string& err);

    struct Share {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> act_tokens, pair;   // tokens whose activations the CPU needs; each CPU row's (token, slot) pair
        int cpu_rows = 0;
        int64_t cpu_at = 0;                      // the CPU rows' first row in the layer's rows
        bool peer = false;                       // the second card took a share
        const float* peer_acc = nullptr;         // non-null when PeerShare reduced into [T, n_embd] on main
        int layer = -1;                          // whose (the tier's layer): the share of that card joins it
        prefill::PeerShare* peer_share = nullptr;
        void* peer_stream = nullptr;
        std::thread cpu_thread;
        void join() {
            if (cpu_thread.joinable()) cpu_thread.join();
        }
        ~Share() {
            join();
            if (peer && peer_share) {
                std::string ignored;
                (void) peer_share->join(peer_stream, ignored);
                peer = false;
            }
        }
    };

    // Orders the main stream behind the peer card's row copies when routed_stq leaves through an early return: the
    // weighted sum must not read rows the second card has not delivered yet. Analogous to Share::~Share().
    struct StqPeerGuard {
        StqPeerPrefill* sp = nullptr;
        void* stream = nullptr;
        bool armed = false;
        ~StqPeerGuard() {
            if (!armed) return;
            armed = false;
            std::string ignored;
            (void) sp->join(stream, ignored);
        }
        void disarm() { armed = false; }
    };
    // prefill_ffn_ahead.cpp
    StqPeerPrefill* stq_peer_for(int tl) const;
    prefill::PeerShare* active_share(int tl) const;

    bool has_share() const { return (tier_ && tier_->peer_share()) || split_share_ != nullptr; }
    prefill::PeerShare::Layer share_layer(int il) const;
    bool start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h, const float*& peer_acc,
                    void* stream, std::string& err);
    std::vector<int> peer_order(int tl) const;
    void prepare_peer(int il);
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0, bool use_lead = false) const;
    bool share_buffers(std::string& err);
    bool plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err);
    bool finish_share(Share& s, void* stream, std::string& err);
    void plan_peer();
    bool start_ahead(cudaStream_t compute);
    void start_stage_worker();
    bool wait_for_stage(std::string& err);
    void stop_stage_worker();
    bool enter_stage_path(StagePath path, cudaStream_t compute);
    bool stage_path_error(std::string& err) const;
    Stage& ahead_stage(int64_t stage_number);
    void release_done(bool wait_oldest);
    bool wait_ready(int64_t seq, std::string& err);
    bool ahead_buffers();
    bool issue_next(std::string& err);
    bool stage_peer(int layer, bool wide, uint8_t* dst, const uint8_t* src, size_t bytes, std::string& err);
    bool whole_tc(const ExpertLayer& el, const kernels::NativeExpertLayout& L, const void* ptr,
                  int layer, const float* x, int64_t pos, int64_t count, cudaStream_t st, std::string& err);
    bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                      std::string& err);
    void stop_prefetch();
    void prefetch_loop(int nl);
    // prefill_ffn.cpp
    struct SharedPlanes {
        int* w[3] = {};
        float* tmp = nullptr;
    };
    SharedPlanes shared_planes(int total,const DevTensor* g,const DevTensor* u,const DevTensor* d,void* st) {
        static const bool enable=[]{
            const auto* v=std::getenv("BASALT_DEEPSEEK_PP_SHARED");
            return v && *v=='1' && !v[1];
        }();
        namespace mmq = basalt::prefill::mmq;
        if (!enable || total<2048 || kSharedRows!=1024 || g_.n_shared!=1 ||
            (g && g->type!=8) || (u && u->type!=8) || (d && d->type!=8)) return {};
        constexpr size_t base=2u*1024*2304, stride=5120u*2304/128*36;
        constexpr size_t space=base+3*stride+170*128*128;
        int* p=projection_scratch(space*sizeof(float));
        if (!p || !mmq::dense_device()) return {};
        SharedPlanes q;
        q.tmp=reinterpret_cast<float*>(p+base+3*stride);
        const DevTensor* t[3]={g,u,d};
        for(int i=0;i<3;++i)if(t[i]){
            q.w[i]=p+base+stride*i;
            mmq::dense_pack(t[i]->ptr,q.w[i],i==2?5120:2304,i==2?2304:5120,st);
        }
        return q;
    }
    void dense(int il, const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream,
               const SharedPlanes& q, int plane);

    template <class P>
    bool dev(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    LayerOps& ops_;
    core::ExpertTier* tier_ = nullptr;
    bool tier_tried_ = false;
    prefill::PeerShare* split_share_ = nullptr;
    prefill::ShareRates split_rates_{};
    struct Stage {
        uint8_t *blobs = nullptr, *host = nullptr;
        int32_t* tok = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        const void **h_w_gu = nullptr, **h_w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    };
    Stage stage_[prefillp::kOrdinaryStageCount];
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr;
    float *evidence_host_ = nullptr, *evidence_dev_ = nullptr;
    int evidence_layer_ = -1, evidence_length_ = 0;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    uint64_t launch_ = 0;
    int early_tokens_=0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false;
    bool reuse_ahead_stages_ = false;
    prefillp::StagePathState stage_path_;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    std::vector<std::vector<uint8_t>> on_peer_;     // [layer][expert] the second card computes it in a long chunk
    int64_t issued_ = 0, consumed_ = 0;
    std::thread stage_worker_;
    std::mutex stage_mutex_;
    std::condition_variable stage_cv_;
    int64_t stage_published_=0,stage_granted_=0,stage_wait_us_=0;
    int stage_limit_=0;
    bool stage_stop_=false,stage_failed_=false;
    std::string stage_message_;
    Stage dstage_[prefillp::kAheadSlots];
    std::vector<Stage> extra_stages_;
    uint64_t warm_copies_ = 0, warm_bytes_ = 0;
    bool refill_tail_ = false;
    bool stable_tail_ = false;
    int layer_tile_ = 0, layer_tiles_ = 1;
    int32_t *tok_all_ = nullptr, *bnd_all_ = nullptr;
    // read-ahead of the experts that only the file has
    bool pf_use_progressive_ = env_enabled("BASALT_DEEPSEEK_PP_PROGRESSIVE");
    const bool pf_profile_ = env_enabled("BASALT_DEEPSEEK_PP_IO_STATS");
    int64_t pf_wait_us_ = 0;
    uint64_t pf_file_bytes_ = 0;
    bool pp_direct_checked_ = false;
    std::unique_ptr<core::FileReads> small_reader_;
    std::unique_ptr<PrefillDirectExperts> short_direct_;
    std::unique_ptr<ProgressiveExpertReads> short_pool_;
    std::unique_ptr<PrefillDirectExperts> pp_direct_;
    PrefillDirectExperts::Counts pp_direct_counts_{};
    bool pp_memo_checked_ = false;
    bool pp_memo_gate_reported_ = false;
    std::unique_ptr<PrefillExpertMemo> pp_memo_;
    std::unique_ptr<PrefixCache> prefix_cache_;
    int64_t prefix_left_ = 0;
    PrefillExpertMemo::Counts pp_memo_counts_{};
    uint64_t pp_memo_fingerprint_ = 0;
    std::unique_ptr<ProgressiveExpertReads> pf_pool_;
    std::thread pf_th_;
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    int64_t pf_ready_ = 0, pf_released_ = 0;   // ring pieces read; pieces whose copies are done
    bool pf_on_ = false, pf_stop_ = false, pf_failed_ = false;
    uint8_t* ring_ = nullptr;                  // the tier's PromptHost ring
    int64_t ring_pieces_ = 0;
    std::deque<std::pair<cudaEvent_t, int64_t>> pf_out_;   // copies out of the ring in flight: event, pieces done after it
    std::vector<cudaEvent_t> pf_events_;                  // events free for reuse
    std::vector<std::vector<int32_t>> pf_idx_;
    std::vector<std::vector<int>> pf_list_;
    std::vector<int64_t> pf_base_;             // [layer] the ring order's first piece of the layer
    int cap_;
    const int device_;    // the card this runs on (the main device with one card)
    const int tier_lo_;   // the global layer its tier's layer 0 covers: a tier call's index is il - tier_lo_
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    size_t slot_ = 0;
    std::vector<void*> dev_, pinned_;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    uint16_t* x_f16_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr, *work_ = nullptr, *reference_ = nullptr;
    double* check_=nullptr;
    bool fold_=false;
    bool late_shared_=false;
    uint8_t* late_q8_=nullptr;
    float *hx_ = nullptr, *hrows_ = nullptr;
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    uint8_t* act_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
    bool has_stq_ = false, all_stq_ = false;
    cublasHandle_t blas_ = nullptr;
    static constexpr int kTcRows=4096;
    int tc_min_=0;
    uint64_t tc_jobs_=0,tc_pairs_=0;
    cudaStream_t dq_st_ = nullptr;
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    cudaEvent_t dq_done_[2] = {nullptr, nullptr}, dq_free_[2] = {nullptr, nullptr};
    void* stq_fused_scr_ = nullptr;
    StqFusedPlan *stq_fused_plan_ = nullptr, *h_fused_plan_ = nullptr;
    uint32_t *stq_v8_plan_ = nullptr, *h_v8_plan_ = nullptr;
    size_t stq_v8_plan_words_ = 0;
    int64_t stq_v8_max_rows_ = 0;
    uint64_t stq_stage_seq_ = 0, stq_dq_seq_ = 0;
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;   // one per second card (--gpu-mode peer); null where open failed
};

}  // namespace basalt::models::deepseek41
