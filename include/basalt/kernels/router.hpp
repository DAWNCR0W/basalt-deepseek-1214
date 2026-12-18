// include/basalt/kernels/router.hpp - the MoE router: scores from a gate matrix, the top-k of the biased scores, the chosen
// unbiased scores normalised.
//
// All activations are fp32 and device pointers; a call takes T tokens (any T >= 1) and the result for a token does not depend
// on T or on the token's place in the window. `stream` may be null (the call then synchronises).
#pragma once

#include "basalt/kernels/route_lossy.hpp"

#include <cstdint>

namespace basalt::kernels {

/// Softmax: the top-k of the logits (plus bias) are chosen, their weights the softmax over the chosen logits (the same as
/// the full softmax's top-k renormalised), times weight_scale.
enum class RouterGate : int { SqrtSoftplus = 0, Sigmoid = 1, Softmax = 2, SqrtSoftplusStable = 3, SqrtSoftplusTail = 4 };

struct RouterArgs {
    int n_expert = 384;               ///< multiple of 32, at most 512
    int n_embd = 5120;                ///< multiple of 128
    int k = 6;                        ///< at most 16
    float weight_scale = 1.5f;        ///< multiplies the normalised weights
    RouterGate gate = RouterGate::SqrtSoftplus;
    /// --route-prior (opt-in, changes the output): above 0, an expert `held` holds is chosen on s + bias + `prior`; the
    /// weights stay the unbiased s of the chosen, normalised as above.  0 = the plain router, bit for bit.
    float prior = 0.0f;
    ResidentTabs held;
    /// Optional mapped output of the biased scores for a 384-expert token or decode batch.
    int reuse_capacity = 1;
    float* reuse_scores = nullptr;
    int calibrated_row = -1;     ///< optional 384-expert output calibration after normalisation
    bool recent_rank2 = false;  ///< single-row, opt-in M141 discount table, never a residency mask
};

/// logits = gate . x (fp32, gate row-major [n_expert][n_embd]); s = the gate function of the logit; the top-k of s + bias
/// are chosen (the lower index wins a tie); weights are the unbiased s of those experts, divided by their sum plus
/// 1e-20, times weight_scale (Softmax: above). `bias` may be null (no bias). `logits` is a [T][n_expert] output (workspace); ids and weights are [T][k].
void router_logits(const float* x, const float* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream);
/// Write a separate forecast to mapped host scratch. No routing state or weights are updated.
void router_read_hint(const float* x,const float* gate,const float* bias,float* work,float* mapped,void* stream);
struct FutureGate { const float *w[3]{}, *b[3]{}; };
void router_read_predictions(const float* x,FutureGate future,int count,float* mapped,void* stream);
/// A copy for cache bookkeeping only, for a bounded suffix of a 384-way prompt.
void router_cache_suffix(const float* logits, const float* bias, int gate, int rows, float* out, void* stream);
void router(const float* x, const float* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
            int32_t* ids, float* weights, void* stream);

/// Same as `router_logits` / `router` with BF16 gate weights (exact bit-for-bit match to fp32 weights whose low 16 bits
/// are zero, at half the VRAM and half the memory traffic).
void router_logits_bf16(const float* x, const uint16_t* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream);
void router_bf16(const float* x, const uint16_t* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
                 int32_t* ids, float* weights, void* stream);

/// router's choice from logits computed another way (a prompt chunk's scores as one product): the same selection and
/// weights `router` makes from the same logits.
void router_select(const float* logits, const float* bias, int n_tokens, const RouterArgs& a, int32_t* ids, float* weights,
                   void* stream);

}  // namespace basalt::kernels
