// DeepSeek-V4.1 prompt-chunk sparse MQA on tensor cores: one block per (chunk of 64 keys, group of 16 heads, token).
// The key rows are gathered once into shared memory and serve as both K and V. The chunk statistics and the merge with
// the sink follow the layout of the scalar kernel in attn_mqa.cu.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

using mqa_tc::e4m3x2_to_h2;
using mqa_tc::fp4x8_to_h8;
using mqa_tc::ldsm4;
using mqa_tc::ldsm4t;
using mqa_tc::mma16816_hacc;

constexpr int kMmaCells = 32;
constexpr int kLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kPLd = kMmaCells + 8;     // 40 halves
constexpr int kBlockHeads = 32;         // 2 blocks of 32 heads = 64 heads total
constexpr int kThreads = 512;           // 16 warps/block (4 warps/sub-core)

constexpr size_t kSmemBytes = (size_t) (kBlockHeads * kLd + kMmaCells * kLd + kBlockHeads * kPLd) * 2 +
                              (2 * (size_t) kBlockHeads * kMmaCells + 2 * kBlockHeads) * sizeof(float) +
                              kMmaCells * sizeof(int);

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// Single-pass fused Flash-MLA kernel for DeepSeek-V4.1 prompt chunks:
// - 2 blocks per token (32 heads/block, 16 warps = 512 threads): eliminates o_part global write/read, mqa_tc_merge,
//   and redundant Q reloads (1x Q load instead of 10x).
// - 16 threads/key coalesced 128-bit loads directly from FP8 window (528 B) and FP4 compressed (288 B) rows.
// - 2x-rate FP16-accumulate MMA (mma.m16n8k16.f16.f16.f16.f16) flushed to FP32 per 32-dim pair (QK^T) and per 32-key
//   tile (PV), hardware __expf softmax, and fused in-register inverse RoPE on dims 448..511.
// ldmatrix groups 8 rows of 8 halves. For 16 workers per key the
// unswizzled stores touch each bank four times. XOR bits 6..8 into bits
// 3..5 of the half-column. This permutes 16-byte vectors inside each row.
template <bool kSwizzle>
__device__ __forceinline__ int vec_column(int x) {
    return kSwizzle ? x ^ ((x >> 3) & 56) : x;
}

template <bool kPacked, bool kSwizzle, bool kPipeline, bool kQuant>
__global__ void __launch_bounds__(kThreads, 1) mqa_tc_fused_kernel(MqaArgs a, bool sparse) {
    // The deeper loader changes only the order of memory requests.
    // Each accepted compressed row is still consumed in selector order,
    // using the same two-stage FP16 MMA and FP32 running sums.
    constexpr int V=kPipeline?31:0;
    static_assert(!kPipeline || (kPacked && kSwizzle));
    extern __shared__ __align__(128) unsigned char smraw[];
    constexpr int M = kBlockHeads;
    constexpr int pitch = kSwizzle ? 40 : 32;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);   // [2][M][32]
    float* alpha_s = sp + 2 * M * pitch;
    float* l_s = alpha_s + M;
    int* row_ok = reinterpret_cast<int*>(l_s + M);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * M, t = (int) blockIdx.y;
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1;
    const int kh = (w >> 1) & 1;
    const int cp = w >> 2;   // 0..3 (8 keys/warp)
    const int dq = w >> 1;   // 0..7 (64 dims/warp)
    const int c_load = tid >> 4, l16 = tid & 15;

    // Load scaled Q (32 x 512 floats = 4096 float4 = 8 float4/thread) -> FP16 in smem.
    const float4* qg4 = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + h0) * kAttnHeadDim);
    const float sc_q = a.scale;
    // Each position shares one phase table across all 32 query heads.
    // Match forward RoPE contraction order from the original standalone kernel.
    __shared__ float2 phases[kQuant ? 32:1];
    if constexpr(kQuant){
        if(tid<32) {
            float s,c;
            sincosf((float)a.pos[t]*a.rope.step[tid],&s,&c);
            phases[tid]=make_float2(c*a.rope.mscale,s*a.rope.mscale);
        }
        __syncthreads();
    }
    auto forward=[](float& a,float& b,float2 sc) {
        const float x=__fmaf_rn(a,sc.x,-__fmul_rn(b,sc.y));
        const float y=__fmaf_rn(b,sc.x,__fmul_rn(a,sc.y));
        a=x;
        b=y;
    };
#pragma unroll
    for (int i = tid; i < M * (kAttnHeadDim / 4); i += kThreads) {
        float4 v=qg4[i];
        if constexpr(kQuant) {
            const int pair=((i&127)-112)*2;
            if(pair>=0){
                forward(v.x,v.y,phases[pair]);
                forward(v.z,v.w,phases[pair+1]);
            }
        }
        const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
        const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
        const int h = i >> 7, e4 = i & 127;
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }

    float m[2], l[2];
    m[0] = a.sinks[h0 + w * 2];
    m[1] = a.sinks[h0 + w * 2 + 1];
    l[0] = 1.f;
    l[1] = 1.f;
    if (!kSwizzle && tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int wn = a.win_n[t];
    const int64_t wstart = a.win_start[t];
    const int wcap = a.win_cap;
    const int n_sel = sparse ? a.n_sel : 0;
    const int comp_lim = sparse ? a.comp_limit[t] : 0;
    const int32_t* sel_row = sparse ? (a.sel + (size_t) t * n_sel) : nullptr;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);
    // Each sparse index is bounded by the current position. Issue advisory
    // cache hints for bytes inside that row, never for a rejected index.
    auto prime=[&](int j) {
        if (j<n_sel) {
            const int id=sel_row[j];
            if (id>=0 && id<comp_lim) {
                const auto* r=comp_base+size_t(id)*kCompRowBytes;
                asm volatile("prefetch.global.L2 [%0];"::"l"(r));
                asm volatile("prefetch.global.L2 [%0];"::"l"(r+128));
                asm volatile("prefetch.global.L2 [%0];"::"l"(r+256));
            }
        }
    };
    constexpr int request=V>>4;
    if constexpr(request==1) { if(blockIdx.x==0)prime(tid); }
    if constexpr(request==2) { prime(tid); }
    if constexpr(request==3) { if(tid<256)prime(2*tid+blockIdx.x); }
    if constexpr(request==4) { if(tid<256)prime(tid+blockIdx.x*256); }


    auto run_mma_tile = [&]() {
        // S = Q K^T (2x-rate FP16 MMA per 32-dim pair, flushed to FP32 every kk for <3e-4 accuracy).
        {
            float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + vec_column<kSwizzle>(kb + id * 8));
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                uint32_t ch[2] = {0u, 0u};
                mma16816_hacc(ch, ah0, b[0], b[1]);
                mma16816_hacc(ch, ah1, b[2], b[3]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[1]));
                cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
            }
            const int row = rg * 16 + (lane >> 2);
            const int col = cp * 8 + (lane & 3) * 2;
            if constexpr (kSwizzle) {
                *reinterpret_cast<float2*>(sp + (kh * M + row) * pitch + col) = make_float2(cf[0], cf[1]);
                *reinterpret_cast<float2*>(sp + (kh * M + row + 8) * pitch + col) = make_float2(cf[2], cf[3]);
            } else {
                sp[(kh * M + row) * 32 + col] = cf[0];
                sp[(kh * M + row) * 32 + col + 1] = cf[1];
                sp[(kh * M + row + 8) * 32 + col] = cf[2];
                sp[(kh * M + row + 8) * 32 + col + 1] = cf[3];
            }
        }
        __syncthreads();

        // Online softmax: 2 heads/warp, 1 lane/key.
        const bool valid_lane = row_ok[lane] != 0;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            const float sc = valid_lane ? (sp[h * pitch + lane] + sp[(M + h) * pitch + lane]) : -INFINITY;
            float mx = sc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (kSwizzle) {
                // Packed score max. Negative floats have reversed magnitude
                // order, so invert their low 31 bits before the signed maximum.
                const int bits = __float_as_int(isnan(sc) ? -INFINITY : sc);
                const int key = bits ^ ((bits >> 31) & 0x7fffffff);
                const int x = __reduce_max_sync(0xffffffffu, key);
                mx = __int_as_float(x ^ ((x >> 31) & 0x7fffffff));
            } else
#endif
            {
#pragma unroll
                for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float nm = fmaxf(m[hh], mx);
            const float alpha = __expf(m[hh] - nm);
            const float p = valid_lane ? __expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                if (!kSwizzle) l_s[h] = l[hh];
            }
        }
        __syncthreads();

        // O = O * alpha + P V (2x-rate FP16 MMA per 32-key tile -> FP32 acc[]).
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
            uint32_t d[8][2];
#pragma unroll
            for (int j=0;j<8;++j)d[j][0]=d[j][1]=0u;
            if constexpr (V&4) {
                uint32_t hh[2][4];
#pragma unroll
                for(int s2=0;s2<2;++s2) ldsm4(hh[s2],ph+(rg*16+(id&1)*8+r8)*kPLd+s2*16+(id>>1)*8);
#pragma unroll
                for(int jj=0;jj<4;++jj) {
#pragma unroll
                    for(int s2=0;s2<2;++s2) {
                        uint32_t b[4];
                        ldsm4t(b,ks+(s2*16+(id&1)*8+r8)*kLd+vec_column<kSwizzle>(dq*64+jj*16+(id>>1)*8));
                        mma16816_hacc(d[2*jj],hh[s2],b[0],b[1]);
                        mma16816_hacc(d[2*jj+1],hh[s2],b[2],b[3]);
                    }
                }
            } else {
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + vec_column<kSwizzle>(dq * 64 + jj * 16 + (id >> 1) * 8));
                    mma16816_hacc(d[2 * jj], ah, b[0], b[1]);
                    mma16816_hacc(d[2 * jj + 1], ah, b[2], b[3]);
                }
            }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][1]));
                acc[j][0] += f0.x; acc[j][1] += f0.y;
                acc[j][2] += f1.x; acc[j][3] += f1.y;
            }
        }
    };

    // Phase 1: Window rows (FP8 packed or FP16).
    int start32 = 0;
    const bool one_wrap = kSwizzle && wn > 0 && wcap >= wn && wcap <= 524288;
    if (one_wrap) {
        start32 = (int) wstart % wcap;
        if (start32 < 0) start32 += wcap;
    }
    struct Win {uint4 x,y;uint8_t scale;};
    auto preload=[&](int j) {
        Win f{};
        if(j<wn) {
            int r;
            if(one_wrap){r=start32+j;if(r>=wcap)r-=wcap;}
            else {r=int((wstart+j)%wcap);if(r<0)r+=wcap;}
            const uint8_t* row=win_base+size_t(r)*kWinRowBytes;
            f.x=reinterpret_cast<const uint4*>(row)[2*l16];
            f.y=reinterpret_cast<const uint4*>(row)[2*l16+1];
            f.scale=row[kLatent+l16];
        }
        return f;
    };
    Win wf{};
    if constexpr(V&8) wf=preload(c_load);
    for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
        Win now=wf;
        if constexpr(V&8)wf=preload(j0+c_load+kMmaCells);
        __syncthreads();
        const int j = j0 + c_load;
        const bool vc = j < wn;
        int r = -1;
        if (vc) {
            if (one_wrap) {
                r = start32 + j;
                if (r >= wcap) r -= wcap;
            } else {
                r = (int) ((wstart + j) % wcap);
                if (r < 0) r += wcap;
            }
        }
        if (l16 == 0) row_ok[c_load] = vc ? 1 : 0;
        uint16_t* dst = ks + c_load * kLd;
        if constexpr (kPacked) {
            if (vc) {
                const uint8_t* row = win_base + (size_t) r * kWinRowBytes;
                const uint4 u0 = (V&8)?now.x:reinterpret_cast<const uint4*>(row)[l16 * 2];
                const uint4 u1 = (V&8)?now.y:reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
                const __half2 hs = __float2half2_rn(rows::ue8m0_value((V&8)?now.scale:row[kLatent + l16]));
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = make_uint4(
                    e4m3x2_to_h2(u0.x & 0xffffu, hs), e4m3x2_to_h2(u0.x >> 16, hs),
                    e4m3x2_to_h2(u0.y & 0xffffu, hs), e4m3x2_to_h2(u0.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = make_uint4(
                    e4m3x2_to_h2(u0.z & 0xffffu, hs), e4m3x2_to_h2(u0.z >> 16, hs),
                    e4m3x2_to_h2(u0.w & 0xffffu, hs), e4m3x2_to_h2(u0.w >> 16, hs));
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = make_uint4(
                    e4m3x2_to_h2(u1.x & 0xffffu, hs), e4m3x2_to_h2(u1.x >> 16, hs),
                    e4m3x2_to_h2(u1.y & 0xffffu, hs), e4m3x2_to_h2(u1.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = make_uint4(
                    e4m3x2_to_h2(u1.z & 0xffffu, hs), e4m3x2_to_h2(u1.z >> 16, hs),
                    e4m3x2_to_h2(u1.w & 0xffffu, hs), e4m3x2_to_h2(u1.w >> 16, hs));
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = z;
            }
        } else {
            if (vc) {
                const uint4* src = reinterpret_cast<const uint4*>(win_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = src[0];
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = src[1];
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = src[2];
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = src[3];
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = z;
            }
        }
        __syncthreads();
        run_mma_tile();
    }

    // Phase 2: Selected compressed rows (FP4 packed or FP16).
    // Read the next packed row while computing the current tile. The
    // real mask is still checked for every row before any use of the cache.
    struct Fetch {
        uint4 q;
        uint16_t sc;
        int row;
    };
    auto ahead = [&](int index) {
        Fetch f{};
        f.row = -1;
        if (index < n_sel) {
            const int id_c = sel_row[index];
            if (id_c >= 0 && id_c < comp_lim) {
                f.row = id_c;
                const uint8_t* row = comp_base + (size_t) id_c * kCompRowBytes;
                f.q = reinterpret_cast<const uint4*>(row)[l16];
                f.sc = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
            }
        }
        return f;
    };
    Fetch next{},second{},third{};
    if constexpr (kSwizzle) next = ahead(c_load);
    if constexpr (V&1) second = ahead(kMmaCells + c_load);
    if constexpr (request==7) third=ahead(2*kMmaCells+c_load);
    for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
        const int j = j0 + c_load;
        int r = -1;
        if constexpr(request==5) { if(!w)prime(j0+lane+128); }
        if constexpr(request==6) { if(w==1 && blockIdx.x==0)prime(j0+lane+160); }

        Fetch use{};
        if constexpr (kSwizzle) {
            use = next;
            r = use.row;
            if constexpr (request==7) {next=second;second=third;third=ahead(j+3*kMmaCells);}
            else if constexpr (V&1) { next=second;second=ahead(j+2*kMmaCells); }
            else next = ahead(j + kMmaCells);
        } else if (j < n_sel) {
            const int id_c = sel_row[j];
            if (id_c >= 0 && id_c < comp_lim) r = id_c;
        }
        const bool any = __syncthreads_or(r >= 0);
        if (!any) continue;
        if (l16 == 0) row_ok[c_load] = r >= 0 ? 1 : 0;
        uint16_t* dst = ks + c_load * kLd;
        if constexpr (kPacked) {
            if (r >= 0) {
                const uint8_t* row = comp_base + (size_t) r * kCompRowBytes;
                const uint4 q = kSwizzle ? use.q : reinterpret_cast<const uint4*>(row)[l16];
                const uint16_t sc16 = kSwizzle ? use.sc : reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
                __half2 hs0,hs1;
                if constexpr (V&2) {
                    const __half2 hs=__half2(__nv_cvt_fp8x2_to_halfraw2(sc16,__NV_E4M3));
                    hs0=__low2half2(hs);hs1=__high2half2(hs);
                } else {
                    hs0=__half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 & 0xffu), __NV_E4M3)));
                    hs1=__half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 >> 8), __NV_E4M3)));
                }
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = fp4x8_to_h8(q.x, hs0);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = fp4x8_to_h8(q.y, hs0);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = fp4x8_to_h8(q.z, hs1);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = fp4x8_to_h8(q.w, hs1);
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = z;
            }
        } else {
            if (r >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(comp_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = src[0];
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = src[1];
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = src[2];
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = src[3];
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 8)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 16)) = z;
                *reinterpret_cast<uint4*>(dst + vec_column<kSwizzle>(l16 * 32 + 24)) = z;
            }
        }
        __syncthreads();
        run_mma_tile();
    }

    if constexpr (kSwizzle) {
        if (lane == 0) *reinterpret_cast<float2*>(l_s + w * 2) = make_float2(l[0], l[1]);
    }
    __syncthreads();
    if constexpr(kQuant) {
        // Match the divider used by the standalone MMQ quantizer, compiled
        // separately with fast math. Attention and RoPE keep full precision.
        // One D4 block contains four FP32 scales and 128 signed codes.
        // The Q and K tiles are dead after the last update. Reuse their shared
        // allocation to turn the tensor-core lane layout into the output groups.
        auto clamp8=[](float v)->signed char {
            const float r=roundf(v);
            return (signed char)(r>127.f?127.f:r< -127.f?-127.f:isnan(r)?0.f:r);
        };
        static_assert(M==32 && kAttnHeads==64 && kAttnHeadDim==512 && kThreads==512);
        const int row=rg*16+(lane>>2);
        const float i0=1.f/l_s[row],i1=1.f/l_s[row+8];
        auto* work=reinterpret_cast<float*>(qh);
        auto* dst=reinterpret_cast<uint8_t*>(a.out);
#pragma unroll
        for(int j=0;j<8;++j) {
            const int dd=dq*64+j*8+(lane&3)*2;
            float x0=acc[j][0]*i0,x1=acc[j][1]*i0;
            float y0=acc[j][2]*i1,y1=acc[j][3]*i1;
            if(dq==7) {
                // The original inverse sine is contracted with the first
                // component in the second output (the forward order differs).
                const auto cs=phases[(dd-kAttnNopeDim)>>1];
                auto inverse=[](float& a,float& b,float2 sc) {
                    const float x=__fmaf_rn(a,sc.x,-__fmul_rn(b,-sc.y));
                    const float y=__fmaf_rn(a,-sc.y,__fmul_rn(b,sc.x));
                    a=x;
                    b=y;
                };
                inverse(x0,x1,cs);
                inverse(y0,y1,cs);
            }
            acc[j][0]=x0;acc[j][1]=x1;acc[j][2]=y0;acc[j][3]=y1;
        }
        // The stride between adjacent 128-value groups of a single head is
        // 8*S blocks. Each 8 consecutive heads map to one of 8 output groups.
        auto where=[&](int head,int band) {
            const int k=(head&7)*4+band;
            const int index=(k*8+((head+h0)>>3))*a.n_tokens+t;
            return dst+index*144;
        };
        {
            constexpr int pitch_q=36;
#pragma unroll
            for(int k=0;k<4;++k){
                const int h=row+(k&1)*8;
                const int j0=(k>>1)*4;
                const int comp=(k&1)*2;
                float z=0;
#pragma unroll
                for(int j=0;j<4;++j){
                    z=fmaxf(z,fabsf(acc[j0+j][comp]));
                    z=fmaxf(z,fabsf(acc[j0+j][comp+1]));
                }
                z=fmaxf(z,__shfl_xor_sync(0xffffffffu,z,2));
                z=fmaxf(z,__shfl_xor_sync(0xffffffffu,z,1));
                const float di=z>0.f?__fdividef(127.f,z):0.f;
                const float d=z>0.f?__fdividef(1.f,di):0.f;
                auto* out=reinterpret_cast<uint8_t*>(work+(4*h+(dq>>1))*pitch_q);
                int base=(dq&1)*64+j0*8;
                if(!(lane&3))reinterpret_cast<float*>(out)[base>>5]=d;
#pragma unroll
                for(int j=0;j<4;++j) {
                    const auto xy=make_char2(clamp8(acc[j0+j][comp]*di),clamp8(acc[j0+j][comp+1]*di));
                    *reinterpret_cast<char2*>(out+16+base+j*8+(lane&3)*2)=xy;
                }
            }
            {
                __syncthreads();
#pragma unroll
                for(int i=tid;i<128*9;i+=512) {
                    const int h=i/36;
                    const int k=(i/9)%4;
                    *reinterpret_cast<uint4*>(where(h,k)+(i%9)*16)=
                        *reinterpret_cast<const uint4*>(work+(i/9)*pitch_q+(i%9)*4);
                }
            }
        }
    } else {
        // Normalize, apply fused inverse RoPE on dims 448..511 (dq == 7), and store float2 to a.out.
        const int row = rg * 16 + (lane >> 2);
        const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
        const float pos_f = (float) a.pos[t];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
            float x0 = acc[j][0] * i0, x1 = acc[j][1] * i0;
            float y0 = acc[j][2] * i1, y1 = acc[j][3] * i1;
            if (dq == 7) {
                const float step = a.rope.step[(dd - kAttnNopeDim) >> 1];
                rotate_pair(x0, x1, pos_f, step, a.rope.mscale, true);
                rotate_pair(y0, y1, pos_f, step, a.rope.mscale, true);
            }
            *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row) * kAttnHeadDim + dd) = make_float2(x0, x1);
            *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row + 8) * kAttnHeadDim + dd) = make_float2(y0, y1);
        }
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <bool kPacked, bool kSwizzle = false, bool kPipeline = false, bool kQuant = false>
bool launch_fused(const MqaArgs& a, bool sparse, cudaStream_t s) {
    static_assert(!kSwizzle || kPacked);
    constexpr size_t bytes = kSmemBytes + (kSwizzle ? 2 * 32 * 8 * sizeof(float) : 0);
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !attr[dev].load(std::memory_order_acquire)) {
        const auto status = cudaFuncSetAttribute(mqa_tc_fused_kernel<kPacked, kSwizzle, kPipeline, kQuant>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
        if constexpr (kSwizzle) {
            if (status == cudaErrorInvalidValue) {
                cudaGetLastError();
                if constexpr(kQuant)return false;
                return launch_fused<kPacked, false>(a, sparse, s);
            }
        }
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (dev >= 0 && dev < 64) attr[dev].store(true, std::memory_order_release);
    }
    mqa_tc_fused_kernel<kPacked, kSwizzle, kPipeline, kQuant><<<dim3(kAttnHeads / kBlockHeads, a.n_tokens), kThreads, bytes, s>>>(a, sparse);
    check("mqa_tc_fused");
    return true;
}

}  // namespace

bool sparse_mqa_tc_q8(const MqaArgs& a, void* dst, void* stream) {
    if(!dst || a.win_type!=LatentType::Fp8 || a.n_tokens<32 || a.n_tokens>1024 ||
       a.n_sel<0 || a.n_sel>512 ||
       (a.sel && a.n_sel>0 && a.comp_type!=LatentType::Fp4))return false;
    static const bool enabled=[]{
        const auto* mode=std::getenv("BASALT_DEEPSEEK_PP_MQA");
        return mode && std::strcmp(mode,"3")==0;
    }();
    if(!enabled)return false;
    MqaArgs b=a;
    b.out=static_cast<float*>(dst);
    return launch_fused<true,true,true,true>(b,b.sel!=nullptr && b.n_sel>0,(cudaStream_t)stream);
}

void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) {
    (void) workspace;
    const bool packed = a.win_type == LatentType::Fp8;
    if (a.n_tokens < 1 || a.n_sel > 512 || a.n_sel < 0 || (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16) ||
        (a.sel && a.n_sel > 0 && a.comp_type != (packed ? LatentType::Fp4 : LatentType::F16)))
        throw std::invalid_argument("sparse_mqa_tc: arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    static const int optimized = []() {
        const char* option = std::getenv("BASALT_DEEPSEEK_PP_MQA");
        return option && (std::strcmp(option,"2")==0 || std::strcmp(option,"3")==0) ? 2
             : option && std::strcmp(option,"1")==0 ? 1 : 0;
    }();
    if (packed && optimized==2) launch_fused<true,true,true>(a,sparse,s);
    else if (packed && optimized) launch_fused<true, true>(a, sparse, s);
    else if (packed) launch_fused<true>(a, sparse, s);
    else launch_fused<false>(a, sparse, s);
}

}  // namespace basalt::models::deepseek41
