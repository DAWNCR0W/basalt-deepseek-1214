// src/models/deepseek41/prefill_ffn.cu - the clamped SwiGLU between the routed experts' two MMQ products.
#include "models/deepseek41/prefill_ffn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::deepseek41 {
// One warp decodes a full group and writes its four identical HC streams. The
// int8 times FP16 product fits in FP32 without rounding for every finite scale.
__global__ void k_expand_prompt_q8(const uint8_t* table,const int32_t* rows,float* x) {
    const unsigned t=blockIdx.x/20u;
    const unsigned group=(blockIdx.x-20u*t)*8u+threadIdx.x/32u, lane=threadIdx.x%32u;
    const uint8_t* src=table+(size_t)rows[t]*5440+group*34;
    const float d=__half2float(*reinterpret_cast<const __half*>(src));
    const float v=float(reinterpret_cast<const int8_t*>(src+2)[lane])*d;
    float* dst=x+(size_t)t*4*5120+group*32+lane;
#pragma unroll
    for(int k=0;k<4;k++)dst[k*5120]=v;
}
void expand_prompt_q8(const uint8_t* table,const int32_t* rows,int tokens,float* x,void* stream) {
    if(tokens>0) k_expand_prompt_q8<<<20*tokens,256,0,(cudaStream_t)stream>>>(table,rows,x);
}

// A launch can include several experts belonging to the same token.
// Only its lowest row in that launch updates the token. Subranges are
// disjoint in expert order and execute in sequence on one stream. Every
// slot contributes once. Retain both halves of the double result until
// the last contribution and overwrite the high plane with the final FP32.
// No floating point atomics or intermediate FP32 rounding.
static __global__ void k_accumulate_prompt(
        const float4* __restrict__ rows,const int* __restrict__ tokens,
        const int* __restrict__ map,const float* __restrict__ weights,
        int start,int stop,uint4* __restrict__ h,uint4* __restrict__ l,bool partial) {
    const int local=int(blockIdx.x)/5;
    const int t=tokens[local];
    const int col=(int(blockIdx.x)-5*local)*256+int(threadIdx.x);
    int own=1,prior=0,more=0,used=0;
    int at[6];
#pragma unroll
    for(int j=0;j<6;++j) {
        const int p=map[6*t+j];
        own &= p<start || p>=start+local;
        prior |= p<start;
        more |= p>=stop;
        at[j]=p;used+=int(p>=start && p<stop);
    }
    if (!own || (partial && used<2)) return;
    constexpr int n=1280;
    const size_t dst=(size_t)t*n+col;
    double a=0.,b=0.,c=0.,d=0.;
    if(prior) {
        const uint4 x=h[dst],y=l[dst];
        a=__hiloint2double(x.x,y.x); b=__hiloint2double(x.y,y.y);
        c=__hiloint2double(x.z,y.z); d=__hiloint2double(x.w,y.w);
    }
#pragma unroll
    for(int j=0;j<6;++j) if(at[j]>=start && at[j]<stop) {
        const float4 v=rows[(size_t)(at[j]-start)*n+col];
        const double w=weights[6*t+j];
        a=__fma_rn(v.x,w,a); b=__fma_rn(v.y,w,b);
        c=__fma_rn(v.z,w,c); d=__fma_rn(v.w,w,d);
    }
    if(more) {
        h[dst]=make_uint4(__double2hiint(a),__double2hiint(b),__double2hiint(c),__double2hiint(d));
        l[dst]=make_uint4(__double2loint(a),__double2loint(b),__double2loint(c),__double2loint(d));
    } else {
        h[dst]=make_uint4(__float_as_uint(__double2float_rn(a)),__float_as_uint(__double2float_rn(b)),
                          __float_as_uint(__double2float_rn(c)),__float_as_uint(__double2float_rn(d)));
    }
}
void accumulate_prompt(const float* rows,const int32_t* tok,const int32_t* pos,const float* w,
                       int first,int count,float* hi,float* lo,void* st,bool partial) {
    if(count>0)k_accumulate_prompt<<<count*5,256,0,(cudaStream_t)st>>>(
        (const float4*)rows,tok,pos,w,first,first+count,(uint4*)hi,(uint4*)lo,partial);
}

// Optional verification. Compare both reductions against serial FP64 on
// the complete, unreduced outputs. Count failures of the forward-error
// bound independently of the squared errors.
static __global__ void k_check_accumulation(const float* rows,const int32_t* map,const float* w,
                                            const float* out,double* stats) {
    const int t=int(blockIdx.x);
    double v[6]={};
    for (int i=threadIdx.x;i<5120;i+=256) {
        double ref=0.,scale=0.;
        float standard=0.f;
#pragma unroll
        for (int k=0;k<6;++k) {
            const float x=rows[(size_t)map[t*6+k]*5120+i],y=w[t*6+k];
            ref=__fma_rn(x,(double)y,ref);
            standard=__fmaf_rn(x,y,standard);
            scale+=fabs((double)x*(double)y);
        }
        const float got=out[(size_t)t*5120+i];
        const double a=ref-got,b=ref-standard;
        v[0]+=ref*ref; v[1]+=a*a; v[2]+=b*b;
        v[3]+=got!=__double2float_rn(ref);
        v[4]+=!(isfinite(ref) && isfinite(got) && isfinite(standard) &&
                fabs(a)<=6.0e-8*fabs(ref)+3.e-15*scale+2.e-38);
        v[5]+=got!=standard;
    }
#pragma unroll
    for (int k=0;k<6;++k) {
        for(int offset=16;offset>0;offset>>=1) v[k]+=__shfl_down_sync(0xffffffffu,v[k],offset);
        if(!(threadIdx.x&31)) atomicAdd(stats+k,v[k]);
    }
}
void check_accumulation(const float* rows,const int32_t* pos,const float* w,const float* out,
                        int tokens,double* summary,void* stream) {
    k_check_accumulation<<<tokens,256,0,(cudaStream_t)stream>>>(rows,pos,w,out,summary);
}

namespace {

// h[r][k] = silu(min(gate, limit)) * clamp(up, -limit, limit); gate = gu[r][k], up = gu[r][n_ff + k]. TAILS: gate and up
// times row r's expert's s_gate and s_up first, h times its s_down.
template <bool TAILS>
__global__ void k_swiglu_split(const float* gu, float* h, int64_t n, int n_ff, float limit, ExpertTails t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / n_ff;
    const int k = (int) (i - r * n_ff);
    float g = gu[r * 2 * n_ff + k], u = gu[r * 2 * n_ff + n_ff + k];
    float sd = 1.f;
    if constexpr (TAILS) {
        int q = 0;   // the row's expert: the last q with bounds[q] <= r
        while (q + 1 < t.n && t.bounds[q + 1] <= r) ++q;
        const float* s = (const float*) (t.blobs + (size_t) q * t.stride + t.tail_off);
        g *= s[0];
        u *= s[1];
        sd = s[2];
    }
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    if constexpr (TAILS) h[i] = g / (1.f + __expf(-g)) * u * sd;
    else h[i] = g / (1.f + __expf(-g)) * u;
}

__global__ void k_wsum_tokens(const float* rows, const int32_t* map, const float* w, int n_rows, int n, float* out,
                              const float* extra) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = blockIdx.y;
    const int32_t* mt = map + t * n_rows;
    const float* wt = w + t * n_rows;
    float s = extra ? extra[t * n + i] : 0.f;
    for (int k = 0; k < n_rows; ++k) {
        const int32_t r = mt[k];
        if (r >= 0) s += wt[k] * rows[(size_t) r * n + i];
    }
    out[t * n + i] = s;
}

__global__ void k_gather_f32_to_f16(const float* __restrict__ x, const int32_t* __restrict__ tok,
                                    uint16_t* __restrict__ dst, int64_t total, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / n;
    const int c = (int) (i - r * n);
    dst[i] = __half_as_ushort(__float2half_rn(x[(size_t) tok[r] * (size_t) n + (size_t) c]));
}

__global__ void k_cast_f32_to_f16_vec4(const float4* __restrict__ x, uint2* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    const __half2 h01 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h23 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    dst[i] = out;
}

__global__ void k_cast_f32_to_f16(const float* __restrict__ x, uint16_t* __restrict__ dst, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = __half_as_ushort(__float2half_rn(x[i]));
}

__global__ void k_gather_f16_vec8(const uint4* __restrict__ x, const int32_t* __restrict__ tok,
                                  uint4* __restrict__ dst, int64_t rows, int n8) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n8) return;
    const int64_t r = blockIdx.y;
    if (r >= rows) return;
    dst[(size_t) r * (size_t) n8 + (size_t) c] = x[(size_t) tok[r] * (size_t) n8 + (size_t) c];
}

__global__ void k_gather_f16_scalar(const uint16_t* __restrict__ x, const int32_t* __restrict__ tok,
                                    uint16_t* __restrict__ dst, int64_t total, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / n;
    const int c = (int) (i - r * n);
    dst[i] = x[(size_t) tok[r] * (size_t) n + (size_t) c];
}

__global__ void k_swiglu_interleaved_clamped_f16(const float* __restrict__ gu, uint16_t* __restrict__ h, int64_t n,
                                                 float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gu[2 * i], u = gu[2 * i + 1];
    if (limit > 0.f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float v = g / (1.f + expf(-g)) * u;
    h[i] = __half_as_ushort(__float2half_rn(v));
}

}  // namespace

void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* extra) {
    if (n_tokens <= 0) return;
    const int part = n_tokens <= 65535 ? n_tokens : 32768;
    for (int i=0; i<n_tokens; i+=part) {
        const int count = n_tokens-i < part ? n_tokens-i : part;
        const size_t k = (size_t)i * n_rows;
        // The map is global across the whole chunk. Its entries index rows
        // from the original base. Only map, weights and output move.
        k_wsum_tokens<<<dim3((n + 255) / 256, count), 256, 0, (cudaStream_t) stream>>>(
            rows, map+k, w+k, n_rows, n, out+(size_t)i*n, extra ? extra+(size_t)i*n : nullptr);
    }
}

void gather_f32_to_f16(const float* x, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) {
    const int64_t total = rows * n;
    if (total <= 0) return;
    k_gather_f32_to_f16<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, tok, dst, total, n);
}

void cast_f32_to_f16(const float* x, uint16_t* dst, int64_t total, void* stream) {
    if (total <= 0) return;
    if ((total & 3) == 0 && (((uintptr_t) x & 15) == 0) && (((uintptr_t) dst & 7) == 0)) {
        const int64_t n4 = total >> 2;
        k_cast_f32_to_f16_vec4<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const float4*) x, (uint2*) dst, n4);
    } else {
        k_cast_f32_to_f16<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, dst, total);
    }
}

void gather_f16(const uint16_t* x_f16, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 7) == 0 && (((uintptr_t) x_f16 & 15) == 0) && (((uintptr_t) dst & 15) == 0)) {
        const int n8 = n >> 3;
        k_gather_f16_vec8<<<dim3((unsigned) ((n8 + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
            (const uint4*) x_f16, tok, (uint4*) dst, rows, n8);
    } else {
        const int64_t total = rows * (int64_t) n;
        k_gather_f16_scalar<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x_f16, tok, dst, total, n);
    }
}

void swiglu_interleaved_clamped_f16(const float* gu, uint16_t* h, int64_t rows, int n_ff, float limit, void* stream) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    k_swiglu_interleaved_clamped_f16<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, h, n, limit);
}

void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream,
                          const ExpertTails* tails) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (tails && tails->n > 0)
        k_swiglu_split<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(gu, h, n, n_ff, limit, *tails);
    else
        k_swiglu_split<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(gu, h, n, n_ff, limit, ExpertTails{});
}

// Optional parity diagnostics. Integer reductions are commutative across chunks.
// Include the absolute location of each FP32 word in both 64-bit fingerprints.
static __global__ void k_residual_signature(const float* values, int64_t count, int64_t start,
                                            unsigned long long* result) {
    using U = unsigned long long;
    U a = 0, b = 0, invalid = 0;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        const unsigned v = __float_as_uint(values[i]);
        invalid += (v & 0x7f800000u) == 0x7f800000u;
        U x = (U)(start + i + 1) * 0x9e3779b97f4a7c15ULL + (U)v;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        a ^= x;
        b += x;
    }
    for (int d = 16; d; d >>= 1) {
        a ^= __shfl_down_sync(0xffffffffu,a,d);
        b += __shfl_down_sync(0xffffffffu,b,d);
        invalid += __shfl_down_sync(0xffffffffu,invalid,d);
    }
    if (!(threadIdx.x & 31)) {
        atomicXor(result, a);
        atomicAdd(result+1, b);
        if (invalid) atomicAdd(result+2, invalid);
    }
}

void residual_signature(const float* values, int64_t count, int64_t start, unsigned long long* result, void* stream) {
    k_residual_signature<<<768,256,0,(cudaStream_t)stream>>>(values,count,start,result);
}

}  // namespace basalt::models::deepseek41
