// Single-token TC7: selected, registered RAM experts run in the same graph as
// VRAM hits. Only a RAM CTA pulls a full tile over PCIe. The rows use exactly
// the same Q8_1 reduction as trellis_single. No change to router IDs or weights.
#pragma once
namespace trellis_mapped {
using namespace trellis_single;
template<bool Async>
__device__ __forceinline__ void coalesced(uint4* tmp,const uint8_t* src,int count) {
    const uint4* in=reinterpret_cast<const uint4*>(src);
    for (int j=threadIdx.x; j<count; j+=blockDim.x) {
#if __CUDA_ARCH__ >= 800
        if constexpr(Async) {
            const unsigned target=(unsigned)__cvta_generic_to_shared(tmp+j);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(target),"l"(in+j):"memory");
        } else
#endif
        tmp[j]=in[j];
    }
#if __CUDA_ARCH__ >= 800
    if constexpr(Async)
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n":::"memory");
#endif
    __syncthreads();
}
template<int T,int Width>
__global__ __launch_bounds__(Width*32)
void up_map(const unsigned long long* __restrict__ ptr,const int32_t* flags,
            const block_q8_1* __restrict__ x,float limit,block_q8_1* __restrict__ h,int ff) {
    constexpr int row_bytes=20*Bytes<T>,words=32*row_bytes/16;
    __shared__ alignas(16) uint32_t lut[T>56?768:T==52?512:1536];
    __shared__ uint4 tile[words];
    __shared__ float z[32];
    const int i=threadIdx.x/Width,t=threadIdx.x%Width;
    const int g=blockIdx.y,b=blockIdx.x*32;
    const bool remote=((*flags>>g)&1)!=0;
    const auto* first=reinterpret_cast<const uint8_t*>(ptr[g])+b*row_bytes;
    auto table=stage<T,true>(lut);
    const auto* sm=reinterpret_cast<const uint8_t*>(tile)+i*row_bytes;
    if (remote) coalesced<true>(tile,first,words);
    const float a=row<T,160,Width,true>(remote?sm:first+i*row_bytes,x,t,table);
    if (remote) {
        __syncthreads();
        coalesced<true>(tile,first+ff*row_bytes,words);
    }
    const float d=row<T,160,Width,true>(remote?sm:first+(ff+i)*row_bytes,x,t,table);
    if(!t) {
        const float v=fminf(a,limit),u=fmaxf(fminf(d,limit),-limit);
        z[i]=__fmul_rn(v/(1.0f+expf(-v)),u);
    }
    __syncthreads();
    if(threadIdx.x<32)q8_1_store(z[threadIdx.x],h,g*ff+b+threadIdx.x);
}
template<int T,int Rows>
__global__ __launch_bounds__(8*Rows)
void dn_map(const unsigned long long* __restrict__ ptr,const int32_t* __restrict__ dst,const int32_t* flags,
            const block_q8_1* __restrict__ h,int offset,float* __restrict__ out,int blocks) {
    __shared__ alignas(16) uint32_t lut[T>56?768:T==52?512:1536];
    __shared__ uint4 tile[Rows*9*Bytes<T>/16];
    const int i=threadIdx.x/8,t=threadIdx.x%8;
    const int g=blockIdx.y,b=blockIdx.x*Rows,chunk=blocks*Bytes<T>;
    const bool remote=((*flags>>g)&1)!=0;
    const auto* first=reinterpret_cast<const uint8_t*>(ptr[g])+offset+b*chunk;
    auto table=stage<T,true>(lut);
    if(remote)coalesced<true>(tile,first,chunk*Rows/16);
    const auto* w=(remote?reinterpret_cast<const uint8_t*>(tile):first)+i*chunk;
    const float y=row<T,0,8,true>(w,h+g*blocks*8,t,table,blocks*8);
    if(!t)out[dst[g]*5120+b+i]=y;
}
template<int T>
static void up(int n,int f,const unsigned long long* ptr,const int32_t* flags,const block_q8_1* q,float lim,
               block_q8_1* h,cudaStream_t st) {
    // Keep the resident geometry and arithmetic stable within a captured graph.
    constexpr int width=32;
    up_map<T,width><<<dim3(f/32,n),32*width,0,st>>>(ptr,flags,q,lim,h,f);
}
template<int T>
static void dn(int n,int f,const unsigned long long* ptr,const int32_t* dst,const int32_t* flags,
               const block_q8_1* h,int off,float* out,cudaStream_t st) {
    constexpr int rows=T==52||T==53?16:32;
    dn_map<T,rows><<<dim3(5120/rows,n),8*rows,0,st>>>(ptr,dst,flags,h,off,out,f/256);
}
static bool run(const NativeExpertLayout& L,float lim,const unsigned long long* ptr,const int32_t* dst,
                const int32_t* flags,int n,const void* x,void* tmp,float* out,cudaStream_t st) {
    const int g=L.gu_type,d=L.d_type,ff=int(L.n_ff);
    auto stride=[](int t) {return 50+4*(t>56?56-t:t-52);};
    if (!flags || n<1 || n>6 || g<52 || g>59 || d<52 || d>59 || g!=L.up_type ||
        (ff!=768 && ff!=1024 && ff!=1280 && ff!=1536 && ff!=1792 && ff!=2304) || L.n_embd!=5120 ||
        L.gu_row!=20*stride(g) || L.up_row!=L.gu_row || L.d_row!=ff/256*stride(d) ||
        L.up_off!=ff*L.gu_row || L.down_off!=2*L.up_off || L.bytes!=L.down_off+5120*L.d_row)
        return false;
    auto* h=static_cast<block_q8_1*>(tmp);
    auto* q=static_cast<const block_q8_1*>(x);
#define TC_VIEW(t) case t:up<t>(n,ff,ptr,flags,q,lim,h,st);break
    switch(g) {
        TC_VIEW(52);TC_VIEW(53);TC_VIEW(54);TC_VIEW(55);TC_VIEW(56);TC_VIEW(57);TC_VIEW(58);TC_VIEW(59);
    }
#undef TC_VIEW
    check("trellis mapped up");
#define TC_VIEW(t) case t:dn<t>(n,ff,ptr,dst,flags,h,int(L.down_off),out,st);break
    switch(d) {
        TC_VIEW(52);TC_VIEW(53);TC_VIEW(54);TC_VIEW(55);TC_VIEW(56);TC_VIEW(57);TC_VIEW(58);TC_VIEW(59);
    }
#undef TC_VIEW
    check("trellis mapped down");
    return true;
}
} // namespace trellis_mapped
