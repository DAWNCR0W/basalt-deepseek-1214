// Local single-token fast path, specialized for TC7 paired scales.
// Included inside the CUDA kernel translation unit after q8_1_store.
#pragma once
namespace trellis_single {
template<int Ty> inline constexpr int Bytes=50+4*(Ty>56?56-Ty:Ty-52);
template<int Ty,bool Staged> __device__ __forceinline__
const uint32_t* stage(uint32_t* lut) {
    if constexpr(Staged) {
        constexpr int n=Ty>56?768:Ty==52?512:1536;
        for(int p=threadIdx.x;p<n;p+=blockDim.x){
            const int i=(Ty>56&&p>=512?p+1024:p)*2;
            lut[p]=uint32_t(bs_tc_grid[i]) | (uint32_t(bs_tc_grid[i+1])<<16);
        }
        __syncthreads();
    }
    return lut;
}
// Decode all 16 transitions of one Q8_1 vector from 2-3 naturally aligned reads.
// A word before the first code is inside the 2-byte header of its paired block.
// At the end of an expert the allocation ends on a 4-byte boundary. The third
// read is used only if live bits extend into that word.
template<int D,bool Staged>
__device__ __forceinline__ uint32_t lookup(int j, uint32_t a,uint32_t b,uint32_t c,const uint16_t* lut) {
    constexpr int R=12+D,base=D<0?2:3,high=D<0?4+D:D;
    const int i=j&3,n=base+int(i<high);
    const int bit=(j/4)*R+i*base+(i<high?i:high);
    const uint32_t lo=bit<32?__funnelshift_r(a,b,bit):__funnelshift_r(b,c,bit-32);
    const uint32_t idx=(lo&((1u<<(7+n))-1u))+(n==4?1024:n==2?(Staged?1024:3072):0);
    return Staged?lut[idx]:bs_tc_grid[idx];
}
template<int Ty,bool Staged>
__device__ __forceinline__ float product(const uint8_t* w,const block_q8_1* x,int k,const uint32_t* table) {
    constexpr int D=Ty>56?56-Ty:Ty-52,R=12+D;
    const int block=k>>3,l=k&7;
    const uint8_t* pair=w+block*Bytes<Ty>;
    const uint8_t* row=pair+(l>>2)*(2*R);
    const float gain=__half2float(__ushort_as_half(bs_ts_half[pair[l>>2]]))*__low2float(x[k].ds);
    const uintptr_t first=(uintptr_t)(row+1+((l&3)*R)/2);
    const uint32_t* words=(const uint32_t*)(first&~uintptr_t(3));
    const int skip=int(first&3)*8+1+((l*R)&1)*4;
    const uint32_t v0=words[0],v1=words[1];
    const uint32_t v2=words[(skip+7+R*4>64)?2:1];
    uint32_t a=__funnelshift_r(v0,v1,skip);
    const uint32_t b=__funnelshift_r(v1,v2,skip),c=v2>>skip;
    if(!(l&3))a&=~127u;
    const uint16_t* lut=(const uint16_t*)table;
    int sum=0;
#pragma unroll
    for(int i=0;i<8;++i) {
        uint32_t x0=lookup<D,Staged>(2*i,a,b,c,lut);
        uint32_t x1=lookup<D,Staged>(2*i+1,a,b,c,lut);
        sum=ggml_cuda_dp4a((int)(x0|(x1<<16)),get_int_b4(x[k].qs,i),sum);
    }
    return gain*(float(sum)*(1.f/38.f));
}

template<int Ty,int K,int Width,bool Staged>
__device__ __forceinline__ float row(const uint8_t* w,const block_q8_1* x,int t,const uint32_t* table,int actual=K) {
    constexpr int parts=32/Width;
    float y[parts]={};
#pragma unroll
    for(int i=0;i<parts;++i){
#pragma unroll 1
        for(int a=0; a<actual; a+=32) {
            const int k=a+i*Width+t;
            if (a+i*Width<actual && (Width<=8||k<actual)) y[i]+=product<Ty,Staged>(w,x,k,table);
        }
    }
#pragma unroll
    for(int step=parts/2;step;step>>=1){
#pragma unroll
        for(int i=0;i<step;++i)y[i]=__fadd_rn(y[i],y[i+step]);
    }
    float v=y[0];
#pragma unroll
    for(int s=Width/2;s;s>>=1)v+=__shfl_xor_sync(0xffffffffu,v,s);
    return v;
}
template<int Ty,int Width,bool Staged>
__global__ void __launch_bounds__(Width*64) gate(const unsigned long long* __restrict__ ptr,const block_q8_1* __restrict__ x,
                                    float limit,block_q8_1* __restrict__ hx,int ff) {
    __shared__ alignas(16) uint32_t lut[Staged?(Ty>56?768:Ty==52?512:1536):1];
    __shared__ float z[64];
    const int i=threadIdx.x/Width, t=threadIdx.x%Width;
    const int g=blockIdx.y,r=blockIdx.x*32+(i&31),wr=r+(i>>5)*ff;
    auto w=reinterpret_cast<const uint8_t*>(ptr[g])+wr*(20*Bytes<Ty>);
    auto table=stage<Ty,Staged>(lut);
    float y=row<Ty,160,Width,Staged>(w,x,t,table);
    if(!t)z[i]=y;
    __syncthreads();
    if(threadIdx.x<32){
        const int j=threadIdx.x;
        const float a=fminf(z[j],limit);
        const float b=fmaxf(fminf(z[j+32],limit),-limit);
        const float h=__fmul_rn(a/(1.0f+expf(-a)),b);
        q8_1_store(h,hx,g*ff+blockIdx.x*32+j);
    }
}
template<int Ty,int Width,bool Staged,int Threads>
__global__ void __launch_bounds__(Threads) down(const unsigned long long* __restrict__ ptr,const int32_t* __restrict__ dst,
                                       const block_q8_1* __restrict__ hx,int offset,float* __restrict__ out,int blocks) {
    __shared__ alignas(16) uint32_t lut[Staged?(Ty>56?768:Ty==52?512:1536):1];
    const int t=threadIdx.x%Width,g=blockIdx.y,r=blockIdx.x*(Threads/Width)+threadIdx.x/Width;
    auto w=reinterpret_cast<const uint8_t*>(ptr[g])+offset+r*(blocks*Bytes<Ty>);
    auto table=stage<Ty,Staged>(lut);
    float q=row<Ty,0,Width,Staged>(w,hx+g*blocks*8,t,table,blocks*8);
    if(!t)out[dst[g]*5120+r]=q;
}
template<int Ty,int Width,bool Staged>
__global__ void __launch_bounds__(Width*32) both(const unsigned long long* __restrict__ ptr,const block_q8_1* __restrict__ x,
                                    float limit,block_q8_1* __restrict__ hx,int ff) {
    __shared__ alignas(16) uint32_t lut[Staged?(Ty>56?768:Ty==52?512:1536):1];
    __shared__ float z[32];
    const int i=threadIdx.x/Width,t=threadIdx.x%Width;
    const int g=blockIdx.y,r=blockIdx.x*32+i;
    auto w=reinterpret_cast<const uint8_t*>(ptr[g])+r*(20*Bytes<Ty>);
    auto table=stage<Ty,Staged>(lut);
    const float a=row<Ty,160,Width,Staged>(w,x,t,table);
    const float b=row<Ty,160,Width,Staged>(w+ff*20*Bytes<Ty>,x,t,table);
    if(!t){
        const float v=fminf(a,limit),u=fmaxf(fminf(b,limit),-limit);
        z[i]=__fmul_rn(v/(1.0f+expf(-v)),u);
    }
    __syncthreads();
    if(threadIdx.x<32)q8_1_store(z[threadIdx.x],hx,g*ff+blockIdx.x*32+threadIdx.x);
}


template<int T> static void up_dispatch(int n,int f,const unsigned long long* ptr,const block_q8_1* x,
                                          float limit,block_q8_1* h,cudaStream_t st) {
    const dim3 tiles(f/32,n);
    if constexpr(T==53 || T==55 || T==57 || T==59) {
        gate<T,16,true><<<tiles,1024,0,st>>>(ptr,x,limit,h,f);
    } else {
        both<T,32,true><<<tiles,1024,0,st>>>(ptr,x,limit,h,f);
    }
}
template<int T> static void down_dispatch(int n,int f,const unsigned long long* ptr,const int32_t* dst,
                                          const block_q8_1* h,int off,float* out,cudaStream_t st) {
    constexpr int nt=T==52||T==53?128:256;
    down<T,8,true,nt><<<dim3(5120*8/nt,n),nt,0,st>>>(ptr,dst,h,off,out,f/256);
}
static bool run(const NativeExpertLayout& L,float lim,const unsigned long long* ptr,const int32_t* dst,
                int n,const void* x,void* tmp,float* out,cudaStream_t st) {
    const int g=L.gu_type,d=L.d_type,ff=int(L.n_ff);
    auto stride=[](int t) { return 50+4*(t>56?56-t:t-52); };
    if(n<1 || n>6 || g<52 || g>59 || d<52 || d>59 || g!=L.up_type ||
       (ff!=1792 && ff!=1536 && ff!=1280 && ff!=1024 && ff!=768 && ff!=2304) || L.n_embd!=5120 ||
       L.gu_row!=20*stride(g) || L.up_row!=L.gu_row || L.d_row!=ff/256*stride(d) ||
       L.up_off!=ff*L.gu_row || L.down_off!=2*L.up_off || L.bytes!=L.down_off+5120*L.d_row)
        return false;
    const auto* q=static_cast<const block_q8_1*>(x);
    auto* h=static_cast<block_q8_1*>(tmp);
#define TC_UP(t) case t:up_dispatch<t>(n,ff,ptr,q,lim,h,st);break
    switch(g) {
        TC_UP(52);TC_UP(53);TC_UP(54);TC_UP(55);TC_UP(56);TC_UP(57);TC_UP(58);TC_UP(59);
    }
#undef TC_UP
    check("trellis single up");
#define TC_DN(t) case t:down_dispatch<t>(n,ff,ptr,dst,h,int(L.down_off),out,st);break
    switch(d) {
        TC_DN(52);TC_DN(53);TC_DN(54);TC_DN(55);TC_DN(56);TC_DN(57);TC_DN(58);TC_DN(59);
    }
#undef TC_DN
    check("trellis single down");
    return true;
}
} // namespace trellis_single
