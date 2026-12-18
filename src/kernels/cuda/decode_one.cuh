// One row per expert at K=5120, N=2304. In the paired kernel
// each group computes gate and up in registers. The first warp performs
// Q8_1 for the 32 retained channels after the clamped nonlinearity.
// The lane reduction, activation, and 32-value quantization match the
// native path. For IQ1_M only the integral dot representation changes.
#pragma once
namespace decode_one {
template<int Ty> inline constexpr int Bytes=Ty==29?56:Ty==16?66:74;
template<int Ty,bool Staged>
__device__ __forceinline__ float product(const uint8_t* w,const block_q8_1* x,int k,const uint32_t* table){
    int b=k>>3,l=k&7;
    if constexpr(Ty!=29) {
        auto lut=table;
        if constexpr(!Staged){
            if constexpr(Ty==16)lut=reinterpret_cast<const uint32_t*>(iq2xxs_grid);
            else lut=reinterpret_cast<const uint32_t*>(iq2xs_grid);
        }
        using F=gu2::Fmt2<Ty>;
        auto z=[&] {
            if constexpr(Ty==16) return F::template load<true>(w,k,lut);
            else return F::load(w,k,lut);
        }();
        float d,f;
        F::apply(z,x+k,d,f);
        return d*f;
    }else{
        auto r=reinterpret_cast<const block_iq1_m*>(w)+b;
        int a=get_int_b4(r->qs,l);
        uint32_t h=reinterpret_cast<const uint16_t*>(r->qh)[l];
        const uint16_t* sc=reinterpret_cast<const uint16_t*>(r->scales);
        iq1m_scale_t scale;
        scale.u16=(sc[0]>>12)|((sc[1]>>8)&0x00f0)|((sc[2]>>4)&0x0f00)|(sc[3]&0xf000);
        unsigned v=sc[l/2]>>(6*(l%2));
        const uint32_t* lut=Staged?table:iq1s_grid_gpu;
        int sum[2]={};
#pragma unroll
        for(int j=0;j<4;++j){
            const unsigned tag=h>>(4*j);
            unsigned q=packed_byte(a,j)|((tag&7)<<8);
            unsigned g=lut[q], offset=(tag&8)?0x77777777u:0x79797979u;
            int y0=int((((g&0x0f0f0f0fu)<<3)+offset)^0x80808080u);
            int y1=int((((g>>1)&0x78787878u)+offset)^0x80808080u);
            int a0=get_int_b4(x[k].qs,j*2),a1=get_int_b4(x[k].qs,j*2+1);
            sum[j>>1]=ggml_cuda_dp4a(y1,a1,ggml_cuda_dp4a(y0,a0,sum[j>>1]));
        }
        int t=sum[0]*int(2*(v&7)+1)+sum[1]*int(2*((v>>3)&7)+1);
        // |t| <= 32*128*9*15. All unscaled partials are exact multiples of 1/8.
        return (__half2float(scale.f16)*__low2float(x[k].ds))*(float(t)*0.125f);
    }
}
template<int Ty,int K,int Width,bool Staged>
__device__ __forceinline__ float row(const uint8_t* w,const block_q8_1* x,int t,const uint32_t* table) {
    constexpr int parts=32/Width;
    float y[parts]={};
#pragma unroll
    for(int i=0;i<parts;++i){
#pragma unroll
        for(int a=0; a<K; a+=32) {
            const int k=a+i*Width+t;
            if (a+i*Width<K && (Width<=8||k<K)) y[i]+=product<Ty,Staged>(w,x,k,table);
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
                                    float limit,block_q8_1* __restrict__ hx) {
    __shared__ alignas(16) uint32_t lut[Staged?(Ty==29?2048:Ty==17?1024:512):1];
    __shared__ float z[64];
    const int i=threadIdx.x/Width, t=threadIdx.x%Width;
    const int g=blockIdx.y,r=blockIdx.x*32+(i&31),wr=r+(i>>5)*2304;
    auto w=reinterpret_cast<const uint8_t*>(ptr[g])+wr*(20*Bytes<Ty>);
    auto table=stage_iq_grid<Ty,Staged>(lut,threadIdx.x,blockDim.x);
    float y=row<Ty,160,Width,Staged>(w,x,t,table);
    if(!t)z[i]=y;
    __syncthreads();
    if(threadIdx.x<32){
        const int j=threadIdx.x;
        const float a=fminf(z[j],limit);
        const float b=fmaxf(fminf(z[j+32],limit),-limit);
        const float h=__fmul_rn(a/(1.0f+expf(-a)),b);
        q8_1_store(h,hx,g*2304+blockIdx.x*32+j);
    }
}
template<int Ty,int Width,bool Staged,int Threads>
__global__ void __launch_bounds__(Threads) down(const unsigned long long* __restrict__ ptr,const int32_t* __restrict__ dst,
                                       const block_q8_1* __restrict__ hx,int offset,float* __restrict__ out) {
    __shared__ alignas(16) uint32_t lut[Staged?(Ty==29?2048:Ty==17?1024:512):1];
    const int t=threadIdx.x%Width,g=blockIdx.y,r=blockIdx.x*(Threads/Width)+threadIdx.x/Width;
    auto w=reinterpret_cast<const uint8_t*>(ptr[g])+offset+r*(9*Bytes<Ty>);
    auto table=stage_iq_grid<Ty,Staged>(lut,threadIdx.x,blockDim.x);
    float q=row<Ty,72,Width,Staged>(w,hx+g*72,t,table);
    if(!t)out[dst[g]*5120+r]=q;
}
template<int Ty,int Width,bool Staged>
__global__ void __launch_bounds__(Width*32) both(const unsigned long long* __restrict__ ptr,const block_q8_1* __restrict__ x,
                                    float limit,block_q8_1* __restrict__ hx) {
    __shared__ alignas(16) uint32_t lut[Staged?(Ty==29?2048:Ty==17?1024:512):1];
    __shared__ float z[32];
    const int i=threadIdx.x/Width,t=threadIdx.x%Width;
    const int g=blockIdx.y,r=blockIdx.x*32+i;
    auto w=reinterpret_cast<const uint8_t*>(ptr[g])+r*(20*Bytes<Ty>);
    auto table=stage_iq_grid<Ty,Staged>(lut,threadIdx.x,blockDim.x);
    const float a=row<Ty,160,Width,Staged>(w,x,t,table);
    const float b=row<Ty,160,Width,Staged>(w+2304*20*Bytes<Ty>,x,t,table);
    if(!t){
        const float v=fminf(a,limit),u=fmaxf(fminf(b,limit),-limit);
        z[i]=__fmul_rn(v/(1.0f+expf(-v)),u);
    }
    __syncthreads();
    if(threadIdx.x<32)q8_1_store(z[threadIdx.x],hx,g*2304+blockIdx.x*32+threadIdx.x);
}

void run(const NativeExpertLayout& L,float lim,const unsigned long long* ptr,const int32_t* dst,int n,
         const void* x,void* tmp,float* out,cudaStream_t st) {
    auto q=static_cast<const block_q8_1*>(x);
    auto h=static_cast<block_q8_1*>(tmp);
    const dim3 gu(72,n);
    switch(L.gu_type) {
        case 29:both<29,32,true><<<gu,1024,0,st>>>(ptr,q,lim,h);break;
        case 16:both<16,16,true><<<gu,512,0,st>>>(ptr,q,lim,h);break;
        case 17:gate<17,16,true><<<gu,1024,0,st>>>(ptr,q,lim,h);break;
    }
    check("native_expert_single/gu");
    int off=int(L.down_off);
    switch(L.d_type) {
        case 29:down<29,16,false,128><<<dim3(640,n),128,0,st>>>(ptr,dst,h,off,out);break;
        case 16:down<16,8,true,256><<<dim3(160,n),256,0,st>>>(ptr,dst,h,off,out);break;
        case 17:down<17,8,true,256><<<dim3(160,n),256,0,st>>>(ptr,dst,h,off,out);break;
    }
    check("native_expert_single/down");
}
}  // namespace decode_one
