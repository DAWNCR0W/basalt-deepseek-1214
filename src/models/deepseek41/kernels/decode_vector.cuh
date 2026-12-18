#pragma once
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace basalt::models::deepseek41::decode_vector {
namespace {
// Output arithmetic is that of the one-token Q8_0 launch with four warps.
// Eight whole blocks at a time. Block 4i starts on a 16-bit boundary and
// each pair occupies 17 words. Load at most three aligned words per lane.
struct Weight { half d; int8_t codes[32]; };
struct Input { half2 ds; int q[8]; };
static_assert(sizeof(Weight)==34 && sizeof(Input)==36);
__device__ __forceinline__ int2 words(const Weight* w,int lane) {
    const int block=lane/4;
    const auto* p=reinterpret_cast<const unsigned*>(w)+2*lane+(block+1)/2;
    const unsigned u=p[0],v=p[1],z=p[(block&1)?1:2],s=(block&1)?0:16;
    return make_int2(__funnelshift_r(u,v,s),__funnelshift_r(v,z,s));
}
template<int K,int Rows,bool Groups>
__global__ void project(const Weight* __restrict__ w,const Input* __restrict__ x,float* __restrict__ y) {
    static_assert(K%256==0 && (!Groups || K==4096));
    const int row=blockIdx.x*Rows+threadIdx.y;
    const int lane=threadIdx.x,block=lane/4,off=(lane&3)*2;
    w+=size_t(row)*(K/32);
    if constexpr(Groups)x+=(row/1024)*(K/32);
    float v[4]={};
#pragma unroll 4
    for(int j=0;j<K/256;++j) {
        const int2 a=words(w+8*j,lane);
        const int i=8*j+block;
        const int dot=__dp4a(a.y,x[i].q[off+1],__dp4a(a.x,x[i].q[off],0));
        v[j&3]+=__half2float(w[i].d)*__low2float(x[i].ds)*float(dot);
    }
    float z=((v[0]+v[1])+v[2])+v[3];
#pragma unroll
    for(int s=16;s>0;s/=2)z+=__shfl_xor_sync(0xffffffffu,z,s,32);
    if(!lane)y[row]=z;
}
// Packed Q8_0 projection, 2-3 simultaneous activation columns.
// Four independent accumulators per token in the original XOR reduction order.
template<int R,int K,bool Groups,int T,int Rows,int Fold,int Code>
__global__ void project_columns(const Weight* __restrict__ src, const Input* __restrict__ in, float* __restrict__ y) {
    constexpr int Step=K/32,Col=Step*(Groups?8:1);
    static_assert(K%256==0 && R%(Rows*Fold)==0 && (!Groups || (R==8192&&K==4096)));
    const int lane=threadIdx.x, a=lane>>2, b=(lane&3)*2;
    const int row=blockIdx.x*(Rows*Fold)+threadIdx.y;
    const auto* w=src+size_t(row)*Step;
    const auto* x=in+(Groups?size_t(row/1024)*Step:0);
    float v[Fold][T][4]={};
#pragma unroll 4
    for(int j=0;j<K/256;++j){
        float dx[T];int px[T],qx[T];
#pragma unroll
        for (int t=0;t<T;++t) {
            const auto& q=x[t*Col+8*j+a];
            dx[t]=__low2float(q.ds);
            px[t]=q.q[b];qx[t]=q.q[b+1];
        }
#pragma unroll
        for(int m=0;m<Fold;++m){
            const auto* z=w+8*j+m*Rows*Step;
            float dw;
            int lo,hi;
            if constexpr(Code==0) {
                const auto pair=words(z,lane);
                lo=pair.x;hi=pair.y;dw=__half2float(z[a].d);
            } else {
                const auto* base=reinterpret_cast<const unsigned*>(z)+2*lane+(lane>>3);
                const unsigned u=base[0],s=base[1],p=base[2];
                lo=(a&1)?int(s):int(__funnelshift_r(u,s,16));
                hi=(a&1)?int(p):int(__funnelshift_r(s,p,16));
                if constexpr(Code==1) {
                    const unsigned h=__shfl_sync(0xffffffffu,u,0,4);
                    const unsigned short bits=static_cast<unsigned short>((a&1)?(h>>16):h);
                    dw=__half2float(__ushort_as_half(bits));
                } else dw=__half2float(z[a].d);
            }
#pragma unroll
            for(int t=0;t<T;++t) {
                const int dot=__dp4a(hi,qx[t],__dp4a(lo,px[t],0));
                v[m][t][j&3]+=dw*dx[t]*float(dot);
            }
        }
    }
#pragma unroll
    for (int m=0;m<Fold;m++) {
#pragma unroll
        for (int t=0;t<T;t++) {
            float z=((v[m][t][0]+v[m][t][1])+v[m][t][2])+v[m][t][3];
#pragma unroll
            for(int s=16;s;s/=2)z+=__shfl_xor_sync(0xffffffffu,z,s,32);
            if(!lane)y[t*R+row+m*Rows]=z;
        }
    }
}

template<int Bit,int R,int K,int Rows=4>
bool run(int tokens,int type,const void* w,const void* x,float* dst,void* stream) {
    static_assert(R%Rows==0 && (Bit!=4 || (R==8192 && K==4096)));
    static const int mode=[] {
        const char* s=std::getenv("BASALT_DEEPSEEK_TG_Q8");
        return s && *s>='1' && *s<='7' && !s[1]?*s-'0':0;
    }();
    if (type!=8 || ((uintptr_t(w)|uintptr_t(x))&3))return false;
    const auto* weights=static_cast<const Weight*>(w);
    const auto* input=static_cast<const Input*>(x);
    const auto st=static_cast<cudaStream_t>(stream);
    static const int batch=[] {
        const char* s=std::getenv("BASALT_DEEPSEEK_BATCH_Q8");
        return s && *s>='1' && *s<='7' && !s[1]?*s-'0':0;
    }();
    if (tokens!=1) {
        if (!(batch&Bit))return false;
        if constexpr(Bit==1) {
            if (tokens==2) {
                project_columns<R,K,Bit==4,2,8,2,1><<<R/16,dim3(32,8),0,st>>>(weights,input,dst);
                return true;
            }
            if (tokens==3) {
                project_columns<R,K,Bit==4,3,4,2,1><<<R/8,dim3(32,4),0,st>>>(weights,input,dst);
                return true;
            }
        }
        if constexpr(Bit==2) {
            if (tokens==2) {
                project_columns<R,K,Bit==4,2,8,1,1><<<R/8,dim3(32,8),0,st>>>(weights,input,dst);
                return true;
            }
            if (tokens==3) {
                project_columns<R,K,Bit==4,3,4,2,1><<<R/8,dim3(32,4),0,st>>>(weights,input,dst);
                return true;
            }
        }
        return false;
    }
    if (!(mode&Bit))return false;
    if constexpr(Bit==4) {
        if (batch&Bit) {
            project_columns<R,K,true,1,8,2,1><<<R/16,dim3(32,8),0,st>>>(weights,input,dst);
            return true;
        }
    }
    project<K,Rows,Bit==4><<<R/Rows,dim3(32,Rows),0,(cudaStream_t)stream>>>(
         static_cast<const Weight*>(w),static_cast<const Input*>(x),dst);
    return true;
}
}
}
