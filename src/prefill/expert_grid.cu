// Use the existing ggml-cuda MMQ inner products with only useful, whole tiles in the launch.
// Each CTA has exclusive ownership of a destination tile. Leave stream-K splits to the stock path.
#include "expert_grid.hpp"
#include "mmq/mmq.cuh"
#include <cuda_pipeline.h>
#include <climits>
#include <cstdint>
namespace basalt::prefill::mmq {
namespace {
// SM120. A BS_TS or BS_TL half-block (128 consecutive weights) has a
// single gain. Match the activation block to that length for routed
// products only. Keep four copies of d for ordinary MMQ fallbacks.
// This changes activation rounding, never the packed expert or its ID.
static __device__ __forceinline__ const char * mmq_x_of(const char * __restrict__ x, const char * const * __restrict__ x_ptrs, uint32_t c) {
    const char * xp = x_ptrs != nullptr ? x_ptrs[c] : x;
#if defined(__CUDA_ARCH__)
    __builtin_assume(__isGlobal(xp));
#endif
    return xp;
}

template<bool Gate>
static __global__ void make_wide_d4(const float* __restrict__ input,int* __restrict__ dst,
                                    int rows,int cols,float limit) {
    const int lane=threadIdx.x&31;
    const int group=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(group>=rows*(cols/128))return;
    const int k=group%(cols/128),r=group/(cols/128);
    const int i=r*(cols/4)*(Gate?2:1)+k*32+lane;
    auto vec=reinterpret_cast<const float4*>(input);
    const float4 g=vec[i];
    float a[4]={g.x,g.y,g.z,g.w};
    if constexpr(Gate) {
        const float4 b=vec[i+cols/4];
        float u[4]={b.x,b.y,b.z,b.w};
#pragma unroll
        for(int z=0;z<4;z++){
            float gate=a[z],val=u[z];
            if(limit>0.f) {
                gate=fminf(gate,limit);
                val=fminf(fmaxf(val,-limit),limit);
            }
            a[z]=__fdiv_rn(gate,1.f+__expf(-gate))*val;
        }
    }
    float peak=0.f;
#pragma unroll
    for(int i=0;i<4;i++)peak=fmaxf(peak,fabsf(a[i]));
#pragma unroll
    for(int j=16;j;j>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,j));
    float inv=peak>0.f?__fdividef(127.f,peak):0.f;
    float d=inv>0.f?__fdividef(1.f,inv):0.f;
    unsigned raw=0;
#pragma unroll
    for(int j=0;j<4;j++){
        const float v=roundf(a[j]*inv);
        const int q=isnan(v)?0:v>127.f?127:v< -127.f?-127:(int)v;
        raw|=((unsigned)q&255u)<<(8*j);
    }
    int* base=dst+36*(k*rows+r);
    base[4+lane]=(int)raw;
    if(lane<4)base[lane]=__float_as_int(d);
}

// Four m16n8k32 integer matrix instructions accumulate into int32
// before applying the two scales once. Worst integer sum is below
// 2^21 for signed bytes in this codebook.
template<ggml_type type>
static __device__ __forceinline__ void dot128(const int* __restrict__ tile_in,
        const int* __restrict__ y,float* __restrict__ sum,int half_offset) {
    using namespace ggml_cuda_mma;
    using A16=tile<16,8,int>;
    using B8=tile<8,8,int>;
    using C16=tile<16,8,int>;
    constexpr int ld=ggml_cuda_mmq_get_sram_stride(type,128,false);
    constexpr int it=ggml_cuda_mmq_get_rows_per_warp(type,128,false)/16;
    static_assert(MMQ_TILE_Y_K==36 && ld==76 && it>=1);
    const int row=threadIdx.y/it*(16*it);
    const int* act=y+(threadIdx.y%it)*(8*36);
    A16 a[it][4];
    float da[it][2];
#pragma unroll
    for(int i=0;i<it;i++){
        const int* base=tile_in+(row+i*16)*ld;
#pragma unroll
        for(int k=0;k<4;k++)load_ldmatrix(a[i][k],base+half_offset+8*k,ld);
#pragma unroll
        for(int z=0;z<2;z++)da[i][z]=__int_as_float(base[C16::get_i(2*z)*ld+64+half_offset/8]);
    }
#pragma unroll
    for(int j=0;j<128;j+=it*8){
        const int* xp=act+j*36;
        C16 c[it];
#pragma unroll
        for(int k=0;k<4;k++) {
            B8 b;
            load_generic(b,xp+4+k*8,36);
#pragma unroll
            for(int n=0;n<it;n++)mma(c[n],a[n][k],b);
        }
        const float d0=__int_as_float(xp[C16::get_j(0)*36]);
        const float d1=__int_as_float(xp[C16::get_j(1)*36]);
#pragma unroll
        for(int n=0;n<it;n++){
#pragma unroll
            for(int l=0;l<4;l++)sum[(j/8+n)*4+l]+=float(c[n].x[l])*da[n][l/2]*((l&1)?d1:d0);
        }
    }
}

struct Plan {
    int starts[17];
    int first[17];
    int transposed;
    int block;
};
// The same 12-bit IQ1_M indices as the ggml loader. Keep the signed
// corrections within independent bytes before restoring the sign bits.
template<int J>
static __device__ __forceinline__ void load_iq1_m_words(const char* __restrict__ x,int* __restrict__ tile,int off,int stride) {
    constexpr int I=ggml_cuda_mmq_get_I(GGML_TYPE_IQ1_M,J,false);
    constexpr int threads=ggml_cuda_mmq_get_nthreads(GGML_TYPE_IQ1_M,J,false);
    constexpr int ld=ggml_cuda_mmq_get_sram_stride(GGML_TYPE_IQ1_M,J,false);
    static_assert(threads==256 && I==128 && MMQ_TILE_NE_K==32 && ld%2==0);
    const int tid=threadIdx.y*32+threadIdx.x;
    const int group=tid%8;
#pragma unroll
    for (int z=0;z<4;++z) {
        const int i=tid/8+z*32;
        const auto* src=(const block_iq1_m*)x+off+i*stride;
        const uint32_t raw=get_int_b4(src->qs,group);
        const uint32_t hi=((const uint16_t*)src->qh)[group];
        const uint2 sc=*((const uint2*)src->scales);
        iq1m_scale_t d;
        d.u16=(sc.x>>12&15)|(sc.x>>24&240)|(sc.y>>4&0xf00)|(sc.y>>16&0xf000);
        const float f=__half2float(d.f16)*.125f;
        const int k=((group<4?sc.x:sc.y) >> (16*((group&3)/2)+6*(group&1)));
        const float2 scale=make_float2(f*(1+2*(k&7)),f*(1+2*((k>>3)&7)));
        auto* into=tile+i*ld+group*8;
#pragma unroll
        for(int j=0;j<4;j++){
            const unsigned q=(raw>>(8*j)&255)|(((hi>>(4*j))&15)<<8);
            int2 pair;
            const uint32_t grid=iq1s_grid_gpu[q&2047];
            const uint32_t adj=(q&2048)?0x77777777u:0x79797979u;
            const auto lo=(grid&0x0f0f0f0fu)<<3;
            const auto up=(grid>>1)&0x78787878u;
            pair=make_int2(int((lo+adj)^0x80808080u),int((up+adj)^0x80808080u));
            *((int2*)into+j)=pair;
        }
        *((float2*)(tile+i*ld+64)+group)=scale;
    }
}

// Single owner epilogue for whole down tiles. The x/y tile space is
// reused only after the last K-step. If two rows touch the same token,
// leave them in the ordinary buffer and fold them together afterwards.
struct RowSum {
    const int* tokens;
    const int* positions;
    const float* weights;
    int first,count;
    uint4 *hi,*lo;
};
static __device__ __forceinline__ unsigned place_row(RowSum job,int local){
    const int t=job.tokens[local];
    const int target=job.first+local;
    const int end=job.first+job.count;
    int n=0;
    unsigned bits=(unsigned)t*8;
#pragma unroll
    for(int a=0;a<6;a++) {
        const int where=job.positions[6*t+a];
        bits|=unsigned(where==target?a:0);
        bits|=unsigned(where<job.first)<<30;
        bits|=unsigned(where>=end)<<29;
        n+=int(where>=job.first && where<end);
    }
    return bits|(unsigned(n!=1)<<31);
}
template<int LD,int J>
static __device__ __forceinline__ void unique_rows(const float* __restrict__ temp,
    const unsigned* __restrict__ places,float* dst,RowSum job,int col,int offset,int last){
    const int warp=threadIdx.y,lane=threadIdx.x;
    const int vec=offset/4+lane;
#pragma unroll 1
    for(int j=warp;j<J;j+=8){
        if(j>last)continue;
        const int local=col+j;
        const unsigned key=places[j];
        const int slot=key&7,t=(key&0x1fffffffu)>>3;
        const bool prior=(key>>30)&1,more=(key>>29)&1;
        float4 v=*reinterpret_cast<const float4*>(temp+j*LD+lane*4);
        if(key>>31) {
            reinterpret_cast<float4*>(dst)[(size_t)local*1280+vec]=v;
            continue;
        }
        const double w=job.weights[6*t+slot];
        const size_t out=(size_t)t*1280+vec;
        double a=0.,b=0.,c=0.,d=0.;
        if(prior){
            const uint4 x=job.hi[out],y=job.lo[out];
            a=__hiloint2double(x.x,y.x);b=__hiloint2double(x.y,y.y);
            c=__hiloint2double(x.z,y.z);d=__hiloint2double(x.w,y.w);
        }
        a=__fma_rn(v.x,w,a);b=__fma_rn(v.y,w,b);
        c=__fma_rn(v.z,w,c);d=__fma_rn(v.w,w,d);
        if(more) {
            job.hi[out]=make_uint4(__double2hiint(a),__double2hiint(b),__double2hiint(c),__double2hiint(d));
            job.lo[out]=make_uint4(__double2loint(a),__double2loint(b),__double2loint(c),__double2loint(d));
        }else{
            job.hi[out]=make_uint4(__float_as_uint(__double2float_rn(a)),__float_as_uint(__double2float_rn(b)),
                             __float_as_uint(__double2float_rn(c)),__float_as_uint(__double2float_rn(d)));
        }
    }
}

// Keep both activation halves in shared memory for this K iteration. While the
// GPU fetches them, the warps expand the input weights into the standard layout.
// The accumulation and final scatter still use the original ggml tile functions.
template<ggml_type T,int J,int Fast>
static __device__ __forceinline__ void full_k(const char* __restrict__ x,int ox,const int* __restrict__ y,
       int oy,int* indices,float* __restrict__ dst,int off,int bpr,int ncol,int ld,int max_i,int max_j,RowSum fold) {
    constexpr int I=ggml_cuda_mmq_get_I(T,J,false);
    constexpr int nt=ggml_cuda_mmq_get_nthreads(T,J,false);
    constexpr int qk=ggml_cuda_type_traits<T>::qk;
    constexpr auto load_tiles=ggml_cuda_mmq_get_load_tiles<T,J,false>();
    constexpr auto vec_dot=ggml_cuda_mmq_get_vec_dot<T,J,false>();
    constexpr auto write_back=ggml_cuda_mmq_get_write_back<T,J,false>();
    constexpr int span=GGML_PAD(J*MMQ_TILE_Y_K,nt);
    constexpr int step=sizeof(block_q8_1_mmq)/sizeof(int);
    static_assert(qk==256 && QK8_1_MMQ==128 && MMQ_ITER_K==256);
    int* a=indices+J;
    int* b=a+span;
    int* tile=b+span;
    float sum[J*I/nt]={0.f};
    const int tid=threadIdx.y*32+threadIdx.x;
    for(int k=0;k<bpr;++k) {
        const int* s=y+oy+(k*2)*ncol*step;
#pragma unroll
        for(int l=0;l<J*MMQ_TILE_Y_K;l+=4*nt) {
            const int p=l+4*tid;
            if(p<J*MMQ_TILE_Y_K) {
                __pipeline_memcpy_async(a+p,s+p,16);
                __pipeline_memcpy_async(b+p,s+ncol*step+p,16);
            }
        }
        __pipeline_commit();
        if constexpr (Fast==1) load_iq1_m_words<J>(x,tile,ox+k,bpr);
        else load_tiles(x,tile,ox+k,max_i,bpr);
        __pipeline_wait_prior(0);
        __syncthreads();
        if constexpr (Fast>=3) {
            dot128<T>(tile,a,sum,0);
            dot128<T>(tile,b,sum,MMQ_TILE_NE_K);
        } else {
            vec_dot(tile,a,sum,0);
            vec_dot(tile,b,sum,MMQ_TILE_NE_K);
        }
        __syncthreads();
    }
    if constexpr ((Fast==2 || Fast==4)) {
        static_assert(I==128 && J==128 && nt==256);
        constexpr int LD=132;
        unsigned* places=(unsigned*)(a+J*LD);
        const int col=oy/step;
        if(tid<J && tid<=max_j)places[tid]=place_row(fold,col+tid);
        write_back(sum,indices,(float*)a,LD,max_i,max_j);
        __syncthreads();
        unique_rows<LD,J>((const float*)a,places,dst,fold,col,off,max_j);
    } else write_back(sum,indices,dst+off,ld,max_i,max_j);
}
template<ggml_type T,int J,bool dual,int Fast>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(T,J,false),ggml_cuda_mmq_get_occupancy(T,J,false))
static __global__ void columns(
    const char* __restrict__ x,const char* const* __restrict__ xp,const int* __restrict__ y,
    const int32_t* __restrict__ ids,float* __restrict__ dst,
    int bpr,int nrow,int ncol,int ld,int stride, Plan pl,RowSum fold) {
    constexpr int I=ggml_cuda_mmq_get_I(T,J,false);
    int item=blockIdx.x, i=blockIdx.y;
    if (pl.transposed) {
        item=blockIdx.y;
        i=blockIdx.x;
    } else if (pl.block) {
        i=blockIdx.y*4+(blockIdx.x&3u);
        item=blockIdx.x>>2;
    }
    // Unused starts have value INT_MAX. Repeated offsets skip empty local experts.
    int z=0;
#pragma unroll
    for(int k=1;k<16;k++) z+=int(item>=pl.starts[k]);
    const int col=pl.first[z]+(item-pl.starts[z])*J;
    const int last=pl.first[z+1]-col-1;
    extern __shared__ int scatter[];
    const int slot=threadIdx.y*32+threadIdx.x;
    if(slot<J && slot<=last) scatter[slot]=(Fast==2 || Fast==4) ? slot : ids[col+slot];
    __syncthreads();
    const char* a=mmq_x_of(x,xp,z);
    const int off_x=i*I*bpr+z*stride;
    const int off_y=col*(sizeof(block_q8_1_mmq)/sizeof(int));
    if constexpr (dual) full_k<T,J,Fast>(a,off_x,y,off_y,scatter,dst,i*I,bpr,ncol,ld,nrow-i*I-1,last,fold);
    else mul_mat_q_process_tile<T,J,false>(a,off_x,y,off_y,scatter,dst,i*I,nullptr,
       bpr,ncol,ld,nrow-i*I-1,last,0,bpr,false);
}
// Large, imbalanced expert groups benefit most from reusing the unpacked
// weight rows. Reserve only scratch whose previous owner is finished on the
// same CUDA stream. A non-selected expert uses the original tile loader.
struct Panel {
    int* ptr[16];
    int expert[16],start[17],first[16],last[16];
};
// Pack the canonical MMQ tile representation without its shared-memory padding.
// The two halves of a K-step have separate scale and integer regions. Each is
// suitable for an independent async copy with the same bank layout as GGML.
template <ggml_type T>
__global__ void expand184(const char* w,const char* const* xp,Panel q,int stride,int steps){
    const int e=q.expert[blockIdx.z];
    w=mmq_x_of(w,xp,e);
    int* packed=q.ptr[blockIdx.z];
    constexpr auto load=ggml_cuda_mmq_get_load_tiles<T,128,false>();
    constexpr int ld=ggml_cuda_mmq_get_sram_stride(T,128,false);
    constexpr int sc=(ld-68)/2, unit=4096+sc*128;
    static_assert(sc==4||sc==8);
    __shared__ int tile[128*ld];
    const int i=blockIdx.y*128,k=blockIdx.x+e*stride, t=threadIdx.y*32+threadIdx.x;
    if constexpr(T==GGML_TYPE_IQ1_M) load_iq1_m_words<128>(w,tile,i*steps+k,steps);
    else load(w,tile,i*steps+k,127,steps);
    __syncthreads();
    packed+=(blockIdx.y*steps+blockIdx.x)*unit*2;
#pragma unroll
    for(int h=0;h<2;++h) {
#pragma unroll
        for(int a=0;a<4;++a){
            const int j=t+256*a;
            reinterpret_cast<int4*>(packed+h*unit)[j]=
                *reinterpret_cast<int4*>(tile+(j/8)*ld+h*32+(j%8)*4);
        }
        if(t<sc*32){
            reinterpret_cast<int4*>(packed+h*unit+4096)[t]=
                *reinterpret_cast<int4*>(tile+(t/(sc/4))*ld+64+h*sc+(t%(sc/4))*4);
        }
    }
}
template<int ld, int H>
static __device__ __forceinline__ void prefetch184(const int* w,const int* y,int* tile,int* a){
    const int t=threadIdx.y*32+threadIdx.x;
    constexpr int sc=(ld-68)/2;
#pragma unroll
    for(int i=0;i<4;++i) {
        const int j=t+256*i;
        __pipeline_memcpy_async(tile+(j/8)*ld+H*32+(j%8)*4,w+4*j,16);
        __pipeline_memcpy_async(a+4*j,y+4*j,16);
    }
    if(t<sc*32) __pipeline_memcpy_async(tile+(t/(sc/4))*ld+64+H*sc+(t%(sc/4))*4,w+4096+4*t,16);
    if(t<128) __pipeline_memcpy_async(a+4096+4*t,y+4096+4*t,16);
}
template<ggml_type T,bool Fold,bool Wide>
__launch_bounds__(256,1) static __global__ void dense184(Panel q,const int* y,const int* ids,float* out,int r,int m,int steps,RowSum fold){
    constexpr int ld=ggml_cuda_mmq_get_sram_stride(T,128,false);
    constexpr int sc=(ld-68)/2,unit=4096+sc*128;
    constexpr auto dot=ggml_cuda_mmq_get_vec_dot<T,128,false>();
    constexpr auto store=ggml_cuda_mmq_get_write_back<T,128,false>();
    static_assert(ggml_cuda_mmq_get_I(T,128,false)==128 && ggml_cuda_mmq_get_nthreads(T,128,false)==256);
    extern __shared__ int mem[];
    int* a=mem+128;int* b=a+4608;int* tile=b+4608;
    const int wm=blockIdx.x,item=blockIdx.y;
    int slot=0;
#pragma unroll
    for(int j=1;j<16;++j)slot+=int(item>=q.start[j]);
    const int* w=q.ptr[slot];
    const int col=q.first[slot]+(item-q.start[slot])*128;
    const int last=q.last[slot]-col-1;
    const int tid=threadIdx.y*32+threadIdx.x;
    if(tid<128 && tid<=last) mem[tid]=Fold?tid:ids[col+tid];
    w+=wm*steps*unit;
    y+=col*36;
    const int sy=m*36;
    float v[64]={};
    prefetch184<ld,0>(w,y,tile,a);
    __pipeline_commit();
#pragma unroll 1
    for(int k=0;k<steps;k+=2){
        prefetch184<ld,1>(w+(k+1)*unit,y+(k+1)*sy,tile,b);
        __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
        if constexpr(Wide) dot128<T>(tile,a,v,0);
        else dot(tile,a,v,0);
        __syncthreads();
        if(k+2<steps)prefetch184<ld,0>(w+(k+2)*unit,y+(k+2)*sy,tile,a);
        __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
        if constexpr(Wide) dot128<T>(tile,b,v,32);
        else dot(tile,b,v,32);
        __syncthreads();
    }
    __pipeline_wait_prior(0);
    if constexpr(Fold) {
        constexpr int LD=132;
        unsigned* places=(unsigned*)(a+128*LD);
        if(tid<128 && tid<=last)places[tid]=place_row(fold,col+tid);
        store(v,mem,(float*)a,LD,127,last);
        __syncthreads();
        unique_rows<LD,128>((const float*)a,places,out,fold,col,wm*128,last);
    }else store(v,mem,out+wm*128,r,127,last);
}
template<ggml_type T,int Fast>
int repack_tiles(const Product& p,const int32_t* bounds,const Scratch* scratch,int stride,
                 Plan& pl,RowSum fold,cudaStream_t st,int smem,int cnt) {
    if (!scratch || scratch->threshold<=0 || p.max_rows<scratch->threshold ||
        p.total_rows>16384 || !p.ids || (p.w_ptrs==nullptr && p.w==nullptr))return cnt;
    constexpr int ld=ggml_cuda_mmq_get_sram_stride(T,128,false);
    constexpr int mem=4*(128+2*4608+128*ld);
    constexpr bool one=((Fast==2 || Fast==4));
    if(smem<mem || p.w_cols%256 || p.w_rows%128 || p.w_cols<=0 || p.w_rows<=0) return cnt;
    const int rows=(int)p.w_rows,steps=(int)p.w_cols/256;
    const size_t words=size_t(rows)*steps*(ld-4);
    if (words>7372800) return cnt;
    // All regions belong to this sub-range only. Actually touched bytes
    // never include the padding before the next quantized activation tile.
    int* banks[5]={scratch->extra,scratch->tail,scratch->spare[0],scratch->spare[1],scratch->spare[2]};
    size_t avail[5]={scratch->extra_words,scratch->tail_words,scratch->lengths[0],scratch->lengths[1],scratch->lengths[2]};
    Panel q{};
    int map[16]={},num=0;
    for(int s=0;s<5 && num<p.n;++s) {
        if(!banks[s] || ((uintptr_t)banks[s]&15u))continue;
        for(size_t off=0;off+words<=avail[s];off+=words){
            int peak=scratch->threshold-1,best=-1;
            for(int j=0;j<p.n;++j)if(!map[j] && bounds[j+1]-bounds[j]>peak){
                best=j;peak=bounds[j+1]-bounds[j];
            }
            if(best<0)break;
            q.ptr[num]=banks[s]+off;
            q.expert[num]=best;
            q.first[num]=bounds[best];
            q.last[num]=bounds[best+1];
            q.start[num+1]=q.start[num]+(peak+127)/128;
            map[best]=1;
            ++num;
        }
    }
    if(!num)return cnt;
    const int packed=q.start[num];
    for(int i=num;i<17;++i)q.start[i]=INT_MAX;
    // Keep the original expert indices. Repeated starts remove the packed
    // experts from the ordinary launch, including the first or last expert.
    int rest=0;
    for(int i=0;i<p.n;++i){
        pl.starts[i]=rest;
        if(!map[i])rest+=(bounds[i+1]-bounds[i]+127)/128;
    }
    const auto* xp=(const char* const*)p.w_ptrs;
    expand184<T><<<dim3(steps,rows/128,num),dim3(32,8),0,st>>>((const char*)p.w,xp,q,stride,steps);
    CUDA_SET_SHARED_MEMORY_LIMIT((dense184<T,one,(Fast>=3)>),mem);
    dense184<T,one,(Fast>=3)><<<dim3(rows/128,packed),dim3(32,8),mem,st>>>(q,(const int*)p.xq,p.ids,p.dst,
                                rows,int(p.total_rows),steps*2,fold);
    if(scratch->packed) *scratch->packed+=num;
    return rest;
}

template<ggml_type T,int J,int Fast>
bool run(const Product& p,const int32_t* b,int order,int nsm,int smem,cudaStream_t stream,const EdgeRows* edge=nullptr,const Scratch* scratch=nullptr){
    constexpr auto config=ggml_cuda_mmq_get_config(T,J,false);
    if constexpr (config.type==GGML_TYPE_COUNT) {
        return false;
    } else {
        constexpr int I=config.I;
        constexpr int qk=ggml_cuda_type_traits<T>::qk;
        if(p.w_rows%I || p.w_cols%qk || config.nthreads<J || config.nthreads%32 || p.n>16) return false;
        const bool dual=order>3;
        if(dual)order-=3;
        const int mem=(int)mmq_get_nbytes_shared(config)+(dual?4*GGML_PAD(J*MMQ_TILE_Y_K,config.nthreads):0);
        if(mem>smem) return false;
        RowSum fold{};
        if constexpr (Fast!=0) if(!dual) return false;
        if constexpr ((Fast==2 || Fast==4)) {
            if(!edge || mem<4*J*134 || !edge->tokens || !edge->positions || !edge->weights ||
               !edge->hi || !edge->lo || edge->hi==edge->lo || edge->first<0 || p.w_rows!=5120) return false;
            fold={edge->tokens,edge->positions,edge->weights,edge->first,(int)p.total_rows,
                 reinterpret_cast<uint4*>(edge->hi),reinterpret_cast<uint4*>(edge->lo)};
        }
        const int nr=(int)p.w_rows/I;
        Plan pl{};
        int count=0;
        for(int k=0;k<17;k++)pl.starts[k]=INT_MAX;
        for(int k=0;k<p.n;k++) {
            if(b[k]<0 || b[k+1]<b[k] || b[k+1]>p.total_rows) return false;
            pl.first[k]=b[k];
            pl.starts[k]=count;
            count+=(b[k+1]-b[k]+J-1)/J;
        }
        pl.first[p.n]=b[p.n];
        if(count<1 || count>=65536 || b[0] || b[p.n]!=p.total_rows) return false;
        pl.transposed=int(order==2);
        pl.block=int(order==3 && !(nr%4));
        const int stride=p.w_ptrs?0:int(p.expert_bytes/ggml_type_size(T));
        if constexpr(J==128 && (T==GGML_TYPE_IQ1_M || T==GGML_TYPE_IQ2_XS || T==GGML_TYPE_IQ2_XXS ||
                                    (T>=GGML_TYPE_BS_TC0 && T<=GGML_TYPE_BS_TL3))){
            if(dual && nsm==170 && scratch && (p.expert_bytes%8)==0) {
                count=repack_tiles<T,Fast>(p,b,scratch,stride,pl,fold,stream,smem,count);
                if(!count)return true;
            }
        }
        const dim3 grid=pl.transposed?dim3(nr,count,1):pl.block?dim3(count*4,nr/4,1):dim3(count,nr,1);
        const dim3 threads(32,config.nthreads/32,1);
        if(dual) {
            CUDA_SET_SHARED_MEMORY_LIMIT((columns<T,J,true,Fast>),mem);
            columns<T,J,true,Fast><<<grid,threads,mem,stream>>>(
                (const char*)p.w,(const char* const*)p.w_ptrs,(const int*)p.xq,p.ids,p.dst,
                int(p.w_cols/qk),int(p.w_rows),int(p.total_rows),int(p.ld_dst),stride,pl,fold);
        } else {
            CUDA_SET_SHARED_MEMORY_LIMIT((columns<T,J,false,Fast>),mem);
            columns<T,J,false,Fast><<<grid,threads,mem,stream>>>(
                (const char*)p.w,(const char* const*)p.w_ptrs,(const int*)p.xq,p.ids,p.dst,
                int(p.w_cols/qk),int(p.w_rows),int(p.total_rows),int(p.ld_dst),stride,pl,fold);
        }
        return true;
    }
}
template<ggml_type T>
bool choose(const Product& p,const int32_t* b,int order,int width,int nsm,int smem,cudaStream_t st,
            int fast,const EdgeRows* edge,bool* reduced,const Scratch* scratch){
    const int64_t opt=p.opt_rows>0 && p.opt_rows<p.max_rows?p.opt_rows:p.max_rows;
    int best=0,nt=INT_MAX;
    for(int j=8;j<=128 && nt>1;j+=8){
        const auto c=ggml_cuda_mmq_get_config(T,j,false);
        if(c.type==GGML_TYPE_COUNT || mmq_get_nbytes_shared(c)>(size_t)smem)continue;
        const int n=int((opt+c.J-1)/c.J);
        if(n<nt){best=j;nt=n;}
    }
    if(best<=0)return false;
    const auto stock=ggml_cuda_mmq_get_config(T,best,false);
    const int blocks=int(((p.max_rows+best-1)/best)*p.n*(p.w_rows/stock.I));
    if constexpr(T>=GGML_TYPE_BS_TS0 && T<=GGML_TYPE_BS_TL3) {
        if ((fast&4) && order>=4 && nsm==170 && p.total_rows>=384 &&
            (width?width:best)==128 && p.w_cols%256==0 && p.w_rows%128==0) {
            if ((fast&2) && edge && reduced && p.w_rows==5120 &&
                run<T,128,4>(p,b,order,nsm,smem,st,edge,scratch)) {
                *reduced=true;
                return true;
            }
            return run<T,128,3>(p,b,order,nsm,smem,st,nullptr,scratch);
        }
    }
    if(stock.stream_k && blocks%nsm && 100*blocks/(nsm*((blocks+nsm-1)/nsm))<90)
        return false;
    if(order>=4 && (width?width:best)==128) {
        if constexpr(T==GGML_TYPE_IQ1_M) {
            // Packed source and the down offset must be at least uint2 aligned.
            if((fast&1) && p.w_cols==5120 && (p.expert_bytes%8)==0 &&
               run<T,128,1>(p,b,order,nsm,smem,st,nullptr,scratch)) return true;
        }
        if constexpr(T==GGML_TYPE_IQ2_XS || (T>=GGML_TYPE_BS_TC0 && T<=GGML_TYPE_BS_TL3)) {
            if((fast&2) && edge && reduced && p.w_rows==5120 &&
               run<T,128,2>(p,b,order,nsm,smem,st,edge,scratch)) {
                *reduced=true;
                return true;
            }
        }
    }
    switch(width?width:best) {
        case 64:return run<T,64,0>(p,b,order,nsm,smem,st);
        case 96:return run<T,96,0>(p,b,order,nsm,smem,st);
        case 112:return run<T,112,0>(p,b,order,nsm,smem,st);
        case 128:return run<T,128,0>(p,b,order,nsm,smem,st,nullptr,scratch);
        default:return false;
    }
}
}
void quantize_128(const float* x,void* y,int rows,int cols,float limit,bool gate,void* st){
    const int blocks=(rows*(cols/128)+7)/8;
    if(gate)make_wide_d4<true><<<blocks,256,0,(cudaStream_t)st>>>(x,(int*)y,rows,cols,limit);
    else make_wide_d4<false><<<blocks,256,0,(cudaStream_t)st>>>(x,(int*)y,rows,cols,limit);
}

bool expert_grid(const Product& p,const int32_t* b,int order,int width,void* stream,
                 int fast,const EdgeRows* edge,bool* reduced,const Scratch* scratch) {
    if(reduced)*reduced=false;
    if (!b || !p.ids || !p.xq || !p.dst || p.n<1 || p.n>16 || order<1 || order>6 ||
        p.max_rows<64 || p.total_rows>65536 || p.max_rows>p.total_rows || p.ld_dst!=p.w_rows ||
        !( (p.w_cols==5120 && p.w_rows>=1536 && p.w_rows<=4608 && p.w_rows%512==0) ||
           (p.w_cols>=768 && p.w_cols<=2304 && p.w_cols%256==0 && p.w_rows==5120) ))return false;
    const auto& dev=ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int nsm=dev.nsm,smem=int(dev.smpbo);
    if(nsm<=0 || smem<=0)return false;
#define GRID(T) case T:return choose<T>(p,b,order,width,nsm,smem,(cudaStream_t)stream,fast,edge,reduced,scratch)
    switch((ggml_type)p.type) {
        GRID(GGML_TYPE_IQ1_S);GRID(GGML_TYPE_IQ1_M);GRID(GGML_TYPE_IQ2_XXS);
        GRID(GGML_TYPE_IQ2_XS);GRID(GGML_TYPE_Q3_K);
        GRID(GGML_TYPE_BS_TC0);GRID(GGML_TYPE_BS_TC1);GRID(GGML_TYPE_BS_TC2);
        GRID(GGML_TYPE_BS_TC3);GRID(GGML_TYPE_BS_TC4);
        GRID(GGML_TYPE_BS_TS0);GRID(GGML_TYPE_BS_TS1);GRID(GGML_TYPE_BS_TS2);
        GRID(GGML_TYPE_BS_TS3);GRID(GGML_TYPE_BS_TS4);
        GRID(GGML_TYPE_BS_TL1);GRID(GGML_TYPE_BS_TL2);GRID(GGML_TYPE_BS_TL3);
        default:return false;
    }
#undef GRID
}
// Pre-expand only Q8_0 block scales, preserving every int8 code and the
// same K order as the non-split path. Each row has 128 contiguous codes
// and four FP32 scales in a second plane. K tiles are contiguous in one CTA.
namespace {
constexpr int dense_words=128*36, dense_stride=76, dense_shared=4*(128+2*dense_words+128*dense_stride);
__global__ void pack_q8_blocks(const block_q8_0* __restrict__ w,int* __restrict__ out,int steps){
    const int l=threadIdx.x, i=blockIdx.x*8+threadIdx.y;
    const int t=blockIdx.y;
    const int z=(i/128*steps+t)*dense_words;
    const int b=i%128;
    const block_q8_0* p=w+4*(i*steps+t);
    out[z+b*32+l]=get_int_b2(p[l/8].qs,l%8);
    if(l<4)reinterpret_cast<float*>(out+z+4096)[b*4+l]=__half2float(p[l].d);
}
template<int H>
static __device__ __forceinline__ void load_dense_pair(const int* w,const int* y,int* x,int* a){
    const int t=threadIdx.y*32+threadIdx.x;
#pragma unroll
    for(int g=0;g<4;++g){
        const int u=t+g*256;
        __pipeline_memcpy_async(x+(u/8)*dense_stride+H*32+(u%8)*4,w+4*u,16);
        __pipeline_memcpy_async(a+4*u,y+4*u,16);
    }
    if(t<128){
        __pipeline_memcpy_async(x+t*dense_stride+64+H*4,w+4096+4*t,16);
        __pipeline_memcpy_async(a+4096+4*t,y+4096+4*t,16);
    }
}
template<int Mode>
__launch_bounds__(256,1) static __global__ void dense_whole(
        const int* __restrict__ w,const int* __restrict__ y,float* __restrict__ dst,int r,int steps,int cols) {
    constexpr auto T=GGML_TYPE_Q8_0;
    constexpr int J=128;
    static_assert(ggml_cuda_mmq_get_I(T,J,false)==128 && ggml_cuda_mmq_get_nthreads(T,J,false)==256);
    static_assert(ggml_cuda_mmq_get_sram_stride(T,J,false)==dense_stride && MMQ_TILE_Y_K==36);
    constexpr auto dot=ggml_cuda_mmq_get_vec_dot<T,J,false>();
    constexpr auto store=ggml_cuda_mmq_get_write_back<T,J,false>();
    extern __shared__ int mem[];
    auto* a=mem+J;auto* b=a+dense_words;auto* tile=b+dense_words;
    const int wm=(Mode&2)?blockIdx.y:blockIdx.x;
    const int ym=(Mode&2)?blockIdx.x:blockIdx.y;
    const int tid=threadIdx.y*32+threadIdx.x;
    if(tid<J)mem[tid]=tid+ym*J;
    w+=wm*steps*dense_words;
    y+=ym*dense_words;
    const int step_y=cols*36;
    float sums[64]={};
    if constexpr(Mode&1){
        load_dense_pair<0>(w,y,tile,a);
        __pipeline_commit();
#pragma unroll 1
        for(int k=0;k<steps;k+=2) {
            load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
            __pipeline_commit();
            __pipeline_wait_prior(1);
            __syncthreads();
            dot(tile,a,sums,0);
            __syncthreads();
            if(k+2<steps)load_dense_pair<0>(w+(k+2)*dense_words,y+(k+2)*step_y,tile,a);
            __pipeline_commit();
            __pipeline_wait_prior(1);
            __syncthreads();
            dot(tile,b,sums,MMQ_TILE_NE_K);
            __syncthreads();
        }
        __pipeline_wait_prior(0);
    }else{
#pragma unroll 1
        for(int k=0;k<steps;k+=2) {
            load_dense_pair<0>(w+k*dense_words,y+k*step_y,tile,a);
            load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
            __pipeline_commit();
            __pipeline_wait_prior(0);
            __syncthreads();
            dot(tile,a,sums,0);dot(tile,b,sums,MMQ_TILE_NE_K);
            __syncthreads();
        }
    }
    store(sums,mem,dst+wm*J,r,J-1,J-1);
}
template<int Mode>
bool whole_dense(const int* w,const int* y,float* out,int r,int k,int m,cudaStream_t st) {
    if(k%256 || r%128 || m%128 || r<128 || k<256 || m<128 || m>4096)return false;
    const auto& dev=ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int cells=(r/128)*(m/128);
    if(int(dev.smpbo)<dense_shared || dev.nsm<=0 || (cells%dev.nsm &&
        100*cells/(dev.nsm*((cells+dev.nsm-1)/dev.nsm))<90))return false;
    CUDA_SET_SHARED_MEMORY_LIMIT((dense_whole<Mode>),dense_shared);
    const dim3 grid=Mode&2?dim3(m/128,r/128):dim3(r/128,m/128);
    dense_whole<Mode><<<grid,dim3(32,8),dense_shared,st>>>(w,y,out,r,k/128,m);
    return true;
}
}
void dense_pack(const void* x,int* out,int r,int k,void* st){
    pack_q8_blocks<<<dim3(r/8,k/128),dim3(32,8),0,(cudaStream_t)st>>>((const block_q8_0*)x,out,k/128);
}
bool dense_run(const int* w,const int* x,float* dst,int r,int k,int m,int mode,void* st){
    switch(mode) {
        case 0:return whole_dense<0>(w,x,dst,r,k,m,(cudaStream_t)st);
        case 1:return whole_dense<1>(w,x,dst,r,k,m,(cudaStream_t)st);
        case 2:return whole_dense<2>(w,x,dst,r,k,m,(cudaStream_t)st);
        case 3:return whole_dense<3>(w,x,dst,r,k,m,(cudaStream_t)st);
        default:return false;
    }
}
// 8 equal groups, each mapping [S,4096] to [S,1024] with S=1024.
// Preserve the original 170-block stream-k cuts, recombining exactly once.
// S and hardware are checked by the caller. Temporary 170*128*128 FP32.
namespace {
template<int Mode>
__launch_bounds__(256,1) static __global__ void out_groups(
        const int* __restrict__ wx,const int* __restrict__ xy,float* __restrict__ dst,float* __restrict__ tmp) {
    constexpr auto T=GGML_TYPE_Q8_0;
    constexpr int J=128;
    static_assert(ggml_cuda_mmq_get_I(T,J,false)==128 && ggml_cuda_mmq_get_nthreads(T,J,false)==256);
    static_assert(ggml_cuda_mmq_get_K_vram(T,J,false)==256);
    constexpr auto dot=ggml_cuda_mmq_get_vec_dot<T,J,false>();
    constexpr auto store=ggml_cuda_mmq_get_write_back<T,J,false>();
    extern __shared__ int mem[];
    auto* a=mem+J;auto* b=a+dense_words;auto* tile=b+dense_words;
    const int tid=threadIdx.y*32+threadIdx.x;
    constexpr int step_y=8192*36;
    const int worker=blockIdx.x;
    const int first=(worker*8192)/170,last=((worker+1)*8192)/170;
    for(int unit=first;unit<last;){
        const int cell=unit>>4;
        const int group=(cell>>3)&7,wm=cell>>6,ym=cell&7;
        const int lo=(unit&15)*2;
        const int hi=min(16,last-(cell<<4))*2;
        const int* w=wx+((group*8+wm)*32+lo)*dense_words;
        const int* y=xy+(group*8+ym)*dense_words+lo*step_y;
        const int steps=hi-lo;
        if(tid<J)mem[tid]=tid+(hi<32?0:ym*J);
        float sums[64]={};
        if constexpr(Mode&1){
            load_dense_pair<0>(w,y,tile,a);
            __pipeline_commit();
#pragma unroll 1
            for(int k=0;k<steps;k+=2) {
                load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
                __pipeline_commit();
                __pipeline_wait_prior(1);
                __syncthreads();
                dot(tile,a,sums,0);
                __syncthreads();
                if(k+2<steps)load_dense_pair<0>(w+(k+2)*dense_words,y+(k+2)*step_y,tile,a);
                __pipeline_commit();
                __pipeline_wait_prior(1);
                __syncthreads();
                dot(tile,b,sums,MMQ_TILE_NE_K);
                __syncthreads();
            }
            __pipeline_wait_prior(0);
        }else{
#pragma unroll 1
            for(int k=0;k<steps;k+=2) {
                load_dense_pair<0>(w+k*dense_words,y+k*step_y,tile,a);
                load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
                __pipeline_commit();
                __pipeline_wait_prior(0);
                __syncthreads();
                dot(tile,a,sums,0);dot(tile,b,sums,MMQ_TILE_NE_K);
                __syncthreads();
            }
        }
        if(hi<32)store(sums,mem,tmp+worker*J*J,J,J-1,J-1);
        else store(sums,mem,dst+group*1024+wm*J,8192,J-1,J-1);
        __syncthreads();
        unit+=steps/2;
    }
}
__global__ void add_partial_groups(float* __restrict__ dst,const float* __restrict__ tmp) {
    const int end=((blockIdx.x+1)*8192)/170;
    if(!(end&15))return;
    const int tile=end>>4;
    const int g=(tile>>3)&7,wm=tile>>6,ym=tile&7;
    auto* d=dst+g*1024+wm*128+ym*128*8192;
    tmp+=blockIdx.x*16384;
#pragma unroll
    for(int j=0;j<8;++j){
        const int u=(j*8+blockIdx.y)*256+threadIdx.x;
        d[(u>>7)*8192+(u&127)]+=tmp[u];
    }
}
template<int Kind>
bool group_body(const int* w,const int* y,float* dst,float* temp,cudaStream_t s) {
    const auto& dev=ggml_cuda_info().devices[ggml_cuda_get_device()];
    if(int(dev.smpbo)<dense_shared || dev.nsm!=170)return false;
    CUDA_SET_SHARED_MEMORY_LIMIT((out_groups<Kind>),dense_shared);
    out_groups<Kind><<<170,dim3(32,8),dense_shared,s>>>(w,y,dst,temp);
    add_partial_groups<<<dim3(169,8),256,0,s>>>(dst,temp);
    return true;
}
}
bool project_output_groups(const int* w,const int* y,float* dst,float* tmp,void* st) {
    return group_body<1>(w,y,dst,tmp,(cudaStream_t)st);
}

namespace {
template<int Mode>
__launch_bounds__(256,1) static __global__ void shared_2304(
        const int* __restrict__ wx,const int* __restrict__ xy,float* __restrict__ dst,float* __restrict__ tmp) {
    constexpr auto T=GGML_TYPE_Q8_0;
    constexpr int J=128;
    static_assert(ggml_cuda_mmq_get_I(T,J,false)==128 && ggml_cuda_mmq_get_nthreads(T,J,false)==256);
    static_assert(ggml_cuda_mmq_get_K_vram(T,J,false)==256);
    constexpr auto dot=ggml_cuda_mmq_get_vec_dot<T,J,false>();
    constexpr auto store=ggml_cuda_mmq_get_write_back<T,J,false>();
    extern __shared__ int mem[];
    auto* a=mem+J;auto* b=a+dense_words;auto* tile=b+dense_words;
    const int tid=threadIdx.y*32+threadIdx.x;
    constexpr int step_y=1024*36;
    const int worker=blockIdx.x;
    const int first=(worker*2880)/170,last=((worker+1)*2880)/170;
    for(int unit=first;unit<last;){
        const int cell=unit/20;
        const int wm=cell/8,ym=cell&7;
        const int lo=(unit%20)*2,hi=min(20,last-cell*20)*2;
        const int* w=wx+(wm*40+lo)*dense_words;
        const int* y=xy+ym*dense_words+lo*step_y;
        const int steps=hi-lo;
        if(tid<J)mem[tid]=tid+(hi<40?0:ym*J);
        float sums[64]={};
        if constexpr(Mode&1){
            load_dense_pair<0>(w,y,tile,a);
            __pipeline_commit();
#pragma unroll 1
            for(int k=0;k<steps;k+=2) {
                load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
                __pipeline_commit();
                __pipeline_wait_prior(1);
                __syncthreads();
                dot(tile,a,sums,0);
                __syncthreads();
                if(k+2<steps)load_dense_pair<0>(w+(k+2)*dense_words,y+(k+2)*step_y,tile,a);
                __pipeline_commit();
                __pipeline_wait_prior(1);
                __syncthreads();
                dot(tile,b,sums,MMQ_TILE_NE_K);
                __syncthreads();
            }
            __pipeline_wait_prior(0);
        }else{
#pragma unroll 1
            for(int k=0;k<steps;k+=2) {
                load_dense_pair<0>(w+k*dense_words,y+k*step_y,tile,a);
                load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
                __pipeline_commit();
                __pipeline_wait_prior(0);
                __syncthreads();
                dot(tile,a,sums,0);dot(tile,b,sums,MMQ_TILE_NE_K);
                __syncthreads();
            }
        }
        if(hi<40)store(sums,mem,tmp+worker*J*J,J,J-1,J-1);
        else store(sums,mem,dst+wm*J,2304,J-1,J-1);
        __syncthreads();
        unit+=steps/2;
    }
}

// Worker spans are 16 or 17 out of 20. Each tile is covered by
// 2 or 3 workers. Sum partials newest-first, then add to the tail.
static __global__ void finish_2304(float* __restrict__ dst,const float* __restrict__ tmp) {
    const int worker=blockIdx.x+1;
    const int start=worker*2880/170, end=(worker+1)*2880/170;
    const int tile=start/20;
    if(end<(tile+1)*20 || !(start%20))return;
    const bool third=(worker-1)*2880/170>tile*20;
    auto* d=dst+(tile/8)*128+(tile&7)*128*2304;
    tmp+=(worker-1)*16384;
#pragma unroll
    for(int j=0;j<8;++j){
        const int u=(j*8+blockIdx.y)*256+threadIdx.x;
        float part=tmp[u];
        if(third)part+=tmp[u-16384];
        d[(u>>7)*2304+(u&127)]+=part;
    }
}
template<int Kind>
bool shared_body(const int* w,const int* y,float* dst,float* temp,cudaStream_t s,bool down,bool full) {
    const auto& dev=ggml_cuda_info().devices[ggml_cuda_get_device()];
    if(int(dev.smpbo)<dense_shared || dev.nsm!=170)return false;
    if(down||full){
        CUDA_SET_SHARED_MEMORY_LIMIT((dense_whole<Kind>),dense_shared);
        dense_whole<Kind><<<dim3(down?40:18,8),dim3(32,8),dense_shared,s>>>(w,y,dst,down?5120:2304,down?18:40,1024);
    }else{
        CUDA_SET_SHARED_MEMORY_LIMIT((shared_2304<Kind>),dense_shared);
        shared_2304<Kind><<<170,dim3(32,8),dense_shared,s>>>(w,y,dst,temp);
        finish_2304<<<dim3(169,8),256,0,s>>>(dst,temp);
    }
    return true;
}
}
bool shared_dense(const int* w,const int* y,float* dst,float* tmp,void* st,bool down,bool full) {
    return shared_body<1>(w,y,dst,tmp,(cudaStream_t)st,down,full);
}

namespace {
template<int Mode>
__launch_bounds__(256,1) static __global__ void att_pair(
        const int* __restrict__ wx,const int* __restrict__ xy,float* __restrict__ kv,float* __restrict__ qr,float* __restrict__ tmp) {
    constexpr auto T=GGML_TYPE_Q8_0;
    constexpr int J=128;
    static_assert(ggml_cuda_mmq_get_I(T,J,false)==128 && ggml_cuda_mmq_get_nthreads(T,J,false)==256);
    static_assert(ggml_cuda_mmq_get_K_vram(T,J,false)==256);
    constexpr auto dot=ggml_cuda_mmq_get_vec_dot<T,J,false>();
    constexpr auto store=ggml_cuda_mmq_get_write_back<T,J,false>();
    extern __shared__ int mem[];
    auto* a=mem+J;auto* b=a+dense_words;auto* tile=b+dense_words;
    const int tid=threadIdx.y*32+threadIdx.x;
    constexpr int step_y=1024*36;
    const bool big=blockIdx.x>=170;
    const int worker=big?blockIdx.x-170:blockIdx.x;
    const int R=big?1280:512,work=big?1600:640;
    if(big){wx+=512*40*36;tmp+=170*16384;}
    const int first=(worker*work)/170,last=((worker+1)*work)/170;
    for(int unit=first;unit<last;){
        const int cell=unit/20;
        const int wm=cell/8,ym=cell&7;
        const int lo=(unit%20)*2,hi=min(20,last-cell*20)*2;
        const int* w=wx+(wm*40+lo)*dense_words;
        const int* y=xy+ym*dense_words+lo*step_y;
        const int steps=hi-lo;
        if(tid<J)mem[tid]=tid+(hi<40?0:ym*J);
        float sums[64]={};
        if constexpr(Mode&1){
            load_dense_pair<0>(w,y,tile,a);
            __pipeline_commit();
#pragma unroll 1
            for(int k=0;k<steps;k+=2) {
                load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
                __pipeline_commit();
                __pipeline_wait_prior(1);
                __syncthreads();
                dot(tile,a,sums,0);
                __syncthreads();
                if(k+2<steps)load_dense_pair<0>(w+(k+2)*dense_words,y+(k+2)*step_y,tile,a);
                __pipeline_commit();
                __pipeline_wait_prior(1);
                __syncthreads();
                dot(tile,b,sums,MMQ_TILE_NE_K);
                __syncthreads();
            }
            __pipeline_wait_prior(0);
        }else{
#pragma unroll 1
            for(int k=0;k<steps;k+=2) {
                load_dense_pair<0>(w+k*dense_words,y+k*step_y,tile,a);
                load_dense_pair<1>(w+(k+1)*dense_words,y+(k+1)*step_y,tile,b);
                __pipeline_commit();
                __pipeline_wait_prior(0);
                __syncthreads();
                dot(tile,a,sums,0);dot(tile,b,sums,MMQ_TILE_NE_K);
                __syncthreads();
            }
        }
        if(hi<40)store(sums,mem,tmp+worker*J*J,J,J-1,J-1);
        else store(sums,mem,(big?qr:kv)+wm*J,R,J-1,J-1);
        __syncthreads();
        unit+=steps/2;
    }
}


static __global__ void finish_pair(float* kv,float* qr,const float* __restrict__ tmp){
    const bool big=blockIdx.x>=32;
    const int tile=blockIdx.x-(big?32:0),work=big?1600:640,R=big?1280:512;
    auto* d=(big?qr:kv)+(tile/8)*128+(tile&7)*128*R;
    if(big)tmp+=170*16384;
    // Worker ceil((start+1)*170/work)-1 is the first to finish beyond start.
    // Worker ceil(stop*170/work)-1 always publishes directly to the output.
    const int first=((tile*20+1)*170-1)/work;
    const int last=((tile*20+20)*170-1)/work;
#pragma unroll
    for(int k=0;k<4;++k){
        const int i=(k*16+blockIdx.y)*256+threadIdx.x;
        float part=0.f;
#pragma unroll
        for(int j=1;j<=6;++j)if(last-j>=first)part+=tmp[(last-j)*16384+i];
        d[(i>>7)*R+(i&127)]+=part;
    }
}
template<int Kind>
bool pair_body(const int* w,const int* y,float* kv,float* qr,float* tmp,cudaStream_t st){
    const auto& dev=ggml_cuda_info().devices[ggml_cuda_get_device()];
    if(int(dev.smpbo)<dense_shared || dev.nsm!=170)return false;
    CUDA_SET_SHARED_MEMORY_LIMIT((att_pair<Kind>),dense_shared);
    att_pair<Kind><<<340,dim3(32,8),dense_shared,st>>>(w,y,kv,qr,tmp);
    finish_pair<<<dim3(112,16),256,0,st>>>(kv,qr,tmp);
    return true;
}
}
bool project_input_pair(const int* w,const int* y,float* kv,float* qr,float* tmp,void* st){
    return pair_body<1>(w,y,kv,qr,tmp,(cudaStream_t)st);
}

bool dense_device() {
    const auto& dev=ggml_cuda_info().devices[ggml_cuda_get_device()];
    return dev.nsm==170 && int(dev.smpbo)>=dense_shared;
}
}
