// CPU-side simultaneous TC7 projections. Used only with AVX-512 VBMI/VNNI.
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(_MSC_VER)
static __forceinline __m128i ts_four832(__m512i ax,__m512i ay,__m512i bx,__m512i by,const int16_t* bsums) {
    const __m512i a=_mm512_add_epi32(_mm512_shuffle_i32x4(ax,ay,0x44),_mm512_shuffle_i32x4(ax,ay,0xee));
    const __m512i b=_mm512_add_epi32(_mm512_shuffle_i32x4(bx,by,0x44),_mm512_shuffle_i32x4(bx,by,0xee));
    __m512i r=_mm512_add_epi32(_mm512_shuffle_i32x4(a,b,0x88),_mm512_shuffle_i32x4(a,b,0xdd));
    const __m256i corr=_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)bsums),_mm256_set1_epi16(128));
    r=_mm512_sub_epi32(r,_mm512_broadcast_i64x4(corr));
    const __m256i a0=_mm512_castsi512_si256(r),b0=_mm512_extracti32x8_epi32(r,1);
    const __m256i c=_mm256_add_epi32(_mm256_unpacklo_epi32(a0,b0),_mm256_unpackhi_epi32(a0,b0));
    const __m128i d=_mm256_castsi256_si128(c),e=_mm256_extracti128_si256(c,1);
    const __m128i lo=_mm_unpacklo_epi32(d,e),hi=_mm_unpackhi_epi32(d,e);
    return _mm_add_epi32(lo,hi);
}
static __forceinline void ts_two832(const uint8_t* x, const uint8_t* y, const block_q8_K* a, int n,int d,
                                     int mode, int pre, float* o, float* p) {
    const int stride=24+2*d;
    const int step=2+stride*2;
    const struct bs_tc_wide* map=bs_tc_wide_map[d>=0?d:4-d];
    __m128 f=_mm_setzero_ps();
    for(int j=0;j<n/256;++j,x+=step,y+=step) {
        if(pre && (n/256-j)*step>pre){
            _mm_prefetch((const char*)x+pre,_MM_HINT_T0);
            _mm_prefetch((const char*)y+pre,_MM_HINT_T0);
        }
        const __mmask32 sz=(1u<<(13+d))-1u;
        const __m512i ax=bs_ts_part479(_mm512_maskz_loadu_epi16(sz,x),map,a[j].qs);
        const __m512i ay=bs_ts_part479(_mm512_maskz_loadu_epi16(sz,x+stride),map,a[j].qs+128);
        const __m512i bx=bs_ts_part479(_mm512_maskz_loadu_epi16(sz,y),map,a[j].qs);
        const __m512i by=bs_ts_part479(_mm512_maskz_loadu_epi16(sz,y+stride),map,a[j].qs+128);
        const __m128i k=mode==1 ?
            _mm_unpacklo_epi64(bs_ts_merge479(ax,ay,a[j].bsums),bs_ts_merge479(bx,by,a[j].bsums)) :
            ts_four832(ax,ay,bx,by,a[j].bsums);
        const uint16_t val[4]={bs_ts_half[x[0]],bs_ts_half[x[1]],bs_ts_half[y[0]],bs_ts_half[y[1]]};
        const __m128 hs=_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)val));
        const __m128 s=_mm_mul_ps(_mm_set1_ps(a[j].d),hs);
        const __m128 t=_mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(k),_mm_set1_ps(1.f/38.f)),s);
        f=_mm_add_ps(f,t);
        f=_mm_add_ps(f,_mm_shuffle_ps(t,t,0xb1));
    }
    *o=_mm_cvtss_f32(f);
    *p=_mm_cvtss_f32(_mm_shuffle_ps(f,f,0xaa));
}
// Repeated IDs in different slots can share one decode of each weight.
static __forceinline void ts_reuse832(const uint8_t* x,const block_q8_K* a,const block_q8_K* b,int n,int d,
                                       float* output0,float* output1) {
    const int stride=24+2*d;
    const struct bs_tc_wide* map=bs_tc_wide_map[d>=0?d:4-d];
    __m128 f=_mm_setzero_ps();
    for(int j=0;j<n/256;++j,x+=2+stride*2) {
        if((n/256-j)*(2+stride*2)>256)_mm_prefetch((const char*)x+256,_MM_HINT_T0);
        const __mmask32 sz=(1u<<(13+d))-1u;
        const __m512i u=_mm512_maskz_loadu_epi16(sz,x),v=_mm512_maskz_loadu_epi16(sz,x+stride);
        const __m512i l0=bs_tc_lookup(u,map),l1=bs_tc_lookup(u,map+1);
        const __m512i h0=bs_tc_lookup(v,map),h1=bs_tc_lookup(v,map+1);
#define TG_PAIR832(a,b,u) _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(),(a),_mm512_loadu_si512(u)),(b),_mm512_loadu_si512((u)+64))
        const __m512i ax=TG_PAIR832(l0,l1,a[j].qs), ay=TG_PAIR832(h0,h1,a[j].qs+128);
        const __m512i bx=TG_PAIR832(l0,l1,b[j].qs), by=TG_PAIR832(h0,h1,b[j].qs+128);
#undef TG_PAIR832
        const __m128i k=_mm_unpacklo_epi64(bs_ts_merge479(ax,ay,a[j].bsums),bs_ts_merge479(bx,by,b[j].bsums));
        const uint16_t val[2]={bs_ts_half[x[0]],bs_ts_half[x[1]]};
        const __m128i pair=_mm_loadu_si32(val);
        const __m128 hs=_mm_cvtph_ps(_mm_unpacklo_epi32(pair,pair));
        const __m128 s=_mm_mul_ps(_mm_set_ps(b[j].d,b[j].d,a[j].d,a[j].d),hs);
        const __m128 t=_mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(k),_mm_set1_ps(1.f/38.f)),s);
        f=_mm_add_ps(f,t);
        f=_mm_add_ps(f,_mm_shuffle_ps(t,t,0xb1));
    }
    *output0=_mm_cvtss_f32(f);
    *output1=_mm_cvtss_f32(_mm_shuffle_ps(f,f,0xaa));
}
typedef void (*ts_rows832_t)(const void*,int,int,const void*,const void*,float*,float*,int);
#define TS_ROWS832(ID,D) \
static void ts_rows832_##ID(const void* raw,int n,int rows,const void* aa,const void* bb,float* oa,float* ob,int mode) { \
    const int step=(n/256)*(50+4*(D));const uint8_t* x=(const uint8_t*)raw;int i=0; \
    const block_q8_K* a=(const block_q8_K*)aa; \
    if(bb){ for(;i<rows;++i,x+=step) ts_reuse832(x,a,(const block_q8_K*)bb,n,D,oa+i,ob+i); return; } \
    if(mode==1) for(;i+1<rows;i+=2,x+=step*2) ts_two832(x,x+step,a,n,D,1,256,oa+i,oa+i+1); \
    if(mode==2) for(;i+1<rows;i+=2,x+=step*2) ts_two832(x,x+step,a,n,D,2,256,oa+i,oa+i+1); \
    if(mode==3) for(;i+1<rows;i+=2,x+=step*2) ts_two832(x,x+step,a,n,D,2,0,oa+i,oa+i+1); \
    for(;i<rows;++i,x+=step)oa[i]=bs_ts_dot(x,a,n,D); \
}
TS_ROWS832(0,0)
TS_ROWS832(1,1)
TS_ROWS832(2,2)
TS_ROWS832(3,3)
TS_ROWS832(4,4)
TS_ROWS832(5,-1)
TS_ROWS832(6,-2)
TS_ROWS832(7,-3)
#undef TS_ROWS832
ts_rows832_t ts_get832(int type){
    bs_tc_prepare();
    static const ts_rows832_t rows[]={ts_rows832_0,ts_rows832_1,ts_rows832_2,ts_rows832_3,ts_rows832_4,ts_rows832_5,ts_rows832_6,ts_rows832_7};
    return type>=52 && type<60 ? rows[type-52] : NULL;
}
#endif
