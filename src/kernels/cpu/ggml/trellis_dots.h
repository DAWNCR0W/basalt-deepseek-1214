// Exact integer products. Each 128-value group has its own binary16 multiplier.
#pragma once
#include "basalt/ggml/trellis.h"
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
// Four output bytes per gather. The low seven bits are the incoming
// state, followed by two decisions. Each pair is 3/3, 4/3, 4/4, 2/2 or 3/2.
static uint32_t bs_tc_table[8192+16384+32768+2048+4096];
#if defined(_MSC_VER)
static volatile long bs_tc_state;
static inline long bs_tc_try(void) { return _InterlockedCompareExchange(&bs_tc_state,1,0); }
static inline void bs_tc_ready(void) { _InterlockedExchange(&bs_tc_state,2); }
#else
static int bs_tc_state;
static inline int bs_tc_try(void) {
    int was=0;
    __atomic_compare_exchange_n(&bs_tc_state,&was,1,0,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE);
    return was;
}
static inline void bs_tc_ready(void) { __atomic_store_n(&bs_tc_state,2,__ATOMIC_RELEASE); }
#endif
static void bs_tc_prepare(void) {
    long state=bs_tc_try();
    if (state==2) return;
    if (state==1) { while (bs_tc_try()!=2) _mm_pause(); return; }
    int base=0;
    for (int i=0;i<3;++i) {
        const int p=i>0?4:3, q=i>1?4:3;
        const unsigned count=1u<<(7+p+q);
        for (unsigned k=0;k<count;++k) {
            unsigned u=bs_tc_grid[(p==4?1024:0)+(k&((1u<<(7+p))-1))];
            unsigned v=bs_tc_grid[(q==4?1024:0)+(k>>p)];
            bs_tc_table[base+k]=(u|(v<<16))^0x80808080u;
        }
        base+=(int)count;
    }
    for(int i=0;i<2;++i) {
        const unsigned p=2+i, count=1u<<(7+p+2);
        for(unsigned k=0;k<count;++k) {
            const unsigned u=bs_tc_grid[(i==0?3072:0)+(k&((1u<<(7+p))-1))];
            const unsigned v=bs_tc_grid[3072+(k>>p)];
            bs_tc_table[base+k]=(u|(v<<16))^0x80808080u;
        }
        base+=(int)count;
    }
    bs_tc_ready();
}
struct bs_tc_wide {
    uint8_t sel[64];
    int shift[16],mask[16],base[16];
};
static const struct bs_tc_wide bs_tc_wide_map[8][2]={
    {
        {
            {63, 2, 3, 63, 63, 2, 3, 63, 2, 3, 4, 63, 3, 4, 5, 63, 4, 5, 6, 63, 4, 5, 6, 63, 5, 6, 7, 63, 6, 7, 8, 63, 7, 8, 9, 63, 7, 8, 9, 63, 8, 9, 10, 63, 9, 10, 11, 63, 10, 11, 12, 63, 10, 11, 12, 63, 11, 12, 13, 63, 12, 13, 14, 63},
            {1, 7, 5, 3, 1, 7, 5, 3, 1, 7, 5, 3, 1, 7, 5, 3},
            {8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191},
            {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
        },
        {
            {13, 14, 15, 63, 13, 14, 15, 63, 14, 15, 16, 63, 15, 16, 17, 63, 16, 17, 18, 63, 16, 17, 18, 63, 17, 18, 19, 63, 18, 19, 20, 63, 19, 20, 21, 63, 19, 20, 21, 63, 20, 21, 22, 63, 21, 22, 23, 63, 22, 23, 24, 63, 22, 23, 24, 63, 23, 24, 25, 63, 24, 25, 63, 63},
            {1, 7, 5, 3, 1, 7, 5, 3, 1, 7, 5, 3, 1, 7, 5, 3},
            {8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191},
            {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
        }
    },
    {
        {
            {63, 2, 3, 63, 2, 3, 4, 63, 2, 3, 4, 63, 3, 4, 5, 63, 4, 5, 6, 63, 5, 6, 7, 63, 6, 7, 8, 63, 6, 7, 8, 63, 7, 8, 9, 63, 8, 9, 10, 63, 9, 10, 11, 63, 10, 11, 12, 63, 10, 11, 12, 63, 11, 12, 13, 63, 12, 13, 14, 63, 13, 14, 15, 63},
            {1, 0, 6, 5, 3, 2, 0, 7, 5, 4, 2, 1, 7, 6, 4, 3},
            {16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191},
            {8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0}
        },
        {
            {14, 15, 16, 63, 15, 16, 17, 63, 15, 16, 17, 63, 16, 17, 18, 63, 17, 18, 19, 63, 18, 19, 20, 63, 19, 20, 21, 63, 19, 20, 21, 63, 20, 21, 22, 63, 21, 22, 23, 63, 22, 23, 24, 63, 23, 24, 25, 63, 23, 24, 25, 63, 24, 25, 26, 63, 25, 26, 27, 63, 26, 27, 63, 63},
            {1, 0, 6, 5, 3, 2, 0, 7, 5, 4, 2, 1, 7, 6, 4, 3},
            {16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191, 16383, 8191},
            {8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0, 8192, 0}
        }
    },
    {
        {
            {63, 2, 3, 63, 2, 3, 4, 63, 2, 3, 4, 63, 3, 4, 5, 63, 4, 5, 6, 63, 5, 6, 7, 63, 6, 7, 8, 63, 7, 8, 9, 63, 8, 9, 10, 63, 9, 10, 11, 63, 9, 10, 11, 63, 10, 11, 12, 63, 11, 12, 13, 63, 12, 13, 14, 63, 13, 14, 15, 63, 14, 15, 16, 63},
            {1, 1, 7, 7, 5, 5, 3, 3, 1, 1, 7, 7, 5, 5, 3, 3},
            {32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191},
            {24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0}
        },
        {
            {15, 16, 17, 63, 16, 17, 18, 63, 16, 17, 18, 63, 17, 18, 19, 63, 18, 19, 20, 63, 19, 20, 21, 63, 20, 21, 22, 63, 21, 22, 23, 63, 22, 23, 24, 63, 23, 24, 25, 63, 23, 24, 25, 63, 24, 25, 26, 63, 25, 26, 27, 63, 26, 27, 28, 63, 27, 28, 29, 63, 28, 29, 63, 63},
            {1, 1, 7, 7, 5, 5, 3, 3, 1, 1, 7, 7, 5, 5, 3, 3},
            {32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191, 32767, 8191},
            {24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0, 24576, 0}
        }
    },
    {
        {
            {63, 2, 3, 63, 2, 3, 4, 63, 3, 4, 5, 63, 4, 5, 6, 63, 4, 5, 6, 63, 5, 6, 7, 63, 6, 7, 8, 63, 7, 8, 9, 63, 8, 9, 10, 63, 9, 10, 11, 63, 10, 11, 12, 63, 11, 12, 13, 63, 12, 13, 14, 63, 13, 14, 15, 63, 14, 15, 16, 63, 15, 16, 17, 63},
            {1, 1, 0, 0, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2},
            {32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383},
            {24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192}
        },
        {
            {16, 17, 18, 63, 17, 18, 19, 63, 18, 19, 20, 63, 19, 20, 21, 63, 19, 20, 21, 63, 20, 21, 22, 63, 21, 22, 23, 63, 22, 23, 24, 63, 23, 24, 25, 63, 24, 25, 26, 63, 25, 26, 27, 63, 26, 27, 28, 63, 27, 28, 29, 63, 28, 29, 30, 63, 29, 30, 31, 63, 30, 31, 63, 63},
            {1, 1, 0, 0, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2},
            {32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383, 32767, 16383},
            {24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192, 24576, 8192}
        }
    },
    {
        {
            {63, 2, 3, 63, 2, 3, 4, 63, 3, 4, 5, 63, 4, 5, 6, 63, 5, 6, 7, 63, 6, 7, 8, 63, 7, 8, 9, 63, 8, 9, 10, 63, 9, 10, 11, 63, 10, 11, 12, 63, 11, 12, 13, 63, 12, 13, 14, 63, 13, 14, 15, 63, 14, 15, 16, 63, 15, 16, 17, 63, 16, 17, 18, 63},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
            {32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767},
            {24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576}
        },
        {
            {17, 18, 19, 63, 18, 19, 20, 63, 19, 20, 21, 63, 20, 21, 22, 63, 21, 22, 23, 63, 22, 23, 24, 63, 23, 24, 25, 63, 24, 25, 26, 63, 25, 26, 27, 63, 26, 27, 28, 63, 27, 28, 29, 63, 28, 29, 30, 63, 29, 30, 31, 63, 30, 31, 32, 63, 31, 32, 33, 63, 32, 33, 63, 63},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
            {32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767},
            {24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576, 24576}
        }
    },
    {
        {
            {63, 2, 63, 63, 63, 2, 3, 63, 2, 3, 4, 63, 3, 4, 63, 63, 3, 4, 5, 63, 4, 5, 6, 63, 5, 6, 63, 63, 6, 7, 63, 63, 6, 7, 8, 63, 7, 8, 63, 63, 8, 9, 63, 63, 8, 9, 10, 63, 9, 10, 63, 63, 10, 11, 63, 63, 10, 11, 12, 63, 11, 12, 63, 63},
            {1, 7, 4, 2, 7, 5, 2, 0, 5, 3, 0, 6, 3, 1, 6, 4},
            {8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095},
            {0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392}
        },
        {
            {12, 13, 63, 63, 12, 13, 14, 63, 13, 14, 15, 63, 14, 15, 63, 63, 14, 15, 16, 63, 15, 16, 17, 63, 16, 17, 63, 63, 17, 18, 63, 63, 17, 18, 19, 63, 18, 19, 63, 63, 19, 20, 63, 63, 19, 20, 21, 63, 20, 21, 63, 63, 21, 22, 63, 63, 21, 22, 23, 63, 22, 23, 63, 63},
            {1, 7, 4, 2, 7, 5, 2, 0, 5, 3, 0, 6, 3, 1, 6, 4},
            {8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095, 8191, 4095},
            {0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392, 0, 59392}
        }
    },
    {
        {
            {63, 2, 63, 63, 63, 2, 3, 63, 2, 3, 63, 63, 3, 4, 63, 63, 3, 4, 5, 63, 4, 5, 63, 63, 4, 5, 6, 63, 5, 6, 63, 63, 6, 7, 63, 63, 6, 7, 8, 63, 7, 8, 63, 63, 8, 9, 63, 63, 8, 9, 10, 63, 9, 10, 63, 63, 9, 10, 11, 63, 10, 11, 63, 63},
            {1, 7, 3, 1, 5, 3, 7, 5, 1, 7, 3, 1, 5, 3, 7, 5},
            {8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047},
            {0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344}
        },
        {
            {11, 12, 63, 63, 11, 12, 13, 63, 12, 13, 63, 63, 13, 14, 63, 63, 13, 14, 15, 63, 14, 15, 63, 63, 14, 15, 16, 63, 15, 16, 63, 63, 16, 17, 63, 63, 16, 17, 18, 63, 17, 18, 63, 63, 18, 19, 63, 63, 18, 19, 20, 63, 19, 20, 63, 63, 19, 20, 21, 63, 20, 21, 63, 63},
            {1, 7, 3, 1, 5, 3, 7, 5, 1, 7, 3, 1, 5, 3, 7, 5},
            {8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047, 8191, 2047},
            {0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344, 0, 57344}
        }
    },
    {
        {
            {63, 2, 63, 63, 63, 2, 3, 63, 2, 3, 63, 63, 2, 3, 4, 63, 3, 4, 63, 63, 4, 5, 63, 63, 4, 5, 63, 63, 5, 6, 63, 63, 5, 6, 7, 63, 6, 7, 63, 63, 6, 7, 8, 63, 7, 8, 63, 63, 7, 8, 9, 63, 8, 9, 63, 63, 9, 10, 63, 63, 9, 10, 63, 63},
            {1, 6, 2, 7, 3, 0, 4, 1, 5, 2, 6, 3, 7, 4, 0, 5},
            {4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047},
            {59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344}
        },
        {
            {10, 11, 63, 63, 10, 11, 12, 63, 11, 12, 63, 63, 11, 12, 13, 63, 12, 13, 63, 63, 13, 14, 63, 63, 13, 14, 63, 63, 14, 15, 63, 63, 14, 15, 16, 63, 15, 16, 63, 63, 15, 16, 17, 63, 16, 17, 63, 63, 16, 17, 18, 63, 17, 18, 63, 63, 18, 19, 63, 63, 18, 19, 63, 63},
            {1, 6, 2, 7, 3, 0, 4, 1, 5, 2, 6, 3, 7, 4, 0, 5},
            {4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047, 4095, 2047},
            {59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344, 59392, 57344}
        }
    }
};
static inline __m512i bs_tc_lookup(__m512i data,const struct bs_tc_wide* p) {
    const __m512i win=_mm512_permutexvar_epi8(_mm512_loadu_si512(p->sel),data);
    const __m512i sym=_mm512_srlv_epi32(win,_mm512_loadu_si512(p->shift));
    const __m512i idx=_mm512_add_epi32(_mm512_loadu_si512(p->base),_mm512_and_si512(sym,_mm512_loadu_si512(p->mask)));
    return _mm512_i32gather_epi32(idx,bs_tc_table,4);
}
#endif

static inline int bs_tc_dot128(const uint8_t* b, const int8_t* q, const int16_t* sums, int d) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    // Masked load also supplies a zero byte at index 63, for both ends.
    const __m512i data=_mm512_maskz_loadu_epi16((1u<<(13+d))-1u,b);
    const struct bs_tc_wide* p=bs_tc_wide_map[d>=0 ? d : 4-d];
    __m512i acc=_mm512_dpbusd_epi32(_mm512_setzero_si512(),bs_tc_lookup(data,p),_mm512_loadu_si512(q));
    acc=_mm512_dpbusd_epi32(acc,bs_tc_lookup(data,p+1),_mm512_loadu_si512(q+64));
    const __m128i s = _mm_madd_epi16(_mm_loadu_si128((const __m128i*)sums),_mm_set1_epi16(128));
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(acc,_mm512_zextsi128_si512(s)));
#else
    (void)sums;
    int dot=0;
    for (int i=0; i<64; ++i) {
        const uint16_t v = bs_tc_grid[bs_tc_index(b,i,d)];
        dot += (int8_t)(v&255)*q[2*i] + (int8_t)(v>>8)*q[2*i+1];
    }
    return dot;
#endif
}
static inline float bs_tc_dot(const void* vx, const void* vy, int n, int d) {
    const uint8_t* b=(const uint8_t*)vx;
    const block_q8_K* a=(const block_q8_K*)vy;
    float out=0.f;
    const int stride=26+2*d;
    for (int j=0;j<n/256;++j,b+=2*stride) {
        uint16_t h[2];
        memcpy(&h[0],b,2);
        memcpy(&h[1],b+stride,2);
        const int x=bs_tc_dot128(b,a[j].qs,a[j].bsums,d);
        const int y=bs_tc_dot128(b+stride,a[j].qs+128,a[j].bsums+8,d);
        const __m128 halfs=_mm_cvtph_ps(_mm_loadu_si32(h));
        const __m128 scales=_mm_mul_ps(_mm_set1_ps(a[j].d),halfs);
        const __m128 ds=_mm_mul_ps(_mm_cvtepi32_ps(_mm_setr_epi32(x,y,0,0)),_mm_set1_ps(1.f/38.f));
        const __m128 terms=_mm_mul_ps(ds,scales);
        out+=_mm_cvtss_f32(terms);
        out+=_mm_cvtss_f32(_mm_shuffle_ps(terms,terms,0x55));
    }
    return out;
}
#define DECLARE_BS_DOT(D) \
    static void bs_tc##D##_dot(int n, float* s, size_t bs, const void* vx, size_t bx, \
                               const void* vy, size_t by, int nrc) { \
        (void)bs; (void)bx; (void)by; (void)nrc; \
        assert(n % 256 == 0 && nrc == 1); \
        *s=bs_tc_dot(vx,vy,n,D); \
    }
DECLARE_BS_DOT(0)
DECLARE_BS_DOT(1)
DECLARE_BS_DOT(2)
DECLARE_BS_DOT(3)
DECLARE_BS_DOT(4)
#undef DECLARE_BS_DOT

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#if defined(_MSC_VER)
#define BS_TS_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define BS_TS_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define BS_TS_ALWAYS_INLINE inline
#endif
// Both 128-element dot products are reduced simultaneously. Order across
// different floating point terms remains identical to the short path.
static BS_TS_ALWAYS_INLINE __m512i bs_ts_part479(__m512i pack,const struct bs_tc_wide* p,const int8_t* a) {
    const __m512i q0=bs_tc_lookup(pack,p);
    const __m512i q1=bs_tc_lookup(pack,p+1);
    const __m512i r0=_mm512_dpbusd_epi32(_mm512_setzero_si512(),q0,_mm512_loadu_si512(a));
    return _mm512_dpbusd_epi32(r0,q1,_mm512_loadu_si512(a+64));
}
static BS_TS_ALWAYS_INLINE __m128i bs_ts_merge479(__m512i x,__m512i y,const int16_t* corr) {
    __m512i t=_mm512_add_epi32(_mm512_shuffle_i32x4(x,y,0x44),_mm512_shuffle_i32x4(x,y,0xee));
    t=_mm512_shuffle_i32x4(t,t,0xd8);
    __m256i s=_mm256_add_epi32(_mm512_castsi512_si256(t),_mm512_extracti32x8_epi32(t,1));
    s=_mm256_sub_epi32(s,_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)corr),_mm256_set1_epi16(128)));
    const __m128i a=_mm256_castsi256_si128(s), b=_mm256_extracti128_si256(s,1);
    const __m128i lo=_mm_add_epi32(_mm_unpacklo_epi32(a,b),_mm_unpackhi_epi32(a,b));
    return _mm_add_epi32(lo,_mm_shuffle_epi32(lo,0xee));
}
static BS_TS_ALWAYS_INLINE float bs_ts_dot(const void* vx,const void* vy,int n,int d) {
    const uint8_t* b=(const uint8_t*)vx;
    const block_q8_K* a=(const block_q8_K*)vy;
    const int stride=24+2*d;
    const struct bs_tc_wide* p=bs_tc_wide_map[d>=0?d:4-d];
    float out=0.f;
    for(int j=0;j<n/256;++j,b+=2+2*stride) {
        if (j+(d>=0?5:6)<n/256) _mm_prefetch((const char*)b+256,_MM_HINT_T0);
        const __m512i q=_mm512_maskz_loadu_epi16((1u<<(13+d))-1u,b);
        const __m512i u=_mm512_maskz_loadu_epi16((1u<<(13+d))-1u,b+stride);
        __m512i x=bs_ts_part479(q,p,a[j].qs);
        __m512i y=bs_ts_part479(u,p,a[j].qs+128);
        const __m128i both=bs_ts_merge479(x,y,a[j].bsums);
        const uint16_t h[2]={bs_ts_half[b[0]],bs_ts_half[b[1]]};
        const __m128 halfs=_mm_cvtph_ps(_mm_loadu_si32(h));
        const __m128 scales=_mm_mul_ps(_mm_set1_ps(a[j].d),halfs);
        const __m128 terms=_mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(both),_mm_set1_ps(1.f/38.f)),scales);
        out+=_mm_cvtss_f32(terms);
        out+=_mm_cvtss_f32(_mm_shuffle_ps(terms,terms,0x55));
    }
    return out;
}

#undef BS_TS_ALWAYS_INLINE
#else
static inline float bs_ts_dot(const void* vx, const void* vy, int n, int d) {
    const uint8_t* b=(const uint8_t*)vx;
    const block_q8_K* a=(const block_q8_K*)vy;
    float out=0.f;
    const int stride=24+2*d;
    for (int j=0;j<n/256;++j,b+=2+2*stride) {
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        if (j+(d>=0?5:6)<n/256) _mm_prefetch((const char*)b+256,_MM_HINT_T0);
#endif
        const uint16_t h[2]={bs_ts_half[b[0]],bs_ts_half[b[1]]};
        const int x=bs_tc_dot128(b,a[j].qs,a[j].bsums,d);
        const int y=bs_tc_dot128(b+stride,a[j].qs+128,a[j].bsums+8,d);
        const __m128 halfs=_mm_cvtph_ps(_mm_loadu_si32(h));
        const __m128 scales=_mm_mul_ps(_mm_set1_ps(a[j].d),halfs);
        const __m128 ds=_mm_mul_ps(_mm_cvtepi32_ps(_mm_setr_epi32(x,y,0,0)),_mm_set1_ps(1.f/38.f));
        const __m128 terms=_mm_mul_ps(ds,scales);
        out+=_mm_cvtss_f32(terms);
        out+=_mm_cvtss_f32(_mm_shuffle_ps(terms,terms,0x55));
    }
    return out;
}
#endif
#define DECLARE_BS_DOT(D) \
    static void bs_ts##D##_dot(int n, float* s, size_t bs, const void* vx, size_t bx, \
                               const void* vy, size_t by, int nrc) { \
        (void)bs; (void)bx; (void)by; (void)nrc; \
        assert(n % 256 == 0 && nrc == 1); \
        *s=bs_ts_dot(vx,vy,n,D); \
    }
DECLARE_BS_DOT(0)
DECLARE_BS_DOT(1)
DECLARE_BS_DOT(2)
DECLARE_BS_DOT(3)
DECLARE_BS_DOT(4)
#undef DECLARE_BS_DOT
#define DECLARE_BS_DOT(D) \
    static void bs_tl##D##_dot(int n, float* s, size_t bs, const void* vx, size_t bx, \
                               const void* vy, size_t by, int nrc) { \
        (void)bs; (void)bx; (void)by; (void)nrc; \
        assert(n % 256 == 0 && nrc == 1); \
        *s=bs_ts_dot(vx,vy,n,-D); \
    }
DECLARE_BS_DOT(1)
DECLARE_BS_DOT(2)
DECLARE_BS_DOT(3)
#undef DECLARE_BS_DOT

// Additional 32-coefficient activation path for the paired TC7 codes.
// 288 bytes per 256 coefficients, inside the 292-byte native temporary.
// The GPU uses the same scale interval. Other formats keep standard Q8_K.
// This is a private temporary, never an on-disk GGML type.
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(_MSC_VER)
struct bs_ts_act32 {
    int8_t q[256];
    int16_t sum[8];
    uint16_t scale[8];
};
static __forceinline __m128i bs_ts_quant16(__m512 x,__m512 d) {
    __m512 f=_mm512_div_ps(x,d);
    f=_mm512_min_ps(_mm512_set1_ps(127.f),_mm512_max_ps(_mm512_set1_ps(-127.f),f));
    __m512i av=_mm512_and_si512(_mm512_castps_si512(f),_mm512_set1_epi32(0x7fffffff));
    const __m512 v=_mm512_castsi512_ps(av);
    const __m512i n=_mm512_cvttps_epi32(v);
    const __mmask16 up=_mm512_cmp_ps_mask(_mm512_sub_ps(v,_mm512_cvtepi32_ps(n)),_mm512_set1_ps(.5f),_CMP_GE_OQ);
    __m512i r=_mm512_mask_add_epi32(n,up,n,_mm512_set1_epi32(1));
    r=_mm512_mask_sub_epi32(r,_mm512_movepi32_mask(_mm512_castps_si512(f)),_mm512_setzero_si512(),r);
    return _mm512_cvtepi32_epi8(r);
}
void bs_ts_activation32(const float* x,void* dst,int n){
    assert(n>=256 && n%256==0 && sizeof(struct bs_ts_act32)<=sizeof(block_q8_K));
    struct bs_ts_act32* a=(struct bs_ts_act32*)dst;
    const __m512i abs_bits=_mm512_set1_epi32(0x7fffffff);
    for(int j=0;j<n/256;++j)for(int i=0;i<8;++i){
        const float* v=x+j*256+32*i;
        const __m512 r0=_mm512_loadu_ps(v),r1=_mm512_loadu_ps(v+16);
        __m512 abs0=_mm512_castsi512_ps(_mm512_and_si512(abs_bits,_mm512_castps_si512(r0)));
        __m512 abs1=_mm512_castsi512_ps(_mm512_and_si512(abs_bits,_mm512_castps_si512(r1)));
        const float peak=_mm512_reduce_max_ps(_mm512_max_ps(abs0,abs1));
        const float d=peak>65504.f*127.f?65504.f:peak/127.f;
        const __m512 step=_mm512_set1_ps(d>0.f?d:1.f);
        __m128i p0=bs_ts_quant16(r0,step),p1=bs_ts_quant16(r1,step);
        _mm_storeu_si128((__m128i*)(a[j].q+32*i),p0);
        _mm_storeu_si128((__m128i*)(a[j].q+32*i+16),p1);
        __m128i u=_mm_add_epi16(_mm_maddubs_epi16(_mm_set1_epi8(1),p0),_mm_maddubs_epi16(_mm_set1_epi8(1),p1));
        u=_mm_madd_epi16(u,_mm_set1_epi16(1));
        u=_mm_add_epi32(u,_mm_srli_si128(u,8));
        u=_mm_add_epi32(u,_mm_srli_si128(u,4));
        a[j].sum[i]=(int16_t)_mm_cvtsi128_si32(u);
        a[j].scale[i]=(uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d),0));
    }
}
static __forceinline __m512i bs_ts_partial32(__m512i data,const struct bs_tc_wide* p,const int8_t* x) {
    __m512i a=_mm512_dpbusd_epi32(_mm512_setzero_si512(),bs_tc_lookup(data,p),_mm512_loadu_si512(x));
    __m512i b=_mm512_dpbusd_epi32(_mm512_setzero_si512(),bs_tc_lookup(data,p+1),_mm512_loadu_si512(x+64));
    return _mm512_add_epi32(_mm512_shuffle_i32x4(a,b,0x88),_mm512_shuffle_i32x4(a,b,0xdd));
}
static __forceinline __m256i bs_ts_products32(__m512i l,__m512i h,const int16_t* corr) {
    const __m512 a=_mm512_castsi512_ps(l),b=_mm512_castsi512_ps(h);
    __m512i p=_mm512_add_epi32(_mm512_castps_si512(_mm512_shuffle_ps(a,b,0x44)),
                                _mm512_castps_si512(_mm512_shuffle_ps(a,b,0xee)));
    p=_mm512_permutexvar_epi32(_mm512_setr_epi32(0,4,8,12,2,6,10,14,1,5,9,13,3,7,11,15),p);
    __m256i sums=_mm256_add_epi32(_mm512_castsi512_si256(p),_mm512_extracti32x8_epi32(p,1));
    return _mm256_sub_epi32(sums,_mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)corr)),7));
}
static __forceinline float bs_ts_dot32(const void* vx,const void* vy,int n,int d) {
    const uint8_t* b=(const uint8_t*)vx;
    const struct bs_ts_act32* a=(const struct bs_ts_act32*)vy;
    const struct bs_tc_wide* p=bs_tc_wide_map[d>=0?d:4-d];
    const int stride=24+2*d;
    __m256 acc[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
    for(int j=0;j<n/256;++j,b+=2+2*stride){
        if(j+(d>=0?5:6)<n/256)_mm_prefetch((const char*)b+256,_MM_HINT_T0);
        const __m512i lo=_mm512_maskz_loadu_epi16((1u<<(13+d))-1u,b);
        const __m512i hi=_mm512_maskz_loadu_epi16((1u<<(13+d))-1u,b+stride);
        const __m512i x=bs_ts_partial32(lo,p,a[j].q);
        const __m512i y=bs_ts_partial32(hi,p,a[j].q+128);
        const __m256i dot=bs_ts_products32(x,y,a[j].sum);
        const __m128i dual=_mm_set_epi16(bs_ts_half[b[1]],bs_ts_half[b[1]],bs_ts_half[b[1]],bs_ts_half[b[1]],
                                        bs_ts_half[b[0]],bs_ts_half[b[0]],bs_ts_half[b[0]],bs_ts_half[b[0]]);
        const __m256 g=_mm256_mul_ps(_mm256_cvtph_ps(dual),_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)a[j].scale)));
        const __m256 v=_mm256_mul_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(1.f/38.f));
        acc[j&3]=_mm256_fmadd_ps(v,g,acc[j&3]);
    }
    __m256 m=_mm256_add_ps(_mm256_add_ps(acc[0],acc[2]),_mm256_add_ps(acc[1],acc[3]));
    __m128 t=_mm_add_ps(_mm256_castps256_ps128(m),_mm256_extractf128_ps(m,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,0x55)));
}
#define BS_TS32_DECL(S,D) \
static void bs_ts32_##S(int n, float* s,size_t bs,const void* x,size_t bx,const void* y,size_t by,int nr){ \
    (void)bs;(void)bx;(void)by;(void)nr; assert(n%256==0 && nr==1); *s=bs_ts_dot32(x,y,n,D); \
}
BS_TS32_DECL(0,0)
BS_TS32_DECL(1,1)
BS_TS32_DECL(2,2)
BS_TS32_DECL(3,3)
BS_TS32_DECL(4,4)
BS_TS32_DECL(5,-1)
BS_TS32_DECL(6,-2)
BS_TS32_DECL(7,-3)
#undef BS_TS32_DECL
ggml_vec_dot_t bs_ts_function32(int type) {
    bs_tc_prepare();
    static const ggml_vec_dot_t dots[]={bs_ts32_0,bs_ts32_1,bs_ts32_2,bs_ts32_3,bs_ts32_4,bs_ts32_5,bs_ts32_6,bs_ts32_7};
    return type>=GGML_TYPE_BS_TS0 && type<=GGML_TYPE_BS_TL3?dots[type-GGML_TYPE_BS_TS0]:NULL;
}
#endif
#include "trellis_rows.h"
