// Opt-in single-token Q8_K row paths, tuned on Zen 5. Kept in iq_avx512.cpp's TU to reuse the tables.
// Preserve the ggml int32 lane reduction, the order of FP32 FMAs, and the original SwiGLU.
// Existing 512-bit capability checks are supplemented with GFNI, DQ and BMI2 at the dispatch site.
#ifdef _MSC_VER
namespace {
// Q3_K: concatenate two independent 32-value groups. A negative quant has magnitude 4 - low.
// Q8_K uses a signed maximum magnitude of 127, so negating an activation in int8 is exact.
template <bool Prefetch> __forceinline float z5_q3(const uint8_t *row, const int nb, const block_q8_K *y) {
    __m256 acc = _mm256_setzero_ps();
    const __m512i four = _mm512_set1_epi8(4);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const uint8_t *x = row + (size_t)i * 110;
        if constexpr (Prefetch)
            _mm_prefetch((const char *)x + 2048, _MM_HINT_T0);
        const __m256 d = _mm256_set1_ps(y[i].d * h2f(u16(x + 108)));
        const __m128i sl = _mm_loadl_epi64((const __m128i *)(x + 96));
        const __m128i h4 = _mm_srlv_epi32(_mm_set1_epi32(u32(x + 104)), _mm_setr_epi32(0, 2, 4, 6));
        const __m128i s0 = _mm_and_si128(_mm_unpacklo_epi64(sl, _mm_srli_epi16(sl, 4)), _mm_set1_epi8(15));
        const __m128i s1 = _mm_and_si128(_mm_slli_epi16(h4, 4), _mm_set1_epi8(48));
        const __m256i scales = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_or_si128(s0, s1), _mm_set1_epi8(32)));
        const __m512i sv = _mm512_broadcast_i64x4(scales);
        const __m512i q = _mm512_loadu_si512((const void *)(x + 32));
        const __m512i h = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x));
        __m512i sum = zero;
        auto part = [&]<int J>() {
            constexpr int j = J;
            const __m512i hm = _mm512_mask_blend_epi8(0xffffffff00000000ull, _mm512_set1_epi8((char)(1 << j)),
                                                      _mm512_set1_epi8((char)(j == 3 ? -128 : (16 << j))));
            const __mmask64 neg = _mm512_testn_epi8_mask(h, hm);
            const __m512i v = _mm512_and_si512(_mm512_srli_epi16(q, j * 2), _mm512_set1_epi8(3));
            const __m256i yp = _mm256_loadu_si256((const __m256i *)(y[i].qs + 32 * j));
            const __m256i yr = _mm256_loadu_si256((const __m256i *)(y[i].qs + 32 * j + 128));
            const __m512i yv = _mm512_inserti64x4(_mm512_castsi256_si512(yp), yr, 1);
            __m512i dp;
            const __m512i a = _mm512_mask_sub_epi8(v, neg, four, v);
            const __m512i b = _mm512_mask_sub_epi8(yv, neg, zero, yv);
            dp = _mm512_maddubs_epi16(a, b);
            constexpr long long unit = 0x0001000100010001ll;
            const __m512i sel =
                _mm512_setr_epi64(unit * (2 * j), unit * (2 * j), unit * (2 * j + 1), unit * (2 * j + 1),
                                  unit * (2 * j + 8), unit * (2 * j + 8), unit * (2 * j + 9), unit * (2 * j + 9));
            const __m512i sc = _mm512_permutexvar_epi16(sel, sv);
            sum = _mm512_dpwssd_epi32(sum, dp, sc);
        };
        part.template operator()<0>();
        part.template operator()<1>();
        part.template operator()<2>();
        part.template operator()<3>();
        const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    return hsum8(acc);
}

// IQ1_M: deposit four local scales with one BMI2 operation. The shift term stays in a separate FP32 sum.
template <bool Prefetch> __forceinline float z5_iq1_m(const uint8_t *row, int nb, const block_q8_K *y) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i id = _mm512_set_epi64(0x303030303030303ll, 0x303030303030303ll, 0x202020202020202ll,
                                        0x202020202020202ll, 0x101010101010101ll, 0x101010101010101ll, 0, 0);
    __m256 c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t *blk = row + (size_t)i * 56;
        if constexpr (Prefetch)
            _mm_prefetch((const char *)blk + 2048, _MM_HINT_T0);
        const uint16_t d16 = (uint16_t)_pext_u64(u64(blk + 48), 0xf000f000f000f000ull);
        const __m256 d = _mm256_set1_ps(h2f(d16) * y[i].d);
        __m512i a = zero, b = zero;
        auto work = [&]<int J>() {
            constexpr int j = J;
            const uint8_t *qs = blk + 8 * j;
            const uint32_t qh = u32(blk + 32 + 4 * j);
            __m512i g;
            const uint64_t i0 =
                _pdep_u64(u32(qs), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh & 0x7777u, 0x0f000f000f000f00ULL);
            const uint64_t i1 =
                _pdep_u64(u32(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64((qh >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
            g = _mm512_set_epi64((long long)iq1s_grid[i1 >> 48], (long long)iq1s_grid[(i1 >> 32) & 0xffff],
                                 (long long)iq1s_grid[(i1 >> 16) & 0xffff], (long long)iq1s_grid[i1 & 0xffff],
                                 (long long)iq1s_grid[i0 >> 48], (long long)iq1s_grid[(i0 >> 32) & 0xffff],
                                 (long long)iq1s_grid[(i0 >> 16) & 0xffff], (long long)iq1s_grid[i0 & 0xffff]);
            const __mmask64 gm = _mm512_movepi8_mask(g);
            const __mmask64 nz = _mm512_test_epi8_mask(g, g);
            const __mmask64 ds = _cvtu64_mask64(_pdep_u64(_pext_u32(qh, 0x88888888u), 0x0101010101010101ull) * 255);
            const __m512i yv = _mm512_loadu_si512((const void *)(y[i].qs + 64 * j));
            const uint32_t packed = _pdep_u32(u16(blk + 48 + 2 * j), 0x0e0e0e0eu) | 0x01010101u;
            const __m512i ls8 = _mm512_permutexvar_epi8(id, _mm512_set1_epi32((int)packed));
            a = _mm512_dpbusd_epi32(a, _mm512_maskz_mov_epi8(nz, ls8), _mm512_mask_sub_epi8(yv, gm, zero, yv));
            b = _mm512_dpbusd_epi32(b, ls8, _mm512_mask_sub_epi8(yv, ds, zero, yv));
        };
        work.template operator()<0>();
        work.template operator()<1>();
        work.template operator()<2>();
        work.template operator()<3>();
        c1 = _mm256_fmadd_ps(
            d, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1))), c1);
        c2 = _mm256_fmadd_ps(
            d, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1))), c2);
    }
    return hsum8(c1) + IQ1M_DELTA * hsum8(c2);
}

// IQ2: GFNI supplies the parity bit for all 32 sign bytes, preserving the ggml sign table.
template <int TY, bool Prefetch> __forceinline float z5_iq2(const uint8_t *row, int nb, const block_q8_K *y) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i id = _mm512_set_epi64(0x303030303030303ll, 0x303030303030303ll, 0x202020202020202ll,
                                        0x202020202020202ll, 0x101010101010101ll, 0x101010101010101ll, 0, 0);
    __m256 c = _mm256_setzero_ps();
    constexpr int bytes = TY == 16 ? 66 : 74;
    for (int i = 0; i < nb; ++i) {
        const uint8_t *blk = row + (size_t)i * bytes;
        if constexpr (Prefetch)
            _mm_prefetch((const char *)blk + 2048, _MM_HINT_T0);
        const __m256 d = _mm256_set1_ps(h2f(u16(blk)) * y[i].d);
        const __m512i u = _mm512_loadu_si512((const void *)(blk + 2));
        __m256i signs;
        if constexpr (TY == 17) {
            const __m256i s = _mm512_cvtepi16_epi8(_mm512_srli_epi16(u, 9));
            signs = _mm256_gf2p8affine_epi64_epi8(s, _mm256_set1_epi64x(0x010204081020407Fll), 0);
        } else {
            const __m512i w =
                _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15), u);
            auto extract = [](uint64_t a) {
                return _pdep_u64(_pext_u64(a, 0x0fffffff0fffffffull), 0x7f7f7f7f7f7f7f7full);
            };
            const __m256i s = _mm256_setr_epi64x(extract(_mm256_extract_epi64(_mm512_extracti64x4_epi64(w, 1), 0)),
                                                 extract(_mm256_extract_epi64(_mm512_extracti64x4_epi64(w, 1), 1)),
                                                 extract(_mm256_extract_epi64(_mm512_extracti64x4_epi64(w, 1), 2)),
                                                 extract(_mm256_extract_epi64(_mm512_extracti64x4_epi64(w, 1), 3)));
            signs = _mm256_gf2p8affine_epi64_epi8(s, _mm256_set1_epi64x(0x010204081020407Fll), 0);
        }
        __m512i a = zero;
        auto work = [&]<int J>() {
            constexpr int j = J;
            const uint8_t *q = blk + 2 + 16 * j;
            const __mmask64 m = _cvtu64_mask64(_mm256_extract_epi64(signs, j));
            __m512i g;
            if constexpr (TY == 16) {
                g = _mm512_set_epi64((long long)iq2xxs_grid[q[11]], (long long)iq2xxs_grid[q[10]],
                                     (long long)iq2xxs_grid[q[9]], (long long)iq2xxs_grid[q[8]],
                                     (long long)iq2xxs_grid[q[3]], (long long)iq2xxs_grid[q[2]],
                                     (long long)iq2xxs_grid[q[1]], (long long)iq2xxs_grid[q[0]]);
            } else {
                g = _mm512_set_epi64((long long)iq2xs_grid[u16(q + 14) & 511], (long long)iq2xs_grid[u16(q + 12) & 511],
                                     (long long)iq2xs_grid[u16(q + 10) & 511], (long long)iq2xs_grid[u16(q + 8) & 511],
                                     (long long)iq2xs_grid[u16(q + 6) & 511], (long long)iq2xs_grid[u16(q + 4) & 511],
                                     (long long)iq2xs_grid[u16(q + 2) & 511], (long long)iq2xs_grid[u16(q) & 511]);
            }
            __m512i sc;
            if constexpr (TY == 16) {
                sc = scales2((q[7] >> 4) * 2 + 1, (q[15] >> 4) * 2 + 1);
            } else {
                const uint32_t p = _pdep_u32(u16(blk + 66 + 2 * j), 0x1e1e1e1eu) | 0x01010101u;
                sc = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, id, _mm512_set1_epi32((int)p));
            }
            const __m512i yv = _mm512_loadu_si512((const void *)(y[i].qs + 64 * j));
            const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(g, ys), sc);
        };
        work.template operator()<0>();
        work.template operator()<1>();
        work.template operator()<2>();
        work.template operator()<3>();
        c = _mm256_fmadd_ps(
            d, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1))), c);
    }
    return 0.125f * hsum8(c);
}

// IQ1_S: each group of 32 uses a signed contribution from the activation sums.
// A single word multiply-add consumes both 16-value sums with replicated scales.
// Keep this term separate through the final FMA, as in the reference dot.
template <bool Prefetch> __forceinline float z5_iq1_s(const uint8_t *row, int nb, const block_q8_K *y) {
    const __m512i zero = _mm512_setzero_si512();
    __m256 accum = _mm256_setzero_ps();
    float tail = 0;
    for (int i = 0; i < nb; ++i) {
        const auto *blk = row + i * 50;
        if constexpr (Prefetch)
            _mm_prefetch((const char *)blk + 2048, _MM_HINT_T0);
        const auto &v = y[i];
        const __m128i h = _mm_loadu_si128((const __m128i *)(blk + 34));
        const __m128i l = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h, 11), _mm_set1_epi16(14)), _mm_set1_epi16(1));
        const __m128i bits = _mm_srai_epi16(h, 15);
        const __m128i ls = _mm_sub_epi16(_mm_xor_si128(l, bits), bits);
        const float d = h2f(u16(blk)) * v.d;
        __m512i a = zero;
        auto work = [&](int j) {
            const uint8_t *q = blk + 2 + 8 * j;
            const uint16_t u0 = u16(blk + 34 + 4 * j), u1 = u16(blk + 36 + 4 * j);
            const uint64_t i0 = _pdep_u64(u32(q), 0x00ff00ff00ff00ffULL) | _pdep_u64(u0, 0x0700070007000700ULL);
            const uint64_t i1 = _pdep_u64(u32(q+4), 0x00ff00ff00ff00ffULL) | _pdep_u64(u1, 0x0700070007000700ULL);
            const __m512i g = _mm512_set_epi64(
                (long long)iq1s_grid[i1 >> 48], (long long)iq1s_grid[(i1 >> 32) & 0xffff],
                (long long)iq1s_grid[(i1 >> 16) & 0xffff], (long long)iq1s_grid[i1 & 0xffff],
                (long long)iq1s_grid[i0 >> 48], (long long)iq1s_grid[(i0 >> 32) & 0xffff],
                (long long)iq1s_grid[(i0 >> 16) & 0xffff], (long long)iq1s_grid[i0 & 0xffff]);
            const __m512i y0 = _mm512_loadu_si512((const void *)(v.qs + 64 * j));
            const __m512i ys = _mm512_mask_sub_epi8(y0, _mm512_movepi8_mask(g), zero, y0);
            const auto sel = _mm512_mask_blend_epi16(0xffff0000u, _mm512_set1_epi16((short)(2*j)),
                                                     _mm512_set1_epi16((short)(2*j+1)));
            // A narrow cast here can generate a stack store followed by a wider
            // reload in MSVC. Broadcasting keeps the select source in registers.
            const __m512i s = _mm512_permutexvar_epi16(sel, _mm512_broadcast_i32x4(l));
            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(_mm512_abs_epi8(g), ys), s);
        };
        work(0); work(1); work(2); work(3);
        const __m256i merged = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(merged), accum);
        const __m256i bs = _mm256_loadu_si256((const __m256i *)v.bsums);
        const __m256i pair = _mm256_permutexvar_epi16(
            _mm256_setr_epi16(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7), _mm256_broadcastsi128_si256(ls));
        const __m256i s8 = _mm256_madd_epi16(pair, bs);
        __m128i z = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
        z = _mm_add_epi32(z, _mm_unpackhi_epi64(z, z));
        const int t = _mm_cvtsi128_si32(_mm_add_epi32(z, _mm_shuffle_epi32(z,1)));
        tail += d * t;
    }
    return hsum8(accum) + IQ1S_DELTA * tail;
}

template <int TY, bool Prefetch>
__declspec(noinline) void zen_single_pass(const uint8_t *w, size_t stride, int nb, const block_q8_K *x, float *dst,
                                          int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = w + (size_t)r * stride;
        if constexpr (TY == 11)
            dst[r] = z5_q3<Prefetch>(row, nb, x);
        else if constexpr (TY == 29)
            dst[r] = z5_iq1_m<Prefetch>(row, nb, x);
        else if constexpr (TY == 19)
            dst[r] = z5_iq1_s<Prefetch>(row, nb, x);
        else
            dst[r] = z5_iq2<TY, Prefetch>(row, nb, x);
    }
}

template <int TY, bool Prefetch>
void zen_single_impl(const uint8_t *w, size_t stride, size_t up, int n, const void *x, float *dst, int r0, int r1,
                     float limit) {
    const auto *y = static_cast<const block_q8_K *>(x);
    if (up == 0) {
        zen_single_pass<TY, Prefetch>(w, stride, n / 256, y, dst, r0, r1);
        return;
    }
    // Tile the two reads separately so neither set of decode temporaries spills into the other.
    constexpr int Tile = 64;
    alignas(64) float u[Tile];
    for (int a = r0; a < r1; a += Tile) {
        const int stop = a + Tile < r1 ? a + Tile : r1;
        zen_single_pass<TY, Prefetch>(w, stride, n / 256, y, dst, a, stop);
        zen_single_pass<TY, Prefetch>(w + up + (size_t)a * stride, stride, n / 256, y, u, 0, stop - a);
        for (int r = a; r < stop; ++r) {
            float g = dst[r], v = u[r - a];
            if (limit > 0.f) {
                g = std::fmin(g, limit);
                v = std::fmax(std::fmin(v, limit), -limit);
            }
            dst[r] = (g / (1.f + std::exp(-g))) * v;
        }
    }
}
} // namespace
bool zen_single_rows(int mode, int type, const uint8_t *w, size_t stride, size_t up, int n, const void *x, float *dst,
                     int r0, int r1, float limit) {
    if (n <= 0 || n % 256 != 0)
        return false;
    auto run = [&]<int TY>() {
        if (mode == 2)
            zen_single_impl<TY, true>(w, stride, up, n, x, dst, r0, r1, limit);
        else
            zen_single_impl<TY, false>(w, stride, up, n, x, dst, r0, r1, limit);
        return true;
    };
    switch (type) {
    case 11:
        return run.template operator()<11>();
    case 16:
        return run.template operator()<16>();
    case 17:
        return run.template operator()<17>();
    case 19:
        return run.template operator()<19>();
    case 29:
        return run.template operator()<29>();
    default:
        return false;
    }
}
#endif
