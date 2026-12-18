// src/models/deepseek41/engram_rows_test.cpp - Engram table rows as floats against the formats' definitions: MXFP4 (OCP
// microscaling: E2M1 codes times 2^(e - 127) per 32 values; low nibble value j, high nibble j + 16) for every scale
// exponent and code, Q5_K and Q6_K super-blocks bit-exact against ports of ggml's dequantize_row_q5_K and
// dequantize_row_q6_K, MXFP8 blocks against their definition, and IQ4_NL rows equal to the block dequantizer they
// always took. No GPU.
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/engram_hq.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

uint16_t read_u16(const uint8_t* p) { return (uint16_t) (p[0] | (uint16_t) (p[1] << 8)); }

/// ggml's get_scale_min_k4 (ggml-quants.c, 3cf03257): the 12 scale bytes hold 16 6-bit scale/min pairs, the second
/// eight of them split between the low nibble of q[j+4] and the top two bits of q[j-4] / q[j].
void ref_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

/// One ggml Q5_K super-block (176 bytes: `fp16 d`, `fp16 dmin`, `scales[12]`, `qh[32]`, `qs[128]`) as 256 floats.
/// Ported from dequantize_row_q5_K (ggml-quants.c, 3cf03257), block for block, as the reference for the rows.
void ref_dequantize_row_q5_K(const uint8_t* x, float* y) {
    const uint8_t* ql = x + 48;        // x->qs
    const uint8_t* qh = x + 16;        // x->qh
    const float d = basalt::fp16_to_fp32(read_u16(x));
    const float min = basalt::fp16_to_fp32(read_u16(x + 2));
    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        ref_scale_min_k4(is + 0, x + 4, sc, m);
        const float d1 = d * (float) sc, m1 = min * (float) m;
        ref_scale_min_k4(is + 1, x + 4, sc, m);
        const float d2 = d * (float) sc, m2 = min * (float) m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t) (u1 << 2);
        u2 = (uint8_t) (u2 << 2);
    }
}

/// One ggml Q6_K super-block (210 bytes: `ql[128]`, `qh[64]`, `int8 scales[16]`, `fp16 d`) as 256 floats.
/// Ported from dequantize_row_q6_K (ggml-quants.c, 3cf03257), as the reference for the rows.
void ref_dequantize_row_q6_K(const uint8_t* x, float* y) {
    const uint8_t* ql = x;
    const uint8_t* qh = x + 128;
    const int8_t* sc = (const int8_t*) (x + 192);
    const float d = basalt::fp16_to_fp32(read_u16(x + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l] = d * sc[is + 0] * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

}  // namespace

#include "basalt/ngram/ple_reader.hpp"

// ACQ7 rank directory. Compare against a literal walk across head boundaries,
// truncated groups, a full 64-row group and the exact table tail.
static bool indexed_layout_test() {
    using basalt::ngram::RowLayout;
    std::vector<uint64_t> counts{1, 64, 63, 65, 129, 8231, 92, 2, 1294, 31, 640, 25047};
    std::vector<uint64_t> widths;
    const unsigned h = (unsigned)counts.size();
    for (unsigned j=0; j<4; ++j)
        for (unsigned i=0;i<h;++i)
            widths.push_back(20 + (17*i + 7*j)%45);
    uint64_t cursor=0;
    std::vector<uint8_t> wire;
    std::vector<uint64_t> offsets;
    unsigned last=0;
    std::mt19937 rng(1214406);
    for (unsigned i=0; i<h; ++i) {
        const auto base=wire.size();
        wire.resize(base+16*((counts[i]+63)/64));
        for (uint64_t k=0; k<counts[i]; ++k) {
            const unsigned b=rng()&3;
            for (int j=0;j<2;++j)
                wire[base+16*(k>>6)+8*j+((k>>3)&7)] |= uint8_t(((b>>j)&1)<<(k&7));
            offsets.push_back(cursor);
            last=unsigned(widths[i+b*h]);
            cursor+=last;
        }
    }
    const auto n=offsets.size();
    RowLayout layout;
    if (!layout.indexed(counts,widths,wire,64,n) || !layout.valid(n,64) || layout.valid(n+1,64) ||
        layout.valid(n,63) || layout.span(n,64)!=cursor+64-last || layout.index_bytes()!=wire.size()/16*24) return false;
    const auto copy=layout;
    if (layout.add(3,64) || layout.indexed(counts,widths,wire,64,n)) return false;
    for (unsigned i=0;i<n;++i)
        if (copy.offset(i,64)!=offsets[i]) return false;
    if (RowLayout().indexed(counts,widths,wire,63,n+1)) return false;
    widths[0]=65;
    if (RowLayout().indexed(counts,widths,wire,64,n)) return false;
    widths[0]=20;wire[0]|=4;
    if (RowLayout().indexed(counts,widths,wire,64,n)) return false;
    wire[0]&=1;wire.pop_back();
    if (RowLayout().indexed(counts,widths,wire,64,n)) return false;
    std::printf("ACQ7 directory checked %llu rows including tail and corrupt inputs\n",(unsigned long long)n);
    return true;
}

int main() {
    if (!indexed_layout_test()) return 6;
    int bad = 0;
    const float e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    std::mt19937 rng(3);
    // MXFP4: a row of 8 blocks per scale exponent 0..254 (255 is NaN), random codes covering all 16
    for (int e = 0; e < 255; ++e) {
        std::vector<uint8_t> row(8 * 17);
        std::vector<float> want(256), got(256);
        for (int b = 0; b < 8; ++b) {
            uint8_t* blk = row.data() + b * 17;
            blk[0] = (uint8_t) e;
            for (int j = 0; j < 16; ++j) {
                const int lo = (b * 16 + j) & 15, hi = (int) (rng() & 15);
                blk[1 + j] = (uint8_t) (lo | hi << 4);
                want[(size_t) b * 32 + j] = e2m1[lo] * std::ldexp(1.f, e - 127);
                want[(size_t) b * 32 + j + 16] = e2m1[hi] * std::ldexp(1.f, e - 127);
            }
        }
        engram_row_f32(kEngramMxfp4, 256, row.data(), got.data());
        for (int i = 0; i < 256; ++i) bad += got[(size_t) i] != want[(size_t) i];
    }
    std::printf("MXFP4 rows, scale exponents 0..254, all codes: %s\n", bad ? "FAIL" : "exact");
    // Q5_K: rows of 176-byte super-blocks (one per model row, two to cover the stride) bit-exact against the reference.
    // Both fp16 scales stay finite (exponent < 31) so the compare is on values, not on NaN payloads.
    int bad3 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 256;
        std::vector<uint8_t> row((size_t) blocks * 176);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b)
            for (int w = 0; w < 2; ++w) {
                const uint16_t h = (uint16_t) (rng() & 0x7bff);
                std::memcpy(row.data() + (size_t) b * 176 + w * 2, &h, 2);
            }
        std::vector<float> want(values), got(values);
        for (int b = 0; b < blocks; ++b)
            ref_dequantize_row_q5_K(row.data() + (size_t) b * 176, want.data() + (size_t) b * 256);
        engram_row_f32(kEngramQ5K, values, row.data(), got.data());
        bad3 += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("Q5_K rows, 512 random super-blocks: %s\n", bad3 ? "FAIL" : "bit-exact with ggml");
    // Q6_K: the same against dequantize_row_q6_K; the fp16 scale stays finite
    int bad4 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 256;
        std::vector<uint8_t> row((size_t) blocks * 210);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b) {
            const uint16_t h = (uint16_t) (rng() & 0x7bff);
            std::memcpy(row.data() + (size_t) b * 210 + 208, &h, 2);
        }
        std::vector<float> want(values), got(values);
        for (int b = 0; b < blocks; ++b)
            ref_dequantize_row_q6_K(row.data() + (size_t) b * 210, want.data() + (size_t) b * 256);
        engram_row_f32(kEngramQ6K, values, row.data(), got.data());
        bad4 += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("Q6_K rows, 512 random super-blocks: %s\n", bad4 ? "FAIL" : "bit-exact with ggml");
    // MXFP8: 512 random rows against the definition (an E4M3 code times 2^(scale - 127) per 32 values). The scales keep
    // every product finite; the reserved NaN code reads as 0.
    int bad5 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 32;
        std::vector<uint8_t> row((size_t) blocks * 33), scales((size_t) blocks);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b) row[(size_t) b * 33] = scales[(size_t) b] = (uint8_t) (100 + rng() % 21);
        std::vector<float> got(values), want(values);
        engram_row_f32(kEngramMxfp8, values, row.data(), got.data());
        for (int b = 0; b < blocks; ++b)
            for (int j = 0; j < 32; ++j) {
                const uint8_t c = row[(size_t) b * 33 + 1 + j];
                const int e = c >> 3 & 15, m = c & 7;
                float v;
                if (e == 15 && m == 7) v = 0.f;
                else {
                    v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.f + m * 0.125f, e - 7);
                    if (c & 0x80) v = -v;
                }
                want[(size_t) b * 32 + j] = v * std::ldexp(1.f, scales[(size_t) b] - 127);
            }
        bad5 += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("MXFP8 rows, 512 random rows: %s\n", bad5 ? "FAIL" : "exact");
    // IQ4_NL: the row is its eight blocks through dequantize_iq4_nl
    int bad2 = 0;
    std::vector<uint8_t> row(8 * 18);
    for (auto& c : row) c = (uint8_t) rng();
    for (int b = 0; b < 8; ++b) {
        const uint16_t h = (uint16_t) (0x2000 + (rng() & 0x0fff));   // a finite fp16 scale
        std::memcpy(row.data() + b * 18, &h, 2);
    }
    std::vector<float> got(256), want(256);
    engram_row_f32(kEngramIq4Nl, 256, row.data(), got.data());
    for (int b = 0; b < 8; ++b) basalt::dequantize_iq4_nl(row.data() + b * 18, want.data() + b * 32);
    bad2 = std::memcmp(got.data(), want.data(), 256 * sizeof(float)) != 0;
    std::printf("IQ4_NL rows: %s\n", bad2 ? "FAIL" : "same as the block dequantizer");
    // Q3_K: independent, per-element decoding. A second 110-byte block starts two bytes past
    // a 32-bit boundary. Neither the scale unpack nor the high-bit mask can rely on word alignment.
    int bad_q3 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int blocks = 1 + (trial & 1);
        std::vector<uint8_t> row(110 * blocks);
        std::vector<float> want(256 * blocks), got(256 * blocks);
        for (auto& byte : row) byte = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b) {
            uint8_t* x = row.data() + 110 * b;
            x[109] &= 0xfb;  // finite binary16, including both signs and subnormals
            const float d = basalt::fp16_to_fp32(read_u16(x + 108));
            for (int i = 0; i < 256; ++i) {
                const int g = i / 16;
                const int lo = (x[96 + (g % 8)] >> (4 * (g / 8))) & 15;
                const int hi = (x[104 + (g % 4)] >> (2 * (g / 4))) & 3;
                const int u = (x[32 + 32 * (i / 128) + i % 32] >> (2 * ((i / 32) % 4))) & 3;
                const int v = u - (((x[i % 32] >> (i / 32)) & 1) ? 0 : 4);
                want[256 * b + i] = d * (float) (lo + 16 * hi - 32) * (float) v;
            }
        }
        engram_row_f32(kEngramQ3K, 256 * blocks, row.data(), got.data());
        bad_q3 += std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) != 0;
    }
    std::printf("Q3_K 512 random rows incl. 2-byte aligned stride: %s\n", bad_q3 ? "FAIL" : "bit-exact");
    bad += bad_q3;
    // Independent row-by-row source lookup. Exercise chunk compaction, repeated
    // indices, row zero, the tail row and split decode windows sharing a buffer.
    const uint32_t ids[] = {0u,7u,65538u,768022849u};
    std::vector<uint8_t> bank(16+4*180);
    std::memcpy(bank.data(),"DS41HQ5A",8);
    const uint32_t count=4, table=768022850;
    std::memcpy(bank.data()+8,&count,4);
    std::memcpy(bank.data()+12,&table,4);
    for (int i=0;i<4;++i) {
        uint8_t* rec=bank.data()+16+i*180;
        std::memcpy(rec,ids+i,4);
        for (int j=4;j<180;++j) rec[j]=(uint8_t)rng();
        rec[5]&=0xfb;
        rec[7]&=0xfb;
    }
    EngramHQ hq;
    if (!hq.load(bank,table,4)) return 1;
    int fail_hq=0;
    for (int i=0;i<6;++i) {
        auto wrong=bank;
        switch (i) {
            case 0: wrong.pop_back();break;
            case 1: wrong[0]^=1;break;
            case 2: wrong[8]=3;break;
            case 3: std::memcpy(wrong.data()+16+180,ids,4);break;
            case 4: std::memcpy(wrong.data()+16+3*180,&table,4);break;
            case 5: wrong[21]=0x7c;break;
        }
        EngramHQ invalid;
        fail_hq+=invalid.load(wrong,table,4) || invalid.active();
    }
    for (uint32_t n:{1u,24u,48u,4095u,4096u,8193u,65536u}) {
        const uint32_t base=48;
        std::vector<uint32_t> orig(n), order(n);
        for (uint32_t i=0;i<n;++i)
            orig[i]= (n==1 || i%5==0) ? ids[i%4] : ((i%7==1) ? 1023u : (uint32_t)(rng()%table));
        auto query=orig;
        const size_t read=hq.plan(query.data(),query.size(),order.data(),base);
        fail_hq+=n==1 && read!=0;
        fail_hq+=n>=4096 && read>n*72/100;
        for (uint32_t i=0;i<n;++i) {
            auto pos=std::find(ids,ids+4,orig[i]);
            if (pos==ids+4) {
                fail_hq+=order[i]<base || order[i]>=base+read || query[order[i]-base]!=orig[i];
            } else {
                fail_hq+=order[i]!=(EngramHQ::kHot+(uint32_t)(pos-ids));
            }
        }
    }
    std::printf("Mixed Q5_K/Q3_K row validation, compact reads, offsets: %s\n",fail_hq?"FAIL":"ok");
    bad+=fail_hq;
    // the row geometry the pack's meta must agree with: 256 values a row, whole blocks only, 0 otherwise
    const bool sizes = engram_row_bytes(kEngramIq4Nl, 256) == 144 && engram_row_bytes(kEngramMxfp4, 256) == 136 &&
                       engram_row_bytes(kEngramQ3K, 256) == 110 && engram_row_bytes(kEngramQ3K, 512) == 220 &&
                       engram_row_bytes(kEngramQ3K, 128) == 0 && engram_row_bytes(kEngramQ3K, 0) == 0 &&
                       engram_row_bytes(kEngramQ5K, 256) == 176 && engram_row_bytes(kEngramQ5K, 512) == 352 &&
                       engram_row_bytes(kEngramQ6K, 256) == 210 && engram_row_bytes(kEngramQ6K, 128) == 0 &&
                       engram_row_bytes(kEngramMxfp8, 256) == 264 && engram_row_bytes(kEngramMxfp8, 512) == 528 &&
                       engram_row_bytes(kEngramMxfp8, 33) == 0 && engram_row_bytes(kEngramQ5K, 128) == 0 &&
                       engram_row_bytes(kEngramIq4Nl, 33) == 0 && engram_row_bytes(kEngramQ5K, 0) == 0 &&
                       engram_row_bytes(8, 256) == 0;
    std::printf("row sizes: %s\n", sizes ? "ok" : "FAIL");
    return bad || bad2 || bad3 || bad4 || bad5 || !sizes ? 1 : 0;
}
