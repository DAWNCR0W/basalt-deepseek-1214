// prefill_mmq_tiles_test - every MMQ kernel a launch can pick (moe_mmq.hpp), against a double-precision reference.
// For each of the 20 formats:
//   - weights of 256 rows (the plain tiles) and of 200 (rows not a multiple of 128: the "fallback" tiles);
//   - every tile width: the rows the launch sizes its tile against run from 8 to 128 in steps of 8, and MMQ takes its
//     narrowest tile of at least that many;
//   - two launch shapes: five experts (stream-k: the tiles split over every SM, and the fix-up kernel) and an expert an
//     SM (two tiles an SM: a tile a block, no fix-up);
//   - the weights addressed both ways: one buffer with the experts a stride apart, and a pointer an expert to matrices
//     that lie elsewhere, in another order.
// Each expert has its own random blocks with sane scales; the experts of a launch have no rows, one row, a few and a
// full tile.  Checked for every launch:
//   - against the reference (the weights dequantized by ggml's to_float, times the FP32 activations): MMQ rounds the
//     activations to int8 per 32 values, so relative RMS 2e-2, worst row 0.1, and no value further from the
//     reference than 0.2 of its row's RMS (a value of another row, column or expert is about 1.4 away);
//   - the two ways to address the weights give the same bits;
//   - every value of a row is written, and nothing beside the rows' w_rows values.
// A line a format: its launches, the largest and the mean relative RMS, the worst row and value, a hash of every
// output.  --list: a line a launch with its hash (two builds that print the same lines compute the same bits).
// --bench (in place of the checks): per format, one product of 16 experts with 1280 x 2560 weights (a gate/up pair's
// shape) at 256 rows an expert and at 100, addressed both ways: microseconds a launch, the best of five runs of 20.
// Exit 77 without a CUDA device.
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>
#include "../../src/prefill/expert_grid.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;

constexpr int C = 768;     // values a weight row: three of the kernel's 256-value steps
constexpr int LD = 256;    // floats from an output row to the next; a row's values are its first w_rows
constexpr int FEW = 5;     // the experts of the stream-k launch

const ggml_type kFormats[] = {
    GGML_TYPE_BS_TS0, GGML_TYPE_BS_TS1, GGML_TYPE_BS_TS2, GGML_TYPE_BS_TS3, GGML_TYPE_BS_TS4,
    GGML_TYPE_BS_TL1, GGML_TYPE_BS_TL2, GGML_TYPE_BS_TL3,
    GGML_TYPE_BS_TC0, GGML_TYPE_BS_TC1, GGML_TYPE_BS_TC2, GGML_TYPE_BS_TC3, GGML_TYPE_BS_TC4,
    GGML_TYPE_Q2_0,  GGML_TYPE_Q8_0,    GGML_TYPE_Q5_0,   GGML_TYPE_Q5_1,  GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K,  GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,  GGML_TYPE_Q6_K,    GGML_TYPE_IQ1_S,  GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4,  GGML_TYPE_NVFP4,
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

template <typename F> void parallel(int n, F f) {
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

// Random blocks with sane scales (any code bytes are a valid block in every format): the fp16 scale where the format
// keeps it, a minimum near the codes' mean times the scale (weights centred on zero, as a trained matrix's are),
// MXFP4's exponent byte and NVFP4's sub-block scales within a few binades.
void fill_matrix(uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = ggml_type_size(t), nb = (size_t) rows * (size_t) (cols / ggml_blck_size(t));
    for (size_t i = 0; i < nb * bs; i += 4) {
        const uint32_t v = (uint32_t) rng();
        std::memcpy(m + i, &v, std::min<size_t>(4, nb * bs - i));
    }
    std::uniform_real_distribution<float> u(1.0f, 4.0f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = m + b * bs;
        const float s = u(rng);
        auto put = [&](size_t at, float v) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(v);
            std::memcpy(p + at, &h, 2);
        };
        switch (t) {
            case GGML_TYPE_Q2_K: put(80, 0.0003f * s); put(82, 0.00045f * s); break;    // {scales, qs, d, dmin}
            case GGML_TYPE_Q3_K: put(108, 0.0001f * s); break;                          // {hmask, qs, scales, d}
            case GGML_TYPE_Q6_K: put(208, 0.00002f * s); break;                         // {ql, qh, int8 scales, d}
            case GGML_TYPE_Q4_K: put(0, 0.0002f * s); put(2, 0.0015f * s); break;       // {d, dmin, ...}
            case GGML_TYPE_Q5_K: put(0, 0.0001f * s); put(2, 0.00155f * s); break;
            case GGML_TYPE_Q5_1: put(0, 0.002f * s); put(2, -0.031f * s); break;        // {d, m, ...}: the minimum is added
            case GGML_TYPE_BS_TS0: case GGML_TYPE_BS_TS1: case GGML_TYPE_BS_TS2:
            case GGML_TYPE_BS_TS3: case GGML_TYPE_BS_TS4:
            case GGML_TYPE_BS_TL1: case GGML_TYPE_BS_TL2: case GGML_TYPE_BS_TL3:
                // Any index maps to a finite scale. Include the entire range.
                break;
            case GGML_TYPE_BS_TC0: case GGML_TYPE_BS_TC1: case GGML_TYPE_BS_TC2:
            case GGML_TYPE_BS_TC3: case GGML_TYPE_BS_TC4:
                put(0, 0.012f * s); put(bs/2, 0.007f * s); break;
            case GGML_TYPE_IQ1_M: {   // its fp16 sits in the top nibbles of the block's last four int16
                const ggml_fp16_t h = ggml_fp32_to_fp16(0.002f * s);
                for (int i = 0; i < 4; ++i) {
                    uint16_t v;
                    std::memcpy(&v, p + bs - 8 + 2 * (size_t) i, 2);
                    v = (uint16_t) ((v & 0x0FFF) | (((h >> (4 * i)) & 0xF) << 12));
                    std::memcpy(p + bs - 8 + 2 * (size_t) i, &v, 2);
                }
                break;
            }
            case GGML_TYPE_MXFP4: p[0] = (uint8_t) (118 + rng() % 6); break;            // E8M0: 2^(e - 127)
            case GGML_TYPE_NVFP4:                                                       // UE4M3: four exponents
                for (int i = 0; i < 4; ++i) p[i] = (uint8_t) (((5 + rng() % 4) << 3) | (rng() & 7));
                break;
            default: put(0, 0.002f * s); break;   // the block starts with its fp16 scale
        }
    }
}

uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// One format's experts with weights of `W` rows of `cols` values: the blocks, as floats (`floats`: for the reference),
// and on the device both ways.
struct Weights {
    ggml_type t;
    int W, n;
    size_t mb, slot;
    std::vector<float> f;   // [n][W][cols]
    Dev flat, apart, ptrs;
    Weights(ggml_type t, int W, int n, std::mt19937& rng, int cols = C, bool floats = true)
        : t(t), W(W), n(n), mb(mmq::matrix_bytes((int) t, W, cols)), slot((mb + 255) / 256 * 256 + 4096),
          f(floats ? (size_t) n * W * cols : 0), flat((size_t) n * mb), apart((size_t) n * slot), ptrs((size_t) n * sizeof(void*)) {
        std::vector<uint8_t> h((size_t) n * mb);
        fill_matrix(h.data(), t, (int64_t) n * W, cols, rng);
        const auto* tr = ggml_get_type_traits(t);
        const size_t row = ggml_row_size(t, cols);
        if (floats) parallel(n * W, [&](int r) { tr->to_float(h.data() + (size_t) r * row, f.data() + (size_t) r * cols, cols); });
        for (float v : f)
            if (!std::isfinite(v)) throw std::runtime_error(std::string("a weight of ") + ggml_type_name(t) + " is not finite");
        ck(cudaMemcpy(flat.p, h.data(), h.size(), cudaMemcpyHostToDevice), "weights");
        // apart: expert e in slot n - 1 - e, a slot longer than a matrix
        std::vector<const uint8_t*> p((size_t) n);
        ck(cudaMemset(apart.p, 0, (size_t) n * slot), "weights");
        for (int e = 0; e < n; ++e) {
            p[(size_t) e] = apart.as<uint8_t>() + (size_t) (n - 1 - e) * slot;
            ck(cudaMemcpy((void*) p[(size_t) e], h.data() + (size_t) e * mb, mb, cudaMemcpyHostToDevice), "weights");
        }
        ck(cudaMemcpy(ptrs.p, p.data(), p.size() * sizeof(void*), cudaMemcpyHostToDevice), "pointers");
    }
};

struct Stats {
    int launches = 0;
    double rms_max = 0.0, rms_sum = 0.0, row_max = 0.0, val_max = 0.0;
    uint64_t hash = 1469598103934665603ull;
    bool ok = true;
};

struct Rig {
    int sms, rows_max;
    std::vector<float> x;   // [rows_max][C]
    Dev x_dev, xq, dst, bounds, ident;
    mmq::Context ctx;
    cudaStream_t s;
    Rig(int sms, cudaStream_t s)
        : sms(sms), rows_max(std::max(2 * 128 + 2, 128 + 3 * sms)), x((size_t) rows_max * C), x_dev(x.size() * 4),
          xq(mmq::q8_bytes(rows_max, C)), dst((size_t) rows_max * LD * 4), bounds((size_t) (std::max(sms, FEW) + 1) * 4),
          ident((size_t) rows_max * 4), s(s) {
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : x) v = nd(rng);
        ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        mmq::iota(ident.as<int32_t>(), rows_max, s);
    }

    // One launch shape against `w`, both ways to address the weights.  `cnt`: the rows of each expert.
    void launch(const Weights& w, const std::vector<int32_t>& cnt, int opt, const char* shape, bool list, Stats& st) {
        const int n = (int) cnt.size(), W = w.W;
        std::vector<int32_t> b((size_t) n + 1, 0);
        int32_t most = 0;
        for (int e = 0; e < n; ++e) {
            b[(size_t) e + 1] = b[(size_t) e] + cnt[(size_t) e];
            most = std::max(most, cnt[(size_t) e]);
        }
        const int rows = b[(size_t) n];
        if (rows > rows_max) throw std::runtime_error("a launch of more rows than the rig holds");
        ck(cudaMemcpyAsync(bounds.p, b.data(), b.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
        std::vector<float> out[2];
        for (int ptr = 0; ptr < 2; ++ptr) {
            ck(cudaMemsetAsync(dst.p, 0xFF, (size_t) rows_max * LD * 4, s), "dst");   // every float a NaN nothing computes
            mmq::Product p;
            p.w = ptr ? nullptr : w.flat.p; p.type = (int) w.t; p.w_rows = W; p.w_cols = C; p.expert_bytes = w.mb;
            p.n = n; p.xq = xq.p; p.bounds = bounds.as<int32_t>(); p.ids = ident.as<int32_t>();
            p.total_rows = rows_max; p.max_rows = most; p.dst = dst.as<float>(); p.ld_dst = LD;
            p.opt_rows = opt;
            if (ptr) p.w_ptrs = w.ptrs.as<const void*>();
            ctx.run(p, s);
            out[ptr].resize((size_t) rows_max * LD);
            ck(cudaMemcpyAsync(out[ptr].data(), dst.p, out[ptr].size() * 4, cudaMemcpyDeviceToHost, s), "dst");
            ck(cudaStreamSynchronize(s), "launch");
        }
        const std::vector<float>& d = out[0];
        // the reference, and what was written
        std::vector<int32_t> expert((size_t) rows);
        for (int e = 0; e < n; ++e)
            for (int32_t r = b[(size_t) e]; r < b[(size_t) e + 1]; ++r) expert[(size_t) r] = e;
        std::vector<double> num((size_t) rows), den((size_t) rows), far((size_t) rows);
        std::vector<char> bad((size_t) rows_max, 0);
        parallel(rows_max, [&](int r) {
            const float* dr = d.data() + (size_t) r * LD;
            const int written = r < rows ? W : 0;
            uint32_t nan;
            for (int i = written; i < LD; ++i) {
                std::memcpy(&nan, dr + i, 4);
                if (nan != 0xFFFFFFFFu) bad[(size_t) r] = 1;
            }
            if (r >= rows) return;
            const float* wf = w.f.data() + (size_t) expert[(size_t) r] * W * C;
            const float* xr = x.data() + (size_t) r * C;
            double e2 = 0.0, r2 = 0.0, worst = 0.0;
            for (int i = 0; i < W; ++i) {
                const float* wr = wf + (size_t) i * C;
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                for (int c = 0; c < C; c += 4) {
                    a0 += (double) wr[c] * xr[c];
                    a1 += (double) wr[c + 1] * xr[c + 1];
                    a2 += (double) wr[c + 2] * xr[c + 2];
                    a3 += (double) wr[c + 3] * xr[c + 3];
                }
                const double ref = (a0 + a1) + (a2 + a3), err = (double) dr[i] - ref;
                if (!std::isfinite(dr[i])) bad[(size_t) r] = 1;
                e2 += err * err;
                r2 += ref * ref;
                worst = std::max(worst, std::fabs(err));
            }
            num[(size_t) r] = e2;
            den[(size_t) r] = r2;
            far[(size_t) r] = r2 > 0.0 ? worst / std::sqrt(r2 / W) : 0.0;
        });
        double e2 = 0.0, r2 = 0.0, row = 0.0, val = 0.0;
        bool wrote = true;
        for (int r = 0; r < rows_max; ++r) wrote = wrote && !bad[(size_t) r];
        for (int r = 0; r < rows; ++r) {
            e2 += num[(size_t) r];
            r2 += den[(size_t) r];
            if (den[(size_t) r] > 0.0) row = std::max(row, std::sqrt(num[(size_t) r] / den[(size_t) r]));
            val = std::max(val, far[(size_t) r]);
        }
        const double rms = r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
        const bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
        uint64_t h = 1469598103934665603ull;
        for (int r = 0; r < rows; ++r) h = fnv(h, d.data() + (size_t) r * LD, (size_t) W * 4);
        const bool ok = wrote && same && rows > 0 && rms <= 2e-2 && row <= 0.1 && val <= 0.2;
        if (list || !ok)
            std::printf("%s %d rows, tile for %d, %s (%d experts, %d rows): relative RMS %.2e, worst row %.2e, worst value %.3f%s%s "
                        "hash %016llx%s\n", ggml_type_name(w.t), W, opt, shape, n, rows, rms, row, val,
                        wrote ? "" : ", WRITES beside the rows or leaves a value", same ? "" : ", the two addressings DIFFER,",
                        (unsigned long long) h, ok ? "" : "  FAIL");
        ++st.launches;
        st.rms_max = std::max(st.rms_max, rms);
        st.rms_sum += rms;
        st.row_max = std::max(st.row_max, row);
        st.val_max = std::max(st.val_max, val);
        st.hash = fnv(st.hash, &h, 8);
        st.ok = st.ok && ok;
    }
};

bool format(Rig& rig, ggml_type t, bool list) {
    Stats st;
    std::mt19937 rng(1000 + (unsigned) t);
    for (int W : {256, 200}) {
        if (!mmq::fits((int) t, W)) {
            std::printf("%s: MMQ has no tile for %d rows on this device\n", ggml_type_name(t), W);
            return false;
        }
        const int many = std::max(rig.sms, FEW);
        const Weights w(t, W, many, rng);
        mmq::load((int) t, W);
        mmq::quantize(rig.x_dev.as<float>(), nullptr, rig.xq.p, (int) t, C, C, rig.rows_max, rig.s);
        for (int opt = 8; opt <= 128; opt += 8) {
            // stream-k: a full tile, no rows, one row, a row less than the tile, two rows
            rig.launch(w, {opt, 0, 1, opt - 1, 2}, opt, "five experts", list, st);
            // a tile a block: the tiles are two an expert (128 weight rows a tile), so an expert an SM fills two waves
            std::vector<int32_t> cnt((size_t) many);
            for (int e = 0; e < many; ++e) cnt[(size_t) e] = e == 0 ? opt : e == 1 ? 0 : 1 + e % 3;
            rig.launch(w, cnt, opt, "an expert an SM", list, st);
        }
    }
    std::printf("%s: %d launches, relative RMS at most %.2e (mean %.2e), worst row %.2e, worst value %.3f of its row's RMS, "
                "hash %016llx  %s\n", ggml_type_name(t), st.launches, st.rms_max, st.rms_sum / st.launches, st.row_max,
                st.val_max, (unsigned long long) st.hash, st.ok ? "ok" : "FAIL");
    return st.ok;
}

// --bench: one product of 16 experts at a gate/up pair's shape, timed both ways to address the weights
// Test the deployment shape both with compact expert addresses and a pointer list.
// Each row finishes an accumulation with five prior zero contributions.
static void test_tc7_panels(cudaStream_t s, ggml_type type, bool down, int per, int reps, int ff = 2304) {
    const int rows = down ? 5120 : 2 * ff, cols = down ? ff : 5120;
    constexpr int n = 5;
    std::vector<int32_t> b(n+1,0);
    for (int e=0;e<n;++e) b[e+1]=b[e]+per-13*e;
    const int t=b.back();
    std::mt19937 rng(1711);
    const bool check_stream = ff==1024 && !down && per==1408;
    Weights w(type,rows,n,rng,cols,check_stream);
    std::vector<float> x(size_t(t)*cols);
    std::normal_distribution<float> nd(0.f,1.f);
    for (float& y:x) y=nd(rng);
    const size_t len=size_t(rows)*t,bytes=4*len;
    std::vector<float> ref(len),h(len),weight(size_t(t)*6,1.f);
    std::vector<int32_t> pos(6*t);
    for(int j=0;j<t;j++)for(int k=0;k<6;k++)pos[6*j+k]=k==5?5+j:k;
    Dev dx(4*x.size()),xq(mmq::q8_bytes(t,cols)),out(bytes),bounds(4*(n+1)),ids(t*4),map(t*24),wt(t*24),hi(bytes),lo(bytes);
    // Exactly two expanded panels, leaving the other groups on the direct path.
    Dev area((down?2:4)*size_t(15)*1024*1024);
    ck(cudaMemcpy(dx.p,x.data(),4*x.size(),cudaMemcpyHostToDevice),"act");
    ck(cudaMemcpy(bounds.p,b.data(),4*b.size(),cudaMemcpyHostToDevice),"bounds");
    ck(cudaMemcpy(map.p,pos.data(),4*pos.size(),cudaMemcpyHostToDevice),"positions");
    ck(cudaMemcpy(wt.p,weight.data(),4*weight.size(),cudaMemcpyHostToDevice),"coefficients");
    mmq::load((int)type,rows);
    mmq::iota(ids.as<int32_t>(),t,s);
    mmq::quantize(dx.as<float>(),nullptr,xq.p,(int)type,cols,cols,t,s);
    int count=0;
    mmq::Scratch space{area.as<int>(),(down?2:4)*size_t(15)*1024*1024/4,nullptr,0,per-60,&count};
    const mmq::EdgeRows edge{ids.as<int32_t>(),map.as<int32_t>(),wt.as<float>(),5,hi.as<float>(),lo.as<float>()};
    mmq::Product p{};
    p.type=(int)type;p.w_rows=rows;p.w_cols=cols;p.expert_bytes=w.mb;
    p.n=n;p.xq=xq.p;p.bounds=bounds.as<int32_t>();p.ids=ids.as<int32_t>();
    p.total_rows=t;p.max_rows=per;p.ld_dst=rows;p.dst=out.as<float>();
    bool reduced=false;
    if(check_stream) {
        // For 170 SMs and FF 1024, 880 blocks need six waves. A regular
        // product goes to stream-K when grid efficiency is below 90%.
        // Check the ordinary path for the original shape too. A separate
        // 1536-row case below exercises the specialized grid on this width.
        mmq::Context ctx;
        for(int ptr=0;ptr<2;++ptr) {
            p.w=ptr?nullptr:w.flat.p;
            p.w_ptrs=ptr?w.ptrs.as<const void*>():nullptr;
            ck(cudaMemsetAsync(out.p,0xff,bytes,s),"poison ordinary");
            const bool grid=mmq::expert_grid(p,b.data(),5,128,s,0,nullptr,nullptr,nullptr);
            if(!grid)ctx.run(p,s);
            ck(cudaStreamSynchronize(s),"TC7 regular");
            ck(cudaMemcpy(h.data(),out.p,bytes,cudaMemcpyDeviceToHost),"TC7 regular results");
            for(float v:h)if(!std::isfinite(v))throw std::runtime_error("nonfinite tc7 regular");
            if(ptr) {
                if(h!=ref)throw std::runtime_error("TC7 regular addressing mismatch");
            } else {
                ref=h;
                double worst=0;
                for(int e=0;e<n;++e)for(int r:{b[e],(b[e]+b[e+1])/2,b[e+1]-1}){
                    double norm=0,diff=0,peak=0;
                    for(int i=0;i<rows;i+=13) {
                        const float* a=w.f.data()+((size_t)e*rows+i)*cols;
                        const float* v=x.data()+(size_t)r*cols;
                        double true_value=0;
                        for(int c=0;c<cols;++c)true_value+=(double)a[c]*v[c];
                        const double d=ref[(size_t)r*rows+i]-true_value;
                        norm+=true_value*true_value;diff+=d*d;peak=std::max(peak,std::abs(d));
                    }
                    if(!(norm>0) || diff>0.0025*norm || peak>.2*std::sqrt(norm/((rows+12)/13)))
                        throw std::runtime_error("TC7 regular reference mismatch");
                    worst=std::max(worst,std::sqrt(diff/norm));
                }
                std::printf("TC7 %d width 1024 regular grid %d relative RMS %.8f\n",(int)type-47,int(grid),worst);
            }
        }
        return;
    }
    auto run=[&](int mode) {
        p.w=mode&4?nullptr:w.flat.p;
        p.w_ptrs=mode&4?w.ptrs.as<const void*>():nullptr;
        reduced=false;count=0;
        if(!mmq::expert_grid(p,b.data(),5,128,s,mode&2,down?&edge:nullptr,&reduced,mode&1?&space:nullptr))
            throw std::runtime_error("unexpected tc7 grid fallback");
        if(((mode&1)!=0)!=(count!=0) || (down&&(mode&2)!=0)!=reduced)throw std::runtime_error("incorrect tc7 dispatch");
    };
    double usec[4]={};
    for(int mode=0;mode<8;mode++) {
        if(!down&&(mode&2))continue;
        ck(cudaMemsetAsync(hi.p,0,bytes,s),"clear hi");
        ck(cudaMemsetAsync(lo.p,0,bytes,s),"clear lo");
        ck(cudaMemsetAsync(out.p,0xff,bytes,s),"poison");
        run(mode);ck(cudaStreamSynchronize(s),"tc7 expert grid");
        ck(cudaMemcpy(h.data(),reduced?hi.p:out.p,bytes,cudaMemcpyDeviceToHost),"tc7 result");
        if(mode==0) {
            ref=h;
            for(float v:h)if(!std::isfinite(v))throw std::runtime_error("nonfinite direct output");
        } else {
            for(size_t j=0;j<h.size();++j)if(h[j]!=ref[j]){
                std::printf("TC7 mismatch d=%d down=%d mode=%d index=%zu got=%g expected=%g\n",(int)type-47,(int)down,mode,j,h[j],ref[j]);
                throw std::runtime_error("panel result");
            }
        }
        if(mode>=4 || reps<1)continue;
        cudaEvent_t a,z;
        ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&z),"event");
        double best=1.e12;
        for(int r=0;r<6;r++){
            ck(cudaEventRecord(a,s),"begin");
            for(int j=0;j<reps;j++)run(mode);
            ck(cudaEventRecord(z,s),"end");ck(cudaEventSynchronize(z),"end");
            float ms;ck(cudaEventElapsedTime(&ms,a,z),"time");
            best=std::min(best,1000.*ms/reps);
        }
        usec[mode]=best;
        ck(cudaEventDestroy(a),"destroy");ck(cudaEventDestroy(z),"destroy");
    }
    std::printf("TC7 %d %s %d %zu numeric match us direct %.1f panel %.1f fold %.1f both %.1f\n",
                (int)type-47,down?"d":"gu",per,len,usec[0],usec[1],usec[2],usec[3]);
    std::fflush(stdout);
}


void bench(cudaStream_t s) {
    constexpr int W = 1280, COLS = 2560, N = 16, ROWS = N * 256, RUNS = 5, REPS = 20;
    std::vector<float> x((size_t) ROWS * COLS);
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    Dev x_dev(x.size() * 4), xq(mmq::q8_bytes(ROWS, COLS)), dst((size_t) ROWS * W * 4), bounds((size_t) (N + 1) * 4), ident((size_t) ROWS * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    mmq::iota(ident.as<int32_t>(), ROWS, s);
    mmq::Context ctx;
    for (ggml_type t : kFormats) {
        const Weights w(t, W, N, rng, COLS, false);
        mmq::load((int) t, W);
        mmq::quantize(x_dev.as<float>(), nullptr, xq.p, (int) t, COLS, COLS, ROWS, s);
        std::printf("%s 1280 x 2560, 16 experts:", ggml_type_name(t));
        for (int per : {256, 100}) {
            std::vector<int32_t> b((size_t) N + 1);
            for (int e = 0; e <= N; ++e) b[(size_t) e] = e * per;
            ck(cudaMemcpyAsync(bounds.p, b.data(), b.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
            for (int ptr = 0; ptr < 2; ++ptr) {
                mmq::Product p;
                p.w = ptr ? nullptr : w.flat.p; p.type = (int) t; p.w_rows = W; p.w_cols = COLS; p.expert_bytes = w.mb;
                p.n = N; p.xq = xq.p; p.bounds = bounds.as<int32_t>(); p.ids = ident.as<int32_t>();
                p.total_rows = ROWS; p.max_rows = per; p.dst = dst.as<float>(); p.ld_dst = W;
                if (ptr) p.w_ptrs = w.ptrs.as<const void*>();
                double best = 1e30;
                for (int run = 0; run <= RUNS; ++run) {   // the first run warms up
                    ck(cudaStreamSynchronize(s), "sync");
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < REPS; ++i) ctx.run(p, s);
                    ck(cudaStreamSynchronize(s), "launches");
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / REPS;
                    if (run > 0) best = std::min(best, us);
                }
                std::printf("%s %d rows %s %.1f us", ptr || per != 256 ? "," : "", per, ptr ? "by pointers" : "in one buffer", best);
            }
        }
        std::printf("\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool list = false, do_bench = false, panel=false, narrow=false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--narrow") == 0) narrow = true;
        if (std::strcmp(argv[i], "--tc7") == 0) panel = true;
        if (std::strcmp(argv[i], "--list") == 0) list = true;
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    try {
        int dev = 0, sms = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "SM count");
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        bool ok = true;
        if (narrow) {
            for (int ff : {768, 1024, 1280, 1536, 1792, 2048})
                for (int j : {5, 6, 7, 8, 9, 10, 11, 12})
                    for (int k = 0; k < 2; k++) {
                        test_tc7_panels(s, (ggml_type)((int)GGML_TYPE_BS_TC0+j), k!=0,
                                        1408, do_bench ? 6 : 0, ff);
                        if(ff==1024 && !k)
                            test_tc7_panels(s, (ggml_type)((int)GGML_TYPE_BS_TC0+j),false,
                                            1536,do_bench ? 6 : 0,ff);
                    }
            cudaStreamDestroy(s);
            return 0;
        }
        if (panel) {
            for(int j=0;j<13;j++)for(int k=0;k<2;k++)
                test_tc7_panels(s,(ggml_type)((int)GGML_TYPE_BS_TC0+j),k!=0,1024,do_bench?6:0);
            cudaStreamDestroy(s);
            return 0;
        }
        if (do_bench) {
            bench(s);
            cudaStreamDestroy(s);
            return 0;
        }
        {
            Rig rig(sms, s);
            for (ggml_type t : kFormats) ok = format(rig, t, list) && ok;
        }
        cudaStreamDestroy(s);
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_mmq_tiles_test: %s\n", ex.what());
        return 1;
    }
}
