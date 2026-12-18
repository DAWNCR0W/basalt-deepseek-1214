#pragma once
// Rate of requests for each expert. Used only to rank host victims.
// Half-lives are in tokens. At scoring time temporal evidence is
// discounted by the elapsed time since the last selection.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace basalt::core {
class Demand {
    static constexpr uint64_t kDepth = 4096;
    struct Row {
        float r, f, s;
    };
    std::array<Row,kDepth + 1> age_{};
    float fast_w_ = 0, slow_w_ = 0, prior_w_ = 0;
public:
    struct State {
        uint64_t last = 0;
        float fast = 0, slow = 0, prior = 0;
    };
    void init(int hr, int hf, int hs, int wf, int ws, int wp) {
        fast_w_ = (float)wf;
        slow_w_ = (float)ws;
        prior_w_ = (float)wp;
        for (size_t i = 0; i <= kDepth; ++i) age_[i] = {
            (float)(100.0 * hr / (i + hr)), (float)std::exp2(-(double)i / hf), (float)std::exp2(-(double)i / hs)};
    }
    void seed(State& x,int rank) const {
        x.prior = prior_w_ * (float)std::sqrt(16.0 / (16 + rank));
    }
    void touch(State& x,uint64_t token) const {
        const auto& a = age_[std::min<uint64_t>(kDepth,token - x.last)];
        x.fast = 1 + x.fast * a.f;
        x.slow = 1 + x.slow * a.s;
        x.last = token;
    }
    float score(const State& x,uint64_t token) const {
        if (!x.last) return x.prior;
        const auto& a = age_[std::min<uint64_t>(kDepth,token - x.last)];
        return x.prior + a.r + fast_w_ * x.fast * a.f + slow_w_ * x.slow * a.s;
    }
};
}
