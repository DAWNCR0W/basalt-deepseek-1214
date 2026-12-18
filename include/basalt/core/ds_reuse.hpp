#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include "basalt/core/ds_likelihood.hpp"

namespace basalt::core {

// A causal cache statistic for the single-slot 40-layer Flash tier. A
// near-top-six expert can be useful again even when not actually selected.
// The scalers are the inverse median biased-score distance from rank 6 to
// rank 32, estimated from the first 10,200 positions of a development trace.
// These scores never feed model weights, router logits or expert selection.
class DsReuse {
public:
    explicit DsReuse(int mode) : mode_(mode) {
        if (mode>=7) nn_=std::make_unique<likelihood::Cache>();
    }
    void seed(int layer, int e, int rank) {
        if (nn_ && e>=0 && e<384) nn_->rank[(size_t)layer*384+e]=(uint16_t) rank;
    }
    bool learned() const {return !!nn_;}
    void update(int layer, const float* scores, const int32_t* ids) {
        if (!scores || !ids || layer < 0 || layer >= 40 || ids[5]<0 || ids[5]>=384) return;
        if (nn_) {
            if (nn_->layers[layer].update(scores,ids,slopes_[layer])) ++rows_;
            return;
        }
        const float boundary = scores[ids[5]];
        if (!std::isfinite(boundary)) return;
        const float scale = slopes_[layer] * (mode_ == 5 ? 1.8f/.95f : 1.f);
        const size_t base = (size_t)layer * 384;
        for (int i = 0; i < 384; ++i) {
            const float val = 1.f + scale * (scores[i] - boundary);
            const float x = val > 0.f ? std::min(val,1.35f) : 0.f;
            fast_[base+i] = .971531941f * fast_[base+i] + x*x;
            slow_[base+i] = .996156587f * slow_[base+i] + x*x;
            float h = .4f*fast_[base+i]+.1f*slow_[base+i];
            if (mode_ >= 5) h = h / (1.5f+h);
            score_[base+i] = h;
        }
        ++rows_;
    }

    float host(size_t index) const {
        if (nn_) return nn_->utility(index);
        return score_[index] * (mode_>=5 ? .5f : (mode_==4 ? .06f : .12f));
    }
    float device(size_t index) const {
        if (nn_) return mode_==8 ? 0.f : (mode_==9 ? 4.f : 12.f)*nn_->utility(index);
        const float gain = (mode_==1 || mode_==5) ? 0.f : (mode_==2 ? 1.f : 4.f);
        return gain * score_[index];
    }
    uint64_t rows() const { return rows_; }

private:
    std::unique_ptr<likelihood::Cache> nn_;
    int mode_;
    uint64_t rows_=0;
    std::array<float,40*384> fast_{},slow_{},score_{};
    static constexpr float slopes_[40] = {
        21.28087675f,21.50785806f,18.80090593f,11.27284167f,11.65247988f,
        11.13150443f,10.18227463f,7.04615896f,7.59119673f,8.77345805f,
        8.45127196f,6.57746495f,6.51353320f,6.39496695f,4.51810467f,
        4.44897256f,3.98772315f,5.18984795f,4.15683993f,4.28551786f,
        2.95540461f,4.09867121f,3.87890418f,4.16834617f,4.28258843f,
        4.10224107f,4.02832024f,4.74355810f,4.65126373f,4.58899633f,
        5.00558875f,4.53376358f,4.31779288f,4.37514005f,4.37157841f,
        3.23411290f,4.49512739f,3.42417468f,4.63906860f,5.02911610f
    };
};
}  // namespace basalt::core
