// src/models/deepseek41/pack.hpp - the DeepSeek-V4.1 .basalt pack as the loader sees it: geometry, the tensor
// table, the experts layout and the Engram hash constants, all from the pack's meta section.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "engram_hq.hpp"
#include "basalt/ngram/ple_reader.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0;
    int n_head = 0, head_dim = 0, rope_dim = 0, q_lora = 0, window = 0;
    int o_groups = 0, o_lora = 0;
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_shared = 0;
    // Optional narrower routed MLP. Keep the GGUF shared expert width
    // and the original upper bound for all aliased scratch allocations.
    int routed_channels = 0;
    std::vector<int> routed_by_layer;
    int routed_ff(int layer=-1) const {
        if (!routed_by_layer.empty() && layer>=0 && (size_t)layer<routed_by_layer.size())
            return routed_by_layer[(size_t)layer];
        return routed_channels ? routed_channels : n_ff_exp;
    }
    float weight_scale = 1.0f, rms_eps = 1e-20f, hc_eps = 1e-6f;
    int sinkhorn_iters = 20;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    float rope_base = 10000.f, comp_rope_base = 160000.f;
    /// The longest context the model was extended to, and the YaRN extension of the compressed layers' rotation.
    int64_t context_length = 0;
    float yarn_factor = 16.f, yarn_beta_fast = 32.f, yarn_beta_slow = 1.f;
    int yarn_orig_ctx = 65536;
    std::vector<float> clamp_exp, clamp_shexp;   ///< per layer
    std::vector<int> compress_ratio;             ///< per layer
    // Optional calibrated output gains. Never change logits or admission
    // of the current router. Apply to its six coefficients before the sum.
    std::vector<float> routed_scale;
    int stable_gate = 0;
    int gate_for_layer(int il) const {
        if (stable_gate==3) return 4;
        return stable_gate==1 || (stable_gate==2 && il>=35) ? 3 : 0;
    }
    float scale_for_layer(int il) const {
        return routed_scale.empty() ? weight_scale : routed_scale[(size_t)il];
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section; blob_bytes = max blob for v8
    /// v8: per-expert types, relative offsets inside the layer, and exact blob sizes. Empty for uniform layers.
    std::vector<int> expert_gu_type, expert_d_type;
    std::vector<uint64_t> expert_off, expert_bytes;

    bool has_per_expert() const { return !expert_bytes.empty(); }
    int gu_type_of(int e) const { return has_per_expert() ? expert_gu_type[(size_t) e] : gu_type; }
    int d_type_of(int e) const { return has_per_expert() ? expert_d_type[(size_t) e] : d_type; }
    uint64_t blob_size(int e) const { return has_per_expert() ? expert_bytes[(size_t) e] : blob_bytes; }
    uint64_t blob_offset(int e) const {
        return offset + (has_per_expert() ? expert_off[(size_t) e] : (uint64_t) e * blob_bytes);
    }
    uint64_t total_bytes(int n_expert) const {
        if (!has_per_expert()) return blob_bytes * (uint64_t) n_expert;
        uint64_t s = 0;
        for (uint64_t b : expert_bytes) s += b;
        return s;
    }
};

struct EngramInfo {
    bool present = false;
    std::string path;              ///< the part file that holds the table
    uint64_t file_offset = 0;      ///< offset of row 0 in `path`
    uint64_t rows = 0;
    int type = 20;                 ///< TCQ7 extension or ggml row type: IQ4_NL (20), Q3_K (11), Q5_K (13), Q6_K (14), MXFP4 (39) or MXFP8 (43)
    uint32_t row_bytes = 144;
    int row_values = 256;
    std::vector<int> layers;       ///< model layers with an Engram
    EngramHashParams hash;
    EngramHQ hq;
    ngram::RowLayout layout;
    uint64_t span() const { return layout.span(rows, row_bytes); }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;
    // Optional wider group at the end of a layer. The logical gate
    // remains in its original order, including the tie-breaking rule.
    struct Wide {
        int first=384, width=0;
        ExpertLayer layer{};
        std::vector<uint16_t> position;
        uint8_t* resident=nullptr;  // borrowed from DsModel's tensor storage
        bool has(int id) const {return id>=first && id<384;}
    };
    std::vector<Wide> wide;
    const Wide* priority(int il) const {
        if((unsigned)il>=wide.size() || wide[il].first==384)return nullptr;
        return &wide[il];
    }
    void remap_experts(int il,int* ids,int count) const {
        if(const auto* h=priority(il))for(int i=0;i<count;++i)
            if((unsigned)ids[i]<384u)ids[i]=h->position[ids[i]];
    }
    core::FileRange experts_range;
    std::string gguf_path;    ///< the part file that holds the `gguf` section and so every tensor of `tensors`
    EngramInfo engram;
    core::FileRange vision;   ///< the vision/mmproj section (empty when the pack carries none)
    core::FileRange dspark;   ///< the dspark/gguf section (empty when the pack carries none)

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a DeepSeek-V4.1 pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::deepseek41
