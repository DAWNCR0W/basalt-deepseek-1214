// src/models/deepseek41/pack.cpp - reads the DeepSeek-V4.1 pack's meta section.
#include "models/deepseek41/pack.hpp"

#include "basalt/model/pack_json.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/ggml/ggml.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string_view>

namespace basalt::models::deepseek41 {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

const Json* member(const Json& o, const char* k) { return o.get(k); }

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    p.geo = {};
    p.tensors.clear();
    p.experts.clear();
    p.wide.clear();
    p.experts_range = {};
    p.engram = {};
    p.gguf_path.clear();
    p.vision = {};
    p.dspark = {};
    if (!p.file.open(path, err, true) || !p.file.load_meta(err)) return false;
    p.gguf_path = p.file.find("gguf") != nullptr ? p.file.find("gguf")->path : path;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "deepseek41") {
        err = path + ": not a deepseek41 pack";
        return false;
    }
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    Geometry& g = p.geo;
    auto u = [&](const char* k, double d = 0) { return (int) num_or(member(*gj, k), d); };
    g.n_layers = u("block_count");
    g.n_embd = u("embedding_length");
    g.n_head = u("attention.head_count");
    g.head_dim = u("attention.key_length");
    g.rope_dim = u("rope.dimension_count");
    g.q_lora = u("attention.q_lora_rank");
    g.window = u("attention.sliding_window");
    g.o_groups = u("attention.output_group_count");
    g.o_lora = u("attention.output_lora_rank");
    g.n_expert = u("expert_count");
    g.n_used = u("expert_used_count");
    g.n_ff_exp = u("expert_feed_forward_length");
    g.n_shared = u("expert_shared_count");
    g.weight_scale = (float) num_or(member(*gj, "expert_weights_scale"), 1.0);
    g.routed_scale.clear();
    g.stable_gate = 0;
    if (const char* val = std::getenv("BASALT_DEEPSEEK_STABLE_GATE");
        val && val[0]>='1' && val[0]<='3' && val[1]=='\0' && g.n_expert==384 && g.n_used==6 &&
        g.n_layers==40 && g.n_embd==5120 && g.n_ff_exp==2304) {
        g.stable_gate = val[0]-'0';
    }
    if (const char* gains = std::getenv("BASALT_DEEPSEEK_FFN_GAIN"); gains && *gains) {
        if (g.n_layers!=40 || g.n_expert!=384 || g.n_used!=6 || g.n_ff_exp!=2304 || g.n_embd!=5120) {
            err = "deepseek41: expert calibration is restricted to 40 x 384 Flash packs";
            return false;
        }
        // Integer units of 1/10000 avoid locale-sensitive conversions.
        const char* p = gains;
        for (int il=0;il<g.n_layers;++il) {
            int units = 0;
            while (*p>='0' && *p<='9' && units<=12000) units = 10*units + (*p++ - '0');
            if (units < 7000 || units > 12000 || *p != (il==g.n_layers-1 ? '\0' : ',')) {
                err = "deepseek41: expected 40 expert output gains in [7000,12000]";
                return false;
            }
            g.routed_scale.push_back(g.weight_scale*((float)units/10000.f));
            if (*p) ++p;
        }
    }
    g.rms_eps = (float) num_or(member(*gj, "attention.layer_norm_rms_epsilon"), 1e-20);
    g.hc_eps = (float) num_or(member(*gj, "hyper_connection.epsilon"), 1e-6);
    g.sinkhorn_iters = u("hyper_connection.sinkhorn_iterations", 20);
    g.idx_heads = u("attention.indexer.head_count");
    g.idx_dim = u("attention.indexer.key_length");
    g.idx_top_k = u("attention.indexer.top_k");
    g.rope_base = (float) num_or(member(*gj, "rope.freq_base"), 10000.0);
    g.comp_rope_base = (float) num_or(member(*gj, "attention.compress_rope_freq_base"), 160000.0);
    g.context_length = (int64_t) num_or(member(*gj, "context_length"), 0);
    g.yarn_factor = (float) num_or(member(*gj, "rope.scaling.factor"), 16.0);
    g.yarn_orig_ctx = (int) num_or(member(*gj, "rope.scaling.original_context_length"), 65536.0);
    if (g.yarn_factor < 1.f || g.yarn_orig_ctx < 1) {
        err = path + ": meta.geometry has an invalid rope scaling";
        return false;
    }
    for (double d : numbers(member(*gj, "swiglu_clamp_exp"))) g.clamp_exp.push_back((float) d);
    for (double d : numbers(member(*gj, "swiglu_clamp_shexp"))) g.clamp_shexp.push_back((float) d);
    for (double d : numbers(member(*gj, "attention.compress_ratios"))) g.compress_ratio.push_back((int) d);
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_embd % 32 != 0 || g.n_expert <= 0 || g.n_used <= 0 || g.n_used > 8 ||
        g.n_used > g.n_expert || g.n_ff_exp <= 0 || g.n_ff_exp % 32 != 0 || g.n_shared < 0) {
        err = path + ": meta.geometry is incomplete or invalid";
        return false;
    }
    for (int r : g.compress_ratio) {
        if (r < 0) {
            err = path + ": meta.geometry has a negative compress ratio";
            return false;
        }
    }
    g.compress_ratio.resize((size_t) g.n_layers, 0);
    g.clamp_exp.resize((size_t) g.n_layers, 10.0f);
    g.clamp_shexp.resize((size_t) g.n_layers, 10.0f);
    if (const Json* gk = meta.get("gguf_kv"))
        if (const Json* t = gk->get("tokenizer.ggml.tokens"); t && t->is_array() && t->count <= (uint64_t) INT_MAX)
            g.n_vocab = (int) t->count;
    if (g.n_vocab <= 0) {
        err = path + ": meta has no vocabulary size";
        return false;
    }

    // Tensors whose kernels read raw F32 (type 0) or BF16 (type 30) directly without a quantized matvec path.
    // Keep in sync with F32_GLOBAL / F32_LAYER / F32_OR_BF16_LAYER / BF16_LAYER in tools/convert/arch/deepseek41.py.
    const auto validate_tensor_type = [&](const std::string& name, int type) -> bool {
        const char* want = nullptr;
        bool ok = true;
        if (name == "output_norm.weight") {
            ok = type == 0;
            want = "F32 (type 0)";
        } else if (name.compare(0, 4, "blk.") == 0) {
            size_t i = 4;
            while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
            if (i > 4 && i < name.size() && name[i] == '.') {
                const std::string_view suf(name.data() + i + 1, name.size() - i - 1);
                if (suf == "attn_norm.weight" || suf == "ffn_norm.weight" || suf == "attn_kv_a_norm.weight" ||
                    suf == "attn_q_a_norm.weight" || suf == "attn_compressor_norm.weight" || suf == "indexer.k_norm.weight" ||
                    suf == "attn_sinks.weight" || suf == "engram_gate.weight" || suf == "exp_probs_b.bias" ||
                    suf == "exp_probs_b_vl.bias" || suf == "hc_attn_fn.weight" || suf == "hc_attn_scale.weight" ||
                    suf == "hc_attn_base.weight" || suf == "hc_ffn_fn.weight" || suf == "hc_ffn_scale.weight" ||
                    suf == "hc_ffn_base.weight") {
                    ok = type == 0;
                    want = "F32 (type 0)";
                } else if (suf == "ffn_gate_inp.weight") {
                    ok = type == 0 || type == 30;
                    want = "F32 (type 0) or BF16 (type 30)";
                } else if (suf == "attn_compressor_kv.weight" || suf == "attn_compressor_gate.weight" ||
                           suf == "indexer.attn_k.weight" || suf == "indexer.attn_q_b.weight" ||
                           suf == "indexer.proj.weight") {
                    ok = type == 30;
                    want = "BF16 (type 30)";
                }
            }
        }
        if (!ok) {
            err = path + ": tensor " + name + " has ggml type " + std::to_string(type) + ", expected " + want;
            return false;
        }
        return true;
    };

    // tensors; offsets are relative to the section a tensor names (the GGUF section by default)
    for (const auto& [name, t] : tj->members) {
        if (!t.is_object()) {
            err = path + ": tensor " + name + " is not an object";
            return false;
        }
        const Json* off_j = t.get("offset");
        if (!off_j || off_j->type != Json::Type::Int || off_j->neg) {
            err = path + ": tensor " + name + " has no valid offset";
            return false;
        }
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), 0);
        if (!validate_tensor_type(name, r.type)) return false;
        if (const Json* sh = t.get("shape"); sh && sh->is_array())
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        const Json* bytes_j = t.get("bytes");
        if (bytes_j && (bytes_j->type != Json::Type::Int || bytes_j->neg)) {
            err = path + ": tensor " + name + " has an invalid byte size";
            return false;
        }
        r.bytes = bytes_j ? bytes_j->u64() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        const uint64_t rel_off = off_j->u64();
        if (rel_off > sec->bytes || r.bytes > sec->bytes - rel_off) {
            err = path + ": tensor " + name + " runs past the end of section " + section;
            return false;
        }
        r.offset = sec->offset + rel_off;
        p.tensors.emplace(name, std::move(r));
    }

    p.vision = p.file.range("vision/mmproj");
    p.dspark = p.file.range("dspark/gguf");

    // the experts section and its per-layer layout
    p.experts_range = p.file.range("experts");
    // Optional two-file form for NTFS. The full expert payload occurs only in the companion.
    // Its table, including SHA-256 and size, must be identical to the one stored in the main file.
    // No path is taken from the model. The pack builder separately verifies every payload digest.
    if (p.experts_range.empty() && p.file.find("experts.ref")) {
        const auto binding = p.file.range("experts.ref");
        const std::string side = path + ".experts";
        constexpr size_t ref_size = sizeof(core::FileHeader) + sizeof(core::SectionEntry);
        uint8_t wanted[ref_size], got[ref_size];
        core::ModelFile ext;
        if (binding.bytes != ref_size || !ext.open(side, err) || ext.sections().size() != 1 ||
            !core::read_range_at(binding, 0, wanted, ref_size, err) ||
            !core::read_range_at(core::FileRange(side), 0, got, ref_size, err) ||
            std::memcmp(wanted, got, ref_size) != 0) {
            err = path + ": missing or mismatched expert companion " + side + " " + err;
            return false;
        }
        p.experts_range = ext.range("experts");
        if (p.experts_range.empty() || p.experts_range.offset + p.experts_range.bytes != ext.file_bytes() ||
            !p.experts_range.exists()) {
            err = path + ": invalid expert companion range";
            return false;
        }
    }
    if (p.experts_range.empty()) {
        err = path + ": missing experts section";
        return false;
    }
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    {
        std::istringstream in(std::string(text.begin(), text.end()));
        std::string line;
        p.experts.resize((size_t) g.n_layers);
        std::vector<uint8_t> has((size_t) g.n_layers, 0);
        struct ELine {
            int layer, expert, gu, d, up;
            uint64_t blob;
        };
        std::vector<ELine> elines;
        int seen = 0, version = 0;
        while (std::getline(in, line)) {
            if (line.rfind("# experts v", 0) == 0) version = std::atoi(line.c_str() + 11);
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            if (version >= 8 && line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
                char tag = 0;
                long long l = -1, e = -1, gu = -1, d = -1, up = -1;
                unsigned long long by = 0;
                if (!(ls >> tag >> l >> e >> gu >> d >> up >> by) || tag != 'e' || l < 0 || l >= g.n_layers ||
                    e < 0 || e >= g.n_expert || by == 0) {
                    err = "experts.layout: bad per-expert line '" + line + "'";
                    return false;
                }
                if (up != gu) {   // this model's kernels take one gate/up type per expert
                    err = "experts.layout: layer " + std::to_string(l) + " expert " + std::to_string(e) +
                          "'s gate and up differ in type";
                    return false;
                }
                elines.push_back({(int) l, (int) e, (int) gu, (int) d, (int) up, (uint64_t) by});
                continue;
            }
            long long l, gu, d, up = -1;
            unsigned long long off, by;
            if (!(ls >> l >> gu >> d >> off >> by) || l < 0 || l >= g.n_layers || by == 0 ||
                (uint64_t) off > p.experts_range.bytes ||
                (version < 8 && (uint64_t) by > (p.experts_range.bytes - (uint64_t) off) / (uint64_t) g.n_expert) ||
                (version >= 7 && !(ls >> up))) {
                err = "experts.layout: bad line '" + line + "'";
                return false;
            }
            if (version >= 7 && up != gu) {   // v7: the up rows' type; this model's kernels take one gate/up type
                err = "experts.layout: layer " + std::to_string(l) + "'s gate and up differ in type";
                return false;
            }
            if (has[(size_t) l]) {
                err = "experts.layout: duplicate layer " + std::to_string(l);
                return false;
            }
            has[(size_t) l] = 1;
            p.experts[(size_t) l] = {(int) gu, (int) d, off, by, {}, {}, {}, {}};
            std::string tag;
            if(version==5 && (ls>>tag) && tag=="priority1") {
                int count,high_gu,high_d,high_width;
                if(g.n_expert!=384 || g.n_layers!=40 ||
                   !(ls>>count>>high_gu>>high_d>>high_width) || count<16 || count>64 || count%16 ||
                   high_gu<52 || high_gu>59 || high_d<52 || high_d>59 ||
                   (high_width!=1280 && high_width!=1536 && high_width!=1792 && high_width!=2304)){
                    err="experts.layout: invalid priority group";
                    return false;
                }
                if(p.wide.empty())p.wide.resize(40);
                auto& group=p.wide[(size_t)l];
                group.first=384-count;
                group.width=high_width;
                group.layer.gu_type=high_gu;
                group.layer.d_type=high_d;
                group.position.assign(384,384);
                int last=-1;
                for(int i=group.first;i<384;++i){
                    int id;
                    if(!(ls>>id) || id<=last || id>=384){
                        err="experts.layout: missing or unordered priority id";
                        return false;
                    }
                    group.position[id]=(uint16_t)i;
                    last=id;
                }
                int cold=0;
                for(auto& p0:group.position)if(p0==384)p0=(uint16_t)cold++;
                if(cold!=group.first || (ls>>tag)){
                    err="experts.layout: the slot permutation is not complete";
                    return false;
                }
            }
            ++seen;
        }
        if (seen != g.n_layers) {
            err = "experts.layout lists " + std::to_string(seen) + " layers, the model has " + std::to_string(g.n_layers);
            return false;
        }
        std::vector<uint8_t> has_e((size_t) g.n_layers, 0);
        for (const ELine& x : elines) has_e[(size_t) x.layer] = 1;
        for (int l = 0; l < g.n_layers; ++l) {
            ExpertLayer& el = p.experts[(size_t) l];
            if (!has_e[(size_t) l]) {
                if (el.blob_bytes > (p.experts_range.bytes - el.offset) / (uint64_t) g.n_expert) {
                    err = "experts.layout: layer " + std::to_string(l) + " runs past the end of experts";
                    return false;
                }
                continue;
            }
            el.expert_gu_type.assign((size_t) g.n_expert, 0);
            el.expert_d_type.assign((size_t) g.n_expert, 0);
            el.expert_off.assign((size_t) g.n_expert, 0);
            el.expert_bytes.assign((size_t) g.n_expert, 0);
            std::vector<uint8_t> seen_e((size_t) g.n_expert, 0);
            uint64_t max_seen = 0;
            for (const ELine& x : elines) {
                if (x.layer != l) continue;
                if (seen_e[(size_t) x.expert]) {
                    err = "experts.layout: duplicate expert " + std::to_string(x.expert) + " in layer " + std::to_string(l);
                    return false;
                }
                if (x.blob > el.blob_bytes) {
                    err = "experts.layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) +
                          " exceeds layer slot bytes";
                    return false;
                }
                seen_e[(size_t) x.expert] = 1;
                el.expert_gu_type[(size_t) x.expert] = x.gu;
                el.expert_d_type[(size_t) x.expert] = x.d;
                el.expert_bytes[(size_t) x.expert] = x.blob;
                if (x.blob > max_seen) max_seen = x.blob;
            }
            for (int e = 0; e < g.n_expert; ++e) {
                if (!seen_e[(size_t) e]) {
                    err = "experts.layout: layer " + std::to_string(l) + " missing expert " + std::to_string(e);
                    return false;
                }
            }
            if (max_seen != el.blob_bytes) {
                err = "experts.layout: layer " + std::to_string(l) + " slot bytes do not match widest expert";
                return false;
            }
            uint64_t sum = 0;
            for (int e = 0; e < g.n_expert; ++e) {
                el.expert_off[(size_t) e] = sum;
                if (el.expert_bytes[(size_t) e] > p.experts_range.bytes - el.offset - sum) {
                    err = "experts.layout: layer " + std::to_string(l) + " runs past the end of experts";
                    return false;
                }
                sum += el.expert_bytes[(size_t) e];
            }
        }
    }

    // TC7 is a private expert payload, never a GGUF tensor type. Both projections
    // must use the codebook against which the bit stream and scales were trained.
    {
        const auto tc = [](int type) { return type >= GGML_TYPE_BS_TC0 && type <= GGML_TYPE_BS_TC4; };
        const auto ts = [](int type) { return type>=GGML_TYPE_BS_TS0 && type<=GGML_TYPE_BS_TL3; };
        const Json* codec = meta.get("expert_trellis");
        if(!p.wide.empty() && !codec){err=path+": missing priority codec";return false;}
        const bool paired = !p.experts.empty() && ts(p.experts[0].gu_type);
        const auto matches = [&](int type) { return paired ? ts(type) : tc(type); };
        bool mixed = false;
        bool compact = false;
        for (const ExpertLayer& e : p.experts) {
            if (e.gu_type>=GGML_TYPE_BS_TL1 || e.d_type>=GGML_TYPE_BS_TL1) compact=true;
            if (codec ? (!matches(e.gu_type)||!matches(e.d_type)) :
                    (tc(e.gu_type)||tc(e.d_type)||ts(e.gu_type)||ts(e.d_type))) mixed=true;
            for (int type : e.expert_gu_type) if (tc(type)||ts(type)) mixed = true;
            for (int type : e.expert_d_type) if (tc(type)||ts(type)) mixed = true;
        }
        if (mixed) {
            err = path + ": TC7 layout requires a matching codebook declaration and uniform layer slots";
            return false;
        }
        if (codec) {
            const Json* id = codec->get("packed_sha256");
            const Json* fmt = codec->get("format");
            if (paired) {
                const Json* table=codec->get("scales_sha256");
                if (!table || !table->is_string() || table->s!="6bf5d72d80e413e1c02c8acac6cb963a39ce6af513ad9c90b20614b95427035a") {
                    err=path + ": invalid TC7 scale codebook";return false;
                }
            }
            if (const Json* width=codec->get("routed_channels")) {
                if (!paired || width->type!=Json::Type::Int || width->neg || width->u64()<768 ||
                    width->u64()>2304 || width->u64()%256 || g.n_ff_exp!=2304) {
                    err = path + ": invalid TC7 routed channel count";
                    return false;
                }
                g.routed_channels=int(width->u64());
            }
            if (const Json* layers=codec->get("routed_by_layer")) {
                const auto widths=unsigneds(layers);
                if (!paired || !g.routed_channels || widths.size()!=40 || p.experts.size()!=40) {
                    err = path + ": incomplete TC7 layer geometry";
                    return false;
                }
                int peak=0;
                for (auto w:widths) {
                    if ((w!=768 && w!=1024 && w!=1280 && w!=1536 && w!=1792 && w!=2304) || w>(uint64_t)g.routed_channels) {
                        err = path + ": invalid layer width";
                        return false;
                    }
                    g.routed_by_layer.push_back((int)w);
                    if ((int)w>peak) peak=(int)w;
                }
                if (peak!=g.routed_channels) {
                    err = path + ": declared scratch width must be the maximum";
                    return false;
                }
            }
            const auto gains = unsigneds(codec->get("profile_ref"));
            const auto offsets = unsigneds(codec->get("output_units"));
            if (!id || !id->is_string() || id->s != (compact ? "7644e8b9ebafc26f5b9a86d9f8bb9f2f5b9c1be32fd8d5ad75115b43cf712d0a" :
                    "69b0d9e1965439451c77077d43d8ecf970f1be8f40e578a01110a3d2857bab25") ||
                !fmt || !fmt->is_string() || fmt->s != (!p.wide.empty() ? "tc7l-38-s8-b128-p1" : compact ? "tc7l-38-s8-b128" : paired ? "tc7-38-s8-b128" : "tc7-38-b128") || g.n_layers != 40 || g.n_expert != 384 ||
                g.n_used != 6 || g.n_embd != 5120 || g.n_ff_exp != 2304 || gains.size()!=40 || offsets.size()!=40) {
                err = path + ": unknown TC7 profile, codebook or geometry";
                return false;
            }
            // The old profile scales compensated a different encoding. Preserve
            // any user change relative to that baseline, with neutral defaults
            // even for a standalone pack loaded without a launcher profile.
            if(!p.wide.empty() && (!compact || !paired || g.routed_channels<1280)){
                err=path+": priority groups require the compact TC7 profile";
                return false;
            }
            const bool profile = !g.routed_scale.empty();
            if (!profile) g.routed_scale.assign(40,g.weight_scale);
            uint64_t end = 0;
            for (size_t i=0;i<40;++i) {
                const ExpertLayer& e = p.experts[i];
                const int first=paired?GGML_TYPE_BS_TS0:GGML_TYPE_BS_TC0;
                const auto step=[&](int type) {
                    return type>=GGML_TYPE_BS_TL1 ? int(GGML_TYPE_BS_TS4)-type : type-first;
                };
                const uint64_t bytes=(5120ULL*g.routed_ff((int)i)/128)*((paired?75:78)+4*step(e.gu_type)+2*step(e.d_type));
                if (e.has_per_expert() || e.offset!=end || e.blob_bytes!=bytes || gains[i]<7000 ||
                    gains[i]>12000 || offsets[i]<8500 || offsets[i]>11500) {
                    err = path + ": inconsistent TC7 offsets, scales or sizes";
                    return false;
                }
                if(p.priority((int)i)) {
                    auto& h=p.wide[i];auto& row=h.layer;
                    row.offset=end+bytes*h.first;
                    row.blob_bytes=40ull*h.width*(75+4*step(row.gu_type)+2*step(row.d_type));
                    if(h.width<=g.routed_ff((int)i) || row.blob_bytes<bytes || row.blob_bytes>8u*1024*1024 ||
                       row.offset%4096 || row.blob_bytes%2048){
                        err=path+": incompatible priority dimensions";return false;
                    }
                    end=row.offset+row.blob_bytes*(384-h.first);
                }else end+=bytes*384;
                if (profile) g.routed_scale[i] /= (float)gains[i]/10000.f;
                g.routed_scale[i] *= (float)offsets[i]/10000.f;
            }
            if (end!=p.experts_range.bytes) {
                err = path + ": TC7 sidecar length mismatch";
                return false;
            }
            if(!p.wide.empty()) {
                if(g.routed_by_layer.empty())g.routed_by_layer.assign(40,g.routed_channels);
                for(const auto& h:p.wide)if(h.width>g.routed_channels)g.routed_channels=h.width;
            }
        }
    }

    // Engram
    if (const Json* ej = meta.get("engram"); ej && ej->is_object()) {
        EngramInfo& e = p.engram;
        const Json* sec_j = ej->get("section");
        const std::string sec_name = sec_j && sec_j->is_string() ? sec_j->s : "engram";
        const core::ModelFile::Section* sec = p.file.find(sec_name);
        if (!sec) {
            err = path + ": meta.engram names a missing section";
            return false;
        }
        const Json *rows_j = ej->get("rows"), *rb_j = ej->get("row_bytes"), *rv_j = ej->get("row_values");
        if (!rows_j || rows_j->type != Json::Type::Int || rows_j->neg ||
            !rb_j || rb_j->type != Json::Type::Int || rb_j->neg ||
            !rv_j || rv_j->type != Json::Type::Int || rv_j->neg) {
            err = path + ": meta.engram is missing rows, row_bytes or row_values";
            return false;
        }
        e.path = sec->path;
        e.file_offset = sec->offset;
        e.rows = rows_j->u64();
        const uint64_t row_bytes_u = rb_j->u64();
        const uint64_t row_values_u = rv_j->u64();
        e.type = (int) num_or(ej->get("type_id"), 20);
        if (row_values_u != 256) {   // every consumer dequantizes one row into 256 floats
            err = path + ": the Engram rows hold " + std::to_string(row_values_u) + " values; rows of 256 values are read";
            return false;
        }
        e.row_values = 256;
        const auto* index = p.file.find(TCQCodec::kIndexSection);
        const size_t want = e.type == kEngramTCQ ? (index ? TCQCodec::kAdaptiveWindow : TCQCodec::kWindow) : engram_row_bytes(e.type, e.row_values);   // the whole row: blocks of 32 values, or of 256
        if (want == 0 || row_bytes_u != want) {
            err = path + ": the Engram rows are type " + std::to_string(e.type) + " of " + std::to_string(row_bytes_u) +
                  " bytes; IQ4_NL, Q3_K, Q5_K, Q6_K, MXFP4 and MXFP8 rows are read";
            return false;
        }
        e.row_bytes = (uint32_t) row_bytes_u;
        if (e.type != kEngramTCQ && e.rows > sec->bytes / (uint64_t) e.row_bytes) {
            err = path + ": meta.engram rows exceed its section size";
            return false;
        }
        for (double d : numbers(ej->get("ple.layers"))) {
            const int l = (int) d;
            if (l < 0 || l >= g.n_layers) {
                err = path + ": meta.engram layer out of range";
                return false;
            }
            e.layers.push_back(l);
        }
        EngramHashParams& h = e.hash;
        h.n_gram = (int) num_or(ej->get("ple.ngram_size"), 4);
        h.n_head = (int) num_or(ej->get("ple.heads_per_ngram"), 8);
        h.pad_token_id = (int) num_or(ej->get("engram.pad_token_id"), 2);
        if (h.n_gram < 2 || h.n_gram > 9 || h.n_head <= 0 || h.n_head > INT_MAX / (h.n_gram - 1)) {
            err = path + ": meta.engram has invalid n-gram geometry";
            return false;
        }
        h.mult = unsigneds(ej->get("ple.layer_multipliers"));
        h.primes = unsigneds(ej->get("ple.head_vocab_sizes"));
        h.offsets = unsigneds(ej->get("ple.head_offsets"));
        const size_t ne = e.layers.size();
        if (h.mult.size() != ne * (size_t) h.n_gram || h.primes.size() != ne * (size_t) h.n_cols() ||
            h.offsets.size() != ne * (size_t) h.n_cols()) {
            err = path + ": the Engram hash arrays do not match its layer count";
            return false;
        }
        for (size_t i = 0; i < h.primes.size(); ++i) {
            if (h.primes[i] == 0) {
                err = path + ": meta.engram has a zero head vocab size";
                return false;
            }
            if (h.offsets[i] > e.rows || h.primes[i] > e.rows - h.offsets[i]) {
                err = path + ": meta.engram head range exceeds table rows";
                return false;
            }
        }
        std::vector<uint8_t> raw;
        if (!p.file.read("meta", raw, err)) return false;
        if (!int_array(std::string(raw.begin(), raw.end()), "deepseek41.engram.token_map", h.token_map)) {
            err = path + ": the Engram token map is missing";
            return false;
        }
        if (h.pad_token_id < 0 || (size_t) h.pad_token_id >= h.token_map.size()) {
            err = path + ": meta.engram pad_token_id is out of range";
            return false;
        }
        const auto* fmt = ej->get("codec");
        const auto* decoder = p.file.find(TCQCodec::kSection);
        if (fmt || decoder || index || e.type == kEngramTCQ) {
            const auto* section = fmt && fmt->is_object() ? fmt->get("section") : nullptr;
            if (!decoder || decoder->bytes != (index ? TCQCodec::kIndexedBytes : TCQCodec::kWireBytes) || e.type != kEngramTCQ ||
                !section || !section->is_string() || section->s != TCQCodec::kSection ||
                num_or(fmt->get("version"), 0) != (index ? 2 : 1) || num_or(fmt->get("scale"), 0) != 112 ||
                num_or(fmt->get("history"), 0) != 7 || h.n_head != 8 || h.n_gram != 4 ||
                h.primes.size() != 48 || e.rows != 768022850) {
                err = path + ": invalid TCQ7 Engram metadata";
                return false;
            }
            const auto* rate_list = fmt->get("widths");
            const auto widths = unsigneds(rate_list);
            if (!rate_list || !rate_list->is_array() || rate_list->count != widths.size() ||
                widths.size() != (index ? 192u : 48u)) {
                err = path + ": invalid TCQ7 rate list";
                return false;
            }
            for (const auto& item : rate_list->items) {
                if (item.type != Json::Type::Int || item.neg || !item.u || item.u > e.row_bytes) {
                    err = path + ": invalid TCQ7 rate";
                    return false;
                }
            }
            uint64_t first = 0, entries = 0;
            for (size_t j = 0; j < 48; ++j) {
                const uint32_t width = TCQCodec::width(j);
                if (h.offsets[j]!=first || h.primes[j]>e.rows-first ||
                    (!index && (widths.size()!=48 || widths[j]!=width || !e.layout.add(h.primes[j], width)))) {
                    err = path + ": invalid TCQ7 row layout";
                    return false;
                }
                first += h.primes[j];
                entries += (h.primes[j]+63)/64;
            }
            if (index) {
                const auto* which=fmt->get("ranks");
                std::vector<uint8_t> planes;
                if (first!=e.rows || index->bytes!=16*entries ||
                    !which || !which->is_string() || which->s!=TCQCodec::kIndexSection) {
                    err = path + ": invalid TCQ7 index metadata";
                    return false;
                }
                if (!p.file.read(TCQCodec::kIndexSection, planes, err)) return false;
                if (!e.layout.indexed(h.primes,widths,planes,e.row_bytes,e.rows)) {
                    err = path + ": invalid TCQ7 class index";
                    return false;
                }
            }
            std::vector<uint8_t> blob;
            if (!e.layout.valid(e.rows, e.row_bytes) || e.span() != sec->bytes ||
                !p.file.read(TCQCodec::kSection, blob, err) || !(index ? e.hq.codec.load(blob, widths) : e.hq.codec.load(blob))) {
                err = path + ": invalid TCQ7 decoder or table span";
                return false;
            }
        }
        const auto* overrides = ej->get("precision_overrides");
        const auto* bank = p.file.find(EngramHQ::kSection);
        if (bank || overrides || e.hq.codec.active()) {
            const auto* section = overrides && overrides->is_object() ? overrides->get("section") : nullptr;
            if (!bank || !section || !section->is_string() || section->s != EngramHQ::kSection ||
                (e.type != kEngramQ3K && !e.hq.codec.active()) || e.row_values != 256 ||
                e.row_bytes != (e.hq.codec.active() ? e.hq.codec.window() : 110) ||
                h.n_cols() != 24 || e.layers.size() != 2 || e.rows != 768022850 ||
                bank->bytes > EngramHQ::kMaxBytes ||
                num_or(overrides->get("bytes"),-1) != (double)bank->bytes ||
                num_or(overrides->get("type_id"),-1) != kEngramQ5K) {
                err = path + ": invalid mixed Engram geometry";
                return false;
            }
            const auto* count = overrides->get("rows");
            std::vector<uint8_t> packed;
            if (!count || count->type != Json::Type::Int || count->neg ||
                !p.file.read(EngramHQ::kSection, packed, err) || !e.hq.load(packed, e.rows, count->u64())) {
                err = path + ": invalid Q5_K Engram override table";
                return false;
            }
        }
        e.present = true;
    }
    if (!p.engram.present && (p.file.find(EngramHQ::kSection) || p.file.find(TCQCodec::kIndexSection) || p.file.find(TCQCodec::kSection))) {
        err = path + ": Engram overrides require a base table";
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
