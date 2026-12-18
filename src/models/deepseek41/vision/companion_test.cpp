// CPU checks for the optional BF16 projector. Pass a .basalt path to verify the actual companion too.
#include "../vision_companion.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cstdio>
#include <string>

namespace ds = basalt::models::deepseek41;
namespace vf = ds::image_file;

static_assert(vf::extra_bytes(0, 0) == vf::kEncodeBudget);
static_assert(vf::extra_bytes(1ull << 30, 2ull << 30) == vf::kEncodeBudget);
static_assert(vf::extra_bytes(3ull << 30, 2ull << 30) == (1ull << 30));
static_assert(vf::extra_bytes(4ull << 30, 2ull << 30) == 0);

int main(int argc, char** argv) {
    std::string err;
    basalt::core::FileRange range;
    if (!vf::bind("", false, true, range, err) || !range.empty()) return 1;
    if (vf::bind("", true, false, range, err) || !range.empty()) return 1;
    basalt::core::FileRange embedded("pack", 2 << 20, vf::kProjectorBytes);
    if (!vf::bind("model", true, true, embedded, err) || vf::external(embedded)) return 1;
    if (argc == 1) return 0;
    if (argc != 2) return 2;
    err.clear();
    if (!vf::bind(argv[1], true, true, range, err) || !vf::external(range)) {
        std::printf("Companion error: %s\n", err.c_str());
        return 1;
    }
    basalt::vision::Mmproj mp;
    if (!mp.open(range, err, "deepseek41v")) {
        std::printf("Projector error: %s\n", err.c_str());
        return 1;
    }
    const auto& h = mp.hp();
    if (h.proj != 5120 || h.layers != 32 || h.merge != 3 || h.patch != ds::kVisionPatch ||
        h.embd != 1024 || h.heads != 16 || h.ffn != 2816) return 1;
    int checked = 0;
    auto check = [&](const std::string& key, uint32_t type, int64_t n) {
        if (mp.need(key, type, n, err)) ++checked;
        else std::printf("Invalid tensor: %s\n", key.c_str());
    };
    const int64_t e = h.embd, f = h.ffn, w = h.proj;
    check("v.patch_embd.weight", 0, ds::kVisionPatchValues * e);
    check("v.patch_embd.bias", 0, e);
    check("v.post_ln.weight", 0, e);
    for (const char* key : {"v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline", "mm.1.bias", "mm.2.bias"})
        check(key, 0, w);
    check("mm.1.weight", 30, e * h.merge * h.merge * w);
    check("mm.2.weight", 30, w * w);
    for (int i = 0; i < h.layers; ++i) {
        const auto prefix = "v.blk." + std::to_string(i) + ".";
        for (const char* key : {"ln1.weight", "ln2.weight", "attn_out.bias"}) check(prefix + key, 0, e);
        check(prefix + "attn_qkv.bias", 0, 3 * e);
        check(prefix + "attn_qkv.weight", 30, 3 * e * e);
        check(prefix + "attn_out.weight", 30, e * e);
        for (const char* key : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) check(prefix + key, 30, f * e);
    }
    if (checked != 298) return 1;
    // Conservative bounds on every image grid and the scratch buffers in VisionEncoder::Impl::ensure.
    const uint64_t groups = ds::kVisionMaxTokens;
    const uint64_t n = groups * h.merge * h.merge;
    const uint64_t scratch = n * (ds::kVisionPatchValues + 9 * e + f + n) * sizeof(float) +
                             n * f * 2 + groups * w * 2 * sizeof(float) + groups * (9 * e + w) * 2;
    if (scratch + range.bytes > vf::kEncodeBudget) return 1;
    std::printf("Verified %d tensors, %d layers, width %d, weights + scratch <= %llu bytes\n", checked, h.layers, h.proj,
                (unsigned long long) (scratch + range.bytes));
    return 0;
}
