#pragma once

#include <string_view>

namespace basalt::models::deepseek41::prefillp {

inline constexpr int kVisionRoomMiB = 1536;

inline bool parse_text_home_release(const char* value, int& mib) {
    const std::string_view setting = value ? value : "";
    mib = 0;
    if (setting.empty() || setting == "0") return true;
    if (setting == "512") mib = 512;
    else if (setting == "1024") mib = 1024;
    else if (setting == "1536") mib = kVisionRoomMiB;
    else return false;
    return true;
}

constexpr int vision_home_reserve_mib(bool primary_with_projector, bool vision_enabled, int text_release_mib) {
    if (!primary_with_projector) return 0;
    return kVisionRoomMiB - (vision_enabled ? 0 : text_release_mib);
}

}  // namespace basalt::models::deepseek41::prefillp
