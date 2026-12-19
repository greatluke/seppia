#pragma once

#include "text/chat.h"

#include <cstdint>
#include <string_view>

namespace seppia::models::muse_glimmer {

inline constexpr std::string_view k_bos_token = "<|begin_of_text|>";
inline constexpr std::string_view k_eos_token = "<|end_of_text|>";
inline constexpr std::string_view k_eom_token = "<|eom|>";
inline constexpr std::string_view k_eot_token = "<|eot|>";
inline constexpr std::string_view k_start_token = "<|start|>";
inline constexpr std::string_view k_message_token = "<|message|>";
inline constexpr std::string_view k_image_token = "<|image|>";
inline constexpr std::string_view k_video_token = "<|video|>";
inline constexpr std::string_view k_patch_token = "<|patch|>";
inline constexpr std::string_view k_recipient_reasoning = "to=self";
inline constexpr int32_t k_image_placeholder_token_id = 200092;

const text::ChatDialect& chat_dialect() noexcept;

}  // namespace seppia::models::muse_glimmer
