#pragma once

#include "seppia/model_config.h"

#include <cstdint>
#include <string_view>

namespace seppia::models::muse_glimmer {

inline constexpr std::string_view k_default_model_id = "muse-glimmer-1.5-30b";

inline constexpr int k_layers = 52;
inline constexpr int k_full_interval = 4;
inline constexpr int k_full_layers = 13;
inline constexpr int k_sliding_layers = 39;
inline constexpr int k_hidden = 6656;
inline constexpr int k_inter_size = 19968;
inline constexpr int k_vocab_size = 202048;
inline constexpr int k_q_heads = 32;
inline constexpr int k_kv_heads = 2;
inline constexpr int k_head_dim = 128;
inline constexpr int k_rotary_dim = 128;
inline constexpr int k_sliding_window = 2048;
inline constexpr int k_max_context_tokens = 1048576;

inline constexpr float k_rope_theta = 500000.0f;
inline constexpr float k_rms_norm_eps = 1e-5f;
inline constexpr float k_post_norm_eps = 1e-8f;
inline constexpr float k_qk_scale_factor = 3.87f;
inline constexpr float k_output_multiplier = 0.19611613513818404f;
inline constexpr float k_final_logit_softcap = 20.0f;

inline constexpr int k_bos_token_id = 200000;
inline constexpr int k_eos_token_id = 200001;
inline constexpr int k_pad_token_id = 200018;
inline constexpr int k_eot_token_id = 200008;
inline constexpr int k_image_token_id = 200092;
inline constexpr int k_video_token_id = 200091;

inline constexpr int k_vision_hidden = 1536;
inline constexpr int k_vision_inter_size = 8960;
inline constexpr int k_vision_layers = 50;
inline constexpr int k_vision_heads = 16;
inline constexpr int k_vision_head_dim = 96;
inline constexpr int k_vision_patch_size = 14;
inline constexpr int k_vision_merge_size = 2;
inline constexpr int k_vision_out_hidden = 6144;
inline constexpr int k_vision_projector_hidden = 4096;
inline constexpr int k_vision_max_positions = 1024;
inline constexpr float k_vision_rope_theta = 10000.0f;
inline constexpr float k_vision_norm_eps = 1e-5f;
inline constexpr std::string_view k_vision_image_token = "<|patch|>";
inline constexpr std::string_view k_vision_video_token = "<|video|>";

inline constexpr uint64_t k_full_layer_mask =
    ModelConfig::muse_glimmer_15_30b_full_layer_mask();

constexpr bool is_full_layer(int layer) noexcept {
    return layer >= 0 && layer < k_layers &&
           ((k_full_layer_mask >> layer) & 1ULL) != 0;
}

constexpr bool layer_uses_rope(int layer) noexcept { return !is_full_layer(layer); }

constexpr int full_layer_slot(int layer) noexcept {
    return is_full_layer(layer) ? (layer / k_full_interval) : -1;
}

}  // namespace seppia::models::muse_glimmer
