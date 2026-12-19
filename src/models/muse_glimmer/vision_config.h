#pragma once

#include <cstddef>
#include <cstdint>

namespace seppia::models::muse_glimmer::vision_cfg {

// Fixed geometry of the Muse-Glimmer 1.5-30B perception encoder + projector.
inline constexpr int k_hidden = 1536;
inline constexpr int k_inter = 8960;
inline constexpr int k_layers = 50;
inline constexpr int k_heads = 16;
inline constexpr int k_head_dim = 96;
inline constexpr int k_patch_px = 14;
inline constexpr int k_temporal = 2;
inline constexpr int k_merge = 2;
inline constexpr int k_tile_px = k_patch_px * k_merge;  // 28
inline constexpr int k_patch_dim = k_temporal * 3 * k_patch_px * k_patch_px;  // 1176
inline constexpr int k_patch_slab_dim = 3 * k_patch_px * k_patch_px;           // 588
inline constexpr int k_patch_dim_padded = 592;  // 588 padded to 16-element alignment for GEMM
inline constexpr int k_pos_grid = 32;
inline constexpr int k_pos_embeddings = k_pos_grid * k_pos_grid;  // 1024
inline constexpr int k_max_image_tokens = 4096;                   // merged LLM tokens per image
inline constexpr int k_max_patches = k_max_image_tokens * k_merge * k_merge;  // 16384
inline constexpr int k_merged = k_hidden * k_merge * k_merge;     // 6144
inline constexpr int k_projector_hidden = 4096;
inline constexpr int k_out_hidden = 6656;
inline constexpr int k_rope_freqs = k_head_dim / 4;  // 24; duplicated/recomposed to 96
inline constexpr int k_rope_dim_half = k_head_dim / 2;  // 48
inline constexpr float k_norm_eps = 1e-5f;
inline constexpr float k_rope_theta = 10000.0f;
inline constexpr int k_attn_window_patches = 32;  // 448 px / 14 px
inline constexpr size_t k_num_tensors = 810;

inline constexpr bool is_full_attention_layer(int layer) noexcept {
    return layer == k_layers - 1 || (((layer + 1) % 4) == 0);
}

inline constexpr std::size_t k_bf16_weight_bytes = 3849152768ULL;
inline constexpr std::size_t k_workspace_bytes_per_token = 360000ULL;
}  // namespace seppia::models::muse_glimmer::vision_cfg
