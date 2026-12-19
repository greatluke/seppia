#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn {

inline constexpr int k_muse_glimmer_num_layers = 52;
inline constexpr int k_muse_glimmer_q_heads = 32;
inline constexpr int k_muse_glimmer_kv_heads = 2;
inline constexpr int k_muse_glimmer_head_dim = 128;
inline constexpr int k_muse_glimmer_gqa = 16;
inline constexpr int k_muse_glimmer_window = 2048;
inline constexpr int k_muse_glimmer_num_local_layers = 39;
inline constexpr int k_muse_glimmer_num_full_layers = 13;
inline constexpr float k_muse_glimmer_rope_theta = 500000.0f;
inline constexpr float k_muse_glimmer_qk_scale_factor = 3.87f;
inline constexpr float k_muse_glimmer_rms_norm_eps = 1e-5f;
inline constexpr int k_muse_glimmer_page_tokens = 16;

inline constexpr bool muse_glimmer_is_full_layer(int layer_idx,
                                                 int num_layers = k_muse_glimmer_num_layers) noexcept {
    return ((num_layers - 1 - layer_idx) % 4) == 0;
}

inline constexpr float muse_glimmer_layer_rope_theta(
    int layer_idx, int num_layers = k_muse_glimmer_num_layers) noexcept {
    return muse_glimmer_is_full_layer(layer_idx, num_layers) ? 0.0f
                                                             : k_muse_glimmer_rope_theta;
}

inline constexpr int muse_glimmer_layer_window(
    int layer_idx, int num_layers = k_muse_glimmer_num_layers) noexcept {
    return muse_glimmer_is_full_layer(layer_idx, num_layers) ? 0 : k_muse_glimmer_window;
}

struct MuseGlimmerPrep {
    const uint16_t* q = nullptr;
    const uint16_t* k = nullptr;
    const uint16_t* v = nullptr;
    uint16_t* q_out = nullptr;
    uint16_t* k_out = nullptr;
    uint16_t* v_out = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int32_t* pos0_dev = nullptr;
    int q_row_stride = 0;
    int k_row_stride = 0;
    int v_row_stride = 0;
    uint16_t* k_cache = nullptr;
    uint16_t* v_cache = nullptr;
    int cache_capacity_tokens = 0;
    bool ring_cache = false;
    const int32_t* block_table = nullptr;
    bool use_rope = true;
    float rope_theta = k_muse_glimmer_rope_theta;
    float qk_scale_factor = k_muse_glimmer_qk_scale_factor;
    float rms_norm_eps = k_muse_glimmer_rms_norm_eps;
};
static_assert(std::is_trivially_copyable_v<MuseGlimmerPrep>);
static_assert(!std::is_polymorphic_v<MuseGlimmerPrep>);

void muse_glimmer_prep(const MuseGlimmerPrep& args, Stream stream);

struct MuseGlimmerPackKv {
    const uint16_t* k = nullptr;
    const uint16_t* v = nullptr;
    uint16_t* k_cache = nullptr;
    uint16_t* v_cache = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int32_t* pos0_dev = nullptr;
    int cache_capacity_tokens = 0;
    bool ring_cache = false;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
};
static_assert(std::is_trivially_copyable_v<MuseGlimmerPackKv>);
static_assert(!std::is_polymorphic_v<MuseGlimmerPackKv>);

void muse_glimmer_pack_kv(const MuseGlimmerPackKv& args, Stream stream);

struct MuseGlimmerAttn {
    const uint16_t* q = nullptr;
    const uint16_t* k_new = nullptr;
    const uint16_t* v_new = nullptr;
    const uint16_t* k_cache = nullptr;
    const uint16_t* v_cache = nullptr;
    const uint16_t* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    uint16_t* out = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int32_t* pos0_dev = nullptr;
    int window = 0;
    int cache_capacity_tokens = 0;
    bool ring_cache = false;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    bool new_in_cache = false;
    float scale = 0.0f;
    int splits = 1;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MuseGlimmerAttn>);
static_assert(!std::is_polymorphic_v<MuseGlimmerAttn>);

inline constexpr std::size_t muse_glimmer_attn_scratch_bytes(int tokens, int splits) noexcept {
    if (tokens <= 0 || splits <= 1) return 0;
    const std::size_t rows = static_cast<std::size_t>(splits) * static_cast<std::size_t>(tokens) *
                             static_cast<std::size_t>(k_muse_glimmer_q_heads);
    return rows * (static_cast<std::size_t>(k_muse_glimmer_head_dim) * sizeof(float) +
                   2 * sizeof(float));
}

inline constexpr int muse_glimmer_choose_splits(int tokens, int64_t max_keys) noexcept {
    if (tokens <= 0 || max_keys <= 0 || tokens > 8 || max_keys < 128) return 1;
    const int useful = static_cast<int>((max_keys + 127) / 128);
    const int splits = useful < 64 ? useful : 64;
    return splits > 1 ? splits : 1;
}

void muse_glimmer_attn(const MuseGlimmerAttn& args, Stream stream);

}
