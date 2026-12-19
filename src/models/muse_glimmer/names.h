#pragma once

#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {

inline constexpr int k_mg_layers = 52;
inline constexpr int k_mg_hidden = 6656;
inline constexpr int k_mg_inter = 19968;
inline constexpr int k_mg_vocab = 202048;
inline constexpr int k_mg_q_heads = 32;
inline constexpr int k_mg_kv_heads = 2;
inline constexpr int k_mg_head_dim = 128;
inline constexpr int k_mg_q_dim = k_mg_q_heads * k_mg_head_dim;
inline constexpr int k_mg_kv_dim = k_mg_kv_heads * k_mg_head_dim;
inline constexpr int k_mg_sliding_window = 2048;
inline constexpr int k_mg_max_position_embeddings = 1048576;
inline constexpr float k_mg_rope_theta = 500000.0f;
inline constexpr float k_mg_rms_norm_eps = 1e-5f;
inline constexpr float k_mg_post_norm_eps = 1e-8f;
inline constexpr float k_mg_qk_scale_factor = 3.87f;
inline constexpr float k_mg_output_multiplier = 0.19611613513818404f;
inline constexpr float k_mg_final_logit_softcapping = 20.0f;
inline constexpr std::string_view k_mg_gguf_arch = "muse-glimmer";

enum class TensorRole : uint8_t {
    embed = 0,
    final_norm,
    lm_head,
    attn_norm,
    attn_q,
    attn_k,
    attn_v,
    attn_output,
    attn_gate,
    attn_q_norm,
    attn_k_norm,
    post_attention_norm,
    ffn_norm,
    ffn_gate,
    ffn_up,
    ffn_down,
    post_ffw_norm,
    count,
};

inline constexpr std::size_t k_mg_role_count = static_cast<std::size_t>(TensorRole::count);

constexpr bool is_layer_role(TensorRole role) noexcept {
    return static_cast<uint8_t>(role) >= static_cast<uint8_t>(TensorRole::attn_norm) &&
           static_cast<uint8_t>(role) < static_cast<uint8_t>(TensorRole::count);
}

constexpr bool is_norm_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::final_norm:
        case TensorRole::attn_norm:
        case TensorRole::attn_q_norm:
        case TensorRole::attn_k_norm:
        case TensorRole::post_attention_norm:
        case TensorRole::ffn_norm:
        case TensorRole::post_ffw_norm:
            return true;
        default:
            return false;
    }
}

constexpr bool is_synthesized_safetensors_role(TensorRole role) noexcept {
    return role == TensorRole::attn_q_norm || role == TensorRole::attn_k_norm;
}

std::string_view role_name(TensorRole role) noexcept;
std::string gguf_tensor_name(TensorRole role, int layer = -1);
std::string safetensors_tensor_name(TensorRole role, int layer = -1);
std::string canonical_tensor_name(TensorRole role, int layer = -1);

struct TensorIdentity {
    TensorRole role = TensorRole::embed;
    int layer = -1;

    constexpr bool operator==(const TensorIdentity&) const noexcept = default;
};

std::optional<TensorIdentity> parse_gguf_tensor_name(std::string_view name);
std::optional<TensorIdentity> parse_safetensors_tensor_name(std::string_view name);
std::optional<TensorIdentity> parse_canonical_tensor_name(std::string_view name);

struct TensorSpec {
    TensorRole role = TensorRole::embed;
    int layer = -1;
    bool is_vector = false;
    int rows = 0;
    int cols = 0;
};

TensorSpec tensor_spec(TensorRole role, int layer = -1);
std::vector<int64_t> expected_raw_shape(TensorRole role, int layer, weights::Container container);
std::vector<TensorSpec> expected_tensors(weights::Container container);
std::size_t expected_tensor_count(weights::Container container) noexcept;

bool is_ignored_multimodal_tensor(std::string_view name) noexcept;

constexpr std::array<uint8_t, k_mg_layers> default_sliding_pattern() noexcept {
    std::array<uint8_t, k_mg_layers> out{};
    for (int i = 0; i < k_mg_layers; ++i) out[static_cast<std::size_t>(i)] = (i % 4) != 3 ? 1 : 0;
    return out;
}

}  // namespace seppia::models::muse_glimmer
