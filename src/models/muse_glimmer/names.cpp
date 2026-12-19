#include "models/muse_glimmer/names.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

struct RoleEntry {
    TensorRole role;
    std::string_view name;
    std::string_view gguf_global;
    std::string_view gguf_suffix;
    std::string_view st_global;
    std::string_view st_suffix;
    bool is_vector;
    int rows;
    int cols;
};

using R = TensorRole;

inline constexpr auto k_roles = std::to_array<RoleEntry>({
    {R::embed, "embed", "token_embd.weight", {}, "model.language_model.embed_tokens.weight", {}, false,
     k_mg_vocab, k_mg_hidden},
    {R::final_norm, "final_norm", "output_norm.weight", {}, "model.language_model.norm.weight", {}, true,
     k_mg_hidden, 0},
    {R::lm_head, "lm_head", "output.weight", {}, "lm_head.weight", {}, false, k_mg_vocab, k_mg_hidden},
    {R::attn_norm, "attn_norm", {}, "attn_norm.weight", {}, "input_layernorm.weight", true, k_mg_hidden, 0},
    {R::attn_q, "attn_q", {}, "attn_q.weight", {}, "self_attn.q_proj.weight", false, k_mg_q_dim, k_mg_hidden},
    {R::attn_k, "attn_k", {}, "attn_k.weight", {}, "self_attn.k_proj.weight", false, k_mg_kv_dim, k_mg_hidden},
    {R::attn_v, "attn_v", {}, "attn_v.weight", {}, "self_attn.v_proj.weight", false, k_mg_kv_dim, k_mg_hidden},
    {R::attn_output, "attn_output", {}, "attn_output.weight", {}, "self_attn.o_proj.weight", false,
     k_mg_hidden, k_mg_q_dim},
    {R::attn_gate, "attn_gate", {}, "attn_gate.weight", {}, "self_attn.gate_proj.weight", false,
     k_mg_q_dim, k_mg_hidden},
    {R::attn_q_norm, "attn_q_norm", {}, "attn_q_norm.weight", {}, {}, true, k_mg_head_dim, 0},
    {R::attn_k_norm, "attn_k_norm", {}, "attn_k_norm.weight", {}, {}, true, k_mg_head_dim, 0},
    {R::post_attention_norm, "post_attention_norm", {}, "post_attention_norm.weight", {},
     "post_attention_layernorm.weight", true, k_mg_hidden, 0},
    {R::ffn_norm, "ffn_norm", {}, "ffn_norm.weight", {}, "pre_feedforward_layernorm.weight", true,
     k_mg_hidden, 0},
    {R::ffn_gate, "ffn_gate", {}, "ffn_gate.weight", {}, "mlp.gate_proj.weight", false, k_mg_inter,
     k_mg_hidden},
    {R::ffn_up, "ffn_up", {}, "ffn_up.weight", {}, "mlp.up_proj.weight", false, k_mg_inter, k_mg_hidden},
    {R::ffn_down, "ffn_down", {}, "ffn_down.weight", {}, "mlp.down_proj.weight", false, k_mg_hidden,
     k_mg_inter},
    {R::post_ffw_norm, "post_ffw_norm", {}, "post_ffw_norm.weight", {},
     "post_feedforward_layernorm.weight", true, k_mg_hidden, 0},
});

const RoleEntry& role_entry(TensorRole role) {
    for (const RoleEntry& e : k_roles) {
        if (e.role == role) return e;
    }
    throw std::out_of_range("muse-glimmer: invalid TensorRole");
}

std::optional<int> parse_layer_index(std::string_view s) {
    if (s.empty() || s.size() > 2) return std::nullopt;
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + (c - '0');
    }
    if (v < 0 || v >= k_mg_layers) return std::nullopt;
    return v;
}

std::optional<TensorRole> role_from_name(std::string_view name) {
    for (const RoleEntry& e : k_roles) {
        if (e.name == name) return e.role;
    }
    return std::nullopt;
}

std::optional<TensorRole> gguf_suffix_role(std::string_view suffix) {
    for (const RoleEntry& e : k_roles) {
        if (!e.gguf_suffix.empty() && e.gguf_suffix == suffix) return e.role;
    }
    return std::nullopt;
}

std::optional<TensorRole> st_suffix_role(std::string_view suffix) {
    for (const RoleEntry& e : k_roles) {
        if (!e.st_suffix.empty() && e.st_suffix == suffix) return e.role;
    }
    return std::nullopt;
}

void require_layer(int layer) {
    if (layer < 0 || layer >= k_mg_layers) {
        throw std::out_of_range("muse-glimmer: layer index out of range: " + std::to_string(layer));
    }
}

std::string layer_prefix_gguf(int layer) { return "blk." + std::to_string(layer) + "."; }
std::string layer_prefix_st(int layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".";
}

}  // namespace

std::string_view role_name(TensorRole role) noexcept {
    for (const RoleEntry& e : k_roles) {
        if (e.role == role) return e.name;
    }
    return "invalid";
}

std::string gguf_tensor_name(TensorRole role, int layer) {
    const RoleEntry& e = role_entry(role);
    if (is_layer_role(role)) {
        require_layer(layer);
        if (e.gguf_suffix.empty()) return {};
        return layer_prefix_gguf(layer) + std::string(e.gguf_suffix);
    }
    return std::string(e.gguf_global);
}

std::string safetensors_tensor_name(TensorRole role, int layer) {
    const RoleEntry& e = role_entry(role);
    if (is_layer_role(role)) {
        require_layer(layer);
        if (e.st_suffix.empty()) return {};
        return layer_prefix_st(layer) + std::string(e.st_suffix);
    }
    return std::string(e.st_global);
}

std::string canonical_tensor_name(TensorRole role, int layer) {
    const RoleEntry& e = role_entry(role);
    if (is_layer_role(role)) {
        require_layer(layer);
        return "layer." + std::to_string(layer) + "." + std::string(e.name);
    }
    return std::string(e.name);
}

std::optional<TensorIdentity> parse_gguf_tensor_name(std::string_view name) {
    for (const RoleEntry& e : k_roles) {
        if (!e.gguf_global.empty() && name == e.gguf_global) return TensorIdentity{e.role, -1};
    }
    if (!name.starts_with("blk.")) return std::nullopt;
    name.remove_prefix(4);
    const std::size_t dot = name.find('.');
    if (dot == std::string_view::npos) return std::nullopt;
    const auto layer = parse_layer_index(name.substr(0, dot));
    if (!layer) return std::nullopt;
    const auto role = gguf_suffix_role(name.substr(dot + 1));
    if (!role) return std::nullopt;
    return TensorIdentity{*role, *layer};
}

std::optional<TensorIdentity> parse_safetensors_tensor_name(std::string_view name) {
    for (const RoleEntry& e : k_roles) {
        if (!e.st_global.empty() && name == e.st_global) return TensorIdentity{e.role, -1};
    }
    if (name == "model.embed_tokens.weight") return TensorIdentity{TensorRole::embed, -1};
    if (name == "model.norm.weight") return TensorIdentity{TensorRole::final_norm, -1};

    constexpr std::string_view k_pfx = "model.language_model.layers.";
    constexpr std::string_view k_alt = "model.layers.";
    std::string_view rest;
    if (name.starts_with(k_pfx)) {
        rest = name.substr(k_pfx.size());
    } else if (name.starts_with(k_alt)) {
        rest = name.substr(k_alt.size());
    } else {
        return std::nullopt;
    }
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos) return std::nullopt;
    const auto layer = parse_layer_index(rest.substr(0, dot));
    if (!layer) return std::nullopt;
    const auto role = st_suffix_role(rest.substr(dot + 1));
    if (!role) return std::nullopt;
    return TensorIdentity{*role, *layer};
}

std::optional<TensorIdentity> parse_canonical_tensor_name(std::string_view name) {
    if (!name.starts_with("layer.")) {
        const auto role = role_from_name(name);
        if (!role || is_layer_role(*role)) return std::nullopt;
        return TensorIdentity{*role, -1};
    }
    name.remove_prefix(6);
    const std::size_t dot = name.find('.');
    if (dot == std::string_view::npos) return std::nullopt;
    const auto layer = parse_layer_index(name.substr(0, dot));
    if (!layer) return std::nullopt;
    const auto role = role_from_name(name.substr(dot + 1));
    if (!role || !is_layer_role(*role)) return std::nullopt;
    return TensorIdentity{*role, *layer};
}

TensorSpec tensor_spec(TensorRole role, int layer) {
    const RoleEntry& e = role_entry(role);
    if (is_layer_role(role)) {
        require_layer(layer);
    } else {
        layer = -1;
    }
    return TensorSpec{role, layer, e.is_vector, e.rows, e.cols};
}

std::vector<int64_t> expected_raw_shape(TensorRole role, int layer, weights::Container container) {
    const TensorSpec s = tensor_spec(role, layer);
    if (s.is_vector) return {s.rows};
    if (container == weights::Container::gguf) return {s.cols, s.rows};
    return {s.rows, s.cols};
}

std::vector<TensorSpec> expected_tensors(weights::Container container) {
    std::vector<TensorSpec> out;
    out.reserve(expected_tensor_count(container));
    const bool include_qk_norm = container == weights::Container::gguf;
    for (const RoleEntry& e : k_roles) {
        if (is_layer_role(e.role)) {
            if (!include_qk_norm && is_synthesized_safetensors_role(e.role)) continue;
            for (int layer = 0; layer < k_mg_layers; ++layer) {
                out.push_back(TensorSpec{e.role, layer, e.is_vector, e.rows, e.cols});
            }
        } else {
            out.push_back(TensorSpec{e.role, -1, e.is_vector, e.rows, e.cols});
        }
    }
    return out;
}

std::size_t expected_tensor_count(weights::Container container) noexcept {
    const std::size_t globals = 3;
    const std::size_t per_layer = container == weights::Container::gguf ? 14 : 12;
    return globals + static_cast<std::size_t>(k_mg_layers) * per_layer;
}

bool is_ignored_multimodal_tensor(std::string_view name) noexcept {
    return name.starts_with("model.vision_tower.") || name.starts_with("model.vision_adapter.") ||
           name.starts_with("model.vision_projection.");
}

}  // namespace seppia::models::muse_glimmer
