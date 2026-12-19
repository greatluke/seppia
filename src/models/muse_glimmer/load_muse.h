#pragma once

#include "core/checkpoint.h"
#include "models/muse_glimmer/names.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {

enum class QkLayout : uint8_t {
    rotate_half = 0,
    interleaved = 1,
};

const char* name_of(QkLayout layout) noexcept;

struct MuseGlimmerConfig {
    int hidden_size = k_mg_hidden;
    int intermediate_size = k_mg_inter;
    int num_layers = k_mg_layers;
    int num_attention_heads = k_mg_q_heads;
    int num_key_value_heads = k_mg_kv_heads;
    int head_dim = k_mg_head_dim;
    int vocab_size = k_mg_vocab;
    int sliding_window = k_mg_sliding_window;
    int max_position_embeddings = k_mg_max_position_embeddings;
    float rms_norm_eps = k_mg_rms_norm_eps;
    float post_norm_eps = k_mg_post_norm_eps;
    float rope_theta = k_mg_rope_theta;
    float qk_scale_factor = k_mg_qk_scale_factor;
    float output_multiplier = k_mg_output_multiplier;
    float final_logit_softcapping = k_mg_final_logit_softcapping;
    bool tie_word_embeddings = false;
    bool embed_norm_weightless = true;
    bool qk_scale_folded_into_q_norm = false;
    QkLayout qk_layout = QkLayout::rotate_half;
    std::array<uint8_t, k_mg_layers> layer_is_sliding{};
    std::array<uint8_t, k_mg_layers> layer_uses_rope{};

    MuseGlimmerConfig() noexcept;

    bool is_sliding(int layer) const noexcept;
    bool uses_rope(int layer) const noexcept;
    int q_dim() const noexcept { return num_attention_heads * head_dim; }
    int kv_dim() const noexcept { return num_key_value_heads * head_dim; }
    int sliding_layer_count() const noexcept;
    int full_layer_count() const noexcept;

    static MuseGlimmerConfig muse_glimmer_15_30b_defaults() noexcept;
};

struct NormWeight {
    const void* data = nullptr;
    int elems = 0;
    weights::Storage storage = weights::Storage::f32;
    float eps = k_mg_rms_norm_eps;
    bool add_one = false;
    bool synthesized = false;
    bool weightless = false;
};

struct LayerWeights {
    NormWeight attn_norm;
    NormWeight attn_q_norm;
    NormWeight attn_k_norm;
    NormWeight post_attention_norm;
    NormWeight ffn_norm;
    NormWeight post_ffw_norm;
    weights::Dense attn_q;
    weights::Dense attn_k;
    weights::Dense attn_v;
    weights::Dense attn_output;
    weights::Dense attn_gate;
    weights::Dense ffn_gate;
    weights::Dense ffn_up;
    weights::Dense ffn_down;
};

struct MuseGlimmerWeights {
    MuseGlimmerConfig config;
    weights::Container container = weights::Container::gguf;
    std::filesystem::path source_path;
    weights::Dense embed;
    NormWeight embed_norm;
    NormWeight final_norm;
    weights::Dense lm_head;
    std::array<LayerWeights, k_mg_layers> layers{};
};

struct LoadOptions {
    bool reject_unexpected = true;
    bool allow_multimodal_vision_tensors = true;
};

struct ValidationReport {
    bool ok = false;
    MuseGlimmerConfig config;
    std::size_t expected_count = 0;
    std::size_t matched_count = 0;
    std::size_t ignored_count = 0;
    std::vector<std::string> errors;
    std::vector<std::string> missing;
    std::vector<std::string> unexpected;
    std::vector<std::string> shape_errors;
    std::vector<std::string> dtype_errors;
    std::vector<std::string> ignored;
    std::map<weights::Storage, std::size_t> storage_counts;
};

MuseGlimmerConfig parse_gguf_config(const gguf::File& file);
ValidationReport validate_muse_glimmer(const checkpoint::Bundle& bundle,
                                       const LoadOptions& options = {});
MuseGlimmerWeights load_muse_glimmer(const checkpoint::Bundle& bundle,
                                     const LoadOptions& options = {});

}  // namespace seppia::models::muse_glimmer
