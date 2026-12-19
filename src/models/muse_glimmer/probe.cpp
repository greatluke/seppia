#include "models/muse_glimmer/probe.h"

#include "core/gguf.h"
#include "models/common/footprint_helpers.h"
#include "models/common/probe_helpers.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/prompt.h"
#include "models/muse_glimmer/vision_config.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <optional>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

bool contains_ci(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (haystack.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < needle.size(); ++j) {
            char a = haystack[i + j];
            char b = needle[j];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("muse-glimmer") != std::string_view::npos ||
           lower_arch.find("muse_glimmer") != std::string_view::npos ||
           lower_arch.find("museglimmer") != std::string_view::npos;
}

bool matches_json_arch(const nlohmann::json& j) noexcept {
    if (!j.is_object()) return false;
    if (const auto it = j.find("model_type"); it != j.end() && it->is_string()) {
        if (contains_ci(it->get_ref<const std::string&>(), "muse_glimmer") ||
            contains_ci(it->get_ref<const std::string&>(), "muse-glimmer")) {
            return true;
        }
    }
    if (const auto it = j.find("architectures"); it != j.end() && it->is_array()) {
        for (const auto& item : *it) {
            if (item.is_string() &&
                contains_ci(item.get_ref<const std::string&>(), "museglimmer")) {
                return true;
            }
        }
    }
    return false;
}

bool matches_json(const JsonProbeView& view) noexcept {
    return matches_json_arch(view.root) || matches_json_arch(view.text);
}

ModelConfig default_config() noexcept { return ModelConfig::muse_glimmer_15_30b(); }

Sampling muse_default_sampling() noexcept {
    Sampling s{};
    s.temperature = 1.0f;
    s.top_p = 0.95f;
    s.top_k = 64;
    return s;
}

uint64_t count_mask_bits(uint64_t mask, int num_layers) noexcept {
    uint64_t count = 0;
    for (int l = 0; l < num_layers && l < 64; ++l) {
        if (((mask >> l) & 1ULL) != 0) ++count;
    }
    return count;
}

uint64_t json_layer_types_mask(const nlohmann::json& text, int num_layers) {
    const auto it = text.find("layer_types");
    if (it == text.end()) return 0;
    if (!it->is_array()) throw std::invalid_argument("muse_glimmer: layer_types must be an array");
    if (static_cast<int>(it->size()) != num_layers) {
        throw std::invalid_argument("muse_glimmer: layer_types length mismatch");
    }
    if (num_layers > 64) throw std::invalid_argument("muse_glimmer: too many layers");
    uint64_t mask = 0;
    for (int l = 0; l < num_layers; ++l) {
        const auto& entry = (*it)[static_cast<std::size_t>(l)];
        if (!entry.is_string()) {
            throw std::invalid_argument("muse_glimmer: non-string layer_types entry");
        }
        const std::string& type = entry.get_ref<const std::string&>();
        if (type == "full_attention" || type == "full") {
            mask |= (uint64_t{1} << l);
        } else if (type == "sliding_attention" || type == "window_attention" ||
                   type == "local_attention" || type == "sliding") {
        } else {
            throw std::invalid_argument("muse_glimmer: unsupported layer type '" + type + "'");
        }
    }
    return mask;
}

uint64_t json_no_rope_mask(const nlohmann::json& text, int num_layers, bool& present) {
    present = false;
    const auto it = text.find("layer_rope_theta");
    if (it == text.end()) return 0;
    if (!it->is_array()) {
        throw std::invalid_argument("muse_glimmer: layer_rope_theta must be an array");
    }
    if (static_cast<int>(it->size()) != num_layers) {
        throw std::invalid_argument("muse_glimmer: layer_rope_theta length mismatch");
    }
    if (num_layers > 64) throw std::invalid_argument("muse_glimmer: too many layers");
    present = true;
    uint64_t mask = 0;
    for (int l = 0; l < num_layers; ++l) {
        const auto& entry = (*it)[static_cast<std::size_t>(l)];
        if (!entry.is_number()) {
            throw std::invalid_argument("muse_glimmer: non-numeric layer_rope_theta entry");
        }
        if (!(entry.get<double>() > 0.0)) mask |= (uint64_t{1} << l);
    }
    return mask;
}

uint64_t gguf_full_mask(const gguf::File& file, std::string_view pfx, int num_layers,
                        bool& present) {
    present = false;
    if (pfx.empty()) return 0;
    const std::string key = std::string(pfx) + "attention.sliding_window_pattern";
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return 0;
    const auto* bits = std::get_if<std::vector<bool>>(&arr->data);
    if (bits == nullptr || static_cast<int>(bits->size()) != num_layers) {
        throw std::invalid_argument("muse_glimmer: invalid " + key);
    }
    if (num_layers > 64) throw std::invalid_argument("muse_glimmer: too many layers");
    present = true;
    uint64_t mask = 0;
    for (int l = 0; l < num_layers; ++l) {
        if (!(*bits)[static_cast<std::size_t>(l)]) mask |= (uint64_t{1} << l);
    }
    return mask;
}

void finalize_masks(ModelConfig& cfg) {
    if (cfg.full_layer_mask != 0) {
        cfg.full_visits = static_cast<int>(count_mask_bits(cfg.full_layer_mask, cfg.num_layers));
    }
    cfg.sliding_visits = cfg.num_layers - cfg.full_visits;
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.qk_scale_factor = json_float(text, "qk_scale_factor", cfg.qk_scale_factor);
    cfg.output_multiplier = json_float(text, "output_multiplier", cfg.output_multiplier);
    cfg.post_norm_eps = json_float(text, "post_norm_eps", cfg.post_norm_eps);
    const float softcap_text = json_float(text, "final_logit_softcapping", cfg.final_logit_softcap);
    cfg.final_logit_softcap =
        json_float(root, "final_logit_softcapping", json_float(text, "final_logit_softcap", softcap_text));
    cfg.max_position_embeddings =
        json_int(text, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.vision_image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", cfg.vision_image_token_id));
    cfg.vision_video_token_id =
        json_int(root, "video_token_id", json_int(text, "video_token_id", cfg.vision_video_token_id));

    const uint64_t full_mask = json_layer_types_mask(text, cfg.num_layers);
    bool has_rope_theta = false;
    const uint64_t no_rope_mask = json_no_rope_mask(text, cfg.num_layers, has_rope_theta);
    if (full_mask != 0) cfg.full_layer_mask = full_mask;
    if (has_rope_theta) {
        cfg.no_rope_layer_mask = no_rope_mask;
        if (text.find("layer_types") == text.end() && no_rope_mask != 0) {
            cfg.full_layer_mask = no_rope_mask;
        }
    } else if (cfg.full_layer_mask != 0) {
        cfg.no_rope_layer_mask = cfg.full_layer_mask;
    }
    finalize_standard_transformer(&view, cfg);
    finalize_masks(cfg);
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    cfg.qk_scale_factor =
        gguf_float(file, pfx, "qk_scale_factor",
                   gguf_float(file, pfx, "attention.qk_scale_factor", cfg.qk_scale_factor));
    cfg.output_multiplier = gguf_float(file, pfx, "logit_scale", cfg.output_multiplier);
    cfg.final_logit_softcap =
        gguf_float(file, pfx, "final_logit_softcapping", cfg.final_logit_softcap);
    cfg.post_norm_eps =
        gguf_float(file, pfx, "post_norm_eps",
                   gguf_float(file, pfx, "attention.post_norm_eps", cfg.post_norm_eps));
    cfg.max_position_embeddings =
        gguf_int(file, pfx, "context_length", cfg.max_position_embeddings);

    bool has_pattern = false;
    const uint64_t full_mask = gguf_full_mask(file, pfx, cfg.num_layers, has_pattern);
    if (has_pattern) {
        cfg.full_layer_mask = full_mask;
        cfg.no_rope_layer_mask = full_mask;
    } else if (cfg.full_layer_mask != 0) {
        cfg.no_rope_layer_mask = cfg.full_layer_mask;
    }
    finalize_standard_transformer(nullptr, cfg);
    finalize_masks(cfg);
}

gpu::ModelFootprint probe_footprint(const FootprintProbeInput& in) {
    const ModelConfig cfg = in.config.hidden > 0 ? in.config : default_config();
    std::optional<std::filesystem::path> vision_path = in.vision_path;
    if ((!vision_path.has_value() || vision_path->empty()) &&
        in.profile.vision_mode != gpu::VisionMode::off && !in.model_path.empty()) {
        std::error_code ec;
        const std::filesystem::path dir =
            std::filesystem::is_directory(in.model_path, ec) ? in.model_path
                                                              : in.model_path.parent_path();
        auto scan = [&](const std::filesystem::path& d) -> std::optional<std::filesystem::path> {
            std::error_code e2;
            if (d.empty() || !std::filesystem::is_directory(d, e2)) return std::nullopt;
            std::vector<std::filesystem::path> matches;
            for (const auto& entry : std::filesystem::directory_iterator(d, e2)) {
                if (e2 || !entry.is_regular_file(e2)) continue;
                std::string name = entry.path().filename().string();
                for (char& c : name) {
                    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                }
                if (name.find("mmproj") != std::string::npos && name.size() > 5 &&
                    name.compare(name.size() - 5, 5, ".gguf") == 0) {
                    matches.push_back(entry.path());
                }
            }
            if (matches.empty()) return std::nullopt;
            std::sort(matches.begin(), matches.end());
            return matches.front();
        };
        if (auto found = scan(dir)) vision_path = *found;
        else if (dir.has_parent_path()) {
            if (auto found = scan(dir.parent_path())) vision_path = *found;
        }
    }
    gpu::ModelFootprint fp = probe_standard_footprint(
        in.model_path, cfg, in.profile, in.loras, vision_path, in.ple_path, in.drafter_path,
        in.has_drafter, in.use_pruned_unembed);
    if (vision_path.has_value() && !vision_path->empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(*vision_path, ec) && !ec) {
            const int req_chunk = in.profile.prefill_chunk_tokens > 0
                                      ? in.profile.prefill_chunk_tokens
                                      : vision_cfg::k_max_image_tokens;
            const int vmax = std::clamp(std::min(vision_cfg::k_max_image_tokens, req_chunk), 1,
                                        vision_cfg::k_max_image_tokens);
            const std::size_t workspace =
                vision_cfg::k_workspace_bytes_per_token * static_cast<std::size_t>(vmax) +
                (std::size_t{64} << 20);
            fp.vision_bytes = vision_cfg::k_bf16_weight_bytes;
            fp.vision_dynamic_peak_bytes = fp.vision_bytes + workspace;
            fp.prefill_peak_bytes = std::max(fp.prefill_peak_bytes, workspace);
        }
    }
    constexpr std::size_t k_drafter_workspace_bytes = std::size_t{64} << 20;
    if (in.has_drafter && in.drafter_path.has_value() && !in.drafter_path->empty() &&
        fp.drafter_bytes > 0) {
        fp.drafter_bytes += k_drafter_workspace_bytes;
    }
    fp.supports_nvme_experts = false;
    // The current text-only runtime keeps the embedding table on-device as raw Q4_K and
    // repacks every other dense quantized matrix to s8tc_16x32 (no FP8 repack/pruned-unembed).
    fp.static_dense_bytes += fp.embed_bytes;
    fp.embed_bytes = 0;
    fp.pruned_unembed_bytes = 0;
    if (!in.model_path.empty() && in.model_path.extension() == ".gguf") {
        const std::size_t q_dim =
            static_cast<std::size_t>(cfg.q_heads) * static_cast<std::size_t>(cfg.head_dim);
        const std::size_t kv_dim =
            static_cast<std::size_t>(cfg.kv_heads) * static_cast<std::size_t>(cfg.head_dim);
        const std::size_t inter = static_cast<std::size_t>(std::max(0, cfg.inter_size));
        const std::size_t hidden = static_cast<std::size_t>(cfg.hidden);
        const std::size_t per_layer_elems = (3u * q_dim + 2u * kv_dim + 3u * inter) * hidden;
        const std::size_t dense_elems =
            static_cast<std::size_t>(cfg.num_layers) * per_layer_elems +
            static_cast<std::size_t>(cfg.vocab_size) * hidden;
        fp.static_dense_bytes += dense_elems / 16u;
    }
    fp.has_lowbit_gguf_dense = false;
    fp.has_gguf_quant_dense = false;
    fp.dense_fp8_repack_delta_bytes = 0;
    // BF16 KV only: 13 full-attention layers keep a linear paged cache
    // (2 * 2 KV heads * 128 dim * 2 bytes = 1024 bytes/token/layer = 13312 bytes/token),
    // while 39 sliding-window layers keep a fixed 2048-token ring cache per layer.
    fp.kv_by_format.fill(gpu::KvFormatFootprint{});
    constexpr std::size_t k_muse_kv_bytes_per_token = 13u * 1024u;
    constexpr std::size_t k_muse_ring_bytes = 39u * 1024u * 2048u;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)] = gpu::KvFormatFootprint{
        .page_tokens = 1,
        .bytes_per_page = k_muse_kv_bytes_per_token,
        .fixed_bytes = k_muse_ring_bytes,
    };
    fp.default_kv_format = kv::Format::bf16;
    fp.prefer_default_kv_format = true;
    fp.kv_fallback.fill(kv::Format::bf16);
    return fp;
}

}  // namespace

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::muse_glimmer,
        .name = "muse_glimmer",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_footprint,
        .matches_json = &matches_json,
        .default_sampling = &muse_default_sampling,
    };
    return k_family;
}

}  // namespace seppia::models::muse_glimmer
