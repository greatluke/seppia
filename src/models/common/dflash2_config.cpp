#include "models/common/dflash2.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::dflash2 {
namespace {

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch == "DFlash2DraftModel" || arch == "DFlash2BeamDraftModel" ||
           arch == "MiniMaxDFlash2DraftModel";
}

template <class T>
T json_opt(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    return it->get<T>();
}

std::string dflash_gguf_key(std::string_view suffix) {
    return std::string("dflash.") + std::string(suffix);
}

int gguf_to_int(int64_t value, std::string_view key) {
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("dflash2 gguf: metadata key '" + std::string(key) +
                                 "' is out of int range");
    }
    return static_cast<int>(value);
}

int require_gguf_int(const gguf::File& file, std::string_view suffix) {
    const std::string key = dflash_gguf_key(suffix);
    const auto value = file.kv_i64(key);
    if (!value.has_value()) {
        throw std::runtime_error("dflash2 gguf: missing or non-integer metadata key '" + key +
                                 "'");
    }
    return gguf_to_int(*value, key);
}

std::optional<int> optional_gguf_int(const gguf::File& file, std::string_view suffix) {
    const std::string key = dflash_gguf_key(suffix);
    const auto value = file.kv_i64(key);
    if (!value.has_value()) return std::nullopt;
    return gguf_to_int(*value, key);
}

std::optional<float> optional_gguf_float(const gguf::File& file, std::string_view suffix) {
    const std::string key = dflash_gguf_key(suffix);
    const auto value = file.kv_f64(key);
    if (!value.has_value()) return std::nullopt;
    return static_cast<float>(*value);
}

std::vector<int64_t> gguf_int_array(const gguf::Array& arr, std::string_view key) {
    std::vector<int64_t> out;
    auto push_signed = [&](auto values) {
        out.reserve(values.size());
        for (const auto& v : values) out.push_back(static_cast<int64_t>(v));
    };
    auto push_unsigned = [&](auto values) {
        out.reserve(values.size());
        for (const auto& v : values) {
            if (static_cast<uint64_t>(v) >
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("dflash2 gguf: metadata array '" + std::string(key) +
                                         "' overflows int64");
            }
            out.push_back(static_cast<int64_t>(v));
        }
    };
    if (const auto* v = std::get_if<std::vector<int8_t>>(&arr.data)) push_signed(*v);
    else if (const auto* v = std::get_if<std::vector<int16_t>>(&arr.data)) push_signed(*v);
    else if (const auto* v = std::get_if<std::vector<int32_t>>(&arr.data)) push_signed(*v);
    else if (const auto* v = std::get_if<std::vector<int64_t>>(&arr.data)) push_signed(*v);
    else if (const auto* v = std::get_if<std::vector<uint8_t>>(&arr.data)) push_unsigned(*v);
    else if (const auto* v = std::get_if<std::vector<uint16_t>>(&arr.data)) push_unsigned(*v);
    else if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr.data)) push_unsigned(*v);
    else if (const auto* v = std::get_if<std::vector<uint64_t>>(&arr.data)) push_unsigned(*v);
    else {
        throw std::runtime_error("dflash2 gguf: metadata key '" + std::string(key) +
                                 "' is not an integer array");
    }
    return out;
}

std::vector<int> gguf_bool_array(const gguf::Array& arr, std::string_view key) {
    std::vector<int> out;
    auto push_bool = [&](auto values) {
        out.reserve(values.size());
        for (const auto& v : values) out.push_back(v ? 1 : 0);
    };
    if (const auto* v = std::get_if<std::vector<bool>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<uint8_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<int8_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<int16_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<int32_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<int64_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<uint16_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr.data)) push_bool(*v);
    else if (const auto* v = std::get_if<std::vector<uint64_t>>(&arr.data)) push_bool(*v);
    else {
        throw std::runtime_error("dflash2 gguf: metadata key '" + std::string(key) +
                                 "' is not a boolean/integer array");
    }
    return out;
}

bool is_dflash_gguf_file(const std::filesystem::path& path) {
    if (!checkpoint::is_gguf_file(path)) return false;
    try {
        const gguf::File file(path);
        if (const auto arch = file.kv_string("general.architecture")) {
            return *arch == "dflash";
        }
        return file.find_kv("dflash.block_count") != nullptr ||
               file.find_kv("dflash.selector_rank") != nullptr;
    } catch (...) {
        return false;
    }
}

std::optional<std::filesystem::path> find_dflash_gguf_in_dir(
    const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    if (dir.empty()) return std::nullopt;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return std::nullopt;
    std::vector<fs::path> candidates;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code file_ec;
        if (!it->is_regular_file(file_ec)) continue;
        const fs::path p = it->path();
        if (parse::ascii_lower(os::path_utf8(p.extension())) != ".gguf") continue;
        const std::string name = parse::ascii_lower(os::path_utf8(p.filename()));
        if (name.find("dflash") == std::string::npos) continue;
        if (is_dflash_gguf_file(p)) candidates.push_back(p);
    }
    if (candidates.empty()) return std::nullopt;
    std::sort(candidates.begin(), candidates.end(), [](const fs::path& a, const fs::path& b) {
        return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
    });
    return candidates.front();
}

}

int Config::effective_ring_slots(int max_ctx_tokens) const noexcept {
    const int base = std::max(max_ctx_tokens, block_size);
    if (use_sliding_window && sliding_window > 0) return sliding_window;
    return base;
}

void Config::validate() const {
    SEPPIA_CHECK(hidden_size > 0 && (hidden_size % 8) == 0,
                 "dflash2: hidden_size must be positive and divisible by 8");
    SEPPIA_CHECK(intermediate_size > 0, "dflash2: intermediate_size must be positive");
    SEPPIA_CHECK(num_layers > 0, "dflash2: num_layers must be positive");
    SEPPIA_CHECK(num_attention_heads > 0 && num_kv_heads > 0 &&
                     (num_attention_heads % num_kv_heads) == 0,
                 "dflash2: invalid attention head counts");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128,
                 "dflash2: head_dim must be 64 or 128");
    SEPPIA_CHECK(vocab_size > 0, "dflash2: vocab_size must be positive");
    SEPPIA_CHECK(block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2: block_size out of supported range [2, 16]");
    SEPPIA_CHECK(mask_token_id >= 0 && mask_token_id < vocab_size,
                 "dflash2: mask_token_id out of vocab range");
    SEPPIA_CHECK(rms_norm_eps > 0.0f, "dflash2: rms_norm_eps must be positive");
    SEPPIA_CHECK(rope_theta > 1.0f, "dflash2: rope_theta must be > 1");
    SEPPIA_CHECK(!target_layer_ids.empty(), "dflash2: target_layer_ids must not be empty");
    for (int layer : target_layer_ids) {
        SEPPIA_CHECK(layer >= 0, "dflash2: target_layer_ids must be non-negative");
    }
    if (conv_kernel_size > 0) {
        SEPPIA_CHECK(conv_kernel_size <= k_max_conv_taps,
                     "dflash2: conv_kernel_size exceeds max supported taps");
        SEPPIA_CHECK(conv_group_size > 0 && (hidden_size % conv_group_size) == 0,
                     "dflash2: conv_group_size must divide hidden_size");
    }
    SEPPIA_CHECK(selector_rank > 0 && selector_rank <= k_max_selector_rank,
                 "dflash2: selector_rank out of supported range");
    SEPPIA_CHECK(selector_top_k >= 1 && selector_top_k <= k_max_top_k,
                 "dflash2: selector_top_k out of supported range");
}

Config parse_config_json(std::string_view json_text) {
    const nlohmann::json j = nlohmann::json::parse(json_text.begin(), json_text.end());
    Config cfg{};
    cfg.hidden_size = j.at("hidden_size").get<int>();
    cfg.intermediate_size = j.at("intermediate_size").get<int>();
    cfg.num_layers = j.at("num_hidden_layers").get<int>();
    cfg.num_attention_heads = j.at("num_attention_heads").get<int>();
    cfg.num_kv_heads = json_opt<int>(j, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim =
        json_opt<int>(j, "head_dim", cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.vocab_size = j.at("vocab_size").get<int>();
    cfg.num_target_layers = json_opt<int>(j, "num_target_layers", 0);
    cfg.sliding_window = json_opt<int>(j, "sliding_window", 0);
    cfg.use_sliding_window = json_opt<bool>(j, "use_sliding_window", cfg.sliding_window > 0);
    cfg.is_causal = json_opt<bool>(j, "is_causal", false);
    cfg.rms_norm_eps = json_opt<float>(j, "rms_norm_eps", 1e-6f);

    if (j.contains("rope_parameters") && j["rope_parameters"].is_object() &&
        j["rope_parameters"].contains("rope_theta") &&
        !j["rope_parameters"]["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    } else if (j.contains("rope_theta") && !j["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_theta"].get<float>();
    }

    const nlohmann::json& dc = j.at("dflash_config");
    cfg.block_size = json_opt<int>(dc, "block_size", json_opt<int>(j, "block_size", 8));
    cfg.mask_token_id = dc.at("mask_token_id").get<int32_t>();
    cfg.conv_kernel_size = json_opt<int>(dc, "conv_kernel_size", 0);
    cfg.conv_group_size = json_opt<int>(dc, "conv_group_size", 0);
    cfg.selector_rank = json_opt<int>(dc, "selector_rank", 0);
    cfg.selector_top_k = json_opt<int>(dc, "selector_top_k", 16);
    cfg.final_logit_softcapping = json_opt<float>(dc, "final_logit_softcapping", 0.0f);
    cfg.output_multiplier = json_opt<float>(dc, "output_multiplier", 1.0f);
    cfg.shift_label = json_opt<bool>(dc, "shift_label", false);
    cfg.valid_vocab_size = json_opt<int>(dc, "valid_vocab_size", 0);
    if (cfg.num_target_layers == 0) {
        cfg.num_target_layers = json_opt<int>(dc, "num_target_layers", 0);
    }
    const std::string mode =
        json_opt<std::string>(dc, "selector_softcap_mode", std::string("before_correction"));
    if (mode == "after_correction") {
        cfg.softcap_mode = SoftcapMode::after_correction;
    } else if (mode == "before_correction") {
        cfg.softcap_mode = SoftcapMode::before_correction;
    } else {
        throw std::invalid_argument("dflash2: unknown selector_softcap_mode: " + mode);
    }
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
        cfg.target_layer_ids = dc["target_layer_ids"].get<std::vector<int>>();
    }
    cfg.validate();
    return cfg;
}

Config parse_gguf_config(const gguf::File& file) {
    const auto arch = file.kv_string("general.architecture");
    if (!arch.has_value() || *arch != "dflash") {
        throw std::runtime_error("dflash2 gguf: general.architecture must be 'dflash'");
    }
    Config cfg{};
    cfg.hidden_size = require_gguf_int(file, "embedding_length");
    cfg.intermediate_size = require_gguf_int(file, "feed_forward_length");
    cfg.num_layers = require_gguf_int(file, "block_count");
    cfg.num_attention_heads = require_gguf_int(file, "attention.head_count");
    cfg.num_kv_heads = optional_gguf_int(file, "attention.head_count_kv")
                           .value_or(cfg.num_attention_heads);
    const auto key_length = optional_gguf_int(file, "attention.key_length");
    const auto value_length = optional_gguf_int(file, "attention.value_length");
    if (key_length.has_value() && value_length.has_value() &&
        *key_length != *value_length) {
        throw std::runtime_error(
            "dflash2 gguf: attention.key_length and attention.value_length differ");
    }
    cfg.head_dim = key_length.value_or(value_length.value_or(
        cfg.hidden_size / std::max(cfg.num_attention_heads, 1)));
    cfg.is_causal = file.kv_bool(dflash_gguf_key("attention.causal")).value_or(false);
    cfg.rms_norm_eps =
        optional_gguf_float(file, "attention.layer_norm_rms_epsilon").value_or(1e-6f);
    cfg.rope_theta = optional_gguf_float(file, "rope.freq_base").value_or(10000.0f);

    if (const auto vocab = file.kv_i64("dflash.vocab_size")) {
        cfg.vocab_size = gguf_to_int(*vocab, "dflash.vocab_size");
    } else if (const gguf::Array* tokens = file.kv_array("tokenizer.ggml.tokens");
               tokens != nullptr && tokens->size() > 0) {
        if (tokens->size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("dflash2 gguf: tokenizer.ggml.tokens count out of int range");
        }
        cfg.vocab_size = static_cast<int>(tokens->size());
    } else {
        throw std::runtime_error(
            "dflash2 gguf: missing vocab size (need dflash.vocab_size or tokenizer.ggml.tokens)");
    }

    if (const auto mask = file.kv_i64("tokenizer.ggml.mask_token_id")) {
        cfg.mask_token_id = gguf_to_int(*mask, "tokenizer.ggml.mask_token_id");
    } else if (const auto mask = file.kv_i64("dflash.mask_token_id")) {
        cfg.mask_token_id = gguf_to_int(*mask, "dflash.mask_token_id");
    } else {
        throw std::runtime_error("dflash2 gguf: missing tokenizer.ggml.mask_token_id");
    }

    cfg.block_size = require_gguf_int(file, "block_size");
    cfg.conv_kernel_size = optional_gguf_int(file, "conv_kernel_size").value_or(0);
    cfg.conv_group_size = optional_gguf_int(file, "conv_group_size").value_or(0);
    cfg.selector_rank = require_gguf_int(file, "selector_rank");
    cfg.selector_top_k = optional_gguf_int(file, "selector_top_k").value_or(16);
    cfg.sliding_window = optional_gguf_int(file, "attention.sliding_window").value_or(0);
    cfg.use_sliding_window = cfg.sliding_window > 0;

    if (const gguf::Array* pattern = file.kv_array("dflash.attention.sliding_window_pattern")) {
        const char* key = "dflash.attention.sliding_window_pattern";
        const std::vector<int> flags = gguf_bool_array(*pattern, key);
        if (static_cast<int>(flags.size()) != cfg.num_layers) {
            throw std::runtime_error(
                "dflash2 gguf: dflash.attention.sliding_window_pattern length mismatch");
        }
        bool any_sliding = false;
        bool any_full = false;
        for (int flag : flags) {
            if (flag != 0) any_sliding = true;
            else any_full = true;
        }
        if (any_sliding && any_full) {
            throw std::runtime_error(
                "dflash2 gguf: mixed sliding_window_pattern is not supported by dflash2");
        }
        cfg.use_sliding_window = any_sliding;
    }

    const std::vector<int> raw_targets = [&] {
        const std::string key = dflash_gguf_key("target_layers");
        const gguf::Array* arr = file.kv_array(key);
        if (arr == nullptr) {
            throw std::runtime_error("dflash2 gguf: missing metadata array '" + key + "'");
        }
        const std::vector<int64_t> values = gguf_int_array(*arr, key);
        std::vector<int> out;
        out.reserve(values.size());
        for (int64_t v : values) {
            if (v < 1 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error(
                    "dflash2 gguf: dflash.target_layers entries must be positive 1-based indices");
            }
            out.push_back(static_cast<int>(v) - 1);
        }
        return out;
    }();
    cfg.target_layer_ids = raw_targets;
    cfg.num_target_layers = optional_gguf_int(file, "num_target_layers").value_or(0);
    cfg.valid_vocab_size = optional_gguf_int(file, "valid_vocab_size").value_or(0);
    cfg.final_logit_softcapping =
        optional_gguf_float(file, "final_logit_softcapping").value_or(0.0f);
    if (const auto mult = optional_gguf_float(file, "output_multiplier"); mult.has_value()) {
        cfg.output_multiplier = *mult;
    } else if (const auto scale = optional_gguf_float(file, "logit_scale"); scale.has_value()) {
        cfg.output_multiplier = *scale;
    }
    if (const auto mode = file.kv_string("dflash.selector_softcap_mode")) {
        if (*mode == "after_correction") {
            cfg.softcap_mode = SoftcapMode::after_correction;
        } else if (*mode == "before_correction") {
            cfg.softcap_mode = SoftcapMode::before_correction;
        } else {
            throw std::invalid_argument("dflash2: unknown selector_softcap_mode: " +
                                        std::string(*mode));
        }
    } else if (const auto after =
                   file.kv_bool("dflash.selector_softcap_after_correction")) {
        cfg.softcap_mode =
            *after ? SoftcapMode::after_correction : SoftcapMode::before_correction;
    }
    cfg.shift_label = file.kv_bool("dflash.shift_label").value_or(false);
    cfg.validate();
    return cfg;
}

Config load_config(const std::filesystem::path& checkpoint_path) {
    std::error_code ec;
    if (checkpoint_path.empty() || !std::filesystem::exists(checkpoint_path, ec)) {
        throw std::runtime_error("dflash2: checkpoint path does not exist: " +
                                 os::path_utf8(checkpoint_path));
    }
    if (std::filesystem::is_directory(checkpoint_path, ec)) {
        const std::filesystem::path config_path = checkpoint_path / "config.json";
        if (!std::filesystem::is_regular_file(config_path, ec)) {
            throw std::runtime_error("dflash2: directory has no config.json: " +
                                     os::path_utf8(checkpoint_path));
        }
        return parse_config_json(os::read_text(config_path));
    }
    if (checkpoint::is_gguf_file(checkpoint_path)) {
        const gguf::File file(checkpoint_path);
        return parse_gguf_config(file);
    }
    return parse_config_json(os::read_text(checkpoint_path));
}

bool is_gguf_path(const std::filesystem::path& path) {
    return checkpoint::is_gguf_file(path);
}

std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return std::nullopt;
    std::filesystem::path dir = path;
    if (std::filesystem::is_regular_file(path, ec)) {
        dir = path.parent_path();
    }
    if (!std::filesystem::is_directory(dir, ec)) return std::nullopt;
    if (!std::filesystem::is_regular_file(dir / "config.json", ec)) return std::nullopt;
    return dir;
}

std::optional<std::filesystem::path> resolve_checkpoint_path(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec)) return std::nullopt;
    if (fs::is_regular_file(path, ec)) {
        if (is_gguf_path(path)) {
            if (is_dflash2_checkpoint(path)) return path;
            return std::nullopt;
        }
        if (const auto dir = resolve_checkpoint_dir(path);
            dir.has_value() && is_dflash2_checkpoint(*dir)) {
            return *dir;
        }
        return std::nullopt;
    }
    if (!fs::is_directory(path, ec)) return std::nullopt;
    if (const auto dir = resolve_checkpoint_dir(path);
        dir.has_value() && is_dflash2_checkpoint(*dir)) {
        return *dir;
    }
    return find_dflash_gguf_in_dir(path);
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec)) return false;
    if (fs::is_regular_file(path, ec) && is_gguf_path(path)) {
        return is_dflash_gguf_file(path);
    }
    const auto dir = resolve_checkpoint_dir(path);
    if (!dir.has_value()) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(os::read_text(*dir / "config.json"));
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) return true;
            }
        }
        if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
            const auto& dc = j["dflash_config"];
            if (json_opt<int>(dc, "selector_rank", 0) > 0) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

CodebookLayout plan_codebook_layout(int rows, int cols, weights::DenseFormat fmt) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dflash2: invalid codebook dimensions");
    constexpr std::size_t k_align_bytes = 256;
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
    if (fmt == weights::DenseFormat::bf16) {
        data_bytes = r * c * sizeof(uint16_t);
    } else if (fmt == weights::DenseFormat::int8) {
        data_bytes = r * c;
        scale_bytes = r * sizeof(float);
    } else if (fmt == weights::DenseFormat::int4) {
        SEPPIA_CHECK((cols % 128) == 0, "dflash2: int4 codebooks require cols % 128 == 0");
        data_bytes = r * (c / 2u);
        scale_bytes = r * (c / 128u) * sizeof(uint16_t);
    } else {
        throw std::invalid_argument("dflash2: only bf16, int8, and int4 codebooks supported");
    }

    CodebookLayout out{};
    out.scale_bytes = scale_bytes;
    std::size_t cur = 0;
    auto advance_off = [&](std::size_t bytes) {
        const std::size_t off = cur;
        cur = math::align_up(cur + bytes, k_align_bytes);
        return off;
    };
    out.pred_data_off_bytes = advance_off(data_bytes);
    if (scale_bytes > 0) out.pred_scale_off_bytes = advance_off(scale_bytes);
    out.succ_data_off_bytes = advance_off(data_bytes);
    if (scale_bytes > 0) out.succ_scale_off_bytes = advance_off(scale_bytes);
    out.total_bytes = cur;
    return out;
}

std::optional<std::filesystem::path> discover_checkpoint(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (model_path.empty()) return std::nullopt;
    std::error_code ec;
    const fs::path abs = fs::absolute(model_path, ec).lexically_normal();
    if (is_dflash2_checkpoint(abs)) return abs;
    if (!fs::exists(abs, ec)) return std::nullopt;
    fs::path dir = fs::is_directory(abs, ec) ? abs : abs.parent_path();
    if (dir.filename().empty()) dir = dir.parent_path();
    const std::string stem = parse::ascii_lower(os::path_utf8(dir.filename()));
    const std::array<std::pair<fs::path, std::string>, 4> wanted{{
        {dir, "dflash2"},
        {dir.parent_path(), stem + "-dflash2"},
        {dir.parent_path(), stem + "_dflash2"},
        {dir.parent_path(), "dflash2"},
    }};
    for (const auto& [root, name] : wanted) {
        if (root.empty()) continue;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec)) continue;
            if (parse::ascii_lower(os::path_utf8(it->path().filename())) != name) continue;
            if (is_dflash2_checkpoint(it->path())) return it->path();
        }
        ec.clear();
    }

    auto scan_gguf_dir = [&](const fs::path& root, const std::function<bool(const std::string&)>& accept)
        -> std::optional<fs::path> {
        if (root.empty()) return std::nullopt;
        std::vector<fs::path> candidates;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code file_ec;
            if (!it->is_regular_file(file_ec)) continue;
            const fs::path p = it->path();
            if (parse::ascii_lower(os::path_utf8(p.extension())) != ".gguf") continue;
            const std::string name = parse::ascii_lower(os::path_utf8(p.filename()));
            if (name.find("dflash") == std::string::npos) continue;
            if (!accept(name)) continue;
            if (is_dflash_gguf_file(p)) candidates.push_back(p);
        }
        ec.clear();
        if (candidates.empty()) return std::nullopt;
        std::sort(candidates.begin(), candidates.end(), [](const fs::path& a, const fs::path& b) {
            return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
        });
        return candidates.front();
    };

    if (const auto found = scan_gguf_dir(dir, [](const std::string&) { return true; })) {
        return found;
    }
    const fs::path parent = dir.parent_path();
    if (const auto found = scan_gguf_dir(parent, [&](const std::string& name) {
            return name.starts_with(stem + "-dflash") || name.starts_with(stem + "_dflash") ||
                   (name.find("dflash") != std::string::npos &&
                    !stem.empty() && name.find(stem) != std::string::npos);
        })) {
        return found;
    }
    return std::nullopt;
}

bool wants_hybrid_dflash2(draft::Kind kind, const draft::Settings& settings,
                          const std::filesystem::path& model_path) {
    if (kind == draft::Kind::dflash2) return settings.has_dflash2_suffix;
    if (kind != draft::Kind::hybrid) return false;
    if (settings.weights_path.has_value()) {
        return is_dflash2_checkpoint(*settings.weights_path);
    }
    return discover_checkpoint(model_path).has_value() || is_dflash2_checkpoint(model_path);
}

TreeSuffixPlan plan_tree_suffix(const draft::SuffixIndex& suffix, int tree_wide_win,
                                int wide_max_tokens, std::span<int32_t> out_tokens,
                                int32_t placeholder_id, int vocab_size) noexcept {
    TreeSuffixPlan plan{};
    const int wide_cap = static_cast<int>(
        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(std::max(0, wide_max_tokens))));
    constexpr int k_hint_cap = seppia::kernels::k_max_tree_nodes - 1;
    const int probe_cap =
        (wide_cap >= 15)
            ? std::min(wide_cap, draft::k_suffix_wide_max_tokens)
            : std::min(static_cast<int>(out_tokens.size()), k_hint_cap);
    if (probe_cap <= 0) return plan;

    const draft::SuffixWideMatch m =
        suffix.lookup_wide(out_tokens.first(static_cast<std::size_t>(probe_cap)));
    if (wide_cap >= 15) {
        const bool trigger =
            (m.count >= 8) &&
            (m.from_corpus
                 ? (m.match_len >= k_suffix_wide_min_match_len)
                 : (m.match_len >= k_suffix_wide_min_match_len ||
                    (tree_wide_win >= 16 && m.match_len >= k_suffix_hint_min_match_len)));
        if (trigger) {
            int eff_win = tree_wide_win;
            if (!m.from_corpus && m.match_len >= k_suffix_wide_min_match_len && m.count >= 16) {
                eff_win = std::max(eff_win, std::min(32, wide_cap + 1));
            }
            int k = 0;
            if (eff_win >= 128 && m.count >= 64 && wide_cap >= 127) k = 127;
            else if (eff_win >= 64 && m.count >= 32 && wide_cap >= 63) k = 63;
            else if (eff_win >= 32 && m.count >= 16 && wide_cap >= 31) k = 31;
            else if (eff_win >= 16 && m.count >= 8 && wide_cap >= 15) k = 15;
            else if (m.match_len >= k_suffix_wide_min_match_len && m.count >= 8 && wide_cap >= 15) {
                k = 15;
            }
            if (k >= 15) {
                const int32_t pad_tok = out_tokens[static_cast<std::size_t>(m.count - 1)];
                for (int i = m.count; i < k; ++i) {
                    out_tokens[static_cast<std::size_t>(i)] = pad_tok;
                }
                plan.wide_tokens = k;
                return plan;
            }
        }
    }

    if (m.count > 0 && m.match_len >= k_suffix_hint_min_match_len) {
        const int n = std::min(m.count, k_hint_cap);
        plan.hint.match_len = m.match_len;
        plan.hint.count = n;
        for (int i = 0; i < n; ++i) {
            int32_t tok = draft::sanitize_token_id(out_tokens[static_cast<std::size_t>(i)],
                                                   placeholder_id);
            if (vocab_size > 0 && tok >= vocab_size) tok = placeholder_id;
            plan.hint.tokens[i] = tok;
        }
    }
    return plan;
}

}
