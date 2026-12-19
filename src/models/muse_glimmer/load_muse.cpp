#include "models/muse_glimmer/load_muse.h"

#include "models/common/weight_helpers.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

using seppia::weights::Storage;

std::string storage_name(Storage s) {
    switch (s) {
        case Storage::f32: return "f32";
        case Storage::f16: return "f16";
        case Storage::bf16: return "bf16";
        case Storage::fp8_e4m3: return "fp8_e4m3";
        case Storage::u8: return "u8";
        case Storage::i8: return "i8";
        case Storage::i16: return "i16";
        case Storage::i32: return "i32";
        case Storage::i64: return "i64";
        case Storage::q4_0: return "q4_0";
        case Storage::q4_1: return "q4_1";
        case Storage::q5_0: return "q5_0";
        case Storage::q8_0: return "q8_0";
        case Storage::q2_k: return "q2_k";
        case Storage::q3_k: return "q3_k";
        case Storage::q4_k: return "q4_k";
        case Storage::q5_k: return "q5_k";
        case Storage::q6_k: return "q6_k";
        case Storage::iq4_nl: return "iq4_nl";
        case Storage::iq4_xs: return "iq4_xs";
        case Storage::mxfp4: return "mxfp4";
        case Storage::nvfp4_ggml: return "nvfp4_ggml";
        case Storage::fp8_e5m2: return "fp8_e5m2";
        case Storage::fp8_e8m0: return "fp8_e8m0";
        case Storage::q5_1: return "q5_1";
        case Storage::q2_0: return "q2_0";
        case Storage::iq1_s: return "iq1_s";
        case Storage::iq1_m: return "iq1_m";
        case Storage::iq2_xxs: return "iq2_xxs";
        case Storage::iq2_xs: return "iq2_xs";
        case Storage::iq2_s: return "iq2_s";
        case Storage::iq3_xxs: return "iq3_xxs";
        case Storage::iq3_s: return "iq3_s";
        case Storage::mxfp8_ggml: return "mxfp8_ggml";
    }
    return "unknown";
}

std::string shape_text(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

bool approx_equal(double a, double b, double tol) noexcept {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

[[noreturn]] void gguf_fail(std::string_view what) {
    throw std::runtime_error("muse-glimmer gguf: " + std::string(what));
}

std::string pfx_key(std::string_view suffix) {
    return std::string(k_mg_gguf_arch) + "." + std::string(suffix);
}

uint64_t require_u64(const gguf::File& file, std::string_view suffix) {
    const std::string key = pfx_key(suffix);
    const auto v = file.kv_u64(key);
    if (!v) gguf_fail("missing or non-integer metadata key '" + key + "'");
    return *v;
}

double require_f64(const gguf::File& file, std::string_view suffix) {
    const std::string key = pfx_key(suffix);
    const auto v = file.kv_f64(key);
    if (!v) gguf_fail("missing or non-float metadata key '" + key + "'");
    return *v;
}

std::vector<uint8_t> require_bool_array(const gguf::File& file, std::string_view suffix) {
    const std::string key = pfx_key(suffix);
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) gguf_fail("missing or non-array metadata key '" + key + "'");
    std::vector<uint8_t> out;
    if (const auto* v = std::get_if<std::vector<bool>>(&arr->data)) {
        out.assign(v->size(), 0);
        for (std::size_t i = 0; i < v->size(); ++i) out[i] = (*v)[i] ? 1 : 0;
        return out;
    }
    if (const auto* v = std::get_if<std::vector<uint8_t>>(&arr->data)) {
        out = *v;
        for (uint8_t& x : out) x = x != 0 ? 1 : 0;
        return out;
    }
    if (const auto* v = std::get_if<std::vector<int8_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int8_t x : *v) out.push_back(x != 0 ? 1 : 0);
        return out;
    }
    if (const auto* v = std::get_if<std::vector<int32_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int32_t x : *v) out.push_back(x != 0 ? 1 : 0);
        return out;
    }
    if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        out.reserve(v->size());
        for (uint32_t x : *v) out.push_back(x != 0 ? 1 : 0);
        return out;
    }
    if (const auto* v = std::get_if<std::vector<int64_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int64_t x : *v) out.push_back(x != 0 ? 1 : 0);
        return out;
    }
    gguf_fail("metadata key '" + key + "' is not a boolean/integer array");
}

void require_geometry(const char* key, double got, double expected) {
    if (!approx_equal(got, expected, 1e-6)) {
        std::ostringstream oss;
        oss << key << " expected " << expected << ", got " << got;
        gguf_fail(oss.str());
    }
}

std::string error_summary(const ValidationReport& report) {
    std::string out = "muse-glimmer load failed";
    if (!report.errors.empty()) {
        out += ": ";
        const std::size_t n = std::min<std::size_t>(report.errors.size(), 12);
        for (std::size_t i = 0; i < n; ++i) {
            if (i != 0) out += "; ";
            out += report.errors[i];
        }
        if (report.errors.size() > n) {
            out += "; ... (" + std::to_string(report.errors.size() - n) + " more errors)";
        }
    }
    return out;
}

const checkpoint::TensorInfo* find_text_tensor(const checkpoint::Bundle& bundle, TensorRole role,
                                               int layer, weights::Container container) {
    const std::string primary = container == weights::Container::gguf
                                    ? gguf_tensor_name(role, layer)
                                    : safetensors_tensor_name(role, layer);
    if (primary.empty()) return nullptr;
    if (const auto* t = bundle.find(primary)) return t;
    if (container != weights::Container::safetensors) return nullptr;

    std::string alt = primary;
    constexpr std::string_view k_pfx = "model.language_model.";
    const std::string_view sv = primary;
    if (sv.starts_with(k_pfx)) {
        alt = "model." + std::string(sv.substr(k_pfx.size()));
        if (const auto* t = bundle.find(alt)) return t;
    }
    if (sv.starts_with("model.language_model.layers.")) {
        alt = "model.layers." +
              std::string(sv.substr(std::string_view("model.language_model.layers.").size()));
        if (const auto* t = bundle.find(alt)) return t;
    }
    return nullptr;
}

void fill_dense(weights::Dense& dst, const checkpoint::TensorInfo& t, int rows, int cols,
                weights::DenseFormat fmt) {
    weights::Dense d{};
    d.data = t.data;
    d.rows = rows;
    d.cols = cols;
    d.format = fmt;
    dst = d;
}

NormWeight make_norm(const checkpoint::TensorInfo& t, int elems, float eps, bool add_one,
                     bool weightless) {
    NormWeight n;
    n.data = t.data;
    n.elems = elems;
    n.storage = t.storage;
    n.eps = eps;
    n.add_one = add_one;
    n.weightless = weightless;
    return n;
}

NormWeight synthetic_qk_norm(float eps) {
    NormWeight n;
    n.data = nullptr;
    n.elems = k_mg_head_dim;
    n.storage = Storage::f32;
    n.eps = eps;
    n.synthesized = true;
    n.weightless = true;
    return n;
}

void validate_tensor_shape_dtype(const checkpoint::TensorInfo& t, const TensorSpec& spec,
                                 weights::Container container, ValidationReport& report) {
    const std::vector<int64_t> expected = expected_raw_shape(spec.role, spec.layer, container);
    if (t.shape != expected) {
        std::string msg = "tensor '" + t.name + "' shape mismatch: expected " +
                          shape_text(expected) + ", got " + shape_text(t.shape);
        report.shape_errors.push_back(msg);
        report.errors.push_back(std::move(msg));
        return;
    }

    if (spec.is_vector) {
        if (!weights::is_float_storage(t.storage)) {
            std::string msg = "tensor '" + t.name + "' dtype " + storage_name(t.storage) +
                              " is unsupported for norm weight (expected f32/f16/bf16)";
            report.dtype_errors.push_back(msg);
            report.errors.push_back(std::move(msg));
            return;
        }
        ++report.matched_count;
        return;
    }

    const auto fmt = model::storage_to_dense(t.storage);
    if (!fmt) {
        std::string msg = "tensor '" + t.name + "' dtype " + storage_name(t.storage) +
                          " has no weights::DenseFormat mapping";
        report.dtype_errors.push_back(msg);
        report.errors.push_back(std::move(msg));
        return;
    }
    weights::Dense probe{};
    fill_dense(probe, t, spec.rows, spec.cols, *fmt);
    try {
        weights::validate_dense(probe, spec.cols);
    } catch (const std::exception& e) {
        std::string msg = "tensor '" + t.name + "' invalid Dense layout for " +
                          std::string(weights::name_of(*fmt)) + ": " + e.what();
        report.dtype_errors.push_back(msg);
        report.errors.push_back(std::move(msg));
        return;
    }
    ++report.matched_count;
}

void fill_norm_from_info(NormWeight& dst, const checkpoint::TensorInfo& t, TensorRole role,
                         const MuseGlimmerConfig& cfg, bool is_safetensors) {
    const bool is_post = role == TensorRole::post_attention_norm || role == TensorRole::post_ffw_norm;
    const float eps = is_post ? cfg.post_norm_eps : cfg.rms_norm_eps;
    const bool add_one = is_safetensors && is_layer_role(role) &&
                         role != TensorRole::attn_q_norm && role != TensorRole::attn_k_norm;
    const int elems = role == TensorRole::attn_q_norm || role == TensorRole::attn_k_norm
                          ? k_mg_head_dim
                          : k_mg_hidden;
    dst = make_norm(t, elems, eps, add_one, false);
}

}  // namespace

MuseGlimmerConfig::MuseGlimmerConfig() noexcept {
    layer_is_sliding = default_sliding_pattern();
    layer_uses_rope = layer_is_sliding;
}

bool MuseGlimmerConfig::is_sliding(int layer) const noexcept {
    return layer >= 0 && layer < num_layers &&
           layer_is_sliding[static_cast<std::size_t>(layer)] != 0;
}

bool MuseGlimmerConfig::uses_rope(int layer) const noexcept {
    return layer >= 0 && layer < num_layers &&
           layer_uses_rope[static_cast<std::size_t>(layer)] != 0;
}

int MuseGlimmerConfig::sliding_layer_count() const noexcept {
    int n = 0;
    for (int i = 0; i < num_layers; ++i) n += is_sliding(i) ? 1 : 0;
    return n;
}

int MuseGlimmerConfig::full_layer_count() const noexcept { return num_layers - sliding_layer_count(); }

MuseGlimmerConfig MuseGlimmerConfig::muse_glimmer_15_30b_defaults() noexcept {
    return MuseGlimmerConfig{};
}

const char* name_of(QkLayout layout) noexcept {
    switch (layout) {
        case QkLayout::rotate_half: return "rotate_half";
        case QkLayout::interleaved: return "interleaved";
    }
    return "unknown";
}

MuseGlimmerConfig parse_gguf_config(const gguf::File& file) {
    const auto arch = file.kv_string("general.architecture");
    if (!arch || *arch != k_mg_gguf_arch) {
        gguf_fail("general.architecture must be '" + std::string(k_mg_gguf_arch) + "'");
    }

    MuseGlimmerConfig cfg;
    const uint64_t layers = require_u64(file, "block_count");
    const uint64_t ctx = require_u64(file, "context_length");
    const uint64_t hidden = require_u64(file, "embedding_length");
    const uint64_t inter = require_u64(file, "feed_forward_length");
    const uint64_t q_heads = require_u64(file, "attention.head_count");
    const uint64_t kv_heads = require_u64(file, "attention.head_count_kv");
    const uint64_t head_dim = require_u64(file, "attention.key_length");
    const uint64_t value_dim = require_u64(file, "attention.value_length");
    const uint64_t window = require_u64(file, "attention.sliding_window");
    const double eps = require_f64(file, "attention.layer_norm_rms_epsilon");
    const double rope_theta = require_f64(file, "rope.freq_base");
    const double softcap = require_f64(file, "final_logit_softcapping");
    const double logit_scale = require_f64(file, "logit_scale");
    const std::vector<uint8_t> pattern =
        require_bool_array(file, "attention.sliding_window_pattern");

    require_geometry("muse-glimmer.block_count", static_cast<double>(layers), k_mg_layers);
    require_geometry("muse-glimmer.context_length", static_cast<double>(ctx),
                     k_mg_max_position_embeddings);
    require_geometry("muse-glimmer.embedding_length", static_cast<double>(hidden), k_mg_hidden);
    require_geometry("muse-glimmer.feed_forward_length", static_cast<double>(inter), k_mg_inter);
    require_geometry("muse-glimmer.attention.head_count", static_cast<double>(q_heads), k_mg_q_heads);
    require_geometry("muse-glimmer.attention.head_count_kv", static_cast<double>(kv_heads),
                     k_mg_kv_heads);
    require_geometry("muse-glimmer.attention.key_length", static_cast<double>(head_dim),
                     k_mg_head_dim);
    require_geometry("muse-glimmer.attention.value_length", static_cast<double>(value_dim),
                     k_mg_head_dim);
    require_geometry("muse-glimmer.attention.sliding_window", static_cast<double>(window),
                     k_mg_sliding_window);
    require_geometry("muse-glimmer.attention.layer_norm_rms_epsilon", eps, k_mg_rms_norm_eps);
    require_geometry("muse-glimmer.rope.freq_base", rope_theta, k_mg_rope_theta);
    require_geometry("muse-glimmer.final_logit_softcapping", softcap, k_mg_final_logit_softcapping);
    require_geometry("muse-glimmer.logit_scale", logit_scale, k_mg_output_multiplier);

    if (pattern.size() != static_cast<std::size_t>(k_mg_layers)) {
        gguf_fail("muse-glimmer.attention.sliding_window_pattern has length " +
                  std::to_string(pattern.size()) + " (expected " +
                  std::to_string(k_mg_layers) + ")");
    }
    const auto expected_pattern = default_sliding_pattern();
    for (int i = 0; i < k_mg_layers; ++i) {
        if (pattern[static_cast<std::size_t>(i)] != expected_pattern[static_cast<std::size_t>(i)]) {
            gguf_fail("muse-glimmer.attention.sliding_window_pattern layer " + std::to_string(i) +
                      " expected " +
                      (expected_pattern[static_cast<std::size_t>(i)] ? "sliding" : "full"));
        }
    }

    cfg.num_layers = static_cast<int>(layers);
    cfg.max_position_embeddings = static_cast<int>(ctx);
    cfg.hidden_size = static_cast<int>(hidden);
    cfg.intermediate_size = static_cast<int>(inter);
    cfg.num_attention_heads = static_cast<int>(q_heads);
    cfg.num_key_value_heads = static_cast<int>(kv_heads);
    cfg.head_dim = static_cast<int>(head_dim);
    cfg.sliding_window = static_cast<int>(window);
    cfg.rms_norm_eps = static_cast<float>(eps);
    cfg.rope_theta = static_cast<float>(rope_theta);
    cfg.final_logit_softcapping = static_cast<float>(softcap);
    cfg.output_multiplier = static_cast<float>(logit_scale);
    for (int i = 0; i < k_mg_layers; ++i) {
        cfg.layer_is_sliding[static_cast<std::size_t>(i)] = pattern[static_cast<std::size_t>(i)];
    }
    cfg.layer_uses_rope = cfg.layer_is_sliding;

    if (const auto post = file.kv_f64("muse-glimmer.post_norm_eps")) {
        cfg.post_norm_eps = static_cast<float>(*post);
    }
    if (const auto qk = file.kv_f64("muse-glimmer.qk_scale_factor")) {
        cfg.qk_scale_factor = static_cast<float>(*qk);
    }

    cfg.qk_scale_folded_into_q_norm = true;
    cfg.qk_layout = QkLayout::interleaved;
    cfg.tie_word_embeddings = false;
    cfg.embed_norm_weightless = true;
    return cfg;
}

ValidationReport validate_muse_glimmer(const checkpoint::Bundle& bundle, const LoadOptions& options) {
    ValidationReport report;
    const weights::Container container = bundle.container();
    if (container == weights::Container::gguf) {
        const gguf::File* gf = bundle.gguf();
        if (gf == nullptr) throw std::runtime_error("muse-glimmer: bundle has no primary GGUF");
        report.config = parse_gguf_config(*gf);
    } else if (container == weights::Container::safetensors) {
        report.config = MuseGlimmerConfig::muse_glimmer_15_30b_defaults();
        report.config.qk_scale_folded_into_q_norm = false;
        report.config.qk_layout = QkLayout::rotate_half;
    } else {
        throw std::runtime_error("muse-glimmer: unsupported checkpoint container");
    }

    const std::vector<TensorSpec> specs = expected_tensors(container);
    report.expected_count = specs.size();
    for (const TensorSpec& spec : specs) {
        const std::string name = container == weights::Container::gguf
                                     ? gguf_tensor_name(spec.role, spec.layer)
                                     : safetensors_tensor_name(spec.role, spec.layer);
        const checkpoint::TensorInfo* t = find_text_tensor(bundle, spec.role, spec.layer, container);
        if (t == nullptr) {
            report.missing.push_back(name);
            report.errors.push_back("missing tensor '" + name + "'");
            continue;
        }
        report.storage_counts[t->storage]++;
        validate_tensor_shape_dtype(*t, spec, container, report);
    }

    for (const std::string_view raw_name : bundle.names()) {
        const std::string name(raw_name);
        bool known = false;
        if (container == weights::Container::gguf) {
            if (parse_gguf_tensor_name(name)) known = true;
        } else {
            if (const auto id = parse_safetensors_tensor_name(name)) {
                known = true;
                (void)id;
            }
        }
        if (known) continue;
        if (container == weights::Container::safetensors && options.allow_multimodal_vision_tensors &&
            is_ignored_multimodal_tensor(name)) {
            report.ignored.push_back(name);
            ++report.ignored_count;
            continue;
        }
        report.unexpected.push_back(name);
        report.errors.push_back("unexpected tensor '" + name + "'");
    }

    report.ok = report.missing.empty() && report.shape_errors.empty() &&
                report.dtype_errors.empty() &&
                (!options.reject_unexpected || report.unexpected.empty());
    return report;
}

MuseGlimmerWeights load_muse_glimmer(const checkpoint::Bundle& bundle, const LoadOptions& options) {
    const ValidationReport report = validate_muse_glimmer(bundle, options);
    if (!report.ok) throw std::runtime_error(error_summary(report));

    MuseGlimmerWeights w;
    w.config = report.config;
    w.container = bundle.container();
    w.source_path = bundle.path();
    const weights::Container container = w.container;
    const bool is_safetensors = container == weights::Container::safetensors;
    const bool gguf = container == weights::Container::gguf;

    auto require = [&](TensorRole role, int layer) -> const checkpoint::TensorInfo& {
        const checkpoint::TensorInfo* t = find_text_tensor(bundle, role, layer, container);
        if (t == nullptr) {
            const std::string name = gguf ? gguf_tensor_name(role, layer)
                                          : safetensors_tensor_name(role, layer);
            throw std::runtime_error("muse-glimmer: missing tensor '" + name + "'");
        }
        return *t;
    };
    auto dense = [&](TensorRole role, int layer) -> weights::Dense {
        const TensorSpec spec = tensor_spec(role, layer);
        const checkpoint::TensorInfo& t = require(role, layer);
        const auto fmt = model::storage_to_dense(t.storage);
        if (!fmt) {
            throw std::runtime_error("muse-glimmer: tensor '" + t.name + "' dtype " +
                                     storage_name(t.storage) + " has no DenseFormat");
        }
        weights::Dense d{};
        fill_dense(d, t, spec.rows, spec.cols, *fmt);
        return d;
    };
    auto norm = [&](TensorRole role, int layer) -> NormWeight {
        const checkpoint::TensorInfo& t = require(role, layer);
        NormWeight n;
        fill_norm_from_info(n, t, role, w.config, is_safetensors);
        return n;
    };

    w.embed = dense(TensorRole::embed, -1);
    w.final_norm = norm(TensorRole::final_norm, -1);
    w.lm_head = dense(TensorRole::lm_head, -1);
    w.embed_norm.data = nullptr;
    w.embed_norm.elems = k_mg_hidden;
    w.embed_norm.storage = weights::Storage::f32;
    w.embed_norm.eps = w.config.rms_norm_eps;
    w.embed_norm.weightless = true;

    for (int layer = 0; layer < k_mg_layers; ++layer) {
        LayerWeights& lw = w.layers[static_cast<std::size_t>(layer)];
        lw.attn_norm = norm(TensorRole::attn_norm, layer);
        lw.attn_q_norm = gguf ? norm(TensorRole::attn_q_norm, layer)
                              : synthetic_qk_norm(w.config.rms_norm_eps);
        lw.attn_k_norm = gguf ? norm(TensorRole::attn_k_norm, layer)
                              : synthetic_qk_norm(w.config.rms_norm_eps);
        lw.post_attention_norm = norm(TensorRole::post_attention_norm, layer);
        lw.ffn_norm = norm(TensorRole::ffn_norm, layer);
        lw.post_ffw_norm = norm(TensorRole::post_ffw_norm, layer);
        lw.attn_q = dense(TensorRole::attn_q, layer);
        lw.attn_k = dense(TensorRole::attn_k, layer);
        lw.attn_v = dense(TensorRole::attn_v, layer);
        lw.attn_output = dense(TensorRole::attn_output, layer);
        lw.attn_gate = dense(TensorRole::attn_gate, layer);
        lw.ffn_gate = dense(TensorRole::ffn_gate, layer);
        lw.ffn_up = dense(TensorRole::ffn_up, layer);
        lw.ffn_down = dense(TensorRole::ffn_down, layer);
    }
    return w;
}

}  // namespace seppia::models::muse_glimmer
