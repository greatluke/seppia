#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "models/muse_glimmer/load_muse.h"
#include "models/muse_glimmer/names.h"
#include "test_support.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::muse_glimmer;

template <class Fn>
void expect_err(Fn&& fn, std::string_view substr, int line) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(substr) != std::string_view::npos) return;
        test::fail_at(__FILE__, line, std::string("unexpected error: ") + e.what());
    }
    test::fail_at(__FILE__, line, "missing error containing '" + std::string(substr) + "'");
}

struct MetaPatch {
    std::string_view arch = "muse-glimmer";
    uint32_t block_count = 52;
    uint32_t hidden = 6656;
    float logit_scale = k_mg_output_multiplier;
    bool omit_logit_scale = false;
    bool bad_pattern = false;
    bool short_pattern = false;
};

std::filesystem::path write_meta_gguf(const test::TempDir& tmp, std::string_view name,
                                      const MetaPatch& m = {}) {
    const auto path = tmp.child(name);
    test::GgufWriter w;
    const int kv_count = m.omit_logit_scale ? 14 : 15;
    w.header(0, static_cast<uint64_t>(kv_count));
    w.kv_str("general.architecture", m.arch);
    w.kv_u32("muse-glimmer.block_count", m.block_count);
    w.kv_u32("muse-glimmer.context_length", static_cast<uint32_t>(k_mg_max_position_embeddings));
    w.kv_u32("muse-glimmer.embedding_length", m.hidden);
    w.kv_u32("muse-glimmer.feed_forward_length", static_cast<uint32_t>(k_mg_inter));
    w.kv_u32("muse-glimmer.attention.head_count", static_cast<uint32_t>(k_mg_q_heads));
    w.kv_u32("muse-glimmer.attention.head_count_kv", static_cast<uint32_t>(k_mg_kv_heads));
    w.kv_u32("muse-glimmer.attention.key_length", static_cast<uint32_t>(k_mg_head_dim));
    w.kv_u32("muse-glimmer.attention.value_length", static_cast<uint32_t>(k_mg_head_dim));
    w.kv_u32("muse-glimmer.attention.sliding_window", static_cast<uint32_t>(k_mg_sliding_window));
    w.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", k_mg_rms_norm_eps);
    w.kv_f32("muse-glimmer.rope.freq_base", k_mg_rope_theta);
    w.kv_f32("muse-glimmer.final_logit_softcapping", k_mg_final_logit_softcapping);
    if (!m.omit_logit_scale) w.kv_f32("muse-glimmer.logit_scale", m.logit_scale);
    auto pattern = default_sliding_pattern();
    std::array<bool, k_mg_layers> bools{};
    for (int i = 0; i < k_mg_layers; ++i) bools[static_cast<std::size_t>(i)] = pattern[static_cast<std::size_t>(i)] != 0;
    if (m.bad_pattern) bools[3] = true;
    const std::size_t pattern_len = m.short_pattern ? 51 : static_cast<std::size_t>(k_mg_layers);
    w.kv_bool_array("muse-glimmer.attention.sliding_window_pattern",
                    std::span<const bool>(bools.data(), pattern_len));
    w.emit_tensors();
    w.write_to(path);
    return path;
}

void test_names_and_specs() {
    SEPPIA_TEST_EQ(expected_tensor_count(weights::Container::gguf), std::size_t{731});
    SEPPIA_TEST_EQ(expected_tensor_count(weights::Container::safetensors), std::size_t{627});
    const auto gguf_specs = expected_tensors(weights::Container::gguf);
    const auto st_specs = expected_tensors(weights::Container::safetensors);
    SEPPIA_TEST_EQ(gguf_specs.size(), std::size_t{731});
    SEPPIA_TEST_EQ(st_specs.size(), std::size_t{627});

    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::embed), std::string("token_embd.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::final_norm), std::string("output_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::lm_head), std::string("output.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::attn_q, 0), std::string("blk.0.attn_q.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::attn_gate, 51), std::string("blk.51.attn_gate.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::attn_q_norm, 0), std::string("blk.0.attn_q_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name(TensorRole::ffn_down, 7), std::string("blk.7.ffn_down.weight"));

    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::embed),
                   std::string("model.language_model.embed_tokens.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::final_norm),
                   std::string("model.language_model.norm.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::lm_head), std::string("lm_head.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::attn_norm, 0),
                   std::string("model.language_model.layers.0.input_layernorm.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::attn_q, 0),
                   std::string("model.language_model.layers.0.self_attn.q_proj.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::attn_gate, 0),
                   std::string("model.language_model.layers.0.self_attn.gate_proj.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::post_attention_norm, 0),
                   std::string("model.language_model.layers.0.post_attention_layernorm.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::ffn_norm, 0),
                   std::string("model.language_model.layers.0.pre_feedforward_layernorm.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::post_ffw_norm, 0),
                   std::string("model.language_model.layers.0.post_feedforward_layernorm.weight"));
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::attn_q_norm, 0), std::string{});
    SEPPIA_TEST_EQ(safetensors_tensor_name(TensorRole::attn_k_norm, 0), std::string{});

    SEPPIA_TEST_EQ(tensor_spec(TensorRole::attn_q, 0).rows, k_mg_q_dim);
    SEPPIA_TEST_EQ(tensor_spec(TensorRole::attn_q, 0).cols, k_mg_hidden);
    SEPPIA_TEST_EQ(tensor_spec(TensorRole::attn_k, 0).rows, k_mg_kv_dim);
    SEPPIA_TEST_EQ(tensor_spec(TensorRole::attn_output, 0).rows, k_mg_hidden);
    SEPPIA_TEST_EQ(tensor_spec(TensorRole::attn_output, 0).cols, k_mg_q_dim);
    SEPPIA_TEST_EQ(tensor_spec(TensorRole::ffn_down, 0).rows, k_mg_hidden);
    SEPPIA_TEST_EQ(tensor_spec(TensorRole::ffn_down, 0).cols, k_mg_inter);

    const auto gq = expected_raw_shape(TensorRole::attn_q, 0, weights::Container::gguf);
    const auto sq = expected_raw_shape(TensorRole::attn_q, 0, weights::Container::safetensors);
    SEPPIA_TEST_EQ(gq.size(), std::size_t{2});
    SEPPIA_TEST_EQ(sq.size(), std::size_t{2});
    SEPPIA_TEST_EQ(gq[0], static_cast<int64_t>(k_mg_hidden));
    SEPPIA_TEST_EQ(gq[1], static_cast<int64_t>(k_mg_q_dim));
    SEPPIA_TEST_EQ(sq[0], static_cast<int64_t>(k_mg_q_dim));
    SEPPIA_TEST_EQ(sq[1], static_cast<int64_t>(k_mg_hidden));

    const auto gembed = expected_raw_shape(TensorRole::embed, -1, weights::Container::gguf);
    SEPPIA_TEST_EQ(gembed[0], static_cast<int64_t>(k_mg_hidden));
    SEPPIA_TEST_EQ(gembed[1], static_cast<int64_t>(k_mg_vocab));

    for (const TensorSpec& s : gguf_specs) {
        const std::string name = gguf_tensor_name(s.role, s.layer);
        const auto parsed = parse_gguf_tensor_name(name);
        SEPPIA_TEST_CHECK(parsed.has_value());
        SEPPIA_TEST_EQ(parsed->role, s.role);
        SEPPIA_TEST_EQ(parsed->layer, s.layer);
        const auto canon = parse_canonical_tensor_name(canonical_tensor_name(s.role, s.layer));
        SEPPIA_TEST_CHECK(canon.has_value());
        SEPPIA_TEST_EQ(canon->role, s.role);
        SEPPIA_TEST_EQ(canon->layer, s.layer);
    }
    for (const TensorSpec& s : st_specs) {
        const std::string name = safetensors_tensor_name(s.role, s.layer);
        SEPPIA_TEST_CHECK(!name.empty());
        const auto parsed = parse_safetensors_tensor_name(name);
        SEPPIA_TEST_CHECK(parsed.has_value());
        SEPPIA_TEST_EQ(parsed->role, s.role);
        SEPPIA_TEST_EQ(parsed->layer, s.layer);
    }
    SEPPIA_TEST_CHECK(parse_gguf_tensor_name("blk.0.attn_q_norm.weight").has_value());
    SEPPIA_TEST_CHECK(!parse_safetensors_tensor_name("model.vision_tower.ln_pre.weight").has_value());
    SEPPIA_TEST_CHECK(is_ignored_multimodal_tensor("model.vision_tower.ln_pre.weight"));
    SEPPIA_TEST_CHECK(is_ignored_multimodal_tensor("model.vision_adapter.fc1.weight"));
    SEPPIA_TEST_CHECK(is_ignored_multimodal_tensor("model.vision_projection.weight"));
    SEPPIA_TEST_CHECK(!is_ignored_multimodal_tensor("lm_head.weight"));
}

void test_gguf_metadata_parsing() {
    test::TempDir tmp("seppia_mg_gguf_meta");
    const auto path = write_meta_gguf(tmp, "meta.gguf");
    const gguf::File file(path);
    const MuseGlimmerConfig cfg = parse_gguf_config(file);
    SEPPIA_TEST_EQ(cfg.num_layers, 52);
    SEPPIA_TEST_EQ(cfg.hidden_size, 6656);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 19968);
    SEPPIA_TEST_EQ(cfg.vocab_size, 202048);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_key_value_heads, 2);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.q_dim(), 4096);
    SEPPIA_TEST_EQ(cfg.kv_dim(), 256);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_EQ(cfg.max_position_embeddings, 1048576);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-5f, 1e-9);
    SEPPIA_TEST_NEAR(cfg.post_norm_eps, 1e-8f, 1e-12);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 500000.0f, 1e-3);
    SEPPIA_TEST_NEAR(cfg.qk_scale_factor, 3.87f, 1e-6);
    SEPPIA_TEST_NEAR(cfg.output_multiplier, 0.19611613513818404f, 1e-8);
    SEPPIA_TEST_NEAR(cfg.final_logit_softcapping, 20.0f, 1e-6);
    SEPPIA_TEST_CHECK(!cfg.tie_word_embeddings);
    SEPPIA_TEST_CHECK(cfg.qk_scale_folded_into_q_norm);
    SEPPIA_TEST_EQ(cfg.qk_layout, QkLayout::interleaved);
    SEPPIA_TEST_EQ(cfg.sliding_layer_count(), 39);
    SEPPIA_TEST_EQ(cfg.full_layer_count(), 13);
    SEPPIA_TEST_CHECK(cfg.is_sliding(0));
    SEPPIA_TEST_CHECK(cfg.is_sliding(2));
    SEPPIA_TEST_CHECK(!cfg.is_sliding(3));
    SEPPIA_TEST_CHECK(!cfg.is_sliding(51));
    SEPPIA_TEST_CHECK(cfg.uses_rope(0));
    SEPPIA_TEST_CHECK(cfg.uses_rope(2));
    SEPPIA_TEST_CHECK(!cfg.uses_rope(3));
    SEPPIA_TEST_CHECK(!cfg.uses_rope(51));
    SEPPIA_TEST_EQ(std::string_view(name_of(cfg.qk_layout)), std::string_view("interleaved"));

    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "bad_arch.gguf", {.arch = "muse-spark"})));
    }, "general.architecture", __LINE__);
    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "bad_blocks.gguf", {.block_count = 51})));
    }, "block_count", __LINE__);
    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "bad_hidden.gguf", {.hidden = 4096})));
    }, "embedding_length", __LINE__);
    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "bad_scale.gguf", {.logit_scale = 1.0f})));
    }, "logit_scale", __LINE__);
    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "no_scale.gguf", {.omit_logit_scale = true})));
    }, "logit_scale", __LINE__);
    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "bad_pattern.gguf", {.bad_pattern = true})));
    }, "sliding_window_pattern", __LINE__);
    expect_err([&] {
        (void)parse_gguf_config(gguf::File(write_meta_gguf(tmp, "short_pattern.gguf", {.short_pattern = true})));
    }, "sliding_window_pattern", __LINE__);
}

void test_validation_missing_shape_unexpected() {
    test::TempDir tmp("seppia_mg_validate");

    {
        const checkpoint::Bundle bundle(write_meta_gguf(tmp, "empty.gguf"));
        const ValidationReport rep = validate_muse_glimmer(bundle);
        SEPPIA_TEST_CHECK(!rep.ok);
        SEPPIA_TEST_EQ(rep.expected_count, std::size_t{731});
        SEPPIA_TEST_EQ(rep.matched_count, std::size_t{0});
        SEPPIA_TEST_EQ(rep.missing.size(), std::size_t{731});
        SEPPIA_TEST_CHECK(rep.unexpected.empty());
        SEPPIA_TEST_CHECK(!rep.errors.empty());
        SEPPIA_TEST_CHECK(rep.errors.front().find("token_embd.weight") != std::string::npos ||
                          rep.missing.front() == "token_embd.weight");
        expect_err([&] { (void)load_muse_glimmer(bundle); }, "missing tensor 'token_embd.weight'", __LINE__);
    }

    {
        const auto path = tmp.child("wrong_shape.gguf");
        test::GgufWriter w;
        w.header(1, 15);
        w.kv_str("general.architecture", "muse-glimmer");
        w.kv_u32("muse-glimmer.block_count", 52);
        w.kv_u32("muse-glimmer.context_length", 1048576);
        w.kv_u32("muse-glimmer.embedding_length", 6656);
        w.kv_u32("muse-glimmer.feed_forward_length", 19968);
        w.kv_u32("muse-glimmer.attention.head_count", 32);
        w.kv_u32("muse-glimmer.attention.head_count_kv", 2);
        w.kv_u32("muse-glimmer.attention.key_length", 128);
        w.kv_u32("muse-glimmer.attention.value_length", 128);
        w.kv_u32("muse-glimmer.attention.sliding_window", 2048);
        w.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
        w.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        w.kv_f32("muse-glimmer.logit_scale", static_cast<float>(k_mg_output_multiplier));
        auto bools = std::array<bool, k_mg_layers>{};
        const auto pat = default_sliding_pattern();
        for (int i = 0; i < k_mg_layers; ++i) bools[static_cast<std::size_t>(i)] = pat[static_cast<std::size_t>(i)] != 0;
        w.kv_bool_array("muse-glimmer.attention.sliding_window_pattern", bools);
        const std::array<float, 4> vals = {1.0f, 2.0f, 3.0f, 4.0f};
        w.add_f32_tensor("token_embd.weight", {4u}, vals);
        w.emit_tensors();
        w.write_to(path);

        const checkpoint::Bundle bundle(path);
        const ValidationReport rep = validate_muse_glimmer(bundle);
        SEPPIA_TEST_CHECK(!rep.ok);
        SEPPIA_TEST_EQ(rep.shape_errors.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(rep.shape_errors[0].find("token_embd.weight") != std::string::npos);
        SEPPIA_TEST_CHECK(rep.shape_errors[0].find("[6656, 202048]") != std::string::npos);
        SEPPIA_TEST_EQ(rep.missing.size(), std::size_t{730});
        expect_err([&] { (void)load_muse_glimmer(bundle); }, "shape mismatch", __LINE__);
    }

    {
        const auto path = tmp.child("unexpected.gguf");
        test::GgufWriter w;
        w.header(1, 15);
        w.kv_str("general.architecture", "muse-glimmer");
        w.kv_u32("muse-glimmer.block_count", 52);
        w.kv_u32("muse-glimmer.context_length", 1048576);
        w.kv_u32("muse-glimmer.embedding_length", 6656);
        w.kv_u32("muse-glimmer.feed_forward_length", 19968);
        w.kv_u32("muse-glimmer.attention.head_count", 32);
        w.kv_u32("muse-glimmer.attention.head_count_kv", 2);
        w.kv_u32("muse-glimmer.attention.key_length", 128);
        w.kv_u32("muse-glimmer.attention.value_length", 128);
        w.kv_u32("muse-glimmer.attention.sliding_window", 2048);
        w.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
        w.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        w.kv_f32("muse-glimmer.logit_scale", static_cast<float>(k_mg_output_multiplier));
        auto bools = std::array<bool, k_mg_layers>{};
        const auto pat = default_sliding_pattern();
        for (int i = 0; i < k_mg_layers; ++i) bools[static_cast<std::size_t>(i)] = pat[static_cast<std::size_t>(i)] != 0;
        w.kv_bool_array("muse-glimmer.attention.sliding_window_pattern", bools);
        const std::array<float, 1> vals = {1.0f};
        w.add_f32_tensor("blk.0.bogus.weight", {1u}, vals);
        w.emit_tensors();
        w.write_to(path);

        const checkpoint::Bundle bundle(path);
        const ValidationReport rep = validate_muse_glimmer(bundle);
        SEPPIA_TEST_CHECK(!rep.ok);
        SEPPIA_TEST_EQ(rep.unexpected.size(), std::size_t{1});
        SEPPIA_TEST_EQ(rep.unexpected[0], std::string("blk.0.bogus.weight"));
        SEPPIA_TEST_CHECK(rep.missing.size() == 731);
    }
}

void test_safetensors_validation_stub() {
    test::TempDir tmp("seppia_mg_st");
    const auto dir = tmp.child("hf");
    std::filesystem::create_directories(dir);
    const std::array<float, 4> small = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 2> vec = {1.0f, 0.5f};
    std::vector<safetensors::WriteTensor> tensors;
    tensors.push_back(safetensors::WriteTensor{
        "model.vision_tower.ln_pre.weight", weights::Storage::f32, {2}, std::as_bytes(std::span<const float>(vec))});
    tensors.push_back(safetensors::WriteTensor{
        "model.language_model.embed_tokens.weight", weights::Storage::f32, {2, 2},
        std::as_bytes(std::span<const float>(small))});
    safetensors::write_file(dir / "model.safetensors", tensors);

    const checkpoint::Bundle bundle(dir);
    SEPPIA_TEST_EQ(bundle.container(), weights::Container::safetensors);
    const ValidationReport rep = validate_muse_glimmer(bundle);
    SEPPIA_TEST_CHECK(!rep.ok);
    SEPPIA_TEST_EQ(rep.expected_count, std::size_t{627});
    SEPPIA_TEST_EQ(rep.ignored_count, std::size_t{1});
    SEPPIA_TEST_EQ(rep.ignored[0], std::string("model.vision_tower.ln_pre.weight"));
    SEPPIA_TEST_CHECK(rep.unexpected.empty());
    SEPPIA_TEST_EQ(rep.missing.size(), std::size_t{626});
    SEPPIA_TEST_EQ(rep.shape_errors.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(rep.shape_errors[0].find("embed_tokens.weight") != std::string::npos);
    SEPPIA_TEST_CHECK(rep.shape_errors[0].find("[202048, 6656]") != std::string::npos);
    SEPPIA_TEST_CHECK(!rep.config.qk_scale_folded_into_q_norm);
    SEPPIA_TEST_EQ(rep.config.qk_layout, QkLayout::rotate_half);

    const LoadOptions no_vision{};
    const ValidationReport rep2 = validate_muse_glimmer(bundle, no_vision);
    SEPPIA_TEST_EQ(rep2.ignored_count, std::size_t{1});
}

void test_real_gguf_if_present() {
    const char* env = std::getenv("SEPPIA_MUSE_GLIMMER_GGUF");
    std::filesystem::path path =
        env != nullptr && *env != '\0'
            ? std::filesystem::path(env)
            : std::filesystem::path("/mnt/avd/seppia/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        SEPPIA_TEST_SKIP("Muse-Glimmer GGUF not present at " + path.string());
    }
    if (std::filesystem::exists(std::filesystem::path(path.string() + ".aria2"), ec)) {
        SEPPIA_TEST_SKIP("Muse-Glimmer GGUF still downloading: " + path.string());
    }

    const checkpoint::Bundle bundle(path);
    const ValidationReport rep = validate_muse_glimmer(bundle);
    SEPPIA_TEST_CHECK(rep.ok);
    SEPPIA_TEST_EQ(rep.expected_count, std::size_t{731});
    SEPPIA_TEST_EQ(rep.matched_count, std::size_t{731});
    SEPPIA_TEST_CHECK(rep.missing.empty());
    SEPPIA_TEST_CHECK(rep.unexpected.empty());
    SEPPIA_TEST_CHECK(rep.shape_errors.empty());
    SEPPIA_TEST_CHECK(rep.dtype_errors.empty());
    SEPPIA_TEST_EQ(rep.ignored_count, std::size_t{0});
    SEPPIA_TEST_EQ(rep.storage_counts.at(weights::Storage::q4_k), std::size_t{418});
    SEPPIA_TEST_EQ(rep.storage_counts.at(weights::Storage::f32), std::size_t{313});

    const MuseGlimmerWeights w = load_muse_glimmer(bundle);
    SEPPIA_TEST_EQ(w.container, weights::Container::gguf);
    SEPPIA_TEST_EQ(w.config.num_layers, 52);
    SEPPIA_TEST_EQ(w.config.sliding_layer_count(), 39);
    SEPPIA_TEST_EQ(w.config.full_layer_count(), 13);
    SEPPIA_TEST_CHECK(w.config.qk_scale_folded_into_q_norm);
    SEPPIA_TEST_EQ(w.config.qk_layout, QkLayout::interleaved);
    SEPPIA_TEST_NEAR(w.config.output_multiplier, 0.19611613513818404f, 1e-8);
    SEPPIA_TEST_NEAR(w.config.final_logit_softcapping, 20.0f, 1e-6);

    SEPPIA_TEST_CHECK(w.embed.data != nullptr);
    SEPPIA_TEST_EQ(w.embed.rows, 202048);
    SEPPIA_TEST_EQ(w.embed.cols, 6656);
    SEPPIA_TEST_EQ(w.embed.format, weights::DenseFormat::q4_k);
    SEPPIA_TEST_CHECK(w.lm_head.data != nullptr);
    SEPPIA_TEST_EQ(w.lm_head.rows, 202048);
    SEPPIA_TEST_EQ(w.lm_head.cols, 6656);
    SEPPIA_TEST_EQ(w.lm_head.format, weights::DenseFormat::q4_k);
    SEPPIA_TEST_CHECK(w.final_norm.data != nullptr);
    SEPPIA_TEST_EQ(w.final_norm.elems, 6656);
    SEPPIA_TEST_EQ(w.final_norm.storage, weights::Storage::f32);
    SEPPIA_TEST_CHECK(!w.final_norm.add_one);
    SEPPIA_TEST_CHECK(w.embed_norm.weightless);

    for (int layer = 0; layer < k_mg_layers; ++layer) {
        const LayerWeights& lw = w.layers[static_cast<std::size_t>(layer)];
        SEPPIA_TEST_CHECK(lw.attn_norm.data != nullptr);
        SEPPIA_TEST_EQ(lw.attn_norm.elems, 6656);
        SEPPIA_TEST_CHECK(!lw.attn_norm.add_one);
        SEPPIA_TEST_CHECK(lw.attn_q_norm.data != nullptr);
        SEPPIA_TEST_EQ(lw.attn_q_norm.elems, 128);
        SEPPIA_TEST_CHECK(lw.attn_k_norm.data != nullptr);
        SEPPIA_TEST_EQ(lw.attn_k_norm.elems, 128);
        SEPPIA_TEST_CHECK(!lw.attn_q_norm.synthesized);
        SEPPIA_TEST_CHECK(!lw.attn_k_norm.synthesized);
        SEPPIA_TEST_EQ(lw.attn_q.rows, 4096);
        SEPPIA_TEST_EQ(lw.attn_q.cols, 6656);
        SEPPIA_TEST_EQ(lw.attn_q.format, weights::DenseFormat::q4_k);
        SEPPIA_TEST_EQ(lw.attn_k.rows, 256);
        SEPPIA_TEST_EQ(lw.attn_k.cols, 6656);
        SEPPIA_TEST_EQ(lw.attn_v.rows, 256);
        SEPPIA_TEST_EQ(lw.attn_v.cols, 6656);
        SEPPIA_TEST_EQ(lw.attn_output.rows, 6656);
        SEPPIA_TEST_EQ(lw.attn_output.cols, 4096);
        SEPPIA_TEST_EQ(lw.attn_gate.rows, 4096);
        SEPPIA_TEST_EQ(lw.attn_gate.cols, 6656);
        SEPPIA_TEST_EQ(lw.ffn_gate.rows, 19968);
        SEPPIA_TEST_EQ(lw.ffn_gate.cols, 6656);
        SEPPIA_TEST_EQ(lw.ffn_up.rows, 19968);
        SEPPIA_TEST_EQ(lw.ffn_up.cols, 6656);
        SEPPIA_TEST_EQ(lw.ffn_down.rows, 6656);
        SEPPIA_TEST_EQ(lw.ffn_down.cols, 19968);
        SEPPIA_TEST_EQ(lw.post_attention_norm.elems, 6656);
        SEPPIA_TEST_EQ(lw.ffn_norm.elems, 6656);
        SEPPIA_TEST_EQ(lw.post_ffw_norm.elems, 6656);
    }

    float q_scale = 0.0f;
    float k_scale = 0.0f;
    std::memcpy(&q_scale, w.layers[0].attn_q_norm.data, sizeof(float));
    std::memcpy(&k_scale, w.layers[0].attn_k_norm.data, sizeof(float));
    SEPPIA_TEST_NEAR(q_scale, 3.87f, 1e-5);
    SEPPIA_TEST_NEAR(k_scale, 1.0f, 1e-6);
}

}  // namespace

int main() {
    return test::run("models_muse_glimmer_loader", [] {
        test_names_and_specs();
        test_gguf_metadata_parsing();
        test_validation_missing_shape_unexpected();
        test_safetensors_validation_stub();
        test_real_gguf_if_present();
    });
}
