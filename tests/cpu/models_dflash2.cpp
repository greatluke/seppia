#include "models/common/dflash2.h"
#include "models/common/dflash2_checkpoint.h"
#include "models/common/spec_helpers.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/gguf.h"
#include "gguf_writer.h"
#ifdef SEPPIA_HAS_CUDA
#include "kernels/dense/dense.h"
#endif
#include "seppia/draft.h"
#include "test_support.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;

constexpr const char* k_qwen4_dflash2_json = R"({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "rope_theta": 10000000,
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default"
  },
  "attention_sink_bias": false,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16"
})";

constexpr const char* k_inkling_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "sliding_window": 2048,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 201024
})";

struct DflashGgufPatch {
    const char* arch = "dflash";
    int block_count = 5;
    int hidden = 6656;
    int intermediate = 19968;
    int heads = 32;
    int kv_heads = 8;
    int head_dim = 128;
    bool causal = false;
    float rope_theta = 500000.0f;
    float rms_eps = 1e-5f;
    int sliding_window = 2048;
    bool mixed_sliding = false;
    int block_size = 16;
    int conv_kernel = 2;
    int conv_group = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    std::array<int, 5> target_layers = {2, 14, 26, 38, 50};
    int target_layer_count = 5;
    bool omit_target_layers = false;
    int tokenizer_vocab = 202048;
    bool include_tokens = true;
    bool include_vocab_key = false;
    int vocab_key = 202048;
    int mask_token_id = 201818;
    bool include_mask = true;
    bool include_target_scale_keys = false;
};

std::filesystem::path write_dflash_meta_gguf(const test::TempDir& tmp, std::string_view name,
                                             const DflashGgufPatch& p = {}) {
    uint64_t kv_count = 18;
    if (!p.omit_target_layers) ++kv_count;
    if (p.include_tokens) ++kv_count;
    if (p.include_vocab_key) ++kv_count;
    if (p.include_mask) ++kv_count;
    if (p.include_target_scale_keys) kv_count += 2;

    test::GgufWriter w;
    w.header(0, kv_count);
    w.kv_str("general.architecture", p.arch);
    w.kv_u32("dflash.block_count", static_cast<uint32_t>(p.block_count));
    w.kv_u32("dflash.embedding_length", static_cast<uint32_t>(p.hidden));
    w.kv_u32("dflash.feed_forward_length", static_cast<uint32_t>(p.intermediate));
    w.kv_u32("dflash.attention.head_count", static_cast<uint32_t>(p.heads));
    w.kv_u32("dflash.attention.head_count_kv", static_cast<uint32_t>(p.kv_heads));
    w.kv_u32("dflash.attention.key_length", static_cast<uint32_t>(p.head_dim));
    w.kv_u32("dflash.attention.value_length", static_cast<uint32_t>(p.head_dim));
    w.kv_bool("dflash.attention.causal", p.causal);
    w.kv_f32("dflash.rope.freq_base", p.rope_theta);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", p.rms_eps);
    w.kv_u32("dflash.attention.sliding_window", static_cast<uint32_t>(p.sliding_window));
    std::array<bool, 64> pattern{};
    for (int i = 0; i < p.block_count && i < 64; ++i) {
        pattern[static_cast<std::size_t>(i)] = true;
    }
    if (p.mixed_sliding && p.block_count > 0) pattern[0] = false;
    w.kv_bool_array("dflash.attention.sliding_window_pattern",
                    std::span<const bool>(pattern.data(), static_cast<std::size_t>(p.block_count)));
    w.kv_u32("dflash.block_size", static_cast<uint32_t>(p.block_size));
    w.kv_u32("dflash.conv_kernel_size", static_cast<uint32_t>(p.conv_kernel));
    w.kv_u32("dflash.conv_group_size", static_cast<uint32_t>(p.conv_group));
    w.kv_u32("dflash.selector_rank", static_cast<uint32_t>(p.selector_rank));
    w.kv_u32("dflash.selector_top_k", static_cast<uint32_t>(p.selector_top_k));
    if (!p.omit_target_layers) {
        w.kv_i32_array("dflash.target_layers",
                       std::span<const int32_t>(p.target_layers.data(),
                                                static_cast<std::size_t>(p.target_layer_count)));
    }
    if (p.include_tokens) {
        std::vector<std::string> tokens(static_cast<std::size_t>(p.tokenizer_vocab), "x");
        w.kv_str_array("tokenizer.ggml.tokens", tokens);
    }
    if (p.include_vocab_key) {
        w.kv_i32("dflash.vocab_size", p.vocab_key);
    }
    if (p.include_mask) {
        w.kv_i32("tokenizer.ggml.mask_token_id", p.mask_token_id);
    }
    if (p.include_target_scale_keys) {
        w.kv_f32("muse-glimmer.logit_scale", 0.1961161345f);
        w.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
    }
    w.emit_tensors();
    const std::filesystem::path path = tmp.child(name);
    w.write_to(path);
    return path;
}

void add_bf16_zeros(test::GgufWriter& w, std::string_view name,
                    std::initializer_list<uint64_t> ne) {
    const std::size_t elems = test::GgufWriter::ne_elems(ne);
    std::vector<uint16_t> data(elems, 0x3F80u);
    w.add_bf16_tensor(name, ne, data);
}

void test_enum_and_config() {
    static_assert(draft::name_of(draft::Kind::dflash2) == "dflash2");
    static_assert(draft::parse("dflash2") == draft::Kind::dflash2);

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    SEPPIA_TEST_EQ(cfg.hidden_size, 2304);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 6912);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 201024);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(!cfg.is_causal);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-6, 1e-12);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 10000.0, 1e-6);
    SEPPIA_TEST_EQ(cfg.block_size, 8);
    SEPPIA_TEST_EQ(cfg.num_draft_tokens(), 7);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 200056);
    SEPPIA_TEST_EQ(cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_num_groups(), 144);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 576);
    SEPPIA_TEST_EQ(cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(cfg.final_logit_softcapping, 30.0, 1e-6);
    SEPPIA_TEST_CHECK(cfg.softcap_mode == SoftcapMode::after_correction);
    SEPPIA_TEST_EQ(cfg.num_taps(), 4);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots(65536), 2048);

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    SEPPIA_TEST_EQ(q4_cfg.hidden_size, 2048);
    SEPPIA_TEST_EQ(q4_cfg.intermediate_size, 6144);
    SEPPIA_TEST_EQ(q4_cfg.num_layers, 5);
    SEPPIA_TEST_EQ(q4_cfg.num_attention_heads, 16);
    SEPPIA_TEST_EQ(q4_cfg.num_kv_heads, 2);
    SEPPIA_TEST_EQ(q4_cfg.head_dim, 128);
    SEPPIA_TEST_EQ(q4_cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(q4_cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(q4_cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(q4_cfg.is_causal);
    SEPPIA_TEST_NEAR(q4_cfg.rope_theta, 1e7, 1.0);
    SEPPIA_TEST_EQ(q4_cfg.block_size, 8);
    SEPPIA_TEST_EQ(q4_cfg.mask_token_id, 248077);
    SEPPIA_TEST_EQ(q4_cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(q4_cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(q4_cfg.conv_proj_out(), 512);
    SEPPIA_TEST_EQ(q4_cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(q4_cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(q4_cfg.final_logit_softcapping, 0.0, 1e-6);
    SEPPIA_TEST_EQ(q4_cfg.num_taps(), 5);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[0], 19);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[4], 35);
}

void test_checkpoint_detection() {
    test::TempDir tmp("dflash2_detect");
    const std::filesystem::path df_dir = tmp.child("df");
    const std::filesystem::path q4_dir = tmp.child("q4");
    const std::filesystem::path other_dir = tmp.child("other");

    test::write_text_file(df_dir / "config.json", k_inkling_dflash2_json);
    test::write_text_file(q4_dir / "config.json", k_qwen4_dflash2_json);
    test::write_text_file(other_dir / "config.json",
                          R"({"architectures":["Inkling2ForCausalLM"],"hidden_size":2304})");
    test::write_text_file(tmp.child("mtp.safetensors"), "stub");

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir));
    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir / "config.json"));
    const Config disk_ink = load_config(df_dir);
    SEPPIA_TEST_EQ(disk_ink.hidden_size, 2304);
    SEPPIA_TEST_EQ(disk_ink.mask_token_id, 200056);
    SEPPIA_TEST_CHECK(disk_ink.softcap_mode == SoftcapMode::after_correction);

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(q4_dir));
    const Config disk_q4 = load_config(q4_dir);
    SEPPIA_TEST_EQ(disk_q4.hidden_size, 2048);
    SEPPIA_TEST_EQ(disk_q4.mask_token_id, 248077);
    SEPPIA_TEST_CHECK(disk_q4.is_causal);

    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(other_dir));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.child("mtp.safetensors")));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.child("nonexistent")));
}

void test_gguf_config_parsing_and_validation() {
    test::TempDir tmp("dflash2_gguf_cfg");
    const std::filesystem::path path = write_dflash_meta_gguf(tmp, "dflash-test.gguf");
    const Config cfg = load_config(path);
    SEPPIA_TEST_EQ(cfg.hidden_size, 6656);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 19968);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 202048);
    SEPPIA_TEST_EQ(cfg.valid_vocab_size, 0);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(!cfg.is_causal);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-5, 1e-9);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 500000.0, 1e-3);
    SEPPIA_TEST_EQ(cfg.block_size, 16);
    SEPPIA_TEST_EQ(cfg.num_draft_tokens(), 15);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 201818);
    SEPPIA_TEST_EQ(cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_num_groups(), 416);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 1664);
    SEPPIA_TEST_EQ(cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(cfg.final_logit_softcapping, 0.0, 1e-6);
    SEPPIA_TEST_NEAR(cfg.output_multiplier, 1.0, 1e-6);
    SEPPIA_TEST_CHECK(cfg.softcap_mode == SoftcapMode::before_correction);
    DflashGgufPatch target_scale_patch{};
    target_scale_patch.include_target_scale_keys = true;
    const Config target_scale_cfg =
        load_config(write_dflash_meta_gguf(tmp, "target_scale.gguf", target_scale_patch));
    SEPPIA_TEST_NEAR(target_scale_cfg.output_multiplier, 1.0, 1e-6);
    SEPPIA_TEST_NEAR(target_scale_cfg.final_logit_softcapping, 0.0, 1e-6);
    SEPPIA_TEST_CHECK(target_scale_cfg.softcap_mode == SoftcapMode::before_correction);
    SEPPIA_TEST_EQ(cfg.num_taps(), 5);
    const std::array<int, 5> want_taps{1, 13, 25, 37, 49};
    for (int i = 0; i < 5; ++i) SEPPIA_TEST_EQ(cfg.target_layer_ids[i], want_taps[i]);

    auto make_patch = [](auto&& fn) {
        DflashGgufPatch patch{};
        fn(patch);
        return patch;
    };
    auto small_patch = make_patch([](DflashGgufPatch& p) {
        p.block_count = 2;
        p.hidden = 512;
        p.intermediate = 1024;
        p.heads = 8;
        p.kv_heads = 2;
        p.head_dim = 64;
        p.block_size = 4;
        p.conv_group = 16;
        p.selector_rank = 16;
        p.selector_top_k = 4;
        p.target_layers = {1, 2, 2, 2, 2};
        p.target_layer_count = 2;
        p.tokenizer_vocab = 4096;
        p.mask_token_id = 2048;
    });
    const Config small =
        load_config(write_dflash_meta_gguf(tmp, "small.gguf", small_patch));
    SEPPIA_TEST_EQ(small.vocab_size, 4096);
    SEPPIA_TEST_EQ(small.target_layer_ids.size(), std::size_t{2});
    SEPPIA_TEST_EQ(small.target_layer_ids[0], 0);
    SEPPIA_TEST_EQ(small.target_layer_ids[1], 1);

    auto vocab_key_patch = small_patch;
    vocab_key_patch.include_tokens = false;
    vocab_key_patch.include_vocab_key = true;
    vocab_key_patch.vocab_key = 4096;
    const Config vocab_key =
        load_config(write_dflash_meta_gguf(tmp, "vocab_key.gguf", vocab_key_patch));
    SEPPIA_TEST_EQ(vocab_key.vocab_size, 4096);

    auto bad_arch = small_patch;
    bad_arch.arch = "muse-glimmer";
    SEPPIA_TEST_THROWS(
        load_config(write_dflash_meta_gguf(tmp, "bad_arch.gguf", bad_arch)),
        std::runtime_error);
    auto no_targets = small_patch;
    no_targets.omit_target_layers = true;
    SEPPIA_TEST_THROWS(
        load_config(write_dflash_meta_gguf(tmp, "no_targets.gguf", no_targets)),
        std::runtime_error);
    auto mixed = small_patch;
    mixed.mixed_sliding = true;
    SEPPIA_TEST_THROWS(load_config(write_dflash_meta_gguf(tmp, "mixed.gguf", mixed)),
                       std::runtime_error);
    auto no_mask = small_patch;
    no_mask.include_mask = false;
    SEPPIA_TEST_THROWS(load_config(write_dflash_meta_gguf(tmp, "no_mask.gguf", no_mask)),
                       std::runtime_error);
    auto bad_target = small_patch;
    bad_target.target_layer_count = 5;
    bad_target.target_layers = {0, 14, 26, 38, 50};
    SEPPIA_TEST_THROWS(
        load_config(write_dflash_meta_gguf(tmp, "bad_zero_target.gguf", bad_target)),
        std::runtime_error);
}

void test_gguf_checkpoint_discovery() {
    test::TempDir tmp("dflash2_gguf_discover");
    const std::filesystem::path model_dir = tmp.child("Muse-Glimmer-1.5-30B");
    test::write_text_file(model_dir / "config.json",
                          R"({"architectures":["MuseGlimmerForConditionalGeneration"]})");
    const auto dflash = write_dflash_meta_gguf(tmp, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(dflash));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(model_dir));
    SEPPIA_TEST_CHECK(resolve_checkpoint_path(dflash).has_value());
    SEPPIA_TEST_EQ(resolve_checkpoint_path(dflash)->filename(), dflash.filename());
    const auto found_dir = discover_checkpoint(model_dir);
    SEPPIA_TEST_CHECK(found_dir.has_value());
    SEPPIA_TEST_CHECK(std::filesystem::equivalent(*found_dir, dflash));
    const std::filesystem::path model_file = model_dir / "Muse-Glimmer-1.5-30B.gguf";
    test::write_text_file(model_file, "not a gguf");
    const auto found_file = discover_checkpoint(model_file);
    SEPPIA_TEST_CHECK(found_file.has_value());
    SEPPIA_TEST_CHECK(std::filesystem::equivalent(*found_file, dflash));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(model_file));

    draft::Settings explicit_path{};
    explicit_path.weights_path = dflash;
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, explicit_path, model_dir));

    DflashGgufPatch wrong_patch{};
    wrong_patch.arch = "other";
    wrong_patch.tokenizer_vocab = 64;
    wrong_patch.mask_token_id = 8;
    const std::filesystem::path not_dflash =
        write_dflash_meta_gguf(tmp, "dflash-wrong.gguf", wrong_patch);
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(not_dflash));

    const std::filesystem::path empty_dir = tmp.child("Empty");
    SEPPIA_TEST_CHECK(!discover_checkpoint(empty_dir).has_value());
}

void test_gguf_aliases_shapes_and_row_conversion() {
    SEPPIA_TEST_EQ(gguf_tensor_name("fc.weight").value(), std::string("fc.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("hidden_norm.weight").value(),
                   std::string("enc.output_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("norm.weight").value(), std::string("output_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("candidate_selector.hidden_projection.weight").value(),
                   std::string("selector_hidden.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("candidate_selector.predecessor_codebook").value(),
                   std::string("selector_predecessor.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("candidate_selector.successor_codebook").value(),
                   std::string("selector_successor.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.0.input_layernorm.weight").value(),
                   std::string("blk.0.attn_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.4.post_attention_layernorm.weight").value(),
                   std::string("blk.4.ffn_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.2.self_attn.q_norm.weight").value(),
                   std::string("blk.2.attn_q_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.2.self_attn.k_norm.weight").value(),
                   std::string("blk.2.attn_k_norm.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.1.self_attn.q_proj.weight").value(),
                   std::string("blk.1.attn_q.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.1.self_attn.k_proj.weight").value(),
                   std::string("blk.1.attn_k.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.1.self_attn.v_proj.weight").value(),
                   std::string("blk.1.attn_v.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.1.self_attn.o_proj.weight").value(),
                   std::string("blk.1.attn_output.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.3.mlp.gate_proj.weight").value(),
                   std::string("blk.3.ffn_gate.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.3.mlp.up_proj.weight").value(),
                   std::string("blk.3.ffn_up.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.3.mlp.down_proj.weight").value(),
                   std::string("blk.3.ffn_down.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.0.attention_conv.base_kernel").value(),
                   std::string("blk.0.attn_conv_base"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.0.attention_conv.kernel_projection.weight").value(),
                   std::string("blk.0.attn_conv_proj.weight"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.0.mlp_conv.base_kernel").value(),
                   std::string("blk.0.ffn_conv_base"));
    SEPPIA_TEST_EQ(gguf_tensor_name("layers.0.mlp_conv.kernel_projection.weight").value(),
                   std::string("blk.0.ffn_conv_proj.weight"));
    SEPPIA_TEST_CHECK(!gguf_tensor_name("layers.x.self_attn.q_proj.weight").has_value());

    test::TempDir tmp("dflash2_alias_gguf");
    const auto path = tmp.child("aliases.gguf");
    constexpr uint64_t hidden = 32;
    constexpr uint64_t head_dim = 8;
    constexpr uint64_t q_dim = 32;
    constexpr uint64_t kv_dim = 16;
    constexpr uint64_t inter = 16;
    constexpr uint64_t tap_cols = 64;
    constexpr uint64_t rank = 4;
    constexpr uint64_t vocab = 8;
    constexpr uint64_t conv_out = 8;

    test::GgufWriter w;
    w.header(0, 0);
    auto add_vec = [&](std::string_view canonical, uint64_t elems) {
        const auto alias = gguf_tensor_name(canonical);
        if (!alias.has_value()) throw std::runtime_error("missing alias");
        add_bf16_zeros(w, *alias, {elems});
    };
    auto add_matrix = [&](std::string_view canonical, uint64_t rows, uint64_t cols) {
        const auto alias = gguf_tensor_name(canonical);
        if (!alias.has_value()) throw std::runtime_error("missing alias");
        add_bf16_zeros(w, *alias, {cols, rows});
    };
    auto add_conv = [&](std::string_view canonical, uint64_t elems) {
        const auto alias = gguf_tensor_name(canonical);
        if (!alias.has_value()) throw std::runtime_error("missing alias");
        add_bf16_zeros(w, *alias, {elems, 2, 2});
    };
    add_matrix("fc.weight", hidden, tap_cols);
    add_vec("hidden_norm.weight", hidden);
    add_vec("norm.weight", hidden);
    add_matrix("candidate_selector.hidden_projection.weight", rank, hidden);
    add_matrix("candidate_selector.predecessor_codebook", vocab, rank);
    add_matrix("candidate_selector.successor_codebook", vocab, rank);
    const std::string pfx = "layers.0.";
    add_vec(pfx + "input_layernorm.weight", hidden);
    add_vec(pfx + "post_attention_layernorm.weight", hidden);
    add_vec(pfx + "self_attn.q_norm.weight", head_dim);
    add_vec(pfx + "self_attn.k_norm.weight", head_dim);
    add_matrix(pfx + "self_attn.q_proj.weight", q_dim, hidden);
    add_matrix(pfx + "self_attn.k_proj.weight", kv_dim, hidden);
    add_matrix(pfx + "self_attn.v_proj.weight", kv_dim, hidden);
    add_matrix(pfx + "self_attn.o_proj.weight", hidden, q_dim);
    add_matrix(pfx + "mlp.gate_proj.weight", inter, hidden);
    add_matrix(pfx + "mlp.up_proj.weight", inter, hidden);
    add_matrix(pfx + "mlp.down_proj.weight", hidden, inter);
    add_conv(pfx + "attention_conv.base_kernel", hidden);
    add_matrix(pfx + "attention_conv.kernel_projection.weight", conv_out, hidden);
    add_conv(pfx + "mlp_conv.base_kernel", hidden);
    add_matrix(pfx + "mlp_conv.kernel_projection.weight", conv_out, hidden);
    w.emit_tensors();
    w.write_to(path);

    const checkpoint::Bundle bundle(path);
    SEPPIA_TEST_EQ(bundle.container(), weights::Container::gguf);
    const checkpoint::TensorInfo& fc = require_checkpoint_tensor(bundle, "fc.weight");
    SEPPIA_TEST_CHECK(checkpoint_shape_matches(fc, {hidden, tap_cols}));
    SEPPIA_TEST_THROWS(check_checkpoint_shape(fc, {tap_cols, hidden}, "fc.weight"),
                       std::runtime_error);
    SEPPIA_TEST_EQ(require_checkpoint_tensor(bundle, "hidden_norm.weight").name,
                   std::string("enc.output_norm.weight"));
    SEPPIA_TEST_EQ(require_checkpoint_tensor(bundle, "norm.weight").name,
                   std::string("output_norm.weight"));
    SEPPIA_TEST_EQ(require_checkpoint_tensor(bundle, "model.layers.0.mlp.down_proj.weight").name,
                   std::string("blk.0.ffn_down.weight"));
    const checkpoint::TensorInfo& conv =
        require_checkpoint_tensor(bundle, "layers.0.attention_conv.base_kernel");
    SEPPIA_TEST_CHECK(checkpoint_shape_matches(conv, {2, 2, hidden}));
    SEPPIA_TEST_EQ(conv.shape.size(), std::size_t{3});
    SEPPIA_TEST_EQ(conv.shape[0], static_cast<int64_t>(hidden));
    SEPPIA_TEST_EQ(conv.shape[1], int64_t{2});
    SEPPIA_TEST_EQ(conv.shape[2], int64_t{2});
    SEPPIA_TEST_THROWS(require_checkpoint_tensor(bundle, "layers.1.input_layernorm.weight"),
                       std::runtime_error);

    std::vector<uint16_t> rows(static_cast<std::size_t>(4 * tap_cols));
    convert_checkpoint_rows_to_bf16(fc, hidden, tap_cols, 2, 4, rows.data());
    for (uint16_t v : rows) SEPPIA_TEST_EQ(v, uint16_t{0x3F80});
    const checkpoint::TensorInfo& norm_vec =
        require_checkpoint_tensor(bundle, "norm.weight");
    std::vector<uint16_t> vec_out(static_cast<std::size_t>(hidden));
    convert_checkpoint_rows_to_bf16(norm_vec, 1, hidden, 0, 1, vec_out.data());
    for (uint16_t v : vec_out) SEPPIA_TEST_EQ(v, uint16_t{0x3F80});
}

void test_muse_shared_q4_validation() {
    Config cfg{};
    cfg.hidden_size = 6656;
    cfg.intermediate_size = 19968;
    cfg.num_layers = 5;
    cfg.num_attention_heads = 32;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 202048;
    cfg.sliding_window = 2048;
    cfg.use_sliding_window = true;
    cfg.is_causal = false;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 500000.0f;
    cfg.block_size = 16;
    cfg.mask_token_id = 201818;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 256;
    cfg.selector_top_k = 16;
    cfg.target_layer_ids = {1, 13, 25, 37, 49};
    cfg.validate();

    alignas(16) std::byte dummy_buf[16]{};
    draft::SharedWeights sw{};
    sw.embed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, 202048, 6656, 0,
                              weights::DenseFormat::q4_k};
    sw.embed_norm_dev = nullptr;
    sw.unembed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, 202048, 6656, 0,
                                weights::DenseFormat::q4_k};
    sw.valid_vocab_size = 202048;
    sw.image_placeholder_token_id = 200092;
    validate_shared_weights(cfg, sw);

    draft::SharedWeights host_q4 = sw;
    host_q4.embed_on_host = true;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, host_q4), std::runtime_error);
    draft::SharedWeights host_bf16 = host_q4;
    host_bf16.embed.format = weights::DenseFormat::bf16;
    validate_shared_weights(cfg, host_bf16);

    draft::SharedWeights bad_mask = sw;
    bad_mask.embed.rows = cfg.mask_token_id;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, bad_mask), std::runtime_error);
    draft::SharedWeights bad_unembed = sw;
    bad_unembed.unembed.rows = cfg.vocab_size + 1;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, bad_unembed), std::runtime_error);
}

void test_real_muse_glimmer_dflash_gguf() {
    const std::filesystem::path path =
        "/mnt/avd/seppia/models/muse-glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return;

    const Config cfg = load_config(path);
    SEPPIA_TEST_EQ(cfg.hidden_size, 6656);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 19968);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 202048);
    SEPPIA_TEST_EQ(cfg.block_size, 16);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 201818);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 1664);
    SEPPIA_TEST_CHECK(!cfg.is_causal);
    SEPPIA_TEST_CHECK(cfg.use_sliding_window);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 500000.0, 1e-3);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-5, 1e-9);
    const std::array<int, 5> want_taps{1, 13, 25, 37, 49};
    for (int i = 0; i < 5; ++i) SEPPIA_TEST_EQ(cfg.target_layer_ids[i], want_taps[i]);

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(path));
    const auto found = discover_checkpoint(path.parent_path());
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_CHECK(std::filesystem::equivalent(*found, path));

    const checkpoint::Bundle bundle(path);
    SEPPIA_TEST_EQ(bundle.container(), weights::Container::gguf);
    SEPPIA_TEST_EQ(bundle.size(), std::size_t{81});

    std::set<std::string> consumed_names;
    auto require_and_check = [&](std::string_view canonical,
                                 std::initializer_list<int64_t> logical_shape,
                                 weights::Storage expected_storage) {
        const checkpoint::TensorInfo& t = require_checkpoint_tensor(bundle, canonical);
        check_checkpoint_shape(t, logical_shape, canonical);
        SEPPIA_TEST_EQ(t.storage, expected_storage);
        consumed_names.insert(t.name);
        return &t;
    };
    const checkpoint::TensorInfo& fc = *require_and_check(
        "fc.weight", {cfg.hidden_size, cfg.num_taps() * cfg.hidden_size},
        weights::Storage::q4_k);
    require_and_check("hidden_norm.weight", {cfg.hidden_size}, weights::Storage::f32);
    require_and_check("norm.weight", {cfg.hidden_size}, weights::Storage::f32);
    require_and_check("candidate_selector.hidden_projection.weight",
                      {cfg.selector_rank, cfg.hidden_size}, weights::Storage::bf16);
    require_and_check("candidate_selector.predecessor_codebook",
                      {cfg.vocab_size, cfg.selector_rank}, weights::Storage::bf16);
    require_and_check("candidate_selector.successor_codebook",
                      {cfg.vocab_size, cfg.selector_rank}, weights::Storage::bf16);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        require_and_check(pfx + "input_layernorm.weight", {cfg.hidden_size},
                          weights::Storage::f32);
        require_and_check(pfx + "post_attention_layernorm.weight", {cfg.hidden_size},
                          weights::Storage::f32);
        require_and_check(pfx + "self_attn.q_norm.weight", {cfg.head_dim},
                          weights::Storage::f32);
        require_and_check(pfx + "self_attn.k_norm.weight", {cfg.head_dim},
                          weights::Storage::f32);
        require_and_check(pfx + "self_attn.q_proj.weight", {cfg.q_dim(), cfg.hidden_size},
                          weights::Storage::q4_k);
        require_and_check(pfx + "self_attn.k_proj.weight", {cfg.kv_dim(), cfg.hidden_size},
                          weights::Storage::q4_k);
        require_and_check(pfx + "self_attn.v_proj.weight", {cfg.kv_dim(), cfg.hidden_size},
                          weights::Storage::q4_k);
        require_and_check(pfx + "self_attn.o_proj.weight", {cfg.hidden_size, cfg.q_dim()},
                          weights::Storage::q4_k);
        require_and_check(pfx + "mlp.gate_proj.weight",
                          {cfg.intermediate_size, cfg.hidden_size}, weights::Storage::q4_k);
        require_and_check(pfx + "mlp.up_proj.weight",
                          {cfg.intermediate_size, cfg.hidden_size}, weights::Storage::q4_k);
        require_and_check(pfx + "mlp.down_proj.weight",
                          {cfg.hidden_size, cfg.intermediate_size}, weights::Storage::q4_k);
        require_and_check(pfx + "attention_conv.base_kernel",
                          {2, cfg.conv_kernel_size, cfg.hidden_size}, weights::Storage::f32);
        require_and_check(pfx + "attention_conv.kernel_projection.weight",
                          {cfg.conv_proj_out(), cfg.hidden_size}, weights::Storage::bf16);
        require_and_check(pfx + "mlp_conv.base_kernel",
                          {2, cfg.conv_kernel_size, cfg.hidden_size}, weights::Storage::f32);
        require_and_check(pfx + "mlp_conv.kernel_projection.weight",
                          {cfg.conv_proj_out(), cfg.hidden_size}, weights::Storage::bf16);
    }
    SEPPIA_TEST_EQ(consumed_names.size(), std::size_t{81});

    std::vector<uint16_t> fc_rows(static_cast<std::size_t>(2 * cfg.num_taps() * cfg.hidden_size));
    convert_checkpoint_rows_to_bf16(fc, cfg.hidden_size, cfg.num_taps() * cfg.hidden_size, 0, 2,
                                    fc_rows.data());
    bool any_nonzero = false;
    bool any_finite = false;
    for (uint16_t v : fc_rows) {
        const float f = bf16_to_f32(v);
        if (f != 0.0f) any_nonzero = true;
        if (std::isfinite(f)) any_finite = true;
    }
    SEPPIA_TEST_CHECK(any_nonzero);
    SEPPIA_TEST_CHECK(any_finite);
}

void test_codebook_layout_and_vram_policy() {
    const CodebookLayout i4 = plan_codebook_layout(248320, 256, weights::DenseFormat::int4);
    const CodebookLayout i8 = plan_codebook_layout(248320, 256, weights::DenseFormat::int8);
    SEPPIA_TEST_EQ(i4.total_bytes, std::size_t{65556480});
    SEPPIA_TEST_EQ(i8.total_bytes, std::size_t{129126400});
    const double i4_mib = static_cast<double>(i4.total_bytes) / (1024.0 * 1024.0);
    const double i8_mib = static_cast<double>(i8.total_bytes) / (1024.0 * 1024.0);
    SEPPIA_TEST_NEAR(i4_mib, 62.52, 0.05);
    SEPPIA_TEST_NEAR(i8_mib, 123.14, 0.05);

    constexpr std::size_t k_base = std::size_t{500} << 20;
    constexpr std::size_t k_reserve = std::size_t{256} << 20;
    const std::size_t exact_fit =
        k_reserve + k_base + i4.total_bytes + k_codebook_vram_headroom_bytes;

    SEPPIA_TEST_CHECK(!should_use_host_codebooks(false, 0, k_reserve, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(
        should_use_host_codebooks(true, std::size_t{24} << 30, 0, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(
        !should_use_host_codebooks(std::nullopt, exact_fit, k_reserve, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(
        should_use_host_codebooks(std::nullopt, exact_fit - 1, k_reserve, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(should_use_host_codebooks(std::nullopt, std::size_t{1} << 30,
                                                std::size_t{2} << 30, k_base, i4.total_bytes));
}

void test_dflash2_discovery_and_suffix_policy() {
    test::TempDir tmp("dflash2_discover");
    const std::filesystem::path model_dir = tmp.child("Qwen4-35B");
    const std::filesystem::path upper_df = model_dir / "DFlash2";
    test::write_text_file(model_dir / "config.json", R"({"architectures":["Qwen4ForCausalLM"]})");
    test::write_text_file(upper_df / "config.json", k_qwen4_dflash2_json);

    const auto found = discover_checkpoint(model_dir);
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(found->filename().string(), std::string("DFlash2"));

    const std::filesystem::path sib_model = tmp.child("Inkling-2-Mini");
    const std::filesystem::path sib_df = tmp.child("Inkling-2-Mini-DFlash2");
    test::write_text_file(sib_model / "config.json", R"({"architectures":["Inkling2ForCausalLM"]})");
    test::write_text_file(sib_df / "config.json", k_inkling_dflash2_json);
    const auto found_sib = discover_checkpoint(sib_model);
    SEPPIA_TEST_CHECK(found_sib.has_value());
    SEPPIA_TEST_EQ(found_sib->filename().string(), std::string("Inkling-2-Mini-DFlash2"));

    const std::filesystem::path plain_model = tmp.child("PlainModel");
    test::write_text_file(plain_model / "config.json", R"({"architectures":["Other"]})");
    SEPPIA_TEST_CHECK(!discover_checkpoint(plain_model).has_value());

    draft::Settings default_s{};
    SEPPIA_TEST_CHECK(default_s.has_dflash2_suffix);
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::dflash2, default_s, model_dir));
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, default_s, model_dir));
    SEPPIA_TEST_CHECK(!wants_hybrid_dflash2(draft::Kind::hybrid, default_s, plain_model));

    draft::Settings no_suf{};
    no_suf.has_dflash2_suffix = false;
    SEPPIA_TEST_CHECK(!wants_hybrid_dflash2(draft::Kind::dflash2, no_suf, model_dir));
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, no_suf, model_dir));

    draft::Settings explicit_path{};
    explicit_path.weights_path = upper_df;
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, explicit_path, plain_model));
}

void test_shortlist_tier_plan_and_compact_q4_policy() {
    static_assert(k_shortlist_tier0 == 98304);
    static_assert(k_max_shortlist_tiers == 4);

    const ShortlistTierPlan p_qwen = plan_shortlist_tiers(248320, 16);
    SEPPIA_TEST_EQ(p_qwen.count, 4);
    SEPPIA_TEST_EQ(p_qwen.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_qwen.vocabs[1], 196608);
    SEPPIA_TEST_EQ(p_qwen.vocabs[2], 221184);
    SEPPIA_TEST_EQ(p_qwen.vocabs[3], 248320);

    const ShortlistTierPlan p_ink = plan_shortlist_tiers(200064, 16);
    SEPPIA_TEST_EQ(p_ink.count, 3);
    SEPPIA_TEST_EQ(p_ink.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_ink.vocabs[1], 147456);
    SEPPIA_TEST_EQ(p_ink.vocabs[2], 200064);

    const ShortlistTierPlan p_mid = plan_shortlist_tiers(129280, 16);
    SEPPIA_TEST_EQ(p_mid.count, 3);
    SEPPIA_TEST_EQ(p_mid.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_mid.vocabs[1], 110592);
    SEPPIA_TEST_EQ(p_mid.vocabs[2], 129280);

    const ShortlistTierPlan p_110k = plan_shortlist_tiers(110592, 16);
    SEPPIA_TEST_EQ(p_110k.count, 2);
    SEPPIA_TEST_EQ(p_110k.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_110k.vocabs[1], 110592);

    const ShortlistTierPlan p_boundary = plan_shortlist_tiers(102400, 16);
    SEPPIA_TEST_EQ(p_boundary.count, 1);
    SEPPIA_TEST_EQ(p_boundary.vocabs[0], 102400);

    const ShortlistTierPlan p_small = plan_shortlist_tiers(64000, 16);
    SEPPIA_TEST_EQ(p_small.count, 1);
    SEPPIA_TEST_EQ(p_small.vocabs[0], 64000);

    for (int v : {32000, 40960, 68000, 129280, 200064, 248320, 524288}) {
        const ShortlistTierPlan p = plan_shortlist_tiers(v, 16);
        SEPPIA_TEST_CHECK(p.count >= 1 && p.count <= k_max_shortlist_tiers);
        SEPPIA_TEST_EQ(p.vocabs[static_cast<std::size_t>(p.count - 1)], v);
        for (int i = 1; i < p.count; ++i) {
            SEPPIA_TEST_CHECK(p.vocabs[static_cast<std::size_t>(i)] >
                              p.vocabs[static_cast<std::size_t>(i - 1)]);
        }
    }

    const std::size_t q4_2304 = q4_lm_head_bytes(65024, 2304);
    const std::size_t q4_3072 = q4_lm_head_bytes(32256, 3072);
    SEPPIA_TEST_EQ(q4_2304, std::size_t{4064} * 72u * 288u);
    SEPPIA_TEST_EQ(q4_3072, std::size_t{2016} * 96u * 288u);

    constexpr std::size_t k_reserve = std::size_t{512} << 20;
    const std::size_t exact = k_reserve + q4_2304 + k_compact_q4_vram_headroom_bytes;
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact, k_reserve, 0));
    SEPPIA_TEST_CHECK(should_build_compact_q4(exact, k_reserve, q4_2304));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact - 1, k_reserve, q4_2304));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(k_reserve / 2, k_reserve, q4_2304));
}

#ifdef SEPPIA_HAS_CUDA
void test_nn_ctx_measure_sizing() {
    const auto* aligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1000});
    const auto* unaligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1002});
    auto make_unembed = [&](int rows, int cols,
                            weights::DenseFormat fmt = weights::DenseFormat::bf16,
                            const void* ptr = nullptr) {
        return weights::Dense{ptr, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    };

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    const weights::Dense ink_unembed = make_unembed(200064, cfg.hidden_size);
    const std::size_t draft_bf16 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::bf16, ink_unembed);
    const std::size_t draft_int8 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int8, ink_unembed);
    const std::size_t draft_int4 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int4, ink_unembed);
    const std::size_t commit_bf16 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t commit_int8 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);
    const std::size_t commit_int4 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int4, k_ctx_chunk_rows);

    SEPPIA_TEST_CHECK(draft_bf16 > (256u << 10) && draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(draft_int8 == draft_bf16);
    SEPPIA_TEST_CHECK(draft_int4 == draft_bf16);
    SEPPIA_TEST_CHECK(commit_int4 >= commit_bf16 && commit_int4 < (128u << 20));
    SEPPIA_TEST_CHECK(commit_bf16 > (4u << 20) && commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(commit_int8 >= commit_bf16 && commit_int8 < (128u << 20));
    SEPPIA_TEST_EQ(draft_bf16 % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(commit_int8 % 256u, std::size_t{0});

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_o{nullptr, nullptr, nullptr, nullptr, 2304, 4096, 0, fmt};
        const weights::Dense w_d{nullptr, nullptr, nullptr, nullptr, 2304, 6912, 0, fmt};
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_o, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_d, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 32, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_o, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_h, 33, 16));
    }
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(200064),
                   seppia::kernels::dense::k_gemv_topk_max_blocks);
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(100), 2);

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    const std::size_t q4_draft_bf16 = measure_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::bf16, make_unembed(248320, q4_cfg.hidden_size));
    const std::size_t q4_draft_q6k = measure_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::bf16,
        make_unembed(248320, q4_cfg.hidden_size, weights::DenseFormat::q6_k, aligned_ptr));
    const std::size_t q4_commit_bf16 =
        measure_commit_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t q4_commit_int8 =
        measure_commit_scratch_bytes(q4_cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);
    SEPPIA_TEST_CHECK(q4_draft_bf16 > (256u << 10) && q4_draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(q4_draft_q6k > (256u << 10) && q4_draft_q6k < (4u << 20));
    SEPPIA_TEST_CHECK(q4_commit_bf16 > (4u << 20) && q4_commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(q4_commit_int8 >= q4_commit_bf16 && q4_commit_int8 < (128u << 20));

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
    }
    const weights::Dense w_q6k{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0,
                               weights::DenseFormat::q6_k};
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 64, 16));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 65, 16));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_q6k, 7));
    const weights::Dense w_i4{nullptr, nullptr, nullptr, nullptr, 2048, 10240, 128,
                              weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 8));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 32));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 64));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv(w_i4, 65));
    const weights::Dense w_fc1_g128{nullptr, nullptr, nullptr, nullptr, 13824, 2304, 128,
                                    weights::DenseFormat::int4};
    const weights::Dense w_fc1_g32{nullptr, nullptr, nullptr, nullptr, 12288, 2048, 32,
                                   weights::DenseFormat::int4};
    const weights::Dense w_fc1_odd{nullptr, nullptr, nullptr, nullptr, 1025, 2048, 128,
                                   weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_g128, 7));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_g32, 32));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_odd, 7));

    const auto* dummy_map = reinterpret_cast<const int32_t*>(std::uintptr_t{0x2000});
    for (int cols : {2048, 2304, 3072}) {
        for (weights::DenseFormat fmt :
             {weights::DenseFormat::bf16, weights::DenseFormat::fp8, weights::DenseFormat::int8,
              weights::DenseFormat::q8_0, weights::DenseFormat::q4_k, weights::DenseFormat::q6_k,
              weights::DenseFormat::nvfp4}) {
            const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, cols, 0, fmt};
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(w_h));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_h, 1, 16));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 16));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_h, 64, 16));
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_h, 0, 16));
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_h, 65, 16));
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 17));
            weights::Dense w_mapped = w_h;
            w_mapped.row_map = dummy_map;
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(w_mapped));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_mapped, 7, 16));
        }
    }
    for (weights::DenseFormat fmt :
         {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k, weights::DenseFormat::q6_k}) {
        weights::Dense w_s8{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        w_s8.layout = weights::DenseLayout::s8tc_16x32;
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(w_s8));
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_s8, 7, 16));
    }
    const weights::Dense w_bad_cols{nullptr, nullptr, nullptr, nullptr, 200064, 2032, 0,
                                    weights::DenseFormat::bf16};
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(w_bad_cols));
    const weights::Dense w_bad_kquant{nullptr, nullptr, nullptr, nullptr, 200064, 224, 0,
                                      weights::DenseFormat::q6_k};
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(w_bad_kquant));

    const std::size_t ink_q4_scratch = measure_draft_scratch_bytes(
        cfg, weights::DenseFormat::bf16, ink_unembed, 200064, false, 0, 0, 0, true);
    SEPPIA_TEST_CHECK(ink_q4_scratch >= draft_bf16 && ink_q4_scratch < (8u << 20));

    const weights::Dense w_q6k_aligned =
        make_unembed(248320, 2048, weights::DenseFormat::q6_k, aligned_ptr);
    const weights::Dense w_q6k_unaligned =
        make_unembed(248320, 2048, weights::DenseFormat::q6_k, unaligned_ptr);
    const std::size_t q4_draft_q6k_aligned =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q6k_aligned, 248320);
    const std::size_t q4_draft_q6k_unaligned =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q6k_unaligned, 248320);
    SEPPIA_TEST_EQ(q4_draft_q6k_aligned, q4_draft_q6k);
    SEPPIA_TEST_CHECK(q4_draft_q6k_unaligned > q4_draft_q6k_aligned);

    const weights::Dense w_q8 = make_unembed(248320, 2048, weights::DenseFormat::q8_0, aligned_ptr);
    const std::size_t q4_draft_q8_full =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, 248320);
    const std::size_t q4_draft_q8_default =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8);
    const std::size_t q4_draft_q8_pruned =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, 151936);
    SEPPIA_TEST_EQ(q4_draft_q8_default, q4_draft_q8_full);
    SEPPIA_TEST_CHECK(q4_draft_q8_pruned < q4_draft_q8_full);

    SEPPIA_TEST_THROWS(measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, -1),
                       std::runtime_error);
    const weights::Dense w_bad = make_unembed(248320, 1024, weights::DenseFormat::bf16, aligned_ptr);
    SEPPIA_TEST_THROWS(measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_bad),
                       std::runtime_error);

    Config muse_cfg{};
    muse_cfg.hidden_size = 6656;
    muse_cfg.intermediate_size = 19968;
    muse_cfg.num_layers = 5;
    muse_cfg.num_attention_heads = 32;
    muse_cfg.num_kv_heads = 8;
    muse_cfg.head_dim = 128;
    muse_cfg.vocab_size = 202048;
    muse_cfg.sliding_window = 2048;
    muse_cfg.use_sliding_window = true;
    muse_cfg.is_causal = false;
    muse_cfg.rms_norm_eps = 1e-5f;
    muse_cfg.rope_theta = 500000.0f;
    muse_cfg.block_size = 16;
    muse_cfg.mask_token_id = 201818;
    muse_cfg.conv_kernel_size = 2;
    muse_cfg.conv_group_size = 16;
    muse_cfg.selector_rank = 256;
    muse_cfg.selector_top_k = 16;
    muse_cfg.target_layer_ids = {1, 13, 25, 37, 49};
    muse_cfg.validate();
    const weights::Dense w_muse_q4k =
        make_unembed(202048, 6656, weights::DenseFormat::q4_k, aligned_ptr);
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(w_muse_q4k));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_muse_q4k, 1, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_muse_q4k, 7, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_muse_q4k, 64, 16));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_muse_q4k, 7, 17));
    SEPPIA_TEST_CHECK(q4_lm_head_bytes(202048 - k_shortlist_hot_slots, 6656) > 0);
    const std::size_t muse_scratch =
        measure_draft_scratch_bytes(muse_cfg, weights::DenseFormat::bf16, w_muse_q4k, 202048);
    const std::size_t muse_compact = measure_draft_scratch_bytes(
        muse_cfg, weights::DenseFormat::bf16, w_muse_q4k, 202048, false, 0, 0, 0, true);
    SEPPIA_TEST_CHECK(muse_scratch > (256u << 10) && muse_scratch < (16u << 20));
    SEPPIA_TEST_CHECK(muse_compact >= muse_scratch && muse_compact < (16u << 20));
}
#endif

void test_shared_weights_vocab_and_anchor_validation() {
    const Config cfg = parse_config_json(k_qwen4_dflash2_json);
    alignas(16) std::byte dummy_buf[16]{};

    draft::SharedWeights sw{};
    sw.embed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, cfg.vocab_size, cfg.hidden_size,
                              0, weights::DenseFormat::bf16};
    sw.unembed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, cfg.vocab_size,
                                cfg.hidden_size, 0, weights::DenseFormat::bf16};
    validate_shared_weights(cfg, sw);

    draft::SharedWeights smaller_unembed = sw;
    smaller_unembed.unembed.rows = cfg.vocab_size - 128;
    validate_shared_weights(cfg, smaller_unembed);

    draft::SharedWeights oversized_unembed = sw;
    oversized_unembed.unembed.rows = cfg.vocab_size + 1;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, oversized_unembed), std::runtime_error);

    draft::SharedWeights tiny_embed = sw;
    tiny_embed.embed.rows = cfg.mask_token_id;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, tiny_embed), std::runtime_error);

    draft::SharedWeights wrong_hidden = sw;
    wrong_hidden.unembed.cols = cfg.hidden_size / 2;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, wrong_hidden), std::runtime_error);

    draft::SharedWeights null_embed = sw;
    null_embed.embed.data = nullptr;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, null_embed), std::runtime_error);

    constexpr int k_vocab = 248320;
    for (int32_t valid_tok : {0, 1, k_vocab / 2, k_vocab - 1}) {
        models::validate_sampled_token(valid_tok, k_vocab);
    }
    const std::array<int32_t, 5> bad_toks{
        -1, std::numeric_limits<int32_t>::min(), k_vocab, k_vocab + 1,
        std::numeric_limits<int32_t>::max()};
    for (int32_t bad_tok : bad_toks) {
        bool caught = false;
        try {
            models::validate_sampled_token(bad_tok, k_vocab);
        } catch (const std::runtime_error& e) {
            caught = (std::string_view(e.what()) == "invalid_logits");
        }
        SEPPIA_TEST_CHECK(caught);

        const std::array<int32_t, 3> seq{42, bad_tok, 7};
        SEPPIA_TEST_THROWS(models::validate_sampled_tokens(seq, k_vocab), std::runtime_error);
    }
}

}

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_checkpoint_detection();
        test_gguf_config_parsing_and_validation();
        test_gguf_checkpoint_discovery();
        test_gguf_aliases_shapes_and_row_conversion();
        test_muse_shared_q4_validation();
        test_codebook_layout_and_vram_policy();
        test_dflash2_discovery_and_suffix_policy();
        test_shortlist_tier_plan_and_compact_q4_policy();
        test_shared_weights_vocab_and_anchor_validation();
        test_real_muse_glimmer_dflash_gguf();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
#endif
    });
}
