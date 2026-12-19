#include "gguf_writer.h"
#include "models/common/probe_helpers.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/probe.h"
#include "models/muse_glimmer/prompt.h"
#include "seppia/kv.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::text;
namespace mg = seppia::models::muse_glimmer;
using OJson = nlohmann::ordered_json;
using Json = nlohmann::json;

constexpr std::array<std::string_view, 9> k_specials = {
    mg::k_bos_token, mg::k_eos_token, mg::k_eom_token, mg::k_eot_token,
    mg::k_start_token, mg::k_message_token, mg::k_image_token, mg::k_video_token,
    mg::k_patch_token,
};

void verify_muse_config(const ModelConfig& cfg) {
    SEPPIA_TEST_EQ(cfg.hidden, 6656);
    SEPPIA_TEST_EQ(cfg.num_layers, 52);
    SEPPIA_TEST_EQ(cfg.num_visits, 52);
    SEPPIA_TEST_EQ(cfg.full_visits, 13);
    SEPPIA_TEST_EQ(cfg.sliding_visits, 39);
    SEPPIA_TEST_EQ(cfg.q_heads, 32);
    SEPPIA_TEST_EQ(cfg.kv_heads, 2);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.gqa(), 16);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_EQ(cfg.inter_size, 19968);
    SEPPIA_TEST_EQ(cfg.experts, 0);
    SEPPIA_TEST_EQ(cfg.top_k, 0);
    SEPPIA_TEST_EQ(cfg.vocab_size, 202048);
    SEPPIA_TEST_EQ(cfg.vocab_padded, 202048);
    SEPPIA_TEST_EQ(cfg.rotary_dim, 128);
    SEPPIA_TEST_EQ(cfg.full_attn_interval, 4);
    SEPPIA_TEST_CHECK(cfg.rope_kind == RopeKind::neox);
    SEPPIA_TEST_CHECK(std::fabs(cfg.rope_theta - 500000.0f) < 1.0f);
    SEPPIA_TEST_CHECK(std::fabs(cfg.rms_norm_eps - 1e-5f) < 1e-7f);
    SEPPIA_TEST_CHECK(std::fabs(cfg.qk_scale_factor - 3.87f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(cfg.output_multiplier - 0.19611613513818404f) < 1e-7f);
    SEPPIA_TEST_CHECK(std::fabs(cfg.post_norm_eps - 1e-8f) < 1e-10f);
    SEPPIA_TEST_CHECK(std::fabs(cfg.final_logit_softcap - 20.0f) < 1e-6f);
    SEPPIA_TEST_CHECK(cfg.has_vision);
    SEPPIA_TEST_CHECK(!cfg.has_mtp);
    SEPPIA_TEST_EQ(cfg.max_position_embeddings, 1048576);
    SEPPIA_TEST_EQ(cfg.vision_image_token_id, 200092);
    SEPPIA_TEST_EQ(cfg.vision_video_token_id, 200091);
    SEPPIA_TEST_CHECK(cfg.full_layer_mask == ModelConfig::muse_glimmer_15_30b_full_layer_mask());
    SEPPIA_TEST_CHECK(cfg.no_rope_layer_mask == cfg.full_layer_mask);
    SEPPIA_TEST_EQ(cfg.full_attention_layer_count(), 13);

    int full = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool want_full = ((l + 1) % 4) == 0;
        SEPPIA_TEST_EQ(cfg.layer_is_full_attention(l), want_full);
        SEPPIA_TEST_EQ(cfg.layer_uses_rope(l), !want_full);
        SEPPIA_TEST_EQ(mg::is_full_layer(l), want_full);
        SEPPIA_TEST_EQ(mg::layer_uses_rope(l), !want_full);
        if (want_full) {
            ++full;
            SEPPIA_TEST_EQ(mg::full_layer_slot(l), l / 4);
        } else {
            SEPPIA_TEST_EQ(mg::full_layer_slot(l), -1);
        }
    }
    SEPPIA_TEST_EQ(full, 13);
}

void test_arch_detection_and_default_config() {
    SEPPIA_TEST_CHECK(models::classify_arch("muse-glimmer") == models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(models::classify_arch("muse_glimmer") == models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(models::classify_arch("muse_glimmer_text") ==
                      models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(models::classify_arch("MuseGlimmerForConditionalGeneration") ==
                      models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(models::classify_arch("muse-glimmer-1.5-30b") ==
                      models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::name_of(models::ArchFamily::muse_glimmer),
                   std::string_view("muse_glimmer"));

    const models::Family* fam = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(fam != nullptr);
    SEPPIA_TEST_EQ(mg::family().id, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(fam->name, std::string_view("muse_glimmer"));
    SEPPIA_TEST_CHECK(fam->matches_arch("muse-glimmer"));
    SEPPIA_TEST_CHECK(fam->matches_arch("muse_glimmer_text"));
    SEPPIA_TEST_CHECK(!fam->matches_arch("qwen4_moe"));
    SEPPIA_TEST_CHECK(models::probe_family("muse-glimmer") == fam);
    SEPPIA_TEST_CHECK(models::probe_family("muse_glimmer_text") == fam);
    SEPPIA_TEST_CHECK(models::probe_family("MuseGlimmerForConditionalGeneration") == fam);

    const Sampling s = fam->default_sampling();
    SEPPIA_TEST_CHECK(std::fabs(s.temperature - 1.0f) < 1e-6f);
    SEPPIA_TEST_CHECK(std::fabs(s.top_p - 0.95f) < 1e-6f);
    SEPPIA_TEST_CHECK(s.top_k.has_value());
    SEPPIA_TEST_EQ(*s.top_k, 64);

    const ModelConfig cfg = ModelConfig::muse_glimmer_15_30b();
    verify_muse_config(cfg);
    const ModelConfig dflt = fam->default_config();
    SEPPIA_TEST_CHECK(dflt == cfg);
}

std::string layer_types_json() {
    Json arr = Json::array();
    for (int l = 0; l < 52; ++l) {
        arr.push_back(((l + 1) % 4) == 0 ? "full_attention" : "sliding_attention");
    }
    return arr.dump();
}

std::string layer_rope_theta_json() {
    Json arr = Json::array();
    for (int l = 0; l < 52; ++l) arr.push_back(((l + 1) % 4) == 0 ? 0.0 : 500000.0);
    return arr.dump();
}

Json make_hf_config(bool include_layer_types, bool include_rope_theta) {
    Json text = {
        {"model_type", "muse_glimmer_text"},
        {"hidden_size", 6656},
        {"num_hidden_layers", 52},
        {"num_attention_heads", 32},
        {"num_key_value_heads", 2},
        {"head_dim", 128},
        {"intermediate_size", 19968},
        {"hidden_activation", "silu"},
        {"vocab_size", 202048},
        {"max_position_embeddings", 1048576},
        {"sliding_window", 2048},
        {"layer_types", include_layer_types ? Json::parse(layer_types_json()) : Json(nullptr)},
        {"layer_rope_theta", include_rope_theta ? Json::parse(layer_rope_theta_json()) : Json(nullptr)},
        {"rms_norm_eps", 1e-5},
        {"post_norm_eps", 1e-8},
        {"qk_scale_factor", 3.87},
        {"output_multiplier", 0.19611613513818404},
        {"final_logit_softcapping", 20.0},
        {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
        {"tie_word_embeddings", false},
        {"bos_token_id", 200000},
        {"eos_token_id", 200001},
        {"pad_token_id", 200018},
    };
    if (!include_layer_types) text.erase("layer_types");
    if (!include_rope_theta) text.erase("layer_rope_theta");
    return Json{
        {"architectures", {"MuseGlimmerForConditionalGeneration"}},
        {"model_type", "muse_glimmer"},
        {"dtype", "bfloat16"},
        {"image_token_id", 200092},
        {"video_token_id", 200091},
        {"out_hidden_size", 6144},
        {"projector_hidden_size", 4096},
        {"text_config", std::move(text)},
        {"vision_config",
         {{"model_type", "muse_glimmer_vision"},
          {"hidden_size", 1536},
          {"intermediate_size", 8960},
          {"num_hidden_layers", 50},
          {"num_attention_heads", 16},
          {"patch_size", 14},
          {"merge_size", 2},
          {"hidden_act", "gelu"}}},
    };
}

void test_json_probe() {
    test::TempDir tmp("seppia_muse_json_probe");

    const auto full_dir = tmp.child("full");
    test::write_text_file(full_dir / "config.json", make_hf_config(true, true).dump(2));
    const models::DetectedModel det = models::detect_model(full_dir);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det.arch_name, std::string("muse_glimmer"));
    verify_muse_config(det.config);

    const auto text_only_dir = tmp.child("text_model_type");
    Json text_only = make_hf_config(true, true);
    text_only.erase("model_type");
    text_only.erase("architectures");
    test::write_text_file(text_only_dir / "config.json", text_only.dump(2));
    const models::DetectedModel det_text = models::detect_model(text_only_dir);
    SEPPIA_TEST_CHECK(det_text.family == models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det_text.arch_name, std::string("muse_glimmer_text"));
    verify_muse_config(det_text.config);

    const auto no_arrays_dir = tmp.child("no_arrays");
    test::write_text_file(no_arrays_dir / "config.json", make_hf_config(false, false).dump(2));
    const models::DetectedModel det_no = models::detect_model(no_arrays_dir);
    SEPPIA_TEST_CHECK(det_no.family == models::ArchFamily::muse_glimmer);
    verify_muse_config(det_no.config);

    const auto rope_only_dir = tmp.child("rope_only");
    test::write_text_file(rope_only_dir / "config.json", make_hf_config(false, true).dump(2));
    const models::DetectedModel det_rope = models::detect_model(rope_only_dir);
    SEPPIA_TEST_CHECK(det_rope.family == models::ArchFamily::muse_glimmer);
    verify_muse_config(det_rope.config);

    const auto bad_dir = tmp.child("bad_layer_types");
    Json bad = make_hf_config(true, true);
    bad["text_config"]["layer_types"] = Json::array({"sliding_attention"});
    test::write_text_file(bad_dir / "config.json", bad.dump(2));
    SEPPIA_TEST_THROWS(models::detect_model(bad_dir), std::invalid_argument);

    const auto bad_type_dir = tmp.child("bad_layer_type");
    Json bad_type = make_hf_config(true, true);
    bad_type["text_config"]["layer_types"][0] = "mamba_attention";
    test::write_text_file(bad_type_dir / "config.json", bad_type.dump(2));
    SEPPIA_TEST_THROWS(models::detect_model(bad_type_dir), std::invalid_argument);
}

void write_synthetic_muse_gguf(const std::filesystem::path& path, bool include_pattern,
                               std::size_t pattern_len = 52) {
    test::GgufWriter w;
    w.header(0, include_pattern ? 16 : 15);
    w.kv_str("general.architecture", "muse-glimmer");
    w.kv_u32("muse-glimmer.block_count", 52);
    w.kv_u32("muse-glimmer.context_length", 1048576);
    w.kv_u32("muse-glimmer.embedding_length", 6656);
    w.kv_u32("muse-glimmer.feed_forward_length", 19968);
    w.kv_u32("muse-glimmer.attention.head_count", 32);
    w.kv_u32("muse-glimmer.attention.head_count_kv", 2);
    w.kv_u32("muse-glimmer.attention.key_length", 128);
    w.kv_u32("muse-glimmer.attention.value_length", 128);
    w.kv_u32("muse-glimmer.vocab_size", 202048);
    w.kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
    w.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
    w.kv_f32("muse-glimmer.logit_scale", 0.1961161345243454f);
    w.kv_u32("muse-glimmer.attention.sliding_window", 2048);
    if (include_pattern) {
        std::array<bool, 52> pattern{};
        for (int l = 0; l < 52; ++l) pattern[static_cast<std::size_t>(l)] = ((l + 1) % 4) != 0;
        w.kv_bool_array("muse-glimmer.attention.sliding_window_pattern",
                        std::span<const bool>(pattern.data(), pattern_len));
    }
    w.pad_to(32);
    w.write_to(path);
}

void test_gguf_probe() {
    test::TempDir tmp("seppia_muse_gguf_probe");
    const auto path = tmp.child("muse.gguf");
    write_synthetic_muse_gguf(path, true);
    const models::DetectedModel det = models::detect_model(path);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det.arch_name, std::string("muse-glimmer"));
    verify_muse_config(det.config);

    const auto path_no_pattern = tmp.child("muse_no_pattern.gguf");
    write_synthetic_muse_gguf(path_no_pattern, false);
    const models::DetectedModel det2 = models::detect_model(path_no_pattern);
    SEPPIA_TEST_CHECK(det2.family == models::ArchFamily::muse_glimmer);
    verify_muse_config(det2.config);

    const auto path_bad_pattern = tmp.child("muse_bad_pattern.gguf");
    write_synthetic_muse_gguf(path_bad_pattern, true, 51);
    SEPPIA_TEST_THROWS(models::detect_model(path_bad_pattern), std::invalid_argument);
}

void test_probe_footprint() {
    models::DetectedModel det{};
    det.family = models::ArchFamily::muse_glimmer;
    det.config = ModelConfig::muse_glimmer_15_30b();
    models::FootprintProbeInput in{};
    in.config = det.config;
    const gpu::ModelFootprint fp = models::probe_footprint(det, in);
    const auto idx = static_cast<std::size_t>(kv::Format::fp8);
    SEPPIA_TEST_CHECK(fp.kv_by_format[idx].bytes_per_page > 0);
    SEPPIA_TEST_EQ(fp.kv_by_format[idx].bytes_per_page,
                   kv::total_bytes(kv::Format::fp8, fp.kv_by_format[idx].page_tokens, det.config));
    SEPPIA_TEST_EQ(kv::total_bytes(kv::Format::fp8, 1048576, det.config),
                   std::size_t{6656} * 1048576u);
    SEPPIA_TEST_EQ(kv::total_bytes(kv::Format::bf16, 1048576, det.config),
                   std::size_t{13312} * 1048576u);
    SEPPIA_TEST_CHECK(fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)].bytes_per_page >
                      fp.kv_by_format[idx].bytes_per_page);
    SEPPIA_TEST_CHECK(!fp.supports_nvme_experts);
}

ChatFormat make_muse_format() {
    const text::ChatDialect& d = mg::chat_dialect();
    return test::make_chat_format(k_specials, d.fallback_template, d);
}

void test_dialect_and_render() {
    const text::ChatDialect& d = mg::chat_dialect();
    SEPPIA_TEST_EQ(d.name, std::string_view("muse_glimmer"));
    SEPPIA_TEST_CHECK(d.framing == text::ChatFraming::structured_header);
    SEPPIA_TEST_CHECK(d.effort_policy == text::EffortPolicy::four_tier_lmhx);
    SEPPIA_TEST_EQ(d.probe_token, std::string_view("<|start|>"));
    SEPPIA_TEST_EQ(d.probe_token_alt, std::string_view("<|message|>"));
    SEPPIA_TEST_EQ(d.turn_open, std::string_view("<|start|>"));
    SEPPIA_TEST_EQ(d.turn_close, std::string_view("<|eot|>"));
    SEPPIA_TEST_EQ(d.required_stops[0], std::string_view("<|eot|>"));
    SEPPIA_TEST_EQ(d.image_placeholder, std::string_view("<|patch|>"));
    SEPPIA_TEST_EQ(d.fallback_image_placeholder_id, 200092);
    SEPPIA_TEST_CHECK(d.tool_framing == text::ToolFraming::inline_xml);
    SEPPIA_TEST_CHECK(d.tag_tools.active());
    SEPPIA_TEST_EQ(d.tag_tools.invoke_open, std::string_view("<atem:invoke name=\""));
    SEPPIA_TEST_EQ(d.tag_tools.param_open, std::string_view("<atem:parameter name=\""));
    SEPPIA_TEST_CHECK(!d.fallback_template.empty());
    SEPPIA_TEST_CHECK(d.prefer_fallback_template);
    SEPPIA_TEST_EQ(d.message_body_token, std::string_view("<|message|>"));
    SEPPIA_TEST_EQ(d.reasoning_recipient, std::string_view("to=self"));

    const ChatFormat fmt = make_muse_format();
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("muse_glimmer"));
    SEPPIA_TEST_EQ(fmt.image_placeholder_id(), *fmt.tokenizer().token_id("<|patch|>"));

    const OJson msgs = OJson::array({
        {{"role", "system"}, {"content", "Be terse."}},
        {{"role", "user"}, {"content", "What is 2+2?"}},
    });
    ChatOptions opts;
    const text::RenderedPrompt base = fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_CHECK(base.text.starts_with("<|start|>system<|message|>"));
    SEPPIA_TEST_CHECK(base.text.find("You are an open source large language model") != std::string::npos);
    SEPPIA_TEST_CHECK(base.text.find("Knowledge cutoff: 2026-02-28.") != std::string::npos);
    SEPPIA_TEST_CHECK(base.text.find("Current date: ") != std::string::npos);
    SEPPIA_TEST_CHECK(base.text.find("Be terse.") != std::string::npos);
    SEPPIA_TEST_CHECK(base.text.find("Reasoning strength: 512.") != std::string::npos);
    SEPPIA_TEST_CHECK(base.text.find("<|start|>user<|message|>What is 2+2?<|eot|>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(base.text.ends_with("<|start|>assistant"));

    const std::array<std::pair<std::string_view, std::string_view>, 4> levels = {{
        {"low", "8"}, {"medium", "32"}, {"high", "256"}, {"xhigh", "512"},
    }};
    for (const auto& [level, strength] : levels) {
        ChatOptions o;
        o.reasoning_effort = std::string(level);
        const text::RenderedPrompt r = fmt.render(msgs, nullptr, o);
        const std::string want = "Reasoning strength: " + std::string(strength) + ".";
        SEPPIA_TEST_CHECK(r.text.find(want) != std::string::npos);
    }
    {
        ChatOptions o;
        o.reasoning_effort = "none";
        const text::RenderedPrompt r = fmt.render(msgs, nullptr, o);
        SEPPIA_TEST_CHECK(r.text.find("Reasoning strength: 8.") != std::string::npos);
    }
    {
        ChatOptions o;
        o.reasoning_effort = "bogus";
        SEPPIA_TEST_THROWS(fmt.render(msgs, nullptr, o), text::ChatError);
    }

    const OJson tools = OJson::array({
        {{"type", "function"},
         {"function",
          {{"name", "lookup"},
           {"description", "Look up a value"},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"key", {{"type", "string"}}}}},
             {"required", {"key"}}}}}}},
    });
    {
        ChatOptions o;
        o.reasoning_effort = "high";
        const text::RenderedPrompt r = fmt.render(msgs, tools, o);
        SEPPIA_TEST_CHECK(r.text.find("lookup") != std::string::npos);
        SEPPIA_TEST_CHECK(r.text.find("<atem:function_calls>") != std::string::npos);
        SEPPIA_TEST_CHECK(r.text.find("Reasoning strength: 256.") != std::string::npos);
    }

    const OJson history = OJson::array({
        {{"role", "user"}, {"content", "hi"}},
        {{"role", "assistant"}, {"reasoning_content", "think"}, {"content", "hello"}},
    });
    const text::RenderedPrompt hr = fmt.render(history, nullptr, opts);
    SEPPIA_TEST_CHECK(
        hr.text.find("<|start|>assistant to=self<|message|>think<|eom|>"
                     "<|start|>assistant to=user<|message|>hello<|eot|>") != std::string::npos);
}

void test_stream_parser() {
    const ChatFormat fmt = make_muse_format();
    {
        const std::string seq =
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=commentary<|message|>visible<|eom|>"
            "<|start|>assistant to=user<|message|>final<|eot|>";
        const auto ids = fmt.tokenizer().encode(seq, true);
        StreamParser p = fmt.parser({});
        std::vector<text::Delta> deltas;
        for (const int32_t id : ids) p.feed(id, deltas);
        p.finish(deltas);
        const text::Completion c = p.result();
        SEPPIA_TEST_EQ(c.reasoning_content, std::string("plan"));
        SEPPIA_TEST_EQ(c.content, std::string("visiblefinal"));
        SEPPIA_TEST_CHECK(c.tool_calls.empty());
        SEPPIA_TEST_CHECK(c.finish_reason.has_value());
        SEPPIA_TEST_EQ(*c.finish_reason, std::string("stop"));
        SEPPIA_TEST_CHECK(p.reasoning_tokens() > 0);
    }
    {
        const OJson tools = OJson::array({
            {{"type", "function"},
             {"function",
              {{"name", "lookup"},
               {"description", "Look up a value"},
               {"parameters",
                {{"type", "object"},
                 {"properties", {{"key", {{"type", "string"}}}}},
                 {"required", {"key"}}}}}}},
        });
        const std::string seq =
            " to=lookup<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"lookup\">\n"
            "<atem:parameter name=\"key\">x</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        text::StreamOptions so;
        so.tools = tools;
        StreamParser p = fmt.parser({}, std::move(so));
        const auto ids = fmt.tokenizer().encode(seq, true);
        std::vector<text::Delta> deltas;
        for (const int32_t id : ids) p.feed(id, deltas);
        p.finish(deltas);
        const text::Completion c = p.result();
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c.tool_calls[0].name, std::string("lookup"));
        const OJson args = OJson::parse(c.tool_calls[0].arguments);
        SEPPIA_TEST_EQ(args.at("key").get<std::string>(), std::string("x"));
        SEPPIA_TEST_CHECK(c.finish_reason.has_value());
        SEPPIA_TEST_EQ(*c.finish_reason, std::string("tool_calls"));
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_muse_glimmer", [] {
        test_arch_detection_and_default_config();
        test_json_probe();
        test_gguf_probe();
        test_probe_footprint();
        test_dialect_and_render();
        test_stream_parser();
    });
}
