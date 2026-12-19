#include "seppia/draft.h"
#include "seppia/engine.h"
#include "engine/options.h"
#include "engine/validate.h"
#include "models/muse_glimmer/prompt.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace seppia;

struct Scenario {
    std::string name;
    std::string prompt;
    int max_new = 64;
    float temp = 0.0f;
    uint64_t seed = 0;
    float pres = 0.0f;
    float freq = 0.0f;
    float rep = 1.0f;
    int rep_last = 0;
    std::vector<std::pair<int32_t, float>> bias;
    std::vector<int32_t> forced;
    std::vector<int32_t> stops;
    bool check_near_tie = false;
};

struct Result {
    std::vector<int32_t> tokens;
    FinishReason finish = FinishReason::length;
    int rounds = 0;
    int accepted = 0;
};

int g_failures = 0;

Result run_one(Engine& e, const Scenario& sc, const text::RenderedPrompt& rp) {
    Sampling s{};
    s.temperature = sc.temp;
    s.seed = sc.seed;
    s.top_k = 64;
    s.top_p = 0.95f;
    s.presence_penalty = sc.pres;
    s.frequency_penalty = sc.freq;
    s.repeat_penalty = sc.rep;
    s.repeat_last_n = sc.rep_last;
    s.logit_bias = sc.bias;
    s.forced = sc.forced;
    Prompt p{rp.ids, {}};
    if (rp.gen_prompt_tokens > 0 &&
        static_cast<std::size_t>(rp.gen_prompt_tokens) < rp.ids.size()) {
        p.checkpoint_splits[0] = static_cast<int>(rp.ids.size()) - rp.gen_prompt_tokens;
        p.checkpoint_split_count = 1;
    }
    Result r;
    GenerateStats st = e.generate(p, sc.max_new, s, sc.stops,
                                   [&](std::span<const int32_t> chunk) {
                                       r.tokens.insert(r.tokens.end(), chunk.begin(),
                                                       chunk.end());
                                       return true;
                                   });
    r.finish = st.finish;
    r.rounds = st.spec_rounds;
    r.accepted = st.spec_accepted_tokens;
    return r;
}

bool near_tie_greedy(const Options& plain, const text::RenderedPrompt& rp,
                     const Result& spec_r, const Result& plain_r) {
    int diff = -1;
    for (std::size_t i = 0; i < std::min(spec_r.tokens.size(), plain_r.tokens.size()); ++i) {
        if (spec_r.tokens[i] != plain_r.tokens[i]) {
            diff = static_cast<int>(i);
            break;
        }
    }
    if (diff < 0) return spec_r.tokens.size() == plain_r.tokens.size();
    validate::LogitsSession session(plain, false);
    std::vector<float> logits = session.prefill_logits(rp.ids);
    for (int d = 0; d < diff; ++d) {
        logits = session.decode_logits(plain_r.tokens[static_cast<std::size_t>(d)],
                                       static_cast<int>(rp.ids.size()) + d);
    }
    const int top = static_cast<int>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    const int st = spec_r.tokens[static_cast<std::size_t>(diff)];
    const double gap = static_cast<double>(logits[static_cast<std::size_t>(top)]) -
                       static_cast<double>(logits[static_cast<std::size_t>(st)]);
    std::printf("  near-tie check diff=%d top=%d spec=%d gap=%.4f\n", diff, top, st, gap);
    return gap <= 0.25;
}

}  // namespace

int main() {
    const char* env_model = std::getenv("SEPPIA_MODEL_PATH");
    if (env_model == nullptr || *env_model == '\0') {
        std::printf("SKIP: SEPPIA_MODEL_PATH is not set\n");
        return 77;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    const std::filesystem::path model_path(env_model);
    const std::filesystem::path draft_path =
        model_path.parent_path() / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
    if (!std::filesystem::exists(model_path) || !std::filesystem::exists(draft_path)) {
        std::printf("SKIP: Muse-Glimmer model or DFlash2 GGUF is not present\n");
        return 77;
    }
    cudaSetDevice(0);
    text::ChatFormat fmt =
        text::ChatFormat::load(model_path, models::muse_glimmer::chat_dialect());

    const std::string p_explain =
        "Explain in detail how a modern GPU executes a matrix multiplication. Include shared "
        "memory, tensor cores, and memory bandwidth.";
    const std::string p_code =
        "Write a complete C++ function that computes the longest common subsequence of two "
        "strings, with tests and explanation.";

    std::vector<Scenario> scenarios;
    {
        Scenario s;
        s.name = "greedy_explain";
        s.prompt = p_explain;
        s.max_new = 64;
        s.check_near_tie = true;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "greedy_code";
        s.prompt = p_code;
        s.max_new = 64;
        s.check_near_tie = true;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "temp08_code";
        s.prompt = p_code;
        s.max_new = 96;
        s.temp = 0.8f;
        s.seed = 1234;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "penalties_greedy";
        s.prompt = p_code;
        s.max_new = 64;
        s.pres = 0.5f;
        s.freq = 0.5f;
        s.rep = 1.1f;
        s.rep_last = 32;
        s.check_near_tie = true;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "penalties_temp";
        s.prompt = p_code;
        s.max_new = 96;
        s.temp = 0.8f;
        s.seed = 99;
        s.pres = 0.5f;
        s.freq = 0.3f;
        s.rep = 1.05f;
        s.rep_last = 16;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "logit_bias";
        s.prompt = p_code;
        s.max_new = 64;
        s.bias = {{1023, 3.0f}, {26, -2.0f}, {328, 1.5f}};
        s.check_near_tie = true;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "stop_token";
        s.prompt = p_explain;
        s.max_new = 64;
        s.stops = {1023};
        s.check_near_tie = true;
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "forced_tokens";
        s.prompt = p_code;
        s.max_new = 16;
        s.forced = {328, 19669, 200023, 2991, 1657, 328, 5210, 262, 6551, 354, 1881, 1023};
        scenarios.push_back(s);
    }
    {
        Scenario s;
        s.name = "forced_temp";
        s.prompt = p_code;
        s.max_new = 12;
        s.temp = 0.7f;
        s.seed = 7;
        s.forced = {1023, 511, 67654, 290, 39928, 4595, 140361, 323};
        scenarios.push_back(s);
    }

    std::vector<text::RenderedPrompt> rendered;
    for (const Scenario& sc : scenarios) {
        nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
        msgs.push_back(nlohmann::ordered_json{{"role", "user"}, {"content", sc.prompt}});
        rendered.push_back(fmt.render(msgs, nlohmann::ordered_json::array(), text::ChatOptions{}));
    }

    Options plain{};
    plain.model_path = model_path;
    plain.use_cuda_graphs = true;
    plain.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 4096};
    plain.overrides.drafter = draft::Kind::none;
    plain.overrides.vision_mode = gpu::VisionMode::off;
    Options spec = plain;
    spec.overrides.drafter = draft::Kind::dflash2;
    spec.drafter.weights_path = draft_path;

    std::vector<Result> spec_res(scenarios.size());
    {
        std::unique_ptr<Engine> e = open_engine(spec);
        for (std::size_t i = 0; i < scenarios.size(); ++i) {
            spec_res[i] = run_one(*e, scenarios[i], rendered[i]);
        }
    }
    std::vector<Result> plain_res(scenarios.size());
    {
        std::unique_ptr<Engine> e = open_engine(plain);
        for (std::size_t i = 0; i < scenarios.size(); ++i) {
            plain_res[i] = run_one(*e, scenarios[i], rendered[i]);
        }
    }

    for (std::size_t i = 0; i < scenarios.size(); ++i) {
        const Scenario& sc = scenarios[i];
        const Result& a = spec_res[i];
        const Result& b = plain_res[i];
        const bool exact =
            a.tokens == b.tokens && a.finish == b.finish;
        const bool ok =
            exact || (sc.check_near_tie && sc.temp <= 0.0f && sc.bias.empty() &&
                      sc.forced.empty() && near_tie_greedy(plain, rendered[i], a, b));
        if (!ok) {
            ++g_failures;
            std::printf("FAIL %s spec_n=%zu plain_n=%zu finish=%d/%d\n", sc.name.c_str(),
                        a.tokens.size(), b.tokens.size(), static_cast<int>(a.finish),
                        static_cast<int>(b.finish));
        } else {
            std::printf("PASS %s%s\n", sc.name.c_str(), exact ? "" : " (near-tie)");
        }
    }
    std::printf("SUMMARY failures=%d scenarios=%zu\n", g_failures, scenarios.size());
    return g_failures == 0 ? 0 : 1;
}
