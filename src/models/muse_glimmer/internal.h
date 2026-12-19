#pragma once

#include "core/arena.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/stream.h"
#include "models/common/batch.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/common/sampler.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/load_muse.h"
#include "models/muse_glimmer/vision.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {

inline constexpr int k_kv_page_tokens = 16;
inline constexpr int k_default_prefill_chunk = 512;
inline constexpr int k_max_decode_m = 16;
inline constexpr int k_spec_default_draft_tokens = 15;
inline constexpr int k_max_step_inputs = 64;
inline constexpr int k_graph_attn_splits = 8;
inline constexpr int k_max_decode_graph_entries = 32;

struct DecodeGraphKey {
    int m = 0;
    bool all_logits = false;
    bool spec_logits = false;
    bool taps = false;
    bool paged = false;

    bool operator==(const DecodeGraphKey& other) const noexcept {
        return m == other.m && all_logits == other.all_logits &&
               spec_logits == other.spec_logits && taps == other.taps &&
               paged == other.paged;
    }
};

struct LayerParams {
    nn::Linear q{};
    nn::Linear k{};
    nn::Linear v{};
    nn::Linear out{};
    nn::Linear gate{};
    nn::Linear qkv_fused{};
    nn::Mlp mlp{};
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_ffw_norm = nullptr;
    bool full_attention = false;
    bool use_rope = true;
    int window = k_sliding_window;
};

struct Weights {
    nn::Embedding embed{};
    nn::LmHead head{};
    const float* final_norm = nullptr;
    std::vector<LayerParams> layers;
    cuda::DeviceBuffer storage;
    weights::Policy resolved_policy{};
    uint64_t hash = 0;
    int num_parameters_bytes = 0;
};

struct State {
    int max_ctx = 0;
    int max_pages_per_slot = 0;
    int window = k_sliding_window;
    int chunk_cap = k_default_prefill_chunk;
    kv::Format kv_fmt = kv::Format::bf16;

    // 13 full-attention layers keep a linear paged K/V indexed by physical page id;
    // 39 sliding-window layers keep a fixed 2048-token ring K/V per layer.
    cuda::DeviceBuffer global_kv;
    std::uint16_t* global_kv_base = nullptr;
    std::size_t global_plane_elems = 0;  // elements in one global layer's K (or V) plane
    cuda::DeviceBuffer local_kv;
    std::uint16_t* local_kv_base = nullptr;
    std::size_t local_plane_elems = 0;  // elements in one local layer's K (or V) plane
    std::array<int, k_layers> global_slot{};
    std::array<int, k_layers> local_slot{};
    std::size_t kv_bytes_total = 0;

    cuda::DeviceBuffer block_table;
    std::int32_t* dev_block_table = nullptr;
    std::vector<std::int32_t> host_block_table;
    bool paged = false;

    cuda::DeviceBuffer logits;
    float* dev_logits = nullptr;

    cuda::DeviceBuffer tokens;
    std::int32_t* dev_tokens = nullptr;
    std::int32_t* dev_pos0 = nullptr;
    cuda::PinnedHost pos0_host;

    model::GraphCache<DecodeGraphKey, std::monostate, k_max_decode_graph_entries> decode_graphs;

    cuda::Arena scratch;
    std::size_t scratch_bytes = 0;
    cuda::Arena attn_scratch;
    std::size_t attn_scratch_bytes = 0;

    cuda::Arena taps_arena;
    uint16_t* dev_taps = nullptr;
    int taps_capacity_rows = 0;
    int taps_capacity_slots = 0;

    cuda::DeviceBuffer spec_logits;
    float* dev_spec_logits = nullptr;

    models::Sampler sampler;
    bool batch_pool_initialized = false;

    bool spec_profile = false;
    double prof_forward_ms = 0.0;
    double prof_sample_ms = 0.0;
    int prof_rows = 0;
};

struct PrefillImageSpan {
    int begin = 0;
    int end = 0;
    const void* emb_dev = nullptr;
};

class MuseGlimmerRuntime final : public ModelRuntime {
  public:
    MuseGlimmerRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~MuseGlimmerRuntime() noexcept override;

    MuseGlimmerRuntime(const MuseGlimmerRuntime&) = delete;
    MuseGlimmerRuntime& operator=(const MuseGlimmerRuntime&) = delete;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "muse_glimmer"; }
    std::string_view default_model_id() const noexcept override { return k_default_model_id; }
    draft::Kind default_drafter_kind() const noexcept override { return draft::Kind::none; }
    draft::Kind drafter_kind_for_path(const std::filesystem::path& path) const override;
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int logits_row_stride() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override;
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    image::GridSpec vision_grid() const noexcept override {
        image::GridSpec g{};
        g.tile_px = vision_cfg::k_patch_px * vision_cfg::k_merge;
        g.max_tokens = vision_max_tokens_;
        g.alpha_bg = image::AlphaBg::white;
        g.patch_px = vision_cfg::k_patch_px;
        g.merge_size = vision_cfg::k_merge;
        return g;
    }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    void bind_drafter(draft::Drafter* drafter) override;
    BatchSpec batch_spec() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
    int grow_kv_pages(int target_pages) override;
    int shrink_kv_pages(int target_pages) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;
    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    bool supports_logprobs() const noexcept override { return true; }
    bool supports_paged_solo_spec() const noexcept override { return true; }
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                              const SpecRoundHook* hook = nullptr) override;
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    void clear_caches() override;
    KvMemoryStats kv_memory_stats() const noexcept override;

  private:
    void forward_tokens(nn::Ctx& c, int m, std::int64_t pos0, bool want_logits,
                        uint16_t* taps_out = nullptr, float* logits_out = nullptr,
                        int logits_rows = 0, int forced_splits = 0,
                        const std::int32_t* pos0_dev = nullptr,
                        std::span<const PrefillImageSpan> image_spans = {});
    void run_chunk(std::span<const int32_t> tokens, int start_pos, bool want_logits,
                   uint16_t* taps_out = nullptr, float* logits_out = nullptr,
                   int logits_rows = 0);
    void clear_decode_graphs();
    void warm_decode_graphs();
    void run_prefill_chunk(std::span<const int32_t> tokens, int start_pos, bool want_logits,
                           bool record_taps, draft::Drafter* active_drafter,
                           std::span<const PrefillImageSpan> image_spans = {});
    void ensure_taps_capacity(int rows, int slots);
    int tap_row_elems() const noexcept { return (num_taps_ > 0 ? num_taps_ : 1) * k_hidden; }
    bool captures_taps() const noexcept { return num_taps_ > 0 || wants_final_h_; }
    uint16_t* tap_destination() const noexcept {
        return captures_taps() ? state_->dev_taps : nullptr;
    }
    void ensure_block_table_capacity(int pages);
    void update_block_table_entry(int logical_page, int32_t physical_page);
    std::uint16_t* k_cache_ptr(int layer) const noexcept;
    std::uint16_t* v_cache_ptr(int layer) const noexcept;

    RuntimeConfig cfg_;
    ModelConfig model_;
    edit::Plan edit_plan_;
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    std::unique_ptr<MuseVisionEncoder> vision_;
    int vision_max_tokens_ = vision_cfg::k_max_image_tokens;
    bool wants_final_h_ = false;
    std::vector<int> verify_widths_{1};
    int last_input_pos_ = 0;
    int last_input_m_ = 0;
    std::array<std::int32_t, k_max_step_inputs> last_input_tokens_{};
};

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

}  // namespace seppia::models::muse_glimmer
