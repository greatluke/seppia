#include "models/muse_glimmer/internal.h"

#include "models/muse_glimmer/ops.h"
#include "core/log.h"
#include "core/os.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::muse_glimmer {
namespace {

constexpr std::size_t k_align_bytes = 256;
constexpr std::size_t k_min_attn_scratch_bytes = std::size_t{18} << 20;

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1) / a * a;
}

}  // namespace

MuseGlimmerRuntime::MuseGlimmerRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::muse_glimmer_15_30b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()) {
    if (edit_plan_.is_active()) {
        throw std::invalid_argument("muse_glimmer: edit plans are not supported yet");
    }
    if (model_.hidden != k_hidden || model_.num_layers != k_layers ||
        model_.vocab_size != k_vocab_size || model_.q_heads != k_q_heads ||
        model_.kv_heads != k_kv_heads || model_.head_dim != k_head_dim) {
        throw std::invalid_argument("muse_glimmer: runtime supports Muse-Glimmer 1.5-30B geometry only");
    }

    state_->kv_fmt = kv::Format::bf16;
    state_->window = model_.sliding_window > 0 ? model_.sliding_window : k_sliding_window;
    const int requested_ctx =
        cfg_.max_ctx_tokens > 0 ? cfg_.max_ctx_tokens : std::min(k_max_context_tokens, 8192);
    state_->max_ctx = std::clamp(requested_ctx, 1, k_max_context_tokens);
    state_->max_pages_per_slot = (state_->max_ctx + k_kv_page_tokens - 1) / k_kv_page_tokens;
    const int chunk_requested =
        cfg_.profile.prefill_chunk_tokens > 0 ? cfg_.profile.prefill_chunk_tokens
                                             : k_default_prefill_chunk;
    state_->chunk_cap = std::clamp(chunk_requested, 1, k_default_prefill_chunk);

    weights_ = load_weights(cfg_, model_, stream_.get());
    {
        const int req_chunk = cfg_.profile.prefill_chunk_tokens > 0
                                  ? cfg_.profile.prefill_chunk_tokens
                                  : vision_cfg::k_max_image_tokens;
        vision_max_tokens_ = std::clamp(
            std::min(vision_cfg::k_max_image_tokens, req_chunk), 1, vision_cfg::k_max_image_tokens);
        if (cfg_.vision_mode != gpu::VisionMode::off) {
            std::optional<std::filesystem::path> vpath = cfg_.vision_path;
            if (!vpath.has_value() || vpath->empty()) {
                vpath = find_muse_glimmer_mmproj(cfg_.model_path);
            }
            if (vpath.has_value() && !vpath->empty()) {
                MuseVisionConfig vcfg{};
                vcfg.max_tokens = vision_max_tokens_;
                const bool allow_resident = cfg_.vision_mode != gpu::VisionMode::dynamic;
                vision_ = std::make_unique<MuseVisionEncoder>(
                    *vpath, cfg_.facts, cfg_.profile.precision.paths, stream_.get(),
                    allow_resident, cfg_.profile.precision.vision, vcfg);
                log::info("muse_glimmer: vision encoder loaded (" + os::path_utf8(*vpath) + ")");
            }
        }
    }

    state_->global_slot.fill(-1);
    state_->local_slot.fill(-1);
    int num_global = 0;
    int num_local = 0;
    for (int l = 0; l < k_layers; ++l) {
        if (model_.layer_is_full_attention(l)) {
            state_->global_slot[static_cast<std::size_t>(l)] = num_global++;
        } else {
            state_->local_slot[static_cast<std::size_t>(l)] = num_local++;
        }
    }
    const int physical_tokens = state_->max_pages_per_slot * k_kv_page_tokens;
    state_->global_plane_elems = static_cast<std::size_t>(physical_tokens) *
                                 static_cast<std::size_t>(k_kv_heads) *
                                 static_cast<std::size_t>(k_head_dim);
    state_->local_plane_elems = static_cast<std::size_t>(state_->window) *
                                static_cast<std::size_t>(k_kv_heads) *
                                static_cast<std::size_t>(k_head_dim);
    const std::size_t global_bytes = static_cast<std::size_t>(num_global) * 2u *
                                     state_->global_plane_elems * sizeof(std::uint16_t);
    const std::size_t local_bytes = static_cast<std::size_t>(num_local) * 2u *
                                    state_->local_plane_elems * sizeof(std::uint16_t);
    state_->kv_bytes_total = global_bytes + local_bytes;
    state_->global_kv = cuda::DeviceBuffer(global_bytes);
    state_->global_kv_base = static_cast<std::uint16_t*>(state_->global_kv.data());
    state_->local_kv = cuda::DeviceBuffer(local_bytes);
    state_->local_kv_base = static_cast<std::uint16_t*>(state_->local_kv.data());

    state_->host_block_table.assign(static_cast<std::size_t>(state_->max_pages_per_slot), 0);
    state_->block_table =
        cuda::DeviceBuffer(static_cast<std::size_t>(state_->max_pages_per_slot) *
                           sizeof(std::int32_t));
    state_->dev_block_table = static_cast<std::int32_t*>(state_->block_table.data());
    CUDA_CHECK(cudaMemsetAsync(state_->dev_block_table, 0,
                               static_cast<std::size_t>(state_->max_pages_per_slot) *
                                   sizeof(std::int32_t),
                               static_cast<cudaStream_t>(stream_.get())));

    state_->logits = cuda::DeviceBuffer(static_cast<std::size_t>(model_.vocab_size) * sizeof(float));
    state_->dev_logits = static_cast<float*>(state_->logits.data());

    state_->tokens = cuda::DeviceBuffer(
        (static_cast<std::size_t>(std::max(state_->chunk_cap, k_max_step_inputs)) + 1u) *
        sizeof(int32_t));
    state_->dev_tokens = static_cast<int32_t*>(state_->tokens.data());
    state_->dev_pos0 = state_->dev_tokens +
                       std::max(state_->chunk_cap, k_max_step_inputs);
    {
        auto pinned = cuda::try_pin(sizeof(int32_t));
        state_->pos0_host = pinned.has_value() ? std::move(*pinned)
                                               : cuda::PinnedHost::unpinned(sizeof(int32_t));
    }

    state_->attn_scratch = cuda::Arena(k_min_attn_scratch_bytes);
    state_->attn_scratch_bytes = k_min_attn_scratch_bytes;

    tap_slot_.assign(static_cast<std::size_t>(k_layers), -1);
    state_->sampler.init(model_.vocab_size, 1, k_max_decode_m, 0.0f);

    // Measure the activation + linear scratch required for prefill and decode passes.
    std::size_t peak = 0;
    {
        nn::Ctx m = nn::Ctx::measure();
        forward_tokens(m, state_->chunk_cap, 0, false);
        peak = std::max(peak, m.total_bytes());
    }
    {
        nn::Ctx m = nn::Ctx::measure();
        forward_tokens(m, 1, 0, true);
        peak = std::max(peak, m.total_bytes());
    }
    state_->scratch_bytes = align_up(std::max<std::size_t>(peak, std::size_t{64} << 20),
                                     k_align_bytes);
    state_->scratch = cuda::Arena(state_->scratch_bytes);
    if (cfg_.use_cuda_graphs) warm_decode_graphs();
}

MuseGlimmerRuntime::~MuseGlimmerRuntime() noexcept {
    vision_.reset();
    if (state_) {
        state_->decode_graphs.clear(stream_.get());
    }
    if (stream_) {
        cuda::drain_teardown(stream_.get());
    }
}

void MuseGlimmerRuntime::clear_decode_graphs() {
    if (state_) state_->decode_graphs.clear(stream_.get());
}

void MuseGlimmerRuntime::warm_decode_graphs() {
    if (!cfg_.use_cuda_graphs || !state_) return;
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream_.get())));
    nn::Ctx ctx = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                static_cast<cudaStream_t>(stream_.get()));
    auto capture_key = [&](const DecodeGraphKey& key, float* dst_logits, uint16_t* taps,
                           int logits_rows) {
        if (state_->decode_graphs.contains(key)) return;
        const auto res = model::capture_only(
            state_->decode_graphs, key, static_cast<cudaStream_t>(stream_.get()), [&]() {
                forward_tokens(ctx, key.m, 0, true, taps, dst_logits, logits_rows,
                               k_graph_attn_splits, state_->dev_pos0);
            });
        (void)res;
    };
    const bool saved_paged = state_->paged;
    state_->paged = true;
    capture_key(DecodeGraphKey{.m = 1, .all_logits = false, .spec_logits = false, .taps = false,
                               .paged = true},
                state_->dev_logits, nullptr, 0);
    if (drafter_ != nullptr && captures_taps()) {
        capture_key(DecodeGraphKey{.m = 1, .all_logits = false, .spec_logits = false, .taps = true,
                                   .paged = true},
                    state_->dev_logits, state_->dev_taps, 0);
        const int max_prewarm = std::min(k_spec_default_draft_tokens + 1, k_max_decode_m);
        for (int m = 2; m <= max_prewarm; ++m) {
            capture_key(DecodeGraphKey{.m = m, .all_logits = true, .spec_logits = true,
                                       .taps = true, .paged = true},
                        state_->dev_spec_logits, state_->dev_taps, m);
        }
    }
    state_->paged = saved_paged;
}

std::size_t MuseGlimmerRuntime::kv_bytes_for(int ctx_tokens) const noexcept {
    if (ctx_tokens <= 0) return 0;
    const std::size_t per_token_per_layer = 2u * static_cast<std::size_t>(k_kv_heads) *
                                            static_cast<std::size_t>(k_head_dim) *
                                            sizeof(std::uint16_t);
    const int local_layers = model_.num_layers - model_.full_attention_layer_count();
    const std::size_t global_bytes =
        static_cast<std::size_t>(ctx_tokens) * model_.full_attention_layer_count() *
        per_token_per_layer;
    const std::size_t local_bytes =
        static_cast<std::size_t>(std::max(0, local_layers)) *
        static_cast<std::size_t>(state_->window) * per_token_per_layer;
    return global_bytes + local_bytes;
}

BatchSpec MuseGlimmerRuntime::batch_spec() const noexcept {
    BatchSpec s{};
    s.branch_mode = BranchMode::any_page;
    s.page_tokens = k_kv_page_tokens;
    // Radix prefix reuse is disabled for now because the local sliding-window layers only
    // retain a 2048-token ring; the single-slot idle-prefix cache in Loop remains valid.
    s.min_prefix_align_tokens =
        ((state_->max_ctx + k_kv_page_tokens - 1) / k_kv_page_tokens) * k_kv_page_tokens;
    s.max_slots = 1;
    s.recommended_max_slots = 1;
    s.max_kv_pages = state_->max_pages_per_slot;
    s.mapped_kv_pages = state_->max_pages_per_slot;
    s.checkpoint_slots = 0;
    s.kv_page_bytes = 0;
    s.slot_state_bytes = 0;
    s.checkpoint_bytes = 0;
    s.max_neural_spec_slots = 0;
    s.max_suffix_spec_slots = 0;
    s.max_spec_verify_rows = 0;
    s.packed_prefill_cap_tokens = 0;
    return s;
}

void MuseGlimmerRuntime::init_batch_pool(const PoolConfig& cfg) {
    if (cfg.max_slots > 1) {
        throw std::invalid_argument("muse_glimmer: batching is not supported yet (max_slots=1)");
    }
    if (cfg.reserved_kv_pages > state_->max_pages_per_slot) {
        throw std::invalid_argument("muse_glimmer: reserved_kv_pages exceeds allocated KV table");
    }
    state_->batch_pool_initialized = true;
}

int MuseGlimmerRuntime::grow_kv_pages(int /*target_pages*/) {
    return state_->max_pages_per_slot;
}

int MuseGlimmerRuntime::shrink_kv_pages(int /*target_pages*/) {
    return state_->max_pages_per_slot;
}

void MuseGlimmerRuntime::reset_state() {
    state_->paged = false;
    state_->sampler.reset_slot(0, stream_.get());
    last_input_m_ = 0;
    last_input_pos_ = 0;
}

void MuseGlimmerRuntime::reset_slot(int32_t slot_id) {
    if (slot_id != 0) return;
    state_->sampler.reset_slot(0, stream_.get());
    last_input_m_ = 0;
    last_input_pos_ = 0;
}

void MuseGlimmerRuntime::ensure_taps_capacity(int rows, int slots) {
    if (rows <= 0 || slots <= 0) return;
    if (rows <= state_->taps_capacity_rows && slots <= state_->taps_capacity_slots &&
        state_->dev_taps != nullptr) {
        return;
    }
    clear_decode_graphs();
    const int new_rows = std::max(rows, state_->taps_capacity_rows);
    const int new_slots = std::max(slots, state_->taps_capacity_slots);
    const std::size_t bytes = static_cast<std::size_t>(new_rows) *
                              static_cast<std::size_t>(new_slots) *
                              static_cast<std::size_t>(k_hidden) * sizeof(uint16_t);
    state_->taps_arena = cuda::Arena(align_up(bytes, k_align_bytes));
    state_->dev_taps = reinterpret_cast<uint16_t*>(state_->taps_arena.data());
    state_->taps_capacity_rows = new_rows;
    state_->taps_capacity_slots = new_slots;
}

void MuseGlimmerRuntime::bind_drafter(draft::Drafter* drafter) {
    clear_decode_graphs();
    drafter_ = drafter;
    tap_slot_.assign(static_cast<std::size_t>(k_layers), -1);
    num_taps_ = 0;
    wants_final_h_ = false;
    const bool has_taps = drafter_ != nullptr && drafter_->has_taps();
    if (has_taps) {
        const TapLayerPlan plan = plan_tap_layers(drafter_->requested_tap_layers());
        tap_slot_.assign(plan.slot.begin(), plan.slot.end());
        num_taps_ = plan.count;
        wants_final_h_ = plan.final_hidden;
        ensure_taps_capacity(std::max(k_max_step_inputs, k_max_decode_m),
                             num_taps_ > 0 ? num_taps_ : 1);
    } else {
        state_->taps_arena = cuda::Arena{};
        state_->dev_taps = nullptr;
        state_->taps_capacity_rows = 0;
        state_->taps_capacity_slots = 0;
    }
    if (drafter_ != nullptr) {
        const std::size_t spec_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                       static_cast<std::size_t>(model_.vocab_size) *
                                       sizeof(float);
        if (state_->dev_spec_logits == nullptr) {
            state_->spec_logits = cuda::DeviceBuffer(spec_bytes);
            state_->dev_spec_logits = static_cast<float*>(state_->spec_logits.data());
        }
    } else {
        state_->spec_logits = cuda::DeviceBuffer{};
        state_->dev_spec_logits = nullptr;
    }
    if (has_taps && captures_taps()) {
        std::size_t peak = state_->scratch_bytes;
        {
            nn::Ctx m = nn::Ctx::measure();
            auto taps = m.alloc<uint16_t>(state_->chunk_cap, tap_row_elems());
            forward_tokens(m, state_->chunk_cap, 0, false, taps.data);
            peak = std::max(peak, m.total_bytes());
        }
        {
            nn::Ctx m = nn::Ctx::measure();
            forward_tokens(m, k_max_decode_m, 0, true, nullptr, state_->dev_spec_logits,
                           k_max_decode_m);
            peak = std::max(peak, m.total_bytes());
        }
        const std::size_t needed = align_up(peak, k_align_bytes);
        if (needed > state_->scratch_bytes) {
            clear_decode_graphs();
            state_->scratch_bytes = needed;
            state_->scratch = cuda::Arena(needed);
        }
    }
    if (cfg_.use_cuda_graphs) warm_decode_graphs();
}

void MuseGlimmerRuntime::ensure_block_table_capacity(int pages) {
    if (pages <= state_->max_pages_per_slot) return;
    throw std::runtime_error("muse_glimmer: block table request exceeds allocated KV pages");
}

void MuseGlimmerRuntime::update_block_table_entry(int logical_page, int32_t physical_page) {
    if (logical_page < 0 || logical_page >= state_->max_pages_per_slot) return;
    state_->host_block_table[static_cast<std::size_t>(logical_page)] = physical_page;
    CUDA_CHECK(cudaMemcpyAsync(
        state_->dev_block_table + logical_page,
        state_->host_block_table.data() + static_cast<std::size_t>(logical_page), sizeof(int32_t),
        cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_.get())));
}

void MuseGlimmerRuntime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    if (slot_id != 0) return;
    ensure_block_table_capacity(static_cast<int>(page_ids.size()));
    for (std::size_t i = 0; i < page_ids.size() &&
                            i < static_cast<std::size_t>(state_->max_pages_per_slot);
         ++i) {
        state_->host_block_table[i] = page_ids[i] >= 0 ? page_ids[i] : 0;
    }
    const std::size_t copy_bytes = std::min(page_ids.size(),
                                            static_cast<std::size_t>(state_->max_pages_per_slot)) *
                                   sizeof(int32_t);
    if (copy_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_block_table, state_->host_block_table.data(),
                                   copy_bytes, cudaMemcpyHostToDevice,
                                   static_cast<cudaStream_t>(stream_.get())));
    }
    state_->paged = true;
}

void MuseGlimmerRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                            std::span<const int32_t> history_tokens) {
    if (slot_id != 0) return;
    state_->sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void MuseGlimmerRuntime::clear_caches() {}

KvMemoryStats MuseGlimmerRuntime::kv_memory_stats() const noexcept {
    return KvMemoryStats{.committed_bytes = state_->kv_bytes_total,
                         .reserved_bytes = state_->kv_bytes_total};
}

std::uint16_t* MuseGlimmerRuntime::k_cache_ptr(int layer) const noexcept {
    const int g = state_->global_slot[static_cast<std::size_t>(layer)];
    if (g >= 0) {
        return state_->global_kv_base +
               (static_cast<std::size_t>(g) * 2u) * state_->global_plane_elems;
    }
    const int l = state_->local_slot[static_cast<std::size_t>(layer)];
    return state_->local_kv_base +
           (static_cast<std::size_t>(l) * 2u) * state_->local_plane_elems;
}

std::uint16_t* MuseGlimmerRuntime::v_cache_ptr(int layer) const noexcept {
    const int g = state_->global_slot[static_cast<std::size_t>(layer)];
    if (g >= 0) {
        return state_->global_kv_base +
               (static_cast<std::size_t>(g) * 2u + 1u) * state_->global_plane_elems;
    }
    const int l = state_->local_slot[static_cast<std::size_t>(layer)];
    return state_->local_kv_base +
           (static_cast<std::size_t>(l) * 2u + 1u) * state_->local_plane_elems;
}

}  // namespace seppia::models::muse_glimmer
