#include "models/muse_glimmer/internal.h"

#include "core/check.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <span>

namespace seppia::models::muse_glimmer {

SlotSampleResult MuseGlimmerRuntime::sample_slot_logits(int32_t slot_id,
                                                        const SlotSampling& sampling,
                                                        const uint32_t* bitmask_host,
                                                        int bitmask_stride_words) {
    if (slot_id != 0) {
        return SlotSampleResult{-1, SlotError::invalid_logits, std::nullopt};
    }
    return state_->sampler.sample_single_logits(slot_id, state_->dev_logits, model_.vocab_size,
                                                sampling, bitmask_host, bitmask_stride_words,
                                                stream_.get());
}

BatchResult MuseGlimmerRuntime::step_batch(const BatchRequest& req) {
    if (req.is_spec_verify()) {
        throw std::runtime_error("muse_glimmer::step_batch: speculative verification not supported");
    }
    if (req.active_slots <= 0) return BatchResult{};
    if (req.active_slots != 1 || req.bucket_slots != 1 || req.total_rows != 1 ||
        req.slots.empty() || req.sampling.empty()) {
        throw std::runtime_error("muse_glimmer::step_batch: only single-slot decode is supported");
    }
    const SlotInput& slot = req.slots[0];
    if (slot.slot_id != 0) {
        throw std::runtime_error("muse_glimmer::step_batch: only slot 0 is supported");
    }
    if (slot.draft_tokens != 0) {
        throw std::runtime_error("muse_glimmer::step_batch: draft tokens are not supported");
    }
    if (slot.seq_tokens < 0 || slot.seq_tokens >= state_->max_ctx) {
        throw std::invalid_argument("muse_glimmer::step_batch: position exceeds max_ctx_tokens");
    }
    if (slot.new_page_id >= 0 && slot.new_logical_page >= 0) {
        update_block_table_entry(slot.new_logical_page, slot.new_page_id);
    }

    const std::array<int32_t, 1> tok{slot.token_id};
    run_chunk(tok, slot.seq_tokens, true);

    BatchRequest effective = req;
    effective.bucket_slots = 1;
    effective.verify_bucket_rows = 0;
    effective.active_slots = 1;
    effective.total_rows = 1;
    state_->sampler.stage_request(effective, stream_.get());
    state_->sampler.emit_apply_and_sample(state_->dev_logits, model_.vocab_size, effective,
                                          stream_.get(), true);
    BatchResult result = state_->sampler.download_and_commit(
        effective, stream_.get(), state_->dev_logits, model_.vocab_size);
    result.was_graph_capture = false;
    return result;
}

SpecStats MuseGlimmerRuntime::run_spec_decode(
    const float* /*first_logits_dev*/, int /*start_pos*/, int /*max_new_tokens*/,
    const Sampling& /*sampling*/, std::span<const int32_t> /*stop_ids*/,
    draft::Drafter& /*drafter*/,
    const std::function<bool(std::span<const int32_t>)>& /*on_tokens*/, CancelToken /*cancel*/,
    std::span<const int32_t> /*prompt_ids*/, const SpecRoundHook* /*hook*/) {
    throw std::runtime_error("muse_glimmer: speculative decoding is not implemented yet");
}

}  // namespace seppia::models::muse_glimmer
