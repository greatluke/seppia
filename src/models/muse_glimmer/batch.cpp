#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "models/common/spec_helpers.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

SlotSampling make_slot_sampling(const Sampling& s, uint64_t seed, uint64_t counter,
                                bool has_modifiers, bool has_bitmask) noexcept {
    SlotSampling out{};
    out.params = to_sampling_params(s);
    out.penalties = kernels::head::PenaltyParams{
        s.presence_penalty,
        s.frequency_penalty,
        s.repeat_penalty,
    };
    out.rng_seed = seed;
    out.rng_counter = counter;
    out.forced_token_id = -1;
    out.logprobs_top_k = 0;
    out.has_bitmask = has_bitmask;
    out.has_modifiers = has_modifiers;
    out.has_gumbel_coupling = (out.params.temperature > 0.0f);
    return out;
}

}  // namespace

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
    Stream stream = stream_.get();
    uint16_t* taps_ptr = nullptr;
    if (req.record_taps && captures_taps()) {
        ensure_taps_capacity(req.total_rows,
                             num_taps_ > 0 ? num_taps_ : 1);
        taps_ptr = tap_destination();
    }

    if (req.is_spec_verify()) {
        if (req.active_slots != 1 || req.bucket_slots != 1 || req.slots.empty() ||
            req.sampling.empty()) {
            throw std::runtime_error(
                "muse_glimmer::step_batch: only single-slot spec verify is supported");
        }
        const SlotInput& slot = req.slots[0];
        if (slot.slot_id != 0) {
            throw std::runtime_error(
                "muse_glimmer::step_batch: only slot 0 is supported");
        }
        const int draft_count = slot.draft_tokens;
        const int rows = req.total_rows;
        if (slot.offset_rows != 0 || draft_count <= 0 || rows != draft_count + 1 ||
            rows > k_max_decode_m ||
            static_cast<int>(req.draft_token_ids.size()) < draft_count) {
            throw std::invalid_argument("muse_glimmer::step_batch: invalid spec verify shape");
        }
        if (slot.seq_tokens < 0 || slot.seq_tokens + rows > state_->max_ctx) {
            throw std::invalid_argument(
                "muse_glimmer::step_batch: position exceeds max_ctx_tokens");
        }
        if (slot.new_page_id >= 0 && slot.new_logical_page >= 0) {
            update_block_table_entry(slot.new_logical_page, slot.new_page_id);
        }
        std::array<int32_t, k_max_decode_m> tokens{};
        tokens[0] = slot.token_id;
        if (tokens[0] < 0 || tokens[0] >= model_.vocab_size) {
            throw std::invalid_argument("muse_glimmer::step_batch: anchor token out of range");
        }
        for (int i = 0; i < draft_count; ++i) {
            const int32_t tok = req.draft_token_ids[static_cast<std::size_t>(i)];
            if (tok < 0 || tok >= model_.vocab_size) {
                throw std::invalid_argument(
                    "muse_glimmer::step_batch: draft token out of range");
            }
            tokens[static_cast<std::size_t>(i + 1)] = tok;
        }
        SEPPIA_CHECK(state_->dev_spec_logits != nullptr,
                     "muse_glimmer::step_batch: spec verify requires bound drafter buffers");
        run_chunk(std::span<const int32_t>(tokens.data(), static_cast<std::size_t>(rows)),
                  slot.seq_tokens, true, taps_ptr, state_->dev_spec_logits, rows);

        BatchRequest effective = req;
        effective.bucket_slots = 1;
        effective.active_slots = 1;
        effective.total_rows = rows;
        effective.verify_bucket_rows = rows;
        state_->sampler.stage_request(effective, stream);
        state_->sampler.emit_apply_and_sample(state_->dev_spec_logits, model_.vocab_size,
                                              effective, stream, true);
        BatchResult result = state_->sampler.download_and_commit(
            effective, stream, state_->dev_spec_logits, model_.vocab_size);
        result.was_graph_capture = false;
        if (req.record_taps && (num_taps_ > 0 || wants_final_h_)) {
            result.verified_taps_bf16_dev = taps_ptr;
            result.tap_row_stride_elems = tap_row_elems();
        }
        return result;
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
    run_chunk(tok, slot.seq_tokens, true, taps_ptr);

    BatchRequest effective = req;
    effective.bucket_slots = 1;
    effective.verify_bucket_rows = 0;
    effective.active_slots = 1;
    effective.total_rows = 1;
    state_->sampler.stage_request(effective, stream);
    state_->sampler.emit_apply_and_sample(state_->dev_logits, model_.vocab_size, effective,
                                          stream, true);
    BatchResult result = state_->sampler.download_and_commit(
        effective, stream, state_->dev_logits, model_.vocab_size);
    result.was_graph_capture = false;
    if (req.record_taps && (num_taps_ > 0 || wants_final_h_)) {
        result.verified_taps_bf16_dev = taps_ptr;
        result.tap_row_stride_elems = tap_row_elems();
    }
    return result;
}

SpecStats MuseGlimmerRuntime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    Stream stream = stream_.get();
    if (start_pos < 0 || start_pos > state_->max_ctx) {
        throw std::invalid_argument("muse_glimmer::run_spec_decode: start_pos out of range");
    }
    if (drafter_ != &drafter) bind_drafter(&drafter);
    set_slot_modifiers(0, sampling, prompt_ids);

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const int bm_words = state_->sampler.bitmask_words();
    const int bm_stride = state_->sampler.bitmask_stride_words();
    std::vector<uint32_t> bitmask(static_cast<std::size_t>(std::max(bm_stride, 1)), 0u);
    TokenConstraint* constraint = sampling.constraint.get();
    const bool has_mods = sampling.has_penalties() || !sampling.logit_bias.empty();
    const uint64_t seed = resolve_seed(sampling.seed);
    uint64_t rng_counter = 0;
    uint64_t draft_seed = seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };

    const bool mask0 =
        constraint != nullptr && constraint->is_active() &&
        constraint->fill_bitmask(bitmask.data(), bm_words);
    const SlotSampling ss0 =
        make_slot_sampling(sampling, seed, rng_counter++, has_mods, mask0);
    const SlotSampleResult first_res = state_->sampler.sample_single_logits(
        0, first_logits_dev, model_.vocab_size, ss0, mask0 ? bitmask.data() : nullptr, bm_stride,
        stream);
    if (first_res.error == SlotError::invalid_logits) {
        throw std::runtime_error("invalid_logits");
    }
    const int32_t anchor0 = first_res.token_id;
    validate_sampled_token(anchor0, model_.vocab_size);
    if (constraint != nullptr) {
        constraint->accept(anchor0);
        constraint->commit();
    }
    ++stats.generated_tokens;

    const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor0, 1));
    const bool hit_stop0 = is_stop_token(anchor0, stop_ids);
    const bool hit_len0 = stats.generated_tokens >= max_new_tokens;
    const bool hit_ctx0 = start_pos >= state_->max_ctx;
    const bool hit_cancel0 = !go_initial || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    const std::size_t draft_host_bytes =
        static_cast<std::size_t>(k_max_decode_m + 2) * sizeof(int32_t);
    auto pinned_draft = cuda::try_pin(draft_host_bytes);
    cuda::PinnedHost host_draft;
    if (pinned_draft.has_value()) {
        host_draft = std::move(*pinned_draft);
    } else {
        perf::state().note("unpinned_host",
                           "muse_glimmer: spec draft host staging fell back to pageable");
        host_draft = cuda::PinnedHost::unpinned(draft_host_bytes);
    }
    int32_t* const host_draft_count = reinterpret_cast<int32_t*>(host_draft.data());
    int32_t* const host_draft_tokens = host_draft_count + 1;

    drafter.set_sampling(sampling.top_k.value_or(0), sampling.top_p);
    drafter.set_tree_mode(false, 0.0f, 0.95f, 4);
    const TreeModeGuard tree_guard{drafter};
    const bool need_taps = drafter.has_taps() && captures_taps();

    int32_t anchor = anchor0;
    int pos = start_pos;
    std::array<int32_t, k_max_decode_m> committed{};
    const float temp = sampling.temperature;
    draft::Proposal prop =
        drafter.propose(anchor, pos, temp, next_draft_seed(), stream);

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (hook != nullptr && hook->before_round &&
            !hook->before_round(pos, k_max_decode_m)) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int round_pos = pos;
        const int remaining_ctx = state_->max_ctx - round_pos;
        const int remaining_gen = max_new_tokens - stats.generated_tokens;
        const int remaining_force =
            constraint != nullptr ? constraint->remaining_before_forced_close() : -1;
        const int remaining_spec =
            remaining_force >= 0 ? std::min(remaining_gen, remaining_force) : remaining_gen;
        const bool force_single =
            constraint != nullptr &&
            (!constraint->pending_forced_tokens().empty() || constraint->is_active() ||
             constraint->may_activate_within(k_max_decode_m - 1));

        const int max_draft = std::min({prop.max_tokens, k_max_decode_m - 1,
                                        remaining_ctx - 1, remaining_spec - 1});
        int draft_count =
            (prop.tree_spec_dev == nullptr && max_draft > 0 && !force_single)
                ? download_draft_tokens(prop, max_draft, host_draft_count, host_draft_tokens,
                                        stream)
                : 0;
        if (constraint != nullptr && draft_count > 0) {
            draft_count = clip_constrained_draft(
                constraint,
                std::span<const int32_t>(host_draft_tokens,
                                         static_cast<std::size_t>(draft_count)));
        }
        const int rows = draft_count + 1;
        const bool masked =
            constraint != nullptr && constraint->is_active() &&
            constraint->fill_bitmask(bitmask.data(), bm_words);
        const SlotSampling ss = make_slot_sampling(sampling, seed, rng_counter, has_mods, masked);
        const SlotInput slot{
            .slot_id = 0,
            .token_id = anchor,
            .seq_tokens = round_pos,
            .new_page_id = -1,
            .new_logical_page = -1,
            .draft_tokens = draft_count,
            .offset_rows = 0,
        };
        const std::span<const int32_t> draft_span(host_draft_tokens,
                                                  static_cast<std::size_t>(draft_count));
        const BatchResult br = step_batch(BatchRequest{
            .bucket_slots = 1,
            .verify_bucket_rows = draft_count > 0 ? rows : 0,
            .active_slots = 1,
            .total_rows = rows,
            .slots = std::span<const SlotInput>(&slot, 1),
            .sampling = std::span<const SlotSampling>(&ss, 1),
            .draft_token_ids = draft_span,
            .bitmasks_host = masked ? bitmask.data() : nullptr,
            .bitmask_stride_words = masked ? bm_stride : 0,
            .record_taps = need_taps,
            .allow_graph = false,
        });
        if (!br.slot_errors.empty() && br.slot_errors[0] == SlotError::invalid_logits) {
            throw std::runtime_error("invalid_logits");
        }
        const int raw_acc = !br.slot_accepted_tokens.empty()
                                ? std::clamp(br.slot_accepted_tokens[0], 1, rows)
                                : 1;
        rng_counter += static_cast<uint64_t>(raw_acc);
        for (int i = 0; i < raw_acc; ++i) {
            committed[static_cast<std::size_t>(i)] =
                br.sampled_tokens[static_cast<std::size_t>(i)];
        }
        const uint16_t* const taps_dev = br.verified_taps_bf16_dev;
        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc)),
            model_.vocab_size);

        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc)),
            remaining_gen, stop_ids, constraint, false);
        const int emit_n = rc.emit_tokens;
        const bool hit_stop = rc.hit_stop;
        const int round_len = rc.round_tokens;
        if (rc.constraint_truncated && round_len < raw_acc) {
            rng_counter -= static_cast<uint64_t>(raw_acc - round_len);
        }
        const int keep_round_acc = std::max(0, round_len - 1);
        stats.rounds += 1;
        stats.accepted_tokens += keep_round_acc;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(),
                                                 static_cast<std::size_t>(emit_n));
        const bool pre_cancel = cancel.is_requested();
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool pre_terminal = pre_cancel || hit_stop || hit_len || hit_ctx;
        const int keep_acc = pre_terminal ? std::max(0, emit_n - 1) : keep_round_acc;
        pos = round_pos + keep_acc + 1;

        if (pre_terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, stream);
            const bool hit_cancel =
                pre_cancel || (on_tokens && !emit_span.empty() && !on_tokens(emit_span));
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
            break;
        }

        anchor = committed[static_cast<std::size_t>(round_len - 1)];
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, temp, next_draft_seed(), stream);
        if ((on_tokens && !emit_span.empty() && !on_tokens(emit_span)) ||
            (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span))) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }
    return stats;
}

}  // namespace seppia::models::muse_glimmer
