#include "models/muse_glimmer/internal.h"

#include "core/perf.h"

#include "kernels/attn/muse_glimmer_attn.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/muse_glimmer/ops.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::models::muse_glimmer {
namespace {

bool q8_gemv_ready(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= kernels::dense::k_max_batch_decode_m &&
           w.layout == weights::DenseLayout::s8tc_16x32 &&
           kernels::dense::s8tc_supports_format(w.format) &&
           kernels::dense::can_prepare_q8_1(w, m);
}

}  // namespace

void MuseGlimmerRuntime::forward_tokens(nn::Ctx& c, int m, std::int64_t pos0, bool want_logits,
                                        uint16_t* taps_out, float* logits_out, int logits_rows,
                                        int forced_splits, const std::int32_t* pos0_dev,
                                        std::span<const PrefillImageSpan> image_spans) {
    if (m <= 0) return;
    const Stream stream = c.stream;
    const bool measuring = c.is_measuring();
    const int hidden = k_hidden;
    const int q_dim = k_q_heads * k_head_dim;
    const int kv_dim = k_kv_heads * k_head_dim;
    const bool all_logits = want_logits && logits_rows > 1;
    if (all_logits && logits_rows != m) {
        throw std::invalid_argument("muse_glimmer: logits_rows must equal token count");
    }

    auto x = c.alloc<__nv_bfloat16>(m, hidden);
    weights_->embed.forward(c, state_->dev_tokens, m, x);
    if (!measuring && !image_spans.empty()) {
        const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        for (const PrefillImageSpan& sp : image_spans) {
            if (sp.emb_dev == nullptr) continue;
            const int lo = static_cast<int>(std::max<std::int64_t>(pos0, sp.begin));
            const int hi = static_cast<int>(
                std::min<std::int64_t>(pos0 + m, sp.end));
            if (lo >= hi) continue;
            CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<std::byte*>(x.data) +
                    static_cast<std::size_t>(lo - static_cast<int>(pos0)) * row_bytes,
                static_cast<const std::byte*>(sp.emb_dev) +
                    static_cast<std::size_t>(lo - sp.begin) * row_bytes,
                static_cast<std::size_t>(hi - lo) * row_bytes, cudaMemcpyDeviceToDevice,
                static_cast<cudaStream_t>(stream)));
        }
    }
    if (!measuring) {
        kernels::norm::rms_norm(x.data, static_cast<const float*>(nullptr), m, hidden,
                                model_.rms_norm_eps, x.data, stream);
    }
    auto h = c.alloc<__nv_bfloat16>(m, hidden);
    auto h2 = c.alloc<__nv_bfloat16>(m, hidden);
    if (!measuring) {
        kernels::norm::rms_norm(x.data, weights_->layers[0].attn_norm, m, hidden,
                                model_.rms_norm_eps, h.data, stream);
    }

    for (int l = 0; l < k_layers; ++l) {
        const LayerParams& lp = weights_->layers[static_cast<std::size_t>(l)];
        auto layer_scope = c.scope();

        const bool qkv_q8 =
            !measuring && q8_gemv_ready(lp.q.w, m) && q8_gemv_ready(lp.k.w, m) &&
            q8_gemv_ready(lp.v.w, m) && q8_gemv_ready(lp.gate.w, m) &&
            lp.q.w.cols == hidden && lp.k.w.cols == hidden && lp.v.w.cols == hidden &&
            lp.gate.w.cols == hidden;
        nn::Tensor<__nv_bfloat16> q{};
        nn::Tensor<__nv_bfloat16> k{};
        nn::Tensor<__nv_bfloat16> v{};
        nn::Tensor<__nv_bfloat16> gate{};
        const __nv_bfloat16* q_in = nullptr;
        const __nv_bfloat16* k_in = nullptr;
        const __nv_bfloat16* v_in = nullptr;
        const __nv_bfloat16* gate_in = nullptr;
        int qkv_in_stride = 0;
        int gate_row_stride = 0;
        const int qkv_rows = 2 * q_dim + 2 * kv_dim;
        if (qkv_q8 && m == 1 && lp.qkv_fused.w.data != nullptr &&
            kernels::dense::can_prepare_q8_1(lp.qkv_fused.w, 1)) {
            auto fused_out = c.alloc<__nv_bfloat16>(1, qkv_rows);
            kernels::dense::prepare_q8_1(
                h.data, 1, hidden, kernels::dense::q8_1_needs_sum(lp.q.w.format), stream, 0);
            kernels::dense::gemv_bf16_prepared(h.data, 1, hidden, lp.qkv_fused.w, fused_out.data,
                                               cfg_.facts, cfg_.profile.precision.paths, stream,
                                               0);
            q = nn::Tensor<__nv_bfloat16>{fused_out.data, 1, q_dim};
            k = nn::Tensor<__nv_bfloat16>{fused_out.data + q_dim, 1, kv_dim};
            v = nn::Tensor<__nv_bfloat16>{fused_out.data + q_dim + kv_dim, 1, kv_dim};
            gate = nn::Tensor<__nv_bfloat16>{fused_out.data + q_dim + 2 * kv_dim, 1, q_dim};
            q_in = q.data;
            k_in = k.data;
            v_in = v.data;
            gate_in = gate.data;
        } else if (qkv_q8 && m > 1 && lp.qkv_fused.w.data != nullptr &&
                   kernels::dense::can_prepare_q8_1(lp.qkv_fused.w, m)) {
            auto fused_out = c.alloc<__nv_bfloat16>(m, qkv_rows);
            kernels::dense::prepare_q8_1(
                h.data, m, hidden, kernels::dense::q8_1_needs_sum(lp.q.w.format), stream, 0);
            kernels::dense::gemv_bf16_prepared(h.data, m, hidden, lp.qkv_fused.w, fused_out.data,
                                               cfg_.facts, cfg_.profile.precision.paths, stream,
                                               0);
            q = c.alloc<__nv_bfloat16>(m, q_dim);
            k = c.alloc<__nv_bfloat16>(m, kv_dim);
            v = c.alloc<__nv_bfloat16>(m, kv_dim);
            q_in = fused_out.data;
            k_in = fused_out.data + q_dim;
            v_in = fused_out.data + q_dim + kv_dim;
            gate_in = fused_out.data + q_dim + 2 * kv_dim;
            qkv_in_stride = qkv_rows;
            gate_row_stride = qkv_rows;
        } else {
            q = c.alloc<__nv_bfloat16>(m, q_dim);
            k = c.alloc<__nv_bfloat16>(m, kv_dim);
            v = c.alloc<__nv_bfloat16>(m, kv_dim);
            gate = c.alloc<__nv_bfloat16>(m, q_dim);
            if (qkv_q8) {
                kernels::dense::prepare_q8_1(
                    h.data, m, hidden, kernels::dense::q8_1_needs_sum(lp.q.w.format), stream, 0);
                kernels::dense::gemv_bf16_prepared(h.data, m, hidden, lp.q.w, q.data, cfg_.facts,
                                                   cfg_.profile.precision.paths, stream, 0);
                kernels::dense::gemv_bf16_prepared(h.data, m, hidden, lp.k.w, k.data, cfg_.facts,
                                                   cfg_.profile.precision.paths, stream, 0);
                kernels::dense::gemv_bf16_prepared(h.data, m, hidden, lp.v.w, v.data, cfg_.facts,
                                                   cfg_.profile.precision.paths, stream, 0);
                kernels::dense::gemv_bf16_prepared(h.data, m, hidden, lp.gate.w, gate.data,
                                                   cfg_.facts, cfg_.profile.precision.paths, stream,
                                                   0);
            } else {
                lp.q.forward(c, h, q);
                lp.k.forward(c, h, k);
                lp.v.forward(c, h, v);
                lp.gate.forward(c, h, gate);
            }
            q_in = q.data;
            k_in = k.data;
            v_in = v.data;
            gate_in = gate.data;
        }

        auto attn_out = c.alloc<__nv_bfloat16>(m, q_dim);
        if (!measuring) {
            const bool full = lp.full_attention;
            const bool paged_global = full && state_->paged;
            kernels::attn::MuseGlimmerPrep prep{};
            prep.q = reinterpret_cast<const std::uint16_t*>(q_in);
            prep.k = reinterpret_cast<const std::uint16_t*>(k_in);
            prep.v = reinterpret_cast<const std::uint16_t*>(v_in);
            prep.q_out = reinterpret_cast<std::uint16_t*>(q.data);
            prep.k_out = nullptr;
            prep.v_out = nullptr;
            prep.k_cache = k_cache_ptr(l);
            prep.v_cache = v_cache_ptr(l);
            prep.cache_capacity_tokens = full ? state_->max_ctx : state_->window;
            prep.ring_cache = !full;
            prep.block_table = paged_global ? state_->dev_block_table : nullptr;
            prep.tokens = m;
            prep.pos0 = pos0;
            prep.pos0_dev = pos0_dev;
            prep.q_row_stride = qkv_in_stride;
            prep.k_row_stride = qkv_in_stride;
            prep.v_row_stride = qkv_in_stride;
            prep.use_rope = lp.use_rope;
            prep.rope_theta = model_.rope_theta;
            prep.qk_scale_factor = model_.qk_scale_factor;
            prep.rms_norm_eps = model_.rms_norm_eps;
            kernels::attn::muse_glimmer_prep(prep, stream);

            const int splits = [&]() noexcept {
                if (m > k_max_decode_m) return 1;
                if (forced_splits > 0) return forced_splits;
                const std::int64_t max_keys = pos0 + static_cast<std::int64_t>(m);
                if (max_keys < 128) return 1;
                const int useful = static_cast<int>((max_keys + 127) / 128);
                const int s = useful < 64 ? useful : 64;
                return s > 1 ? s : 1;
            }();
            const std::size_t need_scratch =
                kernels::attn::muse_glimmer_attn_scratch_bytes(m, splits);
            if (need_scratch > state_->attn_scratch_bytes) {
                throw std::runtime_error("muse_glimmer: attention split-K scratch too small");
            }
            kernels::attn::MuseGlimmerAttn attn{};
            attn.q = reinterpret_cast<const std::uint16_t*>(q.data);
            attn.k_new = reinterpret_cast<const std::uint16_t*>(k.data);
            attn.v_new = reinterpret_cast<const std::uint16_t*>(v.data);
            attn.k_cache = k_cache_ptr(l);
            attn.v_cache = v_cache_ptr(l);
            attn.gate = reinterpret_cast<const std::uint16_t*>(gate_in);
            attn.gate_row_stride = gate_row_stride;
            attn.out = reinterpret_cast<std::uint16_t*>(attn_out.data);
            attn.tokens = m;
            attn.pos0 = pos0;
            attn.pos0_dev = pos0_dev;
            attn.window = full ? 0 : state_->window;
            attn.cache_capacity_tokens = full ? state_->max_ctx : state_->window;
            attn.ring_cache = !full;
            attn.block_table = paged_global ? state_->dev_block_table : nullptr;
            attn.max_pages = paged_global ? state_->max_pages_per_slot : 0;
            attn.scale = 0.0f;
            attn.splits = splits;
            attn.scratch = need_scratch > 0 ? state_->attn_scratch.data() : nullptr;
            attn.scratch_bytes = need_scratch > 0 ? state_->attn_scratch_bytes : 0;
            attn.new_in_cache = true;
            kernels::attn::muse_glimmer_attn(attn, stream);
        }

        auto o = c.alloc<__nv_bfloat16>(m, hidden);
        lp.out.forward(c, attn_out, o);
        if (!measuring) {
            fused_residual_post_norm(o.data, x.data, lp.post_attn_norm, lp.ffn_norm, m, hidden,
                                     model_.post_norm_eps, model_.rms_norm_eps, x.data, h2.data,
                                     stream);
        }

        auto mlp_out = c.alloc<__nv_bfloat16>(m, hidden);
        const bool mlp_fused =
            !measuring && m <= kernels::dense::k_max_batch_decode_m && lp.mlp.is_split_gate() &&
            lp.mlp.fc1.w.layout == weights::DenseLayout::s8tc_16x32 &&
            lp.mlp.up.w.layout == weights::DenseLayout::s8tc_16x32 &&
            lp.mlp.fc1.w.format == lp.mlp.up.w.format &&
            kernels::dense::s8tc_supports_format(lp.mlp.fc1.w.format) &&
            (lp.mlp.fc1.w.rows % 32) == 0 &&
            kernels::dense::supports_gemv_swiglu(lp.mlp.fc1.w, lp.mlp.up.w, m) &&
            kernels::dense::can_prepare_q8_1(lp.mlp.fc1.w, m) &&
            kernels::dense::can_prepare_q8_1(lp.mlp.fc2.w, m);
        if (mlp_fused) {
            kernels::dense::prepare_q8_1(
                h2.data, m, hidden, kernels::dense::q8_1_needs_sum(lp.mlp.fc1.w.format), stream, 0);
            (void)kernels::dense::gemv_swiglu_bf16_prepared(
                h2.data, m, hidden, lp.mlp.fc1.w, lp.mlp.up.w, nullptr, cfg_.facts,
                cfg_.profile.precision.paths, stream, 0, 1);
            kernels::dense::gemv_bf16_prepared(h2.data, m, lp.mlp.fc2.w.cols, lp.mlp.fc2.w,
                                               mlp_out.data, cfg_.facts, cfg_.profile.precision.paths,
                                               stream, 1);
        } else {
            lp.mlp.forward(c, h2, mlp_out);
        }

        const bool last = (l + 1 == k_layers);
        const float* next_norm =
            last ? (want_logits ? weights_->final_norm : nullptr)
                 : weights_->layers[static_cast<std::size_t>(l + 1)].attn_norm;
        if (!measuring) {
            fused_residual_post_norm(mlp_out.data, x.data, lp.post_ffw_norm, next_norm, m, hidden,
                                     model_.post_norm_eps, model_.rms_norm_eps, x.data, h.data,
                                     stream);
        }
        if (!measuring && taps_out != nullptr) {
            const int slot = static_cast<std::size_t>(l) < tap_slot_.size()
                                 ? tap_slot_[static_cast<std::size_t>(l)]
                                 : -1;
            if (slot >= 0) {
                const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
                const std::size_t dst_stride =
                    static_cast<std::size_t>(tap_row_elems()) * sizeof(uint16_t);
                CUDA_CHECK(cudaMemcpy2DAsync(
                    reinterpret_cast<std::byte*>(taps_out) +
                        static_cast<std::size_t>(slot) * row_bytes,
                    dst_stride, x.data, row_bytes, row_bytes, static_cast<std::size_t>(m),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    if (!measuring && taps_out != nullptr && wants_final_h_ && num_taps_ == 0) {
        CUDA_CHECK(cudaMemcpyAsync(taps_out, x.data,
                                   static_cast<std::size_t>(m) * hidden * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }

    if (want_logits) {
        auto head_scope = c.scope();
        float* const dst_logits = logits_out != nullptr ? logits_out : state_->dev_logits;
        if (all_logits) {
            // h already contains the final weighted RMSNorm output for every row
            // (fused residual+next_norm on the last layer).
            nn::Tensor<const __nv_bfloat16> head_in{h.data, m, hidden};
            nn::Tensor<float> head_out{dst_logits, m, model_.vocab_size};
            weights_->head.forward(c, head_in, head_out);
            if (!measuring) {
                scale_softcap_logits_f32(dst_logits, m, model_.vocab_size,
                                         model_.output_multiplier, model_.final_logit_softcap,
                                         stream);
            }
        } else {
            const __nv_bfloat16* h_final =
                h.data + (measuring ? std::size_t{0}
                                    : static_cast<std::size_t>(m - 1) *
                                          static_cast<std::size_t>(hidden));
            nn::Tensor<const __nv_bfloat16> head_in{h_final, 1, hidden};
            nn::Tensor<float> head_out{dst_logits, 1, model_.vocab_size};
            weights_->head.forward(c, head_in, head_out);
            if (!measuring) {
                scale_softcap_logits_f32(dst_logits, 1, model_.vocab_size,
                                         model_.output_multiplier, model_.final_logit_softcap,
                                         stream);
            }
        }
    }
}

void MuseGlimmerRuntime::run_chunk(std::span<const int32_t> tokens, int start_pos,
                                   bool want_logits, uint16_t* taps_out, float* logits_out,
                                   int logits_rows) {
    const int m = static_cast<int>(tokens.size());
    if (m <= 0) return;
    if (m > std::max(state_->chunk_cap, k_max_decode_m)) {
        throw std::invalid_argument("muse_glimmer: internal chunk exceeds measured cap");
    }
    const Stream stream = stream_.get();
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, tokens.data(),
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    nn::Ctx ctx = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                static_cast<cudaStream_t>(stream));
    const bool stable_logits =
        logits_out == nullptr || logits_out == state_->dev_logits ||
        logits_out == state_->dev_spec_logits;
    const bool stable_taps = taps_out == nullptr || taps_out == state_->dev_taps;
    const bool graph_ok = cfg_.use_cuda_graphs && want_logits && m >= 1 &&
                          m <= k_max_decode_m && stable_logits && stable_taps &&
                          state_->dev_pos0 != nullptr;
    if (graph_ok) {
        const int32_t pos_host = static_cast<int32_t>(start_pos);
        std::memcpy(state_->pos0_host.data(), &pos_host, sizeof(pos_host));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos0, state_->pos0_host.data(),
                                   sizeof(int32_t), cudaMemcpyHostToDevice,
                                   static_cast<cudaStream_t>(stream)));
        const DecodeGraphKey key{
            .m = m,
            .all_logits = logits_rows > 1,
            .spec_logits = logits_out != nullptr && logits_out == state_->dev_spec_logits,
            .taps = taps_out != nullptr,
            .paged = state_->paged,
        };
        float* const dst_logits =
            logits_out != nullptr ? logits_out : state_->dev_logits;
        if (!state_->decode_graphs.contains(key)) {
            // Make the token/position uploads visible before graph capture begins.
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        }
        const auto replay = model::capture_or_replay(
            state_->decode_graphs, key, static_cast<cudaStream_t>(stream), [&]() {
                forward_tokens(ctx, m, start_pos, true, taps_out, dst_logits, logits_rows,
                               k_graph_attn_splits, state_->dev_pos0);
            });
        auto& graph_metric =
            key.all_logits ? perf::state().spec_graph : perf::state().decode_graph;
        model::record_graph_result(graph_metric, replay);
        if (replay.status == model::GraphReplay::fallback) {
            forward_tokens(ctx, m, start_pos, want_logits, taps_out, logits_out, logits_rows);
        }
        return;
    }
    forward_tokens(ctx, m, start_pos, want_logits, taps_out, logits_out, logits_rows);
}

void MuseGlimmerRuntime::run_prefill_chunk(std::span<const int32_t> tokens, int start_pos,
                                           bool want_logits, bool record_taps,
                                           draft::Drafter* active_drafter,
                                           std::span<const PrefillImageSpan> image_spans) {
    const int m = static_cast<int>(tokens.size());
    if (m <= 0) return;
    if (m > state_->chunk_cap) {
        throw std::invalid_argument("muse_glimmer: internal chunk exceeds measured cap");
    }
    Stream stream = stream_.get();
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, tokens.data(),
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    nn::Ctx ctx = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), stream);
    const bool capture = record_taps && captures_taps();
    auto taps = capture ? ctx.alloc<uint16_t>(m, tap_row_elems()) : nn::Tensor<uint16_t>{};
    forward_tokens(ctx, m, start_pos, want_logits, capture ? taps.data : nullptr, nullptr, 0, 0,
                   nullptr, image_spans);
    if (active_drafter != nullptr) {
        active_drafter->note_prompt(tokens, capture ? taps.data : nullptr, start_pos, stream);
    }
}

PrefillResult MuseGlimmerRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    const int total = static_cast<int>(req.tokens.size());
    if (total <= 0) throw std::invalid_argument("muse_glimmer::prefill: empty prompt");
    if (req.slot_id != 0) {
        throw std::invalid_argument("muse_glimmer::prefill: only slot 0 is supported");
    }
    if (req.start_pos < 0 || req.start_pos + total > state_->max_ctx) {
        throw std::invalid_argument("muse_glimmer::prefill: prompt exceeds max_ctx_tokens");
    }
    if (!req.page_ids.empty()) {
        set_slot_pages(0, req.page_ids);
    }
    if (req.start_pos == 0) {
        last_input_m_ = 0;
        last_input_pos_ = 0;
    }
    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;

    std::vector<cuda::DeviceBuffer> encoded_bufs;
    std::vector<PrefillImageSpan> image_spans;
    if (!req.images.empty()) {
        SEPPIA_CHECK(vision_ != nullptr,
                     "muse_glimmer::prefill: prompt contains images but vision is disabled");
        const image::GridSpec grid = vision_grid();
        encoded_bufs.reserve(req.images.size());
        image_spans.reserve(req.images.size());
        for (const PromptImage& im : req.images) {
            SEPPIA_CHECK(im.rgb != nullptr && im.height_px > 0 && im.width_px > 0 &&
                             im.rgb->size() == static_cast<std::size_t>(im.height_px) *
                                                   static_cast<std::size_t>(im.width_px) * 3u,
                         "muse_glimmer::prefill: invalid prompt image");
            const int expect_tokens = grid.tokens(im.height_px, im.width_px);
            SEPPIA_CHECK(expect_tokens > 0, "muse_glimmer::prefill: image has no tokens");
            cuda::DeviceBuffer emb = vision_->encode(im.rgb->data(), im.height_px, im.width_px);
            SEPPIA_CHECK(vision_->last_tokens() == expect_tokens,
                         "muse_glimmer::prefill: vision token count mismatch");
            image_spans.push_back(PrefillImageSpan{
                .begin = im.token_pos,
                .end = im.token_pos + expect_tokens,
                .emb_dev = emb.data(),
            });
            encoded_bufs.push_back(std::move(emb));
        }
    }
    std::vector<int32_t> safe_tokens(req.tokens.begin(), req.tokens.end());
    {
        const int32_t image_tok = model_.vision_image_token_id > 0
                                      ? model_.vision_image_token_id
                                      : k_image_token_id;
        for (int32_t& id : safe_tokens) {
            if (id < 0) id = image_tok;
        }
    }
    int done = 0;
    while (done < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(state_->chunk_cap, total - done);
        const bool is_last = (done + n == total);
        run_prefill_chunk(
            std::span<const int32_t>(safe_tokens.data() + done, static_cast<std::size_t>(n)),
            req.start_pos + done, is_last && req.wants_logits, req.record_taps, active_drafter,
            image_spans);
        done += n;
    }
    if (!image_spans.empty()) {
        cuda::sync_setup(static_cast<cudaStream_t>(stream_.get()));
    }
    return PrefillResult{
        .last_logits_dev = req.wants_logits ? state_->dev_logits : nullptr,
        .processed_tokens = done,
        .cancelled = false,
    };
}

void MuseGlimmerRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    if (m <= 0 || m > k_max_step_inputs) {
        throw std::invalid_argument("muse_glimmer::set_inputs: invalid width");
    }
    if (position < 0 || position + m > state_->max_ctx) {
        throw std::invalid_argument("muse_glimmer::set_inputs: position exceeds max_ctx_tokens");
    }
    last_input_pos_ = position;
    last_input_m_ = m;
    for (int i = 0; i < m; ++i) {
        last_input_tokens_[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
    }
}

const float* MuseGlimmerRuntime::run_step(int m) {
    if (m <= 0 || m > last_input_m_) {
        throw std::invalid_argument("muse_glimmer::run_step: invalid width");
    }
    const int pos = last_input_pos_ + (last_input_m_ - m);
    uint16_t* const taps = captures_taps() ? state_->dev_taps : nullptr;
    if (taps != nullptr &&
        (m > state_->taps_capacity_rows ||
         (num_taps_ > 0 ? num_taps_ : 1) > state_->taps_capacity_slots)) {
        ensure_taps_capacity(m, num_taps_ > 0 ? num_taps_ : 1);
    }
    run_chunk(std::span<const int32_t>(last_input_tokens_.data() + (last_input_m_ - m),
                                       static_cast<std::size_t>(m)),
              pos, true, taps);
    return state_->dev_logits;
}

const float* MuseGlimmerRuntime::run_step_eager(int m) { return run_step(m); }

void MuseGlimmerRuntime::run_greedy_step1() { (void)run_step(1); }

const float* MuseGlimmerRuntime::decode_logits(int32_t token, int position) {
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    return run_step(1);
}

void MuseGlimmerRuntime::copy_logits_to_host(const float* logits_dev,
                                             std::span<float> out_host) const {
    if (logits_dev == nullptr ||
        out_host.size() < static_cast<std::size_t>(model_.vocab_size)) {
        throw std::invalid_argument("muse_glimmer::copy_logits_to_host: invalid buffer");
    }
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream_.get())));
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream_.get())));
}

}  // namespace seppia::models::muse_glimmer
