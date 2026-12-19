#include "models/muse_glimmer/internal.h"

#include "kernels/attn/muse_glimmer_attn.h"
#include "kernels/norm/norm.h"
#include "models/muse_glimmer/ops.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace seppia::models::muse_glimmer {

void MuseGlimmerRuntime::forward_tokens(nn::Ctx& c, int m, std::int64_t pos0, bool want_logits) {
    if (m <= 0) return;
    const Stream stream = c.stream;
    const bool measuring = c.is_measuring();
    const int hidden = k_hidden;
    const int q_dim = k_q_heads * k_head_dim;
    const int kv_dim = k_kv_heads * k_head_dim;

    auto x = c.alloc<__nv_bfloat16>(m, hidden);
    weights_->embed.forward(c, state_->dev_tokens, m, x);
    if (!measuring) {
        kernels::norm::rms_norm(x.data, static_cast<const float*>(nullptr), m, hidden,
                                model_.rms_norm_eps, x.data, stream);
    }

    for (int l = 0; l < k_layers; ++l) {
        const LayerParams& lp = weights_->layers[static_cast<std::size_t>(l)];
        auto layer_scope = c.scope();

        auto h = c.alloc<__nv_bfloat16>(m, hidden);
        if (!measuring) {
            kernels::norm::rms_norm(x.data, lp.attn_norm, m, hidden, model_.rms_norm_eps,
                                    h.data, stream);
        }

        auto q = c.alloc<__nv_bfloat16>(m, q_dim);
        auto k = c.alloc<__nv_bfloat16>(m, kv_dim);
        auto v = c.alloc<__nv_bfloat16>(m, kv_dim);
        auto gate = c.alloc<__nv_bfloat16>(m, q_dim);
        lp.q.forward(c, h, q);
        lp.k.forward(c, h, k);
        lp.v.forward(c, h, v);
        lp.gate.forward(c, h, gate);

        auto attn_out = c.alloc<__nv_bfloat16>(m, q_dim);
        if (!measuring) {
            kernels::attn::MuseGlimmerPrep prep{};
            prep.q = reinterpret_cast<const std::uint16_t*>(q.data);
            prep.k = reinterpret_cast<const std::uint16_t*>(k.data);
            prep.v = reinterpret_cast<const std::uint16_t*>(v.data);
            prep.q_out = reinterpret_cast<std::uint16_t*>(q.data);
            prep.k_out = reinterpret_cast<std::uint16_t*>(k.data);
            prep.v_out = reinterpret_cast<std::uint16_t*>(v.data);
            prep.tokens = m;
            prep.pos0 = pos0;
            prep.use_rope = lp.use_rope;
            prep.rope_theta = model_.rope_theta;
            prep.qk_scale_factor = model_.qk_scale_factor;
            prep.rms_norm_eps = model_.rms_norm_eps;
            kernels::attn::muse_glimmer_prep(prep, stream);

            const int splits = m <= 8
                                   ? kernels::attn::muse_glimmer_choose_splits(
                                         m, pos0 + static_cast<std::int64_t>(m))
                                   : 1;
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
            attn.gate = reinterpret_cast<const std::uint16_t*>(gate.data);
            attn.out = reinterpret_cast<std::uint16_t*>(attn_out.data);
            const bool full = lp.full_attention;
            const bool paged_global = full && state_->paged;
            attn.tokens = m;
            attn.pos0 = pos0;
            attn.window = full ? 0 : state_->window;
            attn.cache_capacity_tokens = full ? state_->max_ctx : state_->window;
            attn.ring_cache = !full;
            attn.block_table = paged_global ? state_->dev_block_table : nullptr;
            attn.max_pages = paged_global ? state_->max_pages_per_slot : 0;
            attn.scale = 0.0f;
            attn.splits = splits;
            attn.scratch = need_scratch > 0 ? state_->attn_scratch.data() : nullptr;
            attn.scratch_bytes = need_scratch > 0 ? state_->attn_scratch_bytes : 0;
            kernels::attn::muse_glimmer_attn(attn, stream);

            kernels::attn::MuseGlimmerPackKv pack{};
            pack.k = reinterpret_cast<const std::uint16_t*>(k.data);
            pack.v = reinterpret_cast<const std::uint16_t*>(v.data);
            pack.k_cache = k_cache_ptr(l);
            pack.v_cache = v_cache_ptr(l);
            pack.tokens = m;
            pack.pos0 = pos0;
            pack.cache_capacity_tokens = full ? state_->max_ctx : state_->window;
            pack.ring_cache = !full;
            pack.block_table = paged_global ? state_->dev_block_table : nullptr;
            pack.max_pages = paged_global ? state_->max_pages_per_slot : 0;
            kernels::attn::muse_glimmer_pack_kv(pack, stream);
        }

        auto o = c.alloc<__nv_bfloat16>(m, hidden);
        lp.out.forward(c, attn_out, o);
        auto post_attn = c.alloc<__nv_bfloat16>(m, hidden);
        if (!measuring) {
            kernels::norm::rms_norm(o.data, lp.post_attn_norm, m, hidden, model_.post_norm_eps,
                                    post_attn.data, stream);
            kernels::norm::add_inplace(x.data, post_attn.data,
                                       static_cast<std::size_t>(m) * hidden, stream);
        }

        auto h2 = c.alloc<__nv_bfloat16>(m, hidden);
        if (!measuring) {
            kernels::norm::rms_norm(x.data, lp.ffn_norm, m, hidden, model_.rms_norm_eps, h2.data,
                                    stream);
        }
        auto mlp_out = c.alloc<__nv_bfloat16>(m, hidden);
        lp.mlp.forward(c, h2, mlp_out);
        auto post_ffw = c.alloc<__nv_bfloat16>(m, hidden);
        if (!measuring) {
            kernels::norm::rms_norm(mlp_out.data, lp.post_ffw_norm, m, hidden,
                                    model_.post_norm_eps, post_ffw.data, stream);
            kernels::norm::add_inplace(x.data, post_ffw.data,
                                       static_cast<std::size_t>(m) * hidden, stream);
        }
    }

    if (want_logits) {
        auto head_scope = c.scope();
        auto normed = c.alloc<__nv_bfloat16>(1, hidden);
        if (!measuring) {
            const __nv_bfloat16* last = x.data + static_cast<std::size_t>(m - 1) * hidden;
            kernels::norm::rms_norm(last, weights_->final_norm, 1, hidden, model_.rms_norm_eps,
                                    normed.data, stream);
        }
        nn::Tensor<const __nv_bfloat16> head_in{normed.data, 1, hidden};
        nn::Tensor<float> head_out{state_->dev_logits, 1, model_.vocab_size};
        weights_->head.forward(c, head_in, head_out);
        if (!measuring) {
            scale_softcap_logits_f32(state_->dev_logits, 1, model_.vocab_size,
                                     model_.output_multiplier, model_.final_logit_softcap,
                                     stream);
        }
    }
}

void MuseGlimmerRuntime::run_chunk(std::span<const int32_t> tokens, int start_pos,
                                   bool want_logits) {
    const int m = static_cast<int>(tokens.size());
    if (m <= 0) return;
    if (m > state_->chunk_cap) {
        throw std::invalid_argument("muse_glimmer: internal chunk exceeds measured cap");
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, tokens.data(),
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_.get())));
    nn::Ctx ctx = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(),
                                stream_.get());
    forward_tokens(ctx, m, start_pos, want_logits);
}

PrefillResult MuseGlimmerRuntime::prefill(const PrefillRequest& req, draft::Drafter* /*drafter*/) {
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
        reset_slot(0);
    }

    int done = 0;
    while (done < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(state_->chunk_cap, total - done);
        const bool is_last = (done + n == total);
        run_chunk(req.tokens.subspan(static_cast<std::size_t>(done),
                                     static_cast<std::size_t>(n)),
                  req.start_pos + done, is_last);
        done += n;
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
    run_chunk(std::span<const int32_t>(last_input_tokens_.data() + (last_input_m_ - m),
                                       static_cast<std::size_t>(m)),
              pos, true);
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
