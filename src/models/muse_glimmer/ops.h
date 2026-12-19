#pragma once

#include "core/check.h"
#include "models/muse_glimmer/arch.h"
#include "seppia/draft.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <span>

#include <cuda_bf16.h>

namespace seppia::models::muse_glimmer {

// Applies the Muse-Glimmer LM-head epilogue:
//   v = softcap * tanh((v * multiplier) / softcap)   (softcap <= 0 skips tanh)
void scale_softcap_logits_f32(float* logits, int rows, int vocab, float multiplier,
                              float softcap, Stream stream);

struct TapLayerPlan {
    std::array<int, k_layers> slot{};
    int count = 0;
    bool final_hidden = false;
};

inline TapLayerPlan plan_tap_layers(std::span<const int> layer_ids) {
    TapLayerPlan plan{};
    plan.slot.fill(-1);
    if (layer_ids.empty()) {
        plan.final_hidden = true;
        return plan;
    }
    for (std::size_t i = 0; i < layer_ids.size(); ++i) {
        const int layer = layer_ids[i];
        SEPPIA_CHECK(layer >= 0 && layer < k_layers,
                     "muse_glimmer: target tap layer out of range");
        SEPPIA_CHECK(plan.slot[static_cast<std::size_t>(layer)] < 0,
                     "muse_glimmer: duplicate target tap layer");
        plan.slot[static_cast<std::size_t>(layer)] = static_cast<int>(i);
    }
    plan.count = static_cast<int>(layer_ids.size());
    return plan;
}

constexpr int tap_row_elems(int num_taps) noexcept {
    return (num_taps > 0 ? num_taps : 1) * k_hidden;
}

inline draft::SharedWeights make_shared_weights(const weights::Dense& embed,
                                                const weights::Dense& unembed,
                                                int valid_vocab_size,
                                                int image_placeholder_token_id) noexcept {
    draft::SharedWeights sw{};
    sw.embed = embed;
    sw.embed_norm_dev = nullptr;
    sw.unembed = unembed;
    sw.valid_vocab_size = valid_vocab_size;
    sw.image_placeholder_token_id = image_placeholder_token_id;
    sw.embed_on_host = false;
    return sw;
}

void fused_residual_post_norm(const __nv_bfloat16* src, const __nv_bfloat16* x_in,
                              const float* post_w, const float* next_w, int rows, int cols,
                              float post_eps, float next_eps, __nv_bfloat16* x_out,
                              __nv_bfloat16* next_out, Stream stream);

}  // namespace seppia::models::muse_glimmer
