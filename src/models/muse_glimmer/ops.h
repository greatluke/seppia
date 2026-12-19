#pragma once

#include "seppia/types.h"

#include <cuda_bf16.h>

namespace seppia::models::muse_glimmer {

// Applies the Muse-Glimmer LM-head epilogue:
//   v = softcap * tanh((v * multiplier) / softcap)   (softcap <= 0 skips tanh)
void scale_softcap_logits_f32(float* logits, int rows, int vocab, float multiplier,
                              float softcap, Stream stream);

void fused_residual_post_norm(const __nv_bfloat16* src, const __nv_bfloat16* x_in,
                              const float* post_w, const float* next_w, int rows, int cols,
                              float post_eps, float next_eps, __nv_bfloat16* x_out,
                              __nv_bfloat16* next_out, Stream stream);

}