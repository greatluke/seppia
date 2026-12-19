#pragma once

#include "seppia/types.h"

namespace seppia::models::muse_glimmer {

// Applies the Muse-Glimmer LM-head epilogue:
//   v = softcap * tanh((v * multiplier) / softcap)   (softcap <= 0 skips tanh)
void scale_softcap_logits_f32(float* logits, int rows, int vocab, float multiplier,
                              float softcap, Stream stream);

}  // namespace seppia::models::muse_glimmer
