#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::muse_glimmer::vk {

// All bf16 pointers are raw __nv_bfloat16 storage (uint16_t bit pattern) on device.

struct OnlineAttentionArgs {
    const uint16_t* q = nullptr;  // [rows, heads*head_dim] bf16
    const uint16_t* k = nullptr;
    const uint16_t* v = nullptr;
    uint16_t* out = nullptr;
    const int32_t* seg_offsets = nullptr;  // [num_segments + 1] cumulative token offsets
    int num_segments = 0;
    int max_seg_len = 0;
    int heads = 0;
    int head_dim = 0;  // must be 96 (3 elements per lane)
    int rows = 0;
    float scale = 0.0f;
};

void online_attention(const OnlineAttentionArgs& args, Stream stream);

// Adds bias and applies 2D axial RoPE in the GGUF interleaved Q/K row layout.
// src_f32 is a GEMM output (float32, [rows, heads*head_dim]); the linear output
// including bias is rounded to bf16 before RoPE (HF eager semantics). inv_freq
// has head_dim/4 entries (24). pos_w/pos_h are 1-indexed per token.
void bias_rope_from_f32(const float* src_f32, const float* bias, const int32_t* pos_w,
                        const int32_t* pos_h, const float* inv_freq, int rows, int heads,
                        int head_dim, uint16_t* out, Stream stream);

// dst[i] = bf16(bf16(src[i] + bias[col])) or bf16(gelu_exact(bf16(...))).
void bias_from_f32(const float* src, const float* bias, uint16_t* dst, int rows, int cols,
                   bool apply_gelu, Stream stream);

// residual[row,col] = bf16(residual + bf16(src + bias)) elementwise.
void bias_residual_from_f32(const float* src, const float* bias, uint16_t* residual, int rows,
                            int cols, Stream stream);

// Patch embedding (two temporal slabs) + bilinear-resampled 32x32 learned pos table.
// g0/g1 are f32 [rows, hidden] GEMM results; pos_table_f32 is [1024, hidden] F32 (GGUF
// layout [ne0=hidden, ne1=1024]); output is bf16 [rows, hidden] in raster patch order.
// Matches HF get_vision_interpolation_indices_and_weights(grid_thw[:, [0,2,1]])
// literally (including swapped grid decoding for non-square images).
void patch_embed_assemble(const float* g0, const float* g1, const float* pos_table_f32,
                          int grid_h, int grid_w, int hidden, uint16_t* out, Stream stream);

// dst[j] = src[map[j]] for j in [0, rows).
void gather_rows_bf16(const uint16_t* src, uint16_t* dst, const int32_t* map, int rows, int cols,
                      Stream stream);

// dst[map[j]] = src[j] for j in [0, rows).
void scatter_rows_bf16(const uint16_t* src, uint16_t* dst, const int32_t* map, int rows, int cols,
                       Stream stream);

// 2x2 pixel shuffle: src [grid_h*grid_w, hidden] raster -> dst [(gh/2)*(gw/2), 4*hidden]
// with dst[o, c*4 + s] where s in {00,01,10,11}. Matches HF pixel_shuffle exactly.
void pixel_shuffle_2x2(const uint16_t* src, uint16_t* dst, int grid_h, int grid_w, int hidden,
                       Stream stream);

}  // namespace seppia::models::muse_glimmer::vk
