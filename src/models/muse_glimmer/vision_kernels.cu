#include "models/muse_glimmer/vision_kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace seppia::models::muse_glimmer::vk {
namespace {

__device__ __forceinline__ float ld_bf16_as_f32(const uint16_t* p) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

__device__ __forceinline__ uint16_t bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// ---------------------------------------------------------------------------
// Online softmax attention (non-causal, per-segment), one warp per query row.
// head_dim must be 96 so each lane holds 3 components.
// ---------------------------------------------------------------------------
__global__ void online_attention_kernel(OnlineAttentionArgs args) {
    const int seg = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.z);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_local = static_cast<int>(blockIdx.y) * 4 + warp;
    const int seg_start = args.seg_offsets[seg];
    const int seg_end = args.seg_offsets[seg + 1];
    const int seg_len = seg_end - seg_start;
    if (q_local >= seg_len) return;
    const int q_row = seg_start + q_local;
    const int d = args.head_dim;
    const int hid = args.heads * d;
    const std::size_t q_off = static_cast<std::size_t>(q_row) * hid + head * d;

    // d == 96: lane handles dims lane, lane+32, lane+64.
    const float q0 = ld_bf16_as_f32(args.q + q_off + lane);
    const float q1 = ld_bf16_as_f32(args.q + q_off + lane + 32);
    const float q2 = ld_bf16_as_f32(args.q + q_off + lane + 64);

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    const float scale = args.scale;

    for (int j = seg_start; j < seg_end; ++j) {
        const std::size_t k_off = static_cast<std::size_t>(j) * hid + head * d;
        const float k0 = ld_bf16_as_f32(args.k + k_off + lane);
        const float k1 = ld_bf16_as_f32(args.k + k_off + lane + 32);
        const float k2 = ld_bf16_as_f32(args.k + k_off + lane + 64);
        float dot = q0 * k0 + q1 * k1 + q2 * k2;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        const float v0 = ld_bf16_as_f32(args.v + k_off + lane);
        const float v1 = ld_bf16_as_f32(args.v + k_off + lane + 32);
        const float v2 = ld_bf16_as_f32(args.v + k_off + lane + 64);
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        m = m_new;
    }
    const float inv_l = 1.0f / l;
    uint16_t* orow = args.out + q_off;
    orow[lane] = bf16_bits(o0 * inv_l);
    orow[lane + 32] = bf16_bits(o1 * inv_l);
    orow[lane + 64] = bf16_bits(o2 * inv_l);
}

// ---------------------------------------------------------------------------
// Bias + interleaved 2D axial RoPE for Q/K, from float32 GEMM results.
// GGUF Q/K row layout is interleaved: pair index i (0..47) is at dims 2i,2i+1
// and corresponds to HF rotate-half pair (i, i+48). Frequency index = i%24,
// position coordinate = width if i<24 else height.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rope_pair(float x0_raw, float x1_raw, float b0, float b1,
                                          int pair, int pos_w, int pos_h, const float* inv_freq,
                                          float& y0_out, float& y1_out) {
    // Linear output incl. bias is rounded to bf16 first (HF nn.Linear output dtype).
    const float r0 = __bfloat162float(__float2bfloat16_rn(x0_raw + b0));
    const float r1 = __bfloat162float(__float2bfloat16_rn(x1_raw + b1));
    const int fi = pair % 24;
    const float pos = static_cast<float>(pair < 24 ? pos_w : pos_h);
    const float theta = pos * inv_freq[fi];
    // HF rotary casts cos/sin to the hidden dtype (bf16) before apply_rotary.
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(theta)));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(theta)));
    y0_out = r0 * c - r1 * s;
    y1_out = r1 * c + r0 * s;
}

__global__ void bias_rope_kernel(const float* src_f32, const float* bias,
                                 const int32_t* pos_w, const int32_t* pos_h,
                                 const float* inv_freq, int rows, int heads, int head_dim,
                                 uint16_t* out) {
    const int pairs_per_row = (heads * head_dim) / 2;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::size_t>(rows) * pairs_per_row) return;
    const int row = static_cast<int>(idx / pairs_per_row);
    const int pr = static_cast<int>(idx % pairs_per_row);
    const int half = head_dim / 2;  // 48 pairs per head
    const int h = pr / half;
    const int pair = pr % half;
    const int dim0 = h * head_dim + 2 * pair;
    const int dim1 = dim0 + 1;
    const std::size_t off = static_cast<std::size_t>(row) * (heads * head_dim) + dim0;
    float y0, y1;
    rope_pair(src_f32[off], src_f32[off + 1], bias[dim0], bias[dim1], pair, pos_w[row],
              pos_h[row], inv_freq, y0, y1);
    out[off] = bf16_bits(y0);
    out[off + 1] = bf16_bits(y1);
}

__global__ void bias_from_f32_kernel(const float* src, const float* bias, uint16_t* dst,
                                     int rows, int cols, bool apply_gelu) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    if (apply_gelu) {
        const float lin = __bfloat162float(__float2bfloat16_rn(src[idx] + bias[c]));
        dst[idx] = bf16_bits(kernels::gelu_exact_f32(lin));
    } else {
        dst[idx] = bf16_bits(src[idx] + bias[c]);
    }
}

__global__ void bias_residual_kernel(const float* src, const float* bias, uint16_t* residual,
                                     int rows, int cols) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    const float proj = __bfloat162float(__float2bfloat16_rn(src[idx] + bias[c]));
    const float res = ld_bf16_as_f32(residual + idx);
    residual[idx] = bf16_bits(res + proj);
}

// Bilinear interpolation taps for align_corners=false, padding=zeros (HF helper).
__device__ __forceinline__ void interp_taps(int index, int in_size, int side, int* taps,
                                             float* weights) {
    const float src = (static_cast<float>(index) + 0.5f) * static_cast<float>(side) /
                          static_cast<float>(in_size) -
                      0.5f;
    const float fl = floorf(src);
    const int base = static_cast<int>(fl);
    for (int o = 0; o < 2; ++o) {
        const int raw = base + o;
        int tap = raw < 0 ? 0 : (raw > side - 1 ? side - 1 : raw);
        const float dist = fabsf(src - fl - static_cast<float>(o));
        float w = 1.0f - dist;
        if (w < 0.0f) w = 0.0f;
        if (raw < 0 || raw > side - 1) w = 0.0f;
        taps[o] = tap;
        weights[o] = w;
    }
}

__global__ void patch_embed_assemble_kernel(const float* g0, const float* g1,
                                            const float* pos_table_f32, int grid_h, int grid_w,
                                            int hidden, uint16_t* out) {
    const int p = static_cast<int>(blockIdx.x);
    const int total = grid_h * grid_w;
    if (p >= total) return;
    // Literal HF helper semantics for grid_thw[:, [0,2,1]] with one image:
    // within = p; row = p / grid_h; col = p % grid_h; h_taps use input_size=grid_w,
    // w_taps use input_size=grid_h; table index = tap_h*32 + tap_w.
    const int row = p / grid_h;
    const int col = p % grid_h;
    int th[2], tw[2];
    float wh[2], ww[2];
    interp_taps(row, grid_w, 32, th, wh);
    interp_taps(col, grid_h, 32, tw, ww);
    const std::size_t rbase = static_cast<std::size_t>(p) * hidden;
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) {
        const float g = g0[rbase + c] + g1[rbase + c];
        const float gb = __bfloat162float(__float2bfloat16_rn(g));
        float pos = 0.0f;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const int ti = th[i] * 32 + tw[j];
                const float w = wh[i] * ww[j];
                if (w != 0.0f) {
                    pos += w * pos_table_f32[static_cast<std::size_t>(ti) * hidden + c];
                }
            }
        }
        const float pb = __bfloat162float(__float2bfloat16_rn(pos));
        out[rbase + c] = bf16_bits(gb + pb);
    }
}

__global__ void gather_rows_kernel(const uint16_t* src, uint16_t* dst, const int32_t* map,
                                   int rows, int cols) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= rows) return;
    const int src_row = map[j];
    const uint16_t* s = src + static_cast<std::size_t>(src_row) * cols;
    uint16_t* d = dst + static_cast<std::size_t>(j) * cols;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
        d[c] = s[c];
    }
}

__global__ void scatter_rows_kernel(const uint16_t* src, uint16_t* dst, const int32_t* map,
                                    int rows, int cols) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= rows) return;
    const int dst_row = map[j];
    const uint16_t* s = src + static_cast<std::size_t>(j) * cols;
    uint16_t* d = dst + static_cast<std::size_t>(dst_row) * cols;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
        d[c] = s[c];
    }
}

__global__ void pixel_shuffle_kernel(const uint16_t* src, uint16_t* dst, int grid_h, int grid_w,
                                     int hidden) {
    const int merged_w = grid_w / 2;
    const int o = static_cast<int>(blockIdx.x);
    const int merged_h = grid_h / 2;
    if (o >= merged_h * merged_w) return;
    const int bh = o / merged_w;
    const int bw = o % merged_w;
    const int ph0 = bh * 2;
    const int pw0 = bw * 2;
    // spatial order s: (0,0), (0,1), (1,0), (1,1)
    const uint16_t* patches[4];
    patches[0] = src + (static_cast<std::size_t>(ph0) * grid_w + pw0) * hidden;
    patches[1] = src + (static_cast<std::size_t>(ph0) * grid_w + pw0 + 1) * hidden;
    patches[2] = src + (static_cast<std::size_t>(ph0 + 1) * grid_w + pw0) * hidden;
    patches[3] = src + (static_cast<std::size_t>(ph0 + 1) * grid_w + pw0 + 1) * hidden;
    uint16_t* d = dst + static_cast<std::size_t>(o) * hidden * 4;
    for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) {
        d[c * 4 + 0] = patches[0][c];
        d[c * 4 + 1] = patches[1][c];
        d[c * 4 + 2] = patches[2][c];
        d[c * 4 + 3] = patches[3][c];
    }
}

unsigned grid_for(std::size_t n, unsigned block) {
    return static_cast<unsigned>((n + block - 1) / block);
}

}  // namespace

void online_attention(const OnlineAttentionArgs& args, Stream stream) {
    SEPPIA_CHECK(args.rows > 0 && args.heads > 0 && args.head_dim == 96 &&
                     args.num_segments > 0 && args.max_seg_len > 0,
                 "vision_kernels::online_attention: invalid args (head_dim must be 96)");
    SEPPIA_CHECK(args.q && args.k && args.v && args.out && args.seg_offsets,
                 "vision_kernels::online_attention: null pointer");
    const dim3 grid(static_cast<unsigned>(args.num_segments),
                    static_cast<unsigned>((args.max_seg_len + 3) / 4),
                    static_cast<unsigned>(args.heads));
    const dim3 block(128, 1, 1);
    online_attention_kernel<<<grid, block, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void bias_rope_from_f32(const float* src_f32, const float* bias, const int32_t* pos_w,
                        const int32_t* pos_h, const float* inv_freq, int rows, int heads,
                        int head_dim, uint16_t* out, Stream stream) {
    SEPPIA_CHECK(rows > 0 && heads > 0 && head_dim == 96, "vision_kernels::bias_rope: bad dims");
    SEPPIA_CHECK(src_f32 && bias && pos_w && pos_h && inv_freq && out,
                 "vision_kernels::bias_rope: null pointer");
    const std::size_t pairs = static_cast<std::size_t>(rows) * (heads * head_dim / 2);
    constexpr unsigned k_block = 256;
    bias_rope_kernel<<<grid_for(pairs, k_block), k_block, 0, stream>>>(
        src_f32, bias, pos_w, pos_h, inv_freq, rows, heads, head_dim, out);
    CUDA_CHECK(cudaGetLastError());
}

void bias_from_f32(const float* src, const float* bias, uint16_t* dst, int rows, int cols,
                   bool apply_gelu, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "vision_kernels::bias_from_f32: bad dims");
    SEPPIA_CHECK(src && bias && dst, "vision_kernels::bias_from_f32: null pointer");
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    constexpr unsigned k_block = 256;
    bias_from_f32_kernel<<<grid_for(n, k_block), k_block, 0, stream>>>(src, bias, dst, rows, cols,
                                                                       apply_gelu);
    CUDA_CHECK(cudaGetLastError());
}

void bias_residual_from_f32(const float* src, const float* bias, uint16_t* residual, int rows,
                            int cols, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "vision_kernels::bias_residual: bad dims");
    SEPPIA_CHECK(src && bias && residual, "vision_kernels::bias_residual: null pointer");
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    constexpr unsigned k_block = 256;
    bias_residual_kernel<<<grid_for(n, k_block), k_block, 0, stream>>>(src, bias, residual, rows,
                                                                       cols);
    CUDA_CHECK(cudaGetLastError());
}

void patch_embed_assemble(const float* g0, const float* g1, const float* pos_table_f32,
                          int grid_h, int grid_w, int hidden, uint16_t* out, Stream stream) {
    SEPPIA_CHECK(grid_h > 0 && grid_w > 0 && hidden > 0,
                 "vision_kernels::patch_embed_assemble: bad dims");
    SEPPIA_CHECK(g0 && g1 && pos_table_f32 && out,
                 "vision_kernels::patch_embed_assemble: null pointer");
    const int rows = grid_h * grid_w;
    patch_embed_assemble_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        g0, g1, pos_table_f32, grid_h, grid_w, hidden, out);
    CUDA_CHECK(cudaGetLastError());
}

void gather_rows_bf16(const uint16_t* src, uint16_t* dst, const int32_t* map, int rows, int cols,
                      Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "vision_kernels::gather_rows: bad dims");
    SEPPIA_CHECK(src && dst && map, "vision_kernels::gather_rows: null pointer");
    gather_rows_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(src, dst, map, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_rows_bf16(const uint16_t* src, uint16_t* dst, const int32_t* map, int rows, int cols,
                       Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "vision_kernels::scatter_rows: bad dims");
    SEPPIA_CHECK(src && dst && map, "vision_kernels::scatter_rows: null pointer");
    scatter_rows_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(src, dst, map, rows,
                                                                         cols);
    CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle_2x2(const uint16_t* src, uint16_t* dst, int grid_h, int grid_w, int hidden,
                       Stream stream) {
    SEPPIA_CHECK(grid_h > 0 && grid_w > 0 && (grid_h % 2) == 0 && (grid_w % 2) == 0 && hidden > 0,
                 "vision_kernels::pixel_shuffle: bad dims");
    SEPPIA_CHECK(src && dst, "vision_kernels::pixel_shuffle: null pointer");
    const int merged = (grid_h / 2) * (grid_w / 2);
    pixel_shuffle_kernel<<<static_cast<unsigned>(merged), 256, 0, stream>>>(src, dst, grid_h,
                                                                            grid_w, hidden);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::muse_glimmer::vk
