#include "models/muse_glimmer/ops.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cmath>
#include <cstddef>

namespace seppia::models::muse_glimmer {
namespace {

__global__ void scale_softcap_logits_kernel(float* __restrict__ logits, std::size_t count,
                                            float multiplier, float softcap) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (i >= count) return;
    float v = logits[i] * multiplier;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits[i] = v;
}

constexpr int k_fused_norm_threads = 512;
constexpr int k_fused_norm_warps = k_fused_norm_threads / 32;

__device__ __forceinline__ float block_sum(float v, float (&red)[k_fused_norm_warps]) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = lane < k_fused_norm_warps ? red[lane] : 0.0f;
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 8);
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 4);
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 2);
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 1);
        if (lane == 0) red[0] = w;
    }
    __syncthreads();
    const float total = red[0];
    __syncthreads();
    return total;
}

__global__ void __launch_bounds__(k_fused_norm_threads)
fused_residual_post_norm_kernel(const __nv_bfloat16* __restrict__ src,
                                const __nv_bfloat16* __restrict__ x_in,
                                const float* __restrict__ post_w,
                                const float* __restrict__ next_w,
                                __nv_bfloat16* __restrict__ x_out,
                                __nv_bfloat16* __restrict__ next_out, int cols, float post_eps,
                                float next_eps) {
    extern __shared__ __nv_bfloat16 sx[];
    __shared__ float red[k_fused_norm_warps];
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const std::size_t base = row * static_cast<std::size_t>(cols);
    const __nv_bfloat16* srow = src + base;
    const __nv_bfloat16* xrow = x_in + base;
    __nv_bfloat16* orow = x_out + base;
    const int nvec = cols >> 2;

    float ss = 0.0f;
    for (int g = tid; g < nvec; g += k_fused_norm_threads) {
        const std::size_t c = static_cast<std::size_t>(g) * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(srow + c);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        ss = fmaf(a.x, a.x, ss);
        ss = fmaf(a.y, a.y, ss);
        ss = fmaf(b.x, b.x, ss);
        ss = fmaf(b.y, b.y, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(cols) + post_eps);

    for (int g = tid; g < nvec; g += k_fused_norm_threads) {
        const std::size_t c = static_cast<std::size_t>(g) * 4u;
        const uint2 sraw = *reinterpret_cast<const uint2*>(srow + c);
        const uint2 xraw = *reinterpret_cast<const uint2*>(xrow + c);
        const float2 sa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw.x));
        const float2 sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw.y));
        const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
        const float4 w4 = *reinterpret_cast<const float4*>(post_w + c);
        const __nv_bfloat162 pb0 = __floats2bfloat162_rn(sa.x * inv * w4.x, sa.y * inv * w4.y);
        const __nv_bfloat162 pb1 = __floats2bfloat162_rn(sb.x * inv * w4.z, sb.y * inv * w4.w);
        const float2 pbf0 = __bfloat1622float2(pb0);
        const float2 pbf1 = __bfloat1622float2(pb1);
        const __nv_bfloat162 xb0 = __floats2bfloat162_rn(xa.x + pbf0.x, xa.y + pbf0.y);
        const __nv_bfloat162 xb1 = __floats2bfloat162_rn(xb.x + pbf1.x, xb.y + pbf1.y);
        auto* const dst2 = reinterpret_cast<__nv_bfloat162*>(orow + c);
        dst2[0] = xb0;
        dst2[1] = xb1;
        auto* const sx2 = reinterpret_cast<__nv_bfloat162*>(sx + c);
        sx2[0] = xb0;
        sx2[1] = xb1;
    }
    __syncthreads();
    if (next_w == nullptr) return;
    const __nv_bfloat162* sx2 = reinterpret_cast<const __nv_bfloat162*>(sx);
    float ss2 = 0.0f;
    for (int g = tid; g < nvec; g += k_fused_norm_threads) {
        const std::size_t c = static_cast<std::size_t>(g) * 4u;
        const float2 a = __bfloat1622float2(sx2[c >> 1]);
        const float2 b = __bfloat1622float2(sx2[(c >> 1) + 1]);
        ss2 = fmaf(a.x, a.x, ss2);
        ss2 = fmaf(a.y, a.y, ss2);
        ss2 = fmaf(b.x, b.x, ss2);
        ss2 = fmaf(b.y, b.y, ss2);
    }
    const float inv2 = rsqrtf(block_sum(ss2, red) / static_cast<float>(cols) + next_eps);
    __nv_bfloat16* nrow = next_out + base;
    for (int g = tid; g < nvec; g += k_fused_norm_threads) {
        const std::size_t c = static_cast<std::size_t>(g) * 4u;
        const float2 a = __bfloat1622float2(sx2[c >> 1]);
        const float2 b = __bfloat1622float2(sx2[(c >> 1) + 1]);
        const float4 w4 = *reinterpret_cast<const float4*>(next_w + c);
        const __nv_bfloat162 o0 =
            __floats2bfloat162_rn(a.x * inv2 * w4.x, a.y * inv2 * w4.y);
        const __nv_bfloat162 o1 =
            __floats2bfloat162_rn(b.x * inv2 * w4.z, b.y * inv2 * w4.w);
        auto* const dst2 = reinterpret_cast<__nv_bfloat162*>(nrow + c);
        dst2[0] = o0;
        dst2[1] = o1;
    }
}
}  // namespace

void scale_softcap_logits_f32(float* logits, int rows, int vocab, float multiplier,
                              float softcap, Stream stream) {
    if (logits == nullptr || rows <= 0 || vocab <= 0) return;
    const std::size_t count =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vocab);
    constexpr int k_threads = 256;
    const unsigned blocks = static_cast<unsigned>((count + k_threads - 1) / k_threads);
    scale_softcap_logits_kernel<<<blocks, k_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, count, multiplier, softcap);
    CUDA_CHECK(cudaGetLastError());
}

void fused_residual_post_norm(const __nv_bfloat16* src, const __nv_bfloat16* x_in,
                              const float* post_w, const float* next_w, int rows, int cols,
                              float post_eps, float next_eps, __nv_bfloat16* x_out,
                              __nv_bfloat16* next_out, Stream stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && x_in != nullptr && post_w != nullptr && x_out != nullptr,
                 "muse_glimmer::fused_residual_post_norm: null argument");
    SEPPIA_CHECK(next_w == nullptr || next_out != nullptr,
                 "muse_glimmer::fused_residual_post_norm: missing next output");
    SEPPIA_CHECK(cols <= 16384, "muse_glimmer::fused_residual_post_norm: cols too large");
    fused_residual_post_norm_kernel<<<static_cast<unsigned>(rows), k_fused_norm_threads,
                                      static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16),
                                      static_cast<cudaStream_t>(stream)>>>(
        src, x_in, post_w, next_w, x_out, next_out, cols, post_eps, next_eps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::muse_glimmer
