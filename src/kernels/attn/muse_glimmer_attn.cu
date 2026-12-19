#include "kernels/attn/muse_glimmer_attn.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

namespace detail = seppia::kernels;

inline constexpr int k_q_heads = k_muse_glimmer_q_heads;
inline constexpr int k_kv_heads = k_muse_glimmer_kv_heads;
inline constexpr int k_head_dim = k_muse_glimmer_head_dim;
inline constexpr int k_gqa = k_muse_glimmer_gqa;
inline constexpr int k_prep_threads = 256;
inline constexpr int k_prep_warps = k_prep_threads / 32;
inline constexpr int k_attn_threads = 256;
inline constexpr int k_attn_warps = k_attn_threads / 32;
inline constexpr int k_heads_per_warp = k_gqa / k_attn_warps;
inline constexpr int k_key_tile = 64;
inline constexpr int k_chunks_per_row = k_head_dim / 8;
inline constexpr int k_chunks_per_tile = k_key_tile * k_chunks_per_row;
inline constexpr int k_loads_per_thread = k_chunks_per_tile / k_attn_threads;
inline constexpr float k_log2e = 1.4426950408889634f;
inline constexpr float k_inv_sqrt_head_dim = 0.08838834764831845f;

__device__ __forceinline__ void prep_head(const uint16_t* __restrict__ src,
                                          uint16_t* __restrict__ dst, float factor,
                                          bool use_rope, const float* __restrict__ s_cos,
                                          const float* __restrict__ s_sin, int lane, float eps,
                                          uint16_t* __restrict__ alt_dst = nullptr) {
    float x[4];
    detail::load_bf16x4(src + 4 * lane, x);
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    ss = detail::warp_reduce_sum(ss);
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(k_head_dim)) + eps) * factor;
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= inv;
    if (use_rope) {
        const int j0 = (lane & 15) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, x[e], 16);
            const float c = s_cos[j0 + e];
            const float s = s_sin[j0 + e];
            x[e] = (lane < 16) ? fmaf(x[e], c, -partner * s) : fmaf(x[e], c, partner * s);
        }
    }
    if (dst != nullptr) detail::store_bf16x4(dst + 4 * lane, x);
    if (alt_dst != nullptr) detail::store_bf16x4(alt_dst + 4 * lane, x);
}

__global__ void __launch_bounds__(k_prep_threads, 2) muse_glimmer_prep_kernel(
    MuseGlimmerPrep args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int token = static_cast<int>(blockIdx.x);
    const int q_rs =
        args.q_row_stride > 0 ? args.q_row_stride : k_q_heads * k_head_dim;
    const int k_rs = args.k_row_stride > 0 ? args.k_row_stride : k_kv_heads * k_head_dim;
    const int v_rs = args.v_row_stride > 0 ? args.v_row_stride : k_kv_heads * k_head_dim;
    const int64_t pos0 =
        args.pos0_dev != nullptr ? static_cast<int64_t>(*args.pos0_dev) : args.pos0;
    const int64_t pos = pos0 + token;
    const bool write_cache = args.k_cache != nullptr || args.v_cache != nullptr;
    int64_t slot = pos;
    if (write_cache) {
        if (args.ring_cache) slot = pos % args.cache_capacity_tokens;
        if (args.block_table != nullptr) {
            const int64_t page = __ldg(args.block_table + (slot >> 4));
            slot = (page << 4) | (slot & 15);
        }
    }

    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    if (args.use_rope) {
        if (tid < 64) {
            const double log_base = log(static_cast<double>(args.rope_theta));
            const double inv_freq = exp(-(static_cast<double>(tid) * log_base) / 64.0);
            const double angle = static_cast<double>(pos) * inv_freq;
            s_cos[tid] = static_cast<float>(cos(angle));
            s_sin[tid] = static_cast<float>(sin(angle));
        }
        __syncthreads();
    }

    if (tid < 64) {
        const std::size_t src_row =
            static_cast<std::size_t>(token) * static_cast<std::size_t>(v_rs);
        const auto* const src = reinterpret_cast<const uint2*>(args.v + src_row);
        if (args.v_out != nullptr) {
            const std::size_t dst_row = static_cast<std::size_t>(token) * k_kv_heads * k_head_dim;
            auto* const dst = reinterpret_cast<uint2*>(args.v_out + dst_row);
            dst[tid] = src[tid];
        }
        if (args.v_cache != nullptr) {
            const std::size_t cache_row =
                static_cast<std::size_t>(slot) * k_kv_heads * k_head_dim;
            auto* const dst = reinterpret_cast<uint2*>(args.v_cache + cache_row);
            dst[tid] = src[tid];
        }
    }

    if (warp < k_kv_heads) {
        const std::size_t src_off = static_cast<std::size_t>(token) *
                                        static_cast<std::size_t>(k_rs) +
                                    static_cast<std::size_t>(warp) * k_head_dim;
        uint16_t* const k_cache_dst =
            args.k_cache != nullptr
                ? args.k_cache +
                      (static_cast<std::size_t>(slot) * k_kv_heads + warp) * k_head_dim
                : nullptr;
        uint16_t* const k_out_dst =
            args.k_out != nullptr
                ? args.k_out + (static_cast<std::size_t>(token) * k_kv_heads + warp) * k_head_dim
                : nullptr;
        prep_head(args.k + src_off, k_out_dst, 1.0f, args.use_rope, s_cos, s_sin, lane,
                  args.rms_norm_eps, k_cache_dst);
    }

    for (int head = warp; head < k_q_heads; head += k_prep_warps) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(token) * k_q_heads + head) * k_head_dim;
        const std::size_t src_off = static_cast<std::size_t>(token) *
                                        static_cast<std::size_t>(q_rs) +
                                    static_cast<std::size_t>(head) * k_head_dim;
        prep_head(args.q + src_off, args.q_out + dst_off, args.qk_scale_factor, args.use_rope,
                  s_cos, s_sin, lane, args.rms_norm_eps);
    }
}

__global__ void __launch_bounds__(128) muse_glimmer_pack_kernel(MuseGlimmerPackKv args,
                                                                 int start_token) {
    const int token = start_token + static_cast<int>(blockIdx.x);
    if (token >= args.tokens) return;
    const int64_t pos0 =
        args.pos0_dev != nullptr ? static_cast<int64_t>(*args.pos0_dev) : args.pos0;
    const int64_t pos = pos0 + token;
    int64_t slot = args.ring_cache ? (pos % args.cache_capacity_tokens) : pos;
    if (args.block_table != nullptr) {
        const int64_t page = __ldg(args.block_table + (slot >> 4));
        slot = (page << 4) | (slot & 15);
    }
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t src_row = static_cast<std::size_t>(token) * k_kv_heads * k_head_dim;
    const std::size_t dst_row = static_cast<std::size_t>(slot) * k_kv_heads * k_head_dim;
    if (tid < 64) {
        const auto* const src = reinterpret_cast<const uint2*>(args.k + src_row);
        auto* const dst = reinterpret_cast<uint2*>(args.k_cache + dst_row);
        dst[tid] = src[tid];
    } else {
        const int chunk = tid - 64;
        const auto* const src = reinterpret_cast<const uint2*>(args.v + src_row);
        auto* const dst = reinterpret_cast<uint2*>(args.v_cache + dst_row);
        dst[chunk] = src[chunk];
    }
}

__device__ __forceinline__ int64_t cache_slot(const MuseGlimmerAttn& args, int64_t pos) {
    int64_t slot = args.ring_cache ? (pos % args.cache_capacity_tokens) : pos;
    if (args.block_table != nullptr) {
        const int64_t page = __ldg(args.block_table + (slot >> 4));
        slot = (page << 4) | (slot & 15);
    }
    return slot;
}

__device__ __forceinline__ void store_final(uint16_t* __restrict__ out,
                                            const uint16_t* __restrict__ gate, int gate_head_stride,
                                            int gate_row_stride, int token, int head, int lane,
                                            const float (&o)[4], float inv_l) {
    float x[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] = o[e] * inv_l;
    if (gate != nullptr) {
        float g[4];
        const uint16_t* const gp = gate + static_cast<std::size_t>(token) * gate_row_stride +
                                   static_cast<std::size_t>(head) * gate_head_stride + 4 * lane;
        detail::load_bf16x4(gp, g);
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] *= detail::sigmoid_f32(g[e]);
    }
    const std::size_t out_off =
        (static_cast<std::size_t>(token) * k_q_heads + head) * k_head_dim + 4 * lane;
    detail::store_bf16x4(out + out_off, x);
}

__device__ __forceinline__ void store_partial(float* __restrict__ partial_out,
                                              float2* __restrict__ partial_ml, int tokens,
                                              int token, int head, int split, int lane,
                                              const float (&o)[4], float m, float l) {
    const std::size_t row =
        (static_cast<std::size_t>(split) * tokens + token) * k_q_heads + head;
    float* const dst = partial_out + row * k_head_dim + 4 * lane;
    *reinterpret_cast<float4*>(dst) = make_float4(o[0], o[1], o[2], o[3]);
    if (lane == 0) partial_ml[row] = make_float2(m, l);
}

__global__ void __launch_bounds__(k_attn_threads, 2) muse_glimmer_attn_kernel(
    MuseGlimmerAttn args, float scale_log2e, float* __restrict__ partial_out,
    float2* __restrict__ partial_ml) {
    __shared__ __align__(16) uint16_t s_k[k_key_tile * k_head_dim];
    __shared__ __align__(16) uint16_t s_v[k_key_tile * k_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    const int splits = args.splits;
    const int tokens = args.tokens;
    const int64_t pos0_k =
        args.pos0_dev != nullptr ? static_cast<int64_t>(*args.pos0_dev) : args.pos0;

    const int head0 = kv_head * k_gqa + warp * k_heads_per_warp;
    const int head1 = head0 + 1;

    float q0[4];
    float q1[4];
    detail::load_bf16x4(
        args.q + (static_cast<std::size_t>(token) * k_q_heads + head0) * k_head_dim + 4 * lane, q0);
    detail::load_bf16x4(
        args.q + (static_cast<std::size_t>(token) * k_q_heads + head1) * k_head_dim + 4 * lane, q1);

    const int64_t p = pos0_k + token;
    const int64_t low =
        args.window > 0 ? max(static_cast<int64_t>(0), p - static_cast<int64_t>(args.window) + 1)
                        : 0;
    const int64_t high = p;
    const int64_t total = high - low + 1;
    const int64_t chunk = (total + splits - 1) / splits;
    const int64_t s_lo = low + static_cast<int64_t>(split) * chunk;
    const int64_t s_hi = min(high + 1, s_lo + chunk);

    if (s_lo >= s_hi) {
        if (splits > 1) {
            const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            store_partial(partial_out, partial_ml, tokens, token, head0, split, lane, zero,
                          -INFINITY, 0.0f);
            store_partial(partial_out, partial_ml, tokens, token, head1, split, lane, zero,
                          -INFINITY, 0.0f);
        }
        return;
    }

    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    for (int64_t tile_start = s_lo; tile_start < s_hi; tile_start += k_key_tile) {
        const int n_keys = static_cast<int>(min(static_cast<int64_t>(k_key_tile), s_hi - tile_start));
#pragma unroll
        for (int u = 0; u < k_loads_per_thread; ++u) {
            const int chunk_id = tid + u * k_attn_threads;
            const int j = chunk_id / k_chunks_per_row;
            const int dchunk = chunk_id - j * k_chunks_per_row;
            if (j >= n_keys) continue;
            const int64_t key_pos = tile_start + j;
            const uint16_t* k_src;
            const uint16_t* v_src;
            if (args.new_in_cache || key_pos < pos0_k) {
                const int64_t slot = cache_slot(args, key_pos);
                const std::size_t off =
                    (static_cast<std::size_t>(slot) * k_kv_heads + kv_head) * k_head_dim +
                    dchunk * 8;
                k_src = args.k_cache + off;
                v_src = args.v_cache + off;
            } else {
                const int idx = static_cast<int>(key_pos - pos0_k);
                const std::size_t off =
                    (static_cast<std::size_t>(idx) * k_kv_heads + kv_head) * k_head_dim +
                    dchunk * 8;
                k_src = args.k_new + off;
                v_src = args.v_new + off;
            }
            *reinterpret_cast<uint4*>(s_k + j * k_head_dim + dchunk * 8) =
                __ldg(reinterpret_cast<const uint4*>(k_src));
            *reinterpret_cast<uint4*>(s_v + j * k_head_dim + dchunk * 8) =
                __ldg(reinterpret_cast<const uint4*>(v_src));
        }
        __syncthreads();

        for (int j = 0; j < n_keys; ++j) {
            float kx[4];
            float vx[4];
            detail::load_bf16x4(s_k + j * k_head_dim + 4 * lane, kx);
            detail::load_bf16x4(s_v + j * k_head_dim + 4 * lane, vx);
            float d0 = q0[0] * kx[0] + q0[1] * kx[1] + q0[2] * kx[2] + q0[3] * kx[3];
            float d1 = q1[0] * kx[0] + q1[1] * kx[1] + q1[2] * kx[2] + q1[3] * kx[3];
            d0 = detail::warp_reduce_sum(d0);
            d1 = detail::warp_reduce_sum(d1);
            const float s0 = d0 * scale_log2e;
            const float nm0 = fmaxf(m0, s0);
            const float a0 = detail::ex2_approx_ftz(m0 - nm0);
            const float pv0 = detail::ex2_approx_ftz(s0 - nm0);
            m0 = nm0;
            l0 = l0 * a0 + pv0;
#pragma unroll
            for (int e = 0; e < 4; ++e) o0[e] = fmaf(o0[e], a0, pv0 * vx[e]);

            const float s1 = d1 * scale_log2e;
            const float nm1 = fmaxf(m1, s1);
            const float a1 = detail::ex2_approx_ftz(m1 - nm1);
            const float pv1 = detail::ex2_approx_ftz(s1 - nm1);
            m1 = nm1;
            l1 = l1 * a1 + pv1;
#pragma unroll
            for (int e = 0; e < 4; ++e) o1[e] = fmaf(o1[e], a1, pv1 * vx[e]);
        }
        __syncthreads();
    }

    if (splits == 1) {
        const int gate_head_stride = args.gate_head_stride > 0 ? args.gate_head_stride : k_head_dim;
        const int gate_row_stride =
            args.gate_row_stride > 0 ? args.gate_row_stride : k_q_heads * gate_head_stride;
        const float inv_l0 = l0 > 0.0f ? __fdividef(1.0f, l0) : 0.0f;
        const float inv_l1 = l1 > 0.0f ? __fdividef(1.0f, l1) : 0.0f;
        store_final(args.out, args.gate, gate_head_stride, gate_row_stride, token, head0, lane, o0,
                    inv_l0);
        store_final(args.out, args.gate, gate_head_stride, gate_row_stride, token, head1, lane, o1,
                    inv_l1);
    } else {
        store_partial(partial_out, partial_ml, tokens, token, head0, split, lane, o0, m0, l0);
        store_partial(partial_out, partial_ml, tokens, token, head1, split, lane, o1, m1, l1);
    }
}

__global__ void __launch_bounds__(k_attn_threads, 2) muse_glimmer_combine_kernel(
    MuseGlimmerAttn args, const float* __restrict__ partial_out,
    const float2* __restrict__ partial_ml) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int splits = args.splits;
    const int tokens = args.tokens;
    const int head0 = kv_head * k_gqa + warp * k_heads_per_warp;
    const int head1 = head0 + 1;

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        const std::size_t row0 =
            (static_cast<std::size_t>(split) * tokens + token) * k_q_heads + head0;
        const std::size_t row1 =
            (static_cast<std::size_t>(split) * tokens + token) * k_q_heads + head1;
        const float2 ml0 = partial_ml[row0];
        const float2 ml1 = partial_ml[row1];
        if (ml0.y > 0.0f) m0 = fmaxf(m0, ml0.x);
        if (ml1.y > 0.0f) m1 = fmaxf(m1, ml1.x);
    }

    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float l0 = 0.0f;
    float l1 = 0.0f;
    for (int split = 0; split < splits; ++split) {
        const std::size_t row0 =
            (static_cast<std::size_t>(split) * tokens + token) * k_q_heads + head0;
        const std::size_t row1 =
            (static_cast<std::size_t>(split) * tokens + token) * k_q_heads + head1;
        const float2 ml0 = partial_ml[row0];
        if (ml0.y > 0.0f) {
            const float w = detail::ex2_approx_ftz(ml0.x - m0);
            l0 += ml0.y * w;
            const float4 po =
                *reinterpret_cast<const float4*>(partial_out + row0 * k_head_dim + 4 * lane);
            o0[0] = fmaf(w, po.x, o0[0]);
            o0[1] = fmaf(w, po.y, o0[1]);
            o0[2] = fmaf(w, po.z, o0[2]);
            o0[3] = fmaf(w, po.w, o0[3]);
        }
        const float2 ml1 = partial_ml[row1];
        if (ml1.y > 0.0f) {
            const float w = detail::ex2_approx_ftz(ml1.x - m1);
            l1 += ml1.y * w;
            const float4 po =
                *reinterpret_cast<const float4*>(partial_out + row1 * k_head_dim + 4 * lane);
            o1[0] = fmaf(w, po.x, o1[0]);
            o1[1] = fmaf(w, po.y, o1[1]);
            o1[2] = fmaf(w, po.z, o1[2]);
            o1[3] = fmaf(w, po.w, o1[3]);
        }
    }

    const int gate_head_stride = args.gate_head_stride > 0 ? args.gate_head_stride : k_head_dim;
    const int gate_row_stride =
        args.gate_row_stride > 0 ? args.gate_row_stride : k_q_heads * gate_head_stride;
    const float inv_l0 = l0 > 0.0f ? __fdividef(1.0f, l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? __fdividef(1.0f, l1) : 0.0f;
    store_final(args.out, args.gate, gate_head_stride, gate_row_stride, token, head0, lane, o0,
                inv_l0);
    store_final(args.out, args.gate, gate_head_stride, gate_row_stride, token, head1, lane, o1,
                inv_l1);
}

void validate_gate_strides(const MuseGlimmerAttn& args) {
    const int head_stride = args.gate_head_stride > 0 ? args.gate_head_stride : k_head_dim;
    SEPPIA_CHECK(args.gate_head_stride == 0 || args.gate_head_stride >= k_head_dim,
                 "muse_glimmer_attn: gate_head_stride too small");
    SEPPIA_CHECK(args.gate_row_stride == 0 || args.gate_row_stride >= k_q_heads * head_stride,
                 "muse_glimmer_attn: gate_row_stride too small");
}

}

void muse_glimmer_prep(const MuseGlimmerPrep& args, Stream stream) {
    SEPPIA_CHECK(args.tokens > 0, "muse_glimmer_prep: tokens must be > 0");
    SEPPIA_CHECK(args.pos0 >= 0, "muse_glimmer_prep: pos0 must be >= 0");
    SEPPIA_CHECK(args.q != nullptr && args.k != nullptr && args.v != nullptr,
                 "muse_glimmer_prep: null input");
    SEPPIA_CHECK(args.q_out != nullptr, "muse_glimmer_prep: null q output");
    SEPPIA_CHECK(args.k_out != nullptr || args.k_cache != nullptr,
                 "muse_glimmer_prep: missing k output");
    SEPPIA_CHECK(args.v_out != nullptr || args.v_cache != nullptr,
                 "muse_glimmer_prep: missing v output");
    if (args.k_cache != nullptr || args.v_cache != nullptr) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                         args.cache_capacity_tokens > 0,
                     "muse_glimmer_prep: invalid cache arguments");
    }
    if (args.block_table != nullptr && args.ring_cache) {
        SEPPIA_CHECK((args.cache_capacity_tokens % k_muse_glimmer_page_tokens) == 0,
                     "muse_glimmer_prep: paged ring capacity must be a multiple of page tokens");
    }
    SEPPIA_CHECK(!args.use_rope || args.rope_theta > 0.0f,
                 "muse_glimmer_prep: rope_theta must be > 0");
    SEPPIA_CHECK(args.rms_norm_eps > 0.0f, "muse_glimmer_prep: rms_norm_eps must be > 0");
    muse_glimmer_prep_kernel<<<args.tokens, k_prep_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        args);
    CUDA_CHECK(cudaGetLastError());
}

void muse_glimmer_pack_kv(const MuseGlimmerPackKv& args, Stream stream) {
    SEPPIA_CHECK(args.tokens > 0, "muse_glimmer_pack_kv: tokens must be > 0");
    SEPPIA_CHECK(args.pos0 >= 0, "muse_glimmer_pack_kv: pos0 must be >= 0");
    SEPPIA_CHECK(args.k != nullptr && args.v != nullptr, "muse_glimmer_pack_kv: null source");
    SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                 "muse_glimmer_pack_kv: null cache");
    SEPPIA_CHECK(args.cache_capacity_tokens > 0,
                 "muse_glimmer_pack_kv: cache_capacity_tokens must be > 0");
    if (args.block_table != nullptr && args.ring_cache) {
        SEPPIA_CHECK((args.cache_capacity_tokens % k_muse_glimmer_page_tokens) == 0,
                     "muse_glimmer_pack_kv: paged ring capacity must be a multiple of page tokens");
    }
    if (!args.ring_cache) {
        SEPPIA_CHECK(args.pos0 + args.tokens <= static_cast<int64_t>(args.cache_capacity_tokens),
                     "muse_glimmer_pack_kv: position exceeds cache capacity");
    }
    if (args.block_table != nullptr) {
        SEPPIA_CHECK(args.max_pages > 0, "muse_glimmer_pack_kv: max_pages must be > 0");
        const int64_t max_slot =
            args.ring_cache ? static_cast<int64_t>(args.cache_capacity_tokens)
                            : args.pos0 + args.tokens;
        SEPPIA_CHECK((max_slot + k_muse_glimmer_page_tokens - 1) /
                             k_muse_glimmer_page_tokens <=
                         args.max_pages,
                     "muse_glimmer_pack_kv: block_table capacity too small");
    }
    int start_token = 0;
    if (args.ring_cache && args.tokens > args.cache_capacity_tokens) {
        start_token = args.tokens - args.cache_capacity_tokens;
    }
    const int launch_tokens = args.tokens - start_token;
    muse_glimmer_pack_kernel<<<launch_tokens, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        args, start_token);
    CUDA_CHECK(cudaGetLastError());
}

void muse_glimmer_attn(const MuseGlimmerAttn& args, Stream stream) {
    SEPPIA_CHECK(args.tokens > 0, "muse_glimmer_attn: tokens must be > 0");
    SEPPIA_CHECK(args.pos0 >= 0, "muse_glimmer_attn: pos0 must be >= 0");
    SEPPIA_CHECK(args.window >= 0, "muse_glimmer_attn: window must be >= 0");
    SEPPIA_CHECK(args.q != nullptr && args.k_new != nullptr && args.v_new != nullptr &&
                     args.out != nullptr,
                 "muse_glimmer_attn: null activation");
    SEPPIA_CHECK((args.pos0 == 0 && !args.new_in_cache) ||
                     (args.k_cache != nullptr && args.v_cache != nullptr),
                 "muse_glimmer_attn: null cache");
    SEPPIA_CHECK(args.splits >= 1, "muse_glimmer_attn: splits must be >= 1");
    if (args.ring_cache) {
        SEPPIA_CHECK(args.cache_capacity_tokens > 0,
                     "muse_glimmer_attn: ring capacity must be > 0");
        SEPPIA_CHECK(args.window <= 0 || args.cache_capacity_tokens >= args.window,
                     "muse_glimmer_attn: ring capacity must be >= window");
        if (args.block_table != nullptr) {
            SEPPIA_CHECK((args.cache_capacity_tokens % k_muse_glimmer_page_tokens) == 0,
                         "muse_glimmer_attn: paged ring capacity must be a multiple of page tokens");
        }
    } else {
        SEPPIA_CHECK(args.cache_capacity_tokens >= args.pos0,
                     "muse_glimmer_attn: cache capacity smaller than pos0");
    }
    if (args.block_table != nullptr) {
        SEPPIA_CHECK(args.max_pages > 0, "muse_glimmer_attn: max_pages must be > 0");
        const int64_t pages_needed =
            args.ring_cache
                ? static_cast<int64_t>(args.cache_capacity_tokens / k_muse_glimmer_page_tokens)
                : (args.pos0 + k_muse_glimmer_page_tokens - 1) / k_muse_glimmer_page_tokens;
        SEPPIA_CHECK(pages_needed <= args.max_pages,
                     "muse_glimmer_attn: block_table capacity too small");
    }
    if (args.gate != nullptr) validate_gate_strides(args);
    const float scale = args.scale > 0.0f ? args.scale : k_inv_sqrt_head_dim;
    const float scale_log2e = scale * k_log2e;
    const auto s = static_cast<cudaStream_t>(stream);
    if (args.splits == 1) {
        const dim3 grid(k_kv_heads, static_cast<unsigned>(args.tokens), 1);
        muse_glimmer_attn_kernel<<<grid, k_attn_threads, 0, s>>>(args, scale_log2e, nullptr,
                                                                 nullptr);
    } else {
        const std::size_t needed = muse_glimmer_attn_scratch_bytes(args.tokens, args.splits);
        SEPPIA_CHECK(args.scratch != nullptr && args.scratch_bytes >= needed,
                     "muse_glimmer_attn: scratch buffer too small for splits");
        const std::size_t partial_elems =
            static_cast<std::size_t>(args.splits) * args.tokens * k_q_heads * k_head_dim;
        auto* const partial_out = static_cast<float*>(args.scratch);
        auto* const partial_ml = reinterpret_cast<float2*>(partial_out + partial_elems);
        const dim3 grid(k_kv_heads, static_cast<unsigned>(args.tokens),
                        static_cast<unsigned>(args.splits));
        muse_glimmer_attn_kernel<<<grid, k_attn_threads, 0, s>>>(args, scale_log2e, partial_out,
                                                                 partial_ml);
        const dim3 combine_grid(k_kv_heads, static_cast<unsigned>(args.tokens), 1);
        muse_glimmer_combine_kernel<<<combine_grid, k_attn_threads, 0, s>>>(args, partial_out,
                                                                            partial_ml);
    }
    CUDA_CHECK(cudaGetLastError());
}

}
