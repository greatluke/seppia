#include "kernels/attn/muse_glimmer_attn.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace seppia::kernels::attn;

namespace {

constexpr int k_q_heads = k_muse_glimmer_q_heads;
constexpr int k_kv_heads = k_muse_glimmer_kv_heads;
constexpr int k_head_dim = k_muse_glimmer_head_dim;

void cuda_ok(cudaError_t error, const char* expr, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d (%s): %s\n", line, expr,
                     cudaGetErrorString(error));
        std::exit(1);
    }
}

#define TEST_CUDA(expr) cuda_ok((expr), #expr, __LINE__)

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

template <class T>
T* dev_alloc(std::size_t count) {
    T* ptr = nullptr;
    TEST_CUDA(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

void upload(void* dst, const void* src, std::size_t bytes) {
    TEST_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void download(void* dst, const void* src, std::size_t bytes) {
    TEST_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

std::vector<uint16_t> random_bf16(std::size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = f32_to_bf16(dist(rng));
    return out;
}

void ref_prep_head(const uint16_t* src, uint16_t* dst, int head_dim, float factor, bool use_rope,
                   int64_t pos, double theta, float eps) {
    std::vector<float> x(head_dim);
    float ss = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        x[i] = bf16_to_f32(src[i]);
        ss += x[i] * x[i];
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ss / head_dim) +
                                                         static_cast<double>(eps))) *
                      factor;
    for (int i = 0; i < head_dim; ++i) x[i] *= inv;
    if (use_rope) {
        const double log_base = std::log(theta);
        const int half = head_dim / 2;
        std::vector<float> out(head_dim);
        for (int j = 0; j < half; ++j) {
            const double inv_freq = std::exp(-(static_cast<double>(2 * j) * log_base) / head_dim);
            const double angle = static_cast<double>(pos) * inv_freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            const float a = x[j];
            const float b = x[j + half];
            out[j] = a * c - b * s;
            out[j + half] = b * c + a * s;
        }
        x = out;
    }
    for (int i = 0; i < head_dim; ++i) dst[i] = f32_to_bf16(x[i]);
}

void ref_prep(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
              const std::vector<uint16_t>& v, int tokens, int64_t pos0, bool use_rope, float theta,
              float qk_scale, float eps, std::vector<uint16_t>& q_out, std::vector<uint16_t>& k_out,
              std::vector<uint16_t>& v_out) {
    q_out.resize(q.size());
    k_out.resize(k.size());
    v_out = v;
    for (int t = 0; t < tokens; ++t) {
        const int64_t pos = pos0 + t;
        for (int h = 0; h < k_q_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * k_q_heads + h) * k_head_dim;
            ref_prep_head(q.data() + off, q_out.data() + off, k_head_dim, qk_scale, use_rope, pos,
                          static_cast<double>(theta), eps);
        }
        for (int h = 0; h < k_kv_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * k_kv_heads + h) * k_head_dim;
            ref_prep_head(k.data() + off, k_out.data() + off, k_head_dim, 1.0f, use_rope, pos,
                          static_cast<double>(theta), eps);
        }
    }
}

void ref_attention(const std::vector<uint16_t>& q_full, const std::vector<uint16_t>& k_full,
                   const std::vector<uint16_t>& v_full, int q_start, int tokens, int window,
                   const std::vector<uint16_t>* gate, std::vector<uint16_t>& out) {
    out.assign(static_cast<std::size_t>(tokens) * k_q_heads * k_head_dim, 0);
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_head_dim));
    for (int t = 0; t < tokens; ++t) {
        const int64_t p = static_cast<int64_t>(q_start) + t;
        const int64_t low =
            window > 0 ? std::max<int64_t>(0, p - static_cast<int64_t>(window) + 1) : 0;
        const int64_t high = p;
        const int n_keys = static_cast<int>(high - low + 1);
        for (int h = 0; h < k_q_heads; ++h) {
            const int kv_h = h / (k_q_heads / k_kv_heads);
            const std::size_t q_off =
                (static_cast<std::size_t>(q_start + t) * k_q_heads + h) * k_head_dim;
            std::vector<float> scores(n_keys);
            float max_score = -INFINITY;
            for (int j = 0; j < n_keys; ++j) {
                const int64_t kpos = low + j;
                const std::size_t k_off =
                    (static_cast<std::size_t>(kpos) * k_kv_heads + kv_h) * k_head_dim;
                float dot = 0.0f;
                for (int d = 0; d < k_head_dim; ++d) {
                    dot += bf16_to_f32(q_full[q_off + d]) * bf16_to_f32(k_full[k_off + d]);
                }
                scores[j] = dot * scale;
                max_score = std::max(max_score, scores[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < n_keys; ++j) {
                scores[j] = std::exp(scores[j] - max_score);
                sum += scores[j];
            }
            for (int d = 0; d < k_head_dim; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < n_keys; ++j) {
                    const int64_t kpos = low + j;
                    const std::size_t v_off =
                        (static_cast<std::size_t>(kpos) * k_kv_heads + kv_h) * k_head_dim;
                    acc += (scores[j] / sum) * bf16_to_f32(v_full[v_off + d]);
                }
                if (gate != nullptr) {
                    const std::size_t g_off =
                        (static_cast<std::size_t>(t) * k_q_heads + h) * k_head_dim + d;
                    const float g = bf16_to_f32((*gate)[g_off]);
                    acc *= 1.0f / (1.0f + std::exp(-g));
                }
                const std::size_t out_off =
                    (static_cast<std::size_t>(t) * k_q_heads + h) * k_head_dim + d;
                out[out_off] = f32_to_bf16(acc);
            }
        }
    }
}

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int bad = 0;
    int worst_index = -1;
};

ErrorStats compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                        double atol, double rtol) {
    ErrorStats stats;
    const std::size_t n = std::min(got.size(), ref.size());
    for (std::size_t i = 0; i < n; ++i) {
        const double g = bf16_to_f32(got[i]);
        const double r = bf16_to_f32(ref[i]);
        const double diff = std::fabs(g - r);
        const double rel = diff / std::max(1e-6, std::fabs(r));
        if (diff > stats.max_abs) {
            stats.max_abs = diff;
            stats.worst_index = static_cast<int>(i);
        }
        stats.max_rel = std::max(stats.max_rel, rel);
        if (!(diff <= atol + rtol * std::fabs(r))) ++stats.bad;
    }
    return stats;
}

int g_failures = 0;

void check_bf16(const char* label, const std::vector<uint16_t>& got,
                const std::vector<uint16_t>& ref, double atol, double rtol) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch got=%zu ref=%zu\n", label, got.size(), ref.size());
        ++g_failures;
        return;
    }
    const ErrorStats stats = compare_bf16(got, ref, atol, rtol);
    if (stats.bad == 0) {
        std::printf("PASS %s: max_abs=%.6g max_rel=%.6g\n", label, stats.max_abs, stats.max_rel);
    } else {
        std::printf("FAIL %s: bad=%d/%zu max_abs=%.6g max_rel=%.6g worst_index=%d got=%.6g ref=%.6g\n",
                    label, stats.bad, got.size(), stats.max_abs, stats.max_rel, stats.worst_index,
                    bf16_to_f32(got[stats.worst_index]), bf16_to_f32(ref[stats.worst_index]));
        ++g_failures;
    }
}

void run_prep_on_device(const std::vector<uint16_t>& q_in, const std::vector<uint16_t>& k_in,
                        const std::vector<uint16_t>& v_in, int tokens, int64_t pos0, bool use_rope,
                        uint16_t** q_dev_out, uint16_t** k_dev_out, uint16_t** v_dev_out) {
    uint16_t* q_in_dev = dev_alloc<uint16_t>(q_in.size());
    uint16_t* k_in_dev = dev_alloc<uint16_t>(k_in.size());
    uint16_t* v_in_dev = dev_alloc<uint16_t>(v_in.size());
    upload(q_in_dev, q_in.data(), q_in.size() * sizeof(uint16_t));
    upload(k_in_dev, k_in.data(), k_in.size() * sizeof(uint16_t));
    upload(v_in_dev, v_in.data(), v_in.size() * sizeof(uint16_t));
    uint16_t* q_out_dev = dev_alloc<uint16_t>(q_in.size());
    uint16_t* k_out_dev = dev_alloc<uint16_t>(k_in.size());
    uint16_t* v_out_dev = dev_alloc<uint16_t>(v_in.size());
    MuseGlimmerPrep prep{};
    prep.q = q_in_dev;
    prep.k = k_in_dev;
    prep.v = v_in_dev;
    prep.q_out = q_out_dev;
    prep.k_out = k_out_dev;
    prep.v_out = v_out_dev;
    prep.tokens = tokens;
    prep.pos0 = pos0;
    prep.use_rope = use_rope;
    muse_glimmer_prep(prep, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());
    TEST_CUDA(cudaFree(q_in_dev));
    TEST_CUDA(cudaFree(k_in_dev));
    TEST_CUDA(cudaFree(v_in_dev));
    *q_dev_out = q_out_dev;
    *k_dev_out = k_out_dev;
    *v_dev_out = v_out_dev;
}

void test_prep() {
    const int tokens = 13;
    const std::vector<uint16_t> q = random_bf16(static_cast<std::size_t>(tokens) * k_q_heads * k_head_dim, 11);
    const std::vector<uint16_t> k = random_bf16(static_cast<std::size_t>(tokens) * k_kv_heads * k_head_dim, 12);
    const std::vector<uint16_t> v = random_bf16(static_cast<std::size_t>(tokens) * k_kv_heads * k_head_dim, 13);
    std::vector<uint16_t> q_ref, k_ref, v_ref;
    ref_prep(q, k, v, tokens, 7, true, k_muse_glimmer_rope_theta, k_muse_glimmer_qk_scale_factor,
             k_muse_glimmer_rms_norm_eps, q_ref, k_ref, v_ref);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q, k, v, tokens, 7, true, &q_dev, &k_dev, &v_dev);
    std::vector<uint16_t> q_got(q.size()), k_got(k.size()), v_got(v.size());
    download(q_got.data(), q_dev, q_got.size() * sizeof(uint16_t));
    download(k_got.data(), k_dev, k_got.size() * sizeof(uint16_t));
    download(v_got.data(), v_dev, v_got.size() * sizeof(uint16_t));
    check_bf16("prep.q_rope", q_got, q_ref, 0.05, 0.02);
    check_bf16("prep.k_rope", k_got, k_ref, 0.05, 0.02);
    check_bf16("prep.v_copy", v_got, v_ref, 0.0, 0.0);
    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));

    ref_prep(q, k, v, tokens, 0, false, k_muse_glimmer_rope_theta, k_muse_glimmer_qk_scale_factor,
             k_muse_glimmer_rms_norm_eps, q_ref, k_ref, v_ref);
    run_prep_on_device(q, k, v, tokens, 0, false, &q_dev, &k_dev, &v_dev);
    download(q_got.data(), q_dev, q_got.size() * sizeof(uint16_t));
    download(k_got.data(), k_dev, k_got.size() * sizeof(uint16_t));
    check_bf16("prep.q_nope", q_got, q_ref, 0.05, 0.02);
    check_bf16("prep.k_nope", k_got, k_ref, 0.05, 0.02);
    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));

    const int64_t large_pos = 1048000;
    const int large_tokens = 2;
    const std::vector<uint16_t> lq = random_bf16(static_cast<std::size_t>(large_tokens) * k_q_heads * k_head_dim, 15);
    const std::vector<uint16_t> lk = random_bf16(static_cast<std::size_t>(large_tokens) * k_kv_heads * k_head_dim, 16);
    const std::vector<uint16_t> lv = random_bf16(static_cast<std::size_t>(large_tokens) * k_kv_heads * k_head_dim, 17);
    ref_prep(lq, lk, lv, large_tokens, large_pos, true, k_muse_glimmer_rope_theta,
             k_muse_glimmer_qk_scale_factor, k_muse_glimmer_rms_norm_eps, q_ref, k_ref, v_ref);
    run_prep_on_device(lq, lk, lv, large_tokens, large_pos, true, &q_dev, &k_dev, &v_dev);
    q_got.resize(lq.size());
    k_got.resize(lk.size());
    download(q_got.data(), q_dev, q_got.size() * sizeof(uint16_t));
    download(k_got.data(), k_dev, k_got.size() * sizeof(uint16_t));
    check_bf16("prep.q_rope_1m_pos", q_got, q_ref, 0.05, 0.02);
    check_bf16("prep.k_rope_1m_pos", k_got, k_ref, 0.05, 0.02);
    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));

    uint16_t* q_inplace = dev_alloc<uint16_t>(lq.size());
    uint16_t* k_inplace = dev_alloc<uint16_t>(lk.size());
    uint16_t* v_inplace = dev_alloc<uint16_t>(lv.size());
    upload(q_inplace, lq.data(), lq.size() * sizeof(uint16_t));
    upload(k_inplace, lk.data(), lk.size() * sizeof(uint16_t));
    upload(v_inplace, lv.data(), lv.size() * sizeof(uint16_t));
    MuseGlimmerPrep prep{};
    prep.q = q_inplace;
    prep.k = k_inplace;
    prep.v = v_inplace;
    prep.q_out = q_inplace;
    prep.k_out = k_inplace;
    prep.v_out = v_inplace;
    prep.tokens = large_tokens;
    prep.pos0 = large_pos;
    prep.use_rope = true;
    muse_glimmer_prep(prep, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());
    download(q_got.data(), q_inplace, q_got.size() * sizeof(uint16_t));
    download(k_got.data(), k_inplace, k_got.size() * sizeof(uint16_t));
    check_bf16("prep.q_rope_inplace", q_got, q_ref, 0.05, 0.02);
    check_bf16("prep.k_rope_inplace", k_got, k_ref, 0.05, 0.02);
    TEST_CUDA(cudaFree(q_inplace));
    TEST_CUDA(cudaFree(k_inplace));
    TEST_CUDA(cudaFree(v_inplace));
}

void test_global_nope_with_gate() {
    const int tokens = 17;
    const std::vector<uint16_t> q_raw = random_bf16(static_cast<std::size_t>(tokens) * k_q_heads * k_head_dim, 21);
    const std::vector<uint16_t> k_raw = random_bf16(static_cast<std::size_t>(tokens) * k_kv_heads * k_head_dim, 22);
    const std::vector<uint16_t> v_raw = random_bf16(static_cast<std::size_t>(tokens) * k_kv_heads * k_head_dim, 23);
    const std::vector<uint16_t> gate = random_bf16(static_cast<std::size_t>(tokens) * k_q_heads * k_head_dim, 24);
    const std::vector<uint16_t> gate_none;

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q_raw, k_raw, v_raw, tokens, 0, false, &q_dev, &k_dev, &v_dev);
    uint16_t* gate_dev = dev_alloc<uint16_t>(gate.size());
    upload(gate_dev, gate.data(), gate.size() * sizeof(uint16_t));
    uint16_t* out_dev = dev_alloc<uint16_t>(gate.size());

    std::vector<uint16_t> q_host(q_raw.size()), k_host(k_raw.size()), v_host(v_raw.size());
    download(q_host.data(), q_dev, q_host.size() * sizeof(uint16_t));
    download(k_host.data(), k_dev, k_host.size() * sizeof(uint16_t));
    download(v_host.data(), v_dev, v_host.size() * sizeof(uint16_t));

    MuseGlimmerAttn args{};
    args.q = q_dev;
    args.k_new = k_dev;
    args.v_new = v_dev;
    args.out = out_dev;
    args.tokens = tokens;
    args.pos0 = 0;
    args.window = 0;
    args.gate = gate_dev;
    args.splits = 1;
    muse_glimmer_attn(args, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> got(gate.size()), ref;
    download(got.data(), out_dev, got.size() * sizeof(uint16_t));
    ref_attention(q_host, k_host, v_host, 0, tokens, 0, &gate, ref);
    check_bf16("global_nope.gate", got, ref, 0.02, 0.02);

    args.gate = nullptr;
    muse_glimmer_attn(args, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());
    download(got.data(), out_dev, got.size() * sizeof(uint16_t));
    ref_attention(q_host, k_host, v_host, 0, tokens, 0, nullptr, ref);
    check_bf16("global_nope.no_gate", got, ref, 0.02, 0.02);

    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));
    TEST_CUDA(cudaFree(gate_dev));
    TEST_CUDA(cudaFree(out_dev));
}

void test_local_rope_window() {
    const int tokens = 23;
    const int window = 8;
    const std::vector<uint16_t> q_raw = random_bf16(static_cast<std::size_t>(tokens) * k_q_heads * k_head_dim, 31);
    const std::vector<uint16_t> k_raw = random_bf16(static_cast<std::size_t>(tokens) * k_kv_heads * k_head_dim, 32);
    const std::vector<uint16_t> v_raw = random_bf16(static_cast<std::size_t>(tokens) * k_kv_heads * k_head_dim, 33);
    const std::vector<uint16_t> gate = random_bf16(static_cast<std::size_t>(tokens) * k_q_heads * k_head_dim, 34);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q_raw, k_raw, v_raw, tokens, 0, true, &q_dev, &k_dev, &v_dev);
    uint16_t* gate_dev = dev_alloc<uint16_t>(gate.size());
    upload(gate_dev, gate.data(), gate.size() * sizeof(uint16_t));
    uint16_t* out_dev = dev_alloc<uint16_t>(gate.size());

    std::vector<uint16_t> q_host(q_raw.size()), k_host(k_raw.size()), v_host(v_raw.size());
    download(q_host.data(), q_dev, q_host.size() * sizeof(uint16_t));
    download(k_host.data(), k_dev, k_host.size() * sizeof(uint16_t));
    download(v_host.data(), v_dev, v_host.size() * sizeof(uint16_t));

    MuseGlimmerAttn args{};
    args.q = q_dev;
    args.k_new = k_dev;
    args.v_new = v_dev;
    args.out = out_dev;
    args.tokens = tokens;
    args.pos0 = 0;
    args.window = window;
    args.gate = gate_dev;
    args.splits = 1;
    muse_glimmer_attn(args, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> got(gate.size()), ref;
    download(got.data(), out_dev, got.size() * sizeof(uint16_t));
    ref_attention(q_host, k_host, v_host, 0, tokens, window, &gate, ref);
    check_bf16("local_rope_window8", got, ref, 0.02, 0.02);

    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));
    TEST_CUDA(cudaFree(gate_dev));
    TEST_CUDA(cudaFree(out_dev));
}

void test_prefill_chunk_and_splits() {
    const int total = 64;
    const int prefix = 60;
    const int tail = total - prefix;
    const int capacity = 64;
    const std::vector<uint16_t> q_raw = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 41);
    const std::vector<uint16_t> k_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 42);
    const std::vector<uint16_t> v_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 43);
    const std::vector<uint16_t> gate_all = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 44);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q_raw, k_raw, v_raw, total, 0, false, &q_dev, &k_dev, &v_dev);
    uint16_t* gate_dev = dev_alloc<uint16_t>(gate_all.size());
    upload(gate_dev, gate_all.data(), gate_all.size() * sizeof(uint16_t));
    uint16_t* cache_k_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* cache_v_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* out_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(tail) * k_q_heads * k_head_dim);

    std::vector<uint16_t> q_host(q_raw.size()), k_host(k_raw.size()), v_host(v_raw.size());
    download(q_host.data(), q_dev, q_host.size() * sizeof(uint16_t));
    download(k_host.data(), k_dev, k_host.size() * sizeof(uint16_t));
    download(v_host.data(), v_dev, v_host.size() * sizeof(uint16_t));

    MuseGlimmerPackKv pack{};
    pack.k = k_dev;
    pack.v = v_dev;
    pack.k_cache = cache_k_dev;
    pack.v_cache = cache_v_dev;
    pack.tokens = prefix;
    pack.pos0 = 0;
    pack.cache_capacity_tokens = capacity;
    pack.ring_cache = false;
    muse_glimmer_pack_kv(pack, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> cache_k_host(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    std::vector<uint16_t> cache_v_host(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    download(cache_k_host.data(), cache_k_dev, cache_k_host.size() * sizeof(uint16_t));
    download(cache_v_host.data(), cache_v_dev, cache_v_host.size() * sizeof(uint16_t));
    std::vector<uint16_t> expect_k(k_host.begin(), k_host.begin() + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim);
    std::vector<uint16_t> expect_v(v_host.begin(), v_host.begin() + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim);
    std::vector<uint16_t> got_k(expect_k.size()), got_v(expect_v.size());
    std::copy(cache_k_host.begin(), cache_k_host.begin() + expect_k.size(), got_k.begin());
    std::copy(cache_v_host.begin(), cache_v_host.begin() + expect_v.size(), got_v.begin());
    check_bf16("pack_kv.global_k", got_k, expect_k, 0.0, 0.0);
    check_bf16("pack_kv.global_v", got_v, expect_v, 0.0, 0.0);

    const std::vector<uint16_t> gate_tail(gate_all.begin() + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim, gate_all.end());
    std::vector<uint16_t> ref;
    ref_attention(q_host, k_host, v_host, prefix, tail, 0, &gate_tail, ref);

    for (int splits : {1, 8}) {
        MuseGlimmerAttn args{};
        args.q = q_dev + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim;
        args.k_new = k_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
        args.v_new = v_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
        args.k_cache = cache_k_dev;
        args.v_cache = cache_v_dev;
        args.out = out_dev;
        args.tokens = tail;
        args.pos0 = prefix;
        args.window = 0;
        args.cache_capacity_tokens = capacity;
        args.ring_cache = false;
        args.gate = gate_dev + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim;
        args.splits = splits;
        void* scratch_dev = nullptr;
        const std::size_t scratch_bytes = muse_glimmer_attn_scratch_bytes(tail, splits);
        if (scratch_bytes > 0) {
            scratch_dev = dev_alloc<unsigned char>(scratch_bytes);
            args.scratch = scratch_dev;
            args.scratch_bytes = scratch_bytes;
        }
        muse_glimmer_attn(args, nullptr);
        TEST_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> got(ref.size());
        download(got.data(), out_dev, got.size() * sizeof(uint16_t));
        const std::string label = splits == 1 ? "prefill_cache_splits1" : "prefill_cache_splits8";
        check_bf16(label.c_str(), got, ref, 0.02, 0.02);
        if (scratch_dev != nullptr) TEST_CUDA(cudaFree(scratch_dev));
    }

    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));
    TEST_CUDA(cudaFree(gate_dev));
    TEST_CUDA(cudaFree(cache_k_dev));
    TEST_CUDA(cudaFree(cache_v_dev));
    TEST_CUDA(cudaFree(out_dev));
}

void test_decode_ring_rope() {
    const int total = 20;
    const int window = 8;
    const int capacity = 8;
    const std::vector<uint16_t> q_raw = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 51);
    const std::vector<uint16_t> k_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 52);
    const std::vector<uint16_t> v_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 53);
    const std::vector<uint16_t> gate_all = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 54);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q_raw, k_raw, v_raw, total, 0, true, &q_dev, &k_dev, &v_dev);
    uint16_t* gate_dev = dev_alloc<uint16_t>(gate_all.size());
    upload(gate_dev, gate_all.data(), gate_all.size() * sizeof(uint16_t));
    uint16_t* cache_k_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* cache_v_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* out_dev = dev_alloc<uint16_t>(gate_all.size());

    std::vector<uint16_t> q_host(q_raw.size()), k_host(k_raw.size()), v_host(v_raw.size());
    download(q_host.data(), q_dev, q_host.size() * sizeof(uint16_t));
    download(k_host.data(), k_dev, k_host.size() * sizeof(uint16_t));
    download(v_host.data(), v_dev, v_host.size() * sizeof(uint16_t));

    constexpr int k_max_splits = 4;
    const std::size_t scratch_bytes = muse_glimmer_attn_scratch_bytes(1, k_max_splits);
    void* scratch_dev = dev_alloc<unsigned char>(scratch_bytes);

    for (int t = 0; t < total; ++t) {
        const bool use_splits = (t >= 4);
        MuseGlimmerAttn args{};
        args.q = q_dev + static_cast<std::size_t>(t) * k_q_heads * k_head_dim;
        args.k_new = k_dev + static_cast<std::size_t>(t) * k_kv_heads * k_head_dim;
        args.v_new = v_dev + static_cast<std::size_t>(t) * k_kv_heads * k_head_dim;
        args.k_cache = cache_k_dev;
        args.v_cache = cache_v_dev;
        args.out = out_dev + static_cast<std::size_t>(t) * k_q_heads * k_head_dim;
        args.gate = gate_dev + static_cast<std::size_t>(t) * k_q_heads * k_head_dim;
        args.tokens = 1;
        args.pos0 = t;
        args.window = window;
        args.cache_capacity_tokens = capacity;
        args.ring_cache = true;
        args.splits = use_splits ? k_max_splits : 1;
        args.scratch = use_splits ? scratch_dev : nullptr;
        args.scratch_bytes = use_splits ? scratch_bytes : 0;
        muse_glimmer_attn(args, nullptr);

        MuseGlimmerPackKv pack{};
        pack.k = args.k_new;
        pack.v = args.v_new;
        pack.k_cache = cache_k_dev;
        pack.v_cache = cache_v_dev;
        pack.tokens = 1;
        pack.pos0 = t;
        pack.cache_capacity_tokens = capacity;
        pack.ring_cache = true;
        muse_glimmer_pack_kv(pack, nullptr);
        TEST_CUDA(cudaDeviceSynchronize());
    }

    std::vector<uint16_t> got(gate_all.size()), ref;
    download(got.data(), out_dev, got.size() * sizeof(uint16_t));
    ref_attention(q_host, k_host, v_host, 0, total, window, &gate_all, ref);
    check_bf16("decode_ring_rope_splits", got, ref, 0.02, 0.02);

    TEST_CUDA(cudaFree(scratch_dev));
    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));
    TEST_CUDA(cudaFree(gate_dev));
    TEST_CUDA(cudaFree(cache_k_dev));
    TEST_CUDA(cudaFree(cache_v_dev));
    TEST_CUDA(cudaFree(out_dev));
}

void test_chunked_prefill_ring() {
    const int total = 20;
    const int prefix = 9;
    const int tail = total - prefix;
    const int window = 8;
    const int capacity = 8;
    const std::vector<uint16_t> q_raw = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 61);
    const std::vector<uint16_t> k_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 62);
    const std::vector<uint16_t> v_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 63);
    const std::vector<uint16_t> gate_all = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 64);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q_raw, k_raw, v_raw, total, 0, true, &q_dev, &k_dev, &v_dev);
    uint16_t* gate_dev = dev_alloc<uint16_t>(gate_all.size());
    upload(gate_dev, gate_all.data(), gate_all.size() * sizeof(uint16_t));
    uint16_t* cache_k_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* cache_v_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* out_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(tail) * k_q_heads * k_head_dim);

    std::vector<uint16_t> q_host(q_raw.size()), k_host(k_raw.size()), v_host(v_raw.size());
    download(q_host.data(), q_dev, q_host.size() * sizeof(uint16_t));
    download(k_host.data(), k_dev, k_host.size() * sizeof(uint16_t));
    download(v_host.data(), v_dev, v_host.size() * sizeof(uint16_t));

    MuseGlimmerPackKv pack{};
    pack.k = k_dev;
    pack.v = v_dev;
    pack.k_cache = cache_k_dev;
    pack.v_cache = cache_v_dev;
    pack.tokens = prefix;
    pack.pos0 = 0;
    pack.cache_capacity_tokens = capacity;
    pack.ring_cache = true;
    muse_glimmer_pack_kv(pack, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());

    MuseGlimmerAttn args{};
    args.q = q_dev + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim;
    args.k_new = k_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
    args.v_new = v_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
    args.k_cache = cache_k_dev;
    args.v_cache = cache_v_dev;
    args.out = out_dev;
    args.gate = gate_dev + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim;
    args.tokens = tail;
    args.pos0 = prefix;
    args.window = window;
    args.cache_capacity_tokens = capacity;
    args.ring_cache = true;
    args.splits = 1;
    muse_glimmer_attn(args, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());

    const std::vector<uint16_t> gate_tail(gate_all.begin() + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim, gate_all.end());
    std::vector<uint16_t> ref;
    ref_attention(q_host, k_host, v_host, prefix, tail, window, &gate_tail, ref);
    std::vector<uint16_t> got(ref.size());
    download(got.data(), out_dev, got.size() * sizeof(uint16_t));
    check_bf16("chunked_prefill_ring", got, ref, 0.02, 0.02);

    pack.k = k_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
    pack.v = v_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
    pack.tokens = tail;
    pack.pos0 = prefix;
    muse_glimmer_pack_kv(pack, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> cache_k_host(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    download(cache_k_host.data(), cache_k_dev, cache_k_host.size() * sizeof(uint16_t));
    bool pack_ok = true;
    for (int pos = total - capacity; pos < total; ++pos) {
        const int slot = pos % capacity;
        for (int e = 0; e < k_kv_heads * k_head_dim; ++e) {
            const uint16_t expected = k_host[(static_cast<std::size_t>(pos) * k_kv_heads * k_head_dim) + e];
            const uint16_t actual = cache_k_host[(static_cast<std::size_t>(slot) * k_kv_heads * k_head_dim) + e];
            if (expected != actual) pack_ok = false;
        }
    }
    if (pack_ok) {
        std::printf("PASS pack_kv.ring_wrap_table\n");
    } else {
        std::printf("FAIL pack_kv.ring_wrap_table\n");
        ++g_failures;
    }

    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));
    TEST_CUDA(cudaFree(gate_dev));
    TEST_CUDA(cudaFree(cache_k_dev));
    TEST_CUDA(cudaFree(cache_v_dev));
    TEST_CUDA(cudaFree(out_dev));
}

void test_block_table_mapping() {
    const int total = 12;
    const int prefix = 8;
    const int tail = total - prefix;
    const int capacity = 32;
    const std::vector<uint16_t> q_raw = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 71);
    const std::vector<uint16_t> k_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 72);
    const std::vector<uint16_t> v_raw = random_bf16(static_cast<std::size_t>(total) * k_kv_heads * k_head_dim, 73);
    const std::vector<uint16_t> gate_all = random_bf16(static_cast<std::size_t>(total) * k_q_heads * k_head_dim, 74);

    uint16_t *q_dev = nullptr, *k_dev = nullptr, *v_dev = nullptr;
    run_prep_on_device(q_raw, k_raw, v_raw, total, 0, false, &q_dev, &k_dev, &v_dev);
    uint16_t* gate_dev = dev_alloc<uint16_t>(gate_all.size());
    upload(gate_dev, gate_all.data(), gate_all.size() * sizeof(uint16_t));
    uint16_t* cache_k_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* cache_v_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(capacity) * k_kv_heads * k_head_dim);
    uint16_t* out_dev = dev_alloc<uint16_t>(static_cast<std::size_t>(tail) * k_q_heads * k_head_dim);
    const std::vector<int32_t> block_table = {1};
    int32_t* block_table_dev = dev_alloc<int32_t>(block_table.size());
    upload(block_table_dev, block_table.data(), block_table.size() * sizeof(int32_t));

    std::vector<uint16_t> q_host(q_raw.size()), k_host(k_raw.size()), v_host(v_raw.size());
    download(q_host.data(), q_dev, q_host.size() * sizeof(uint16_t));
    download(k_host.data(), k_dev, k_host.size() * sizeof(uint16_t));
    download(v_host.data(), v_dev, v_host.size() * sizeof(uint16_t));

    MuseGlimmerPackKv pack{};
    pack.k = k_dev;
    pack.v = v_dev;
    pack.k_cache = cache_k_dev;
    pack.v_cache = cache_v_dev;
    pack.tokens = prefix;
    pack.pos0 = 0;
    pack.cache_capacity_tokens = capacity;
    pack.ring_cache = false;
    pack.block_table = block_table_dev;
    pack.max_pages = 1;
    muse_glimmer_pack_kv(pack, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());

    MuseGlimmerAttn args{};
    args.q = q_dev + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim;
    args.k_new = k_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
    args.v_new = v_dev + static_cast<std::size_t>(prefix) * k_kv_heads * k_head_dim;
    args.k_cache = cache_k_dev;
    args.v_cache = cache_v_dev;
    args.out = out_dev;
    args.gate = gate_dev + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim;
    args.tokens = tail;
    args.pos0 = prefix;
    args.window = 0;
    args.cache_capacity_tokens = capacity;
    args.ring_cache = false;
    args.block_table = block_table_dev;
    args.max_pages = 1;
    args.splits = 1;
    muse_glimmer_attn(args, nullptr);
    TEST_CUDA(cudaDeviceSynchronize());

    const std::vector<uint16_t> gate_tail(gate_all.begin() + static_cast<std::size_t>(prefix) * k_q_heads * k_head_dim, gate_all.end());
    std::vector<uint16_t> ref;
    ref_attention(q_host, k_host, v_host, prefix, tail, 0, &gate_tail, ref);
    std::vector<uint16_t> got(ref.size());
    download(got.data(), out_dev, got.size() * sizeof(uint16_t));
    check_bf16("block_table_global", got, ref, 0.02, 0.02);

    TEST_CUDA(cudaFree(block_table_dev));
    TEST_CUDA(cudaFree(q_dev));
    TEST_CUDA(cudaFree(k_dev));
    TEST_CUDA(cudaFree(v_dev));
    TEST_CUDA(cudaFree(gate_dev));
    TEST_CUDA(cudaFree(cache_k_dev));
    TEST_CUDA(cudaFree(cache_v_dev));
    TEST_CUDA(cudaFree(out_dev));
}

void test_layer_schedule_constants() {
    int full = 0;
    int local = 0;
    for (int layer = 0; layer < k_muse_glimmer_num_layers; ++layer) {
        if (muse_glimmer_is_full_layer(layer)) {
            ++full;
            if (muse_glimmer_layer_rope_theta(layer) != 0.0f ||
                muse_glimmer_layer_window(layer) != 0) {
                std::printf("FAIL layer_schedule: layer %d wrong full params\n", layer);
                ++g_failures;
            }
        } else {
            ++local;
            if (muse_glimmer_layer_rope_theta(layer) != k_muse_glimmer_rope_theta ||
                muse_glimmer_layer_window(layer) != k_muse_glimmer_window) {
                std::printf("FAIL layer_schedule: layer %d wrong local params\n", layer);
                ++g_failures;
            }
        }
    }
    if (full == k_muse_glimmer_num_full_layers && local == k_muse_glimmer_num_local_layers &&
        muse_glimmer_is_full_layer(3) && !muse_glimmer_is_full_layer(2) &&
        muse_glimmer_is_full_layer(51)) {
        std::printf("PASS layer_schedule_constants\n");
    } else {
        std::printf("FAIL layer_schedule_constants full=%d local=%d\n", full, local);
        ++g_failures;
    }
}

}

int main() {
    test_layer_schedule_constants();
    test_prep();
    test_global_nope_with_gate();
    test_local_rope_window();
    test_prefill_chunk_and_splits();
    test_decode_ring_rope();
    test_chunked_prefill_ring();
    test_block_table_mapping();
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAILURES: %d\n", g_failures);
    return 1;
}
