#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/stream.h"
#include "models/muse_glimmer/vision.h"
#include "models/muse_glimmer/vision_kernels.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models::muse_glimmer;

std::filesystem::path fixtures_dir() {
    const std::filesystem::path rel =
        std::filesystem::path(__FILE__).parent_path() / "fixtures";
    if (std::filesystem::exists(rel)) return rel;
    const std::filesystem::path cwd = std::filesystem::current_path() / "tests" / "muse_glimmer" /
                                      "vision" / "fixtures";
    if (std::filesystem::exists(cwd)) return cwd;
    return rel;
}

std::string default_mmproj() {
    if (const char* p = std::getenv("MUSE_GLIMMER_MMPROJ")) return p;
    return "/mnt/avd/seppia/models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
}

template <class T>
std::vector<T> read_bin(const std::string& name) {
    const std::filesystem::path p = fixtures_dir() / name;
    std::ifstream f(p, std::ios::binary);
    if (!f) test::fail_at(__FILE__, __LINE__, "missing fixture " + p.string());
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0);
    std::vector<T> out(static_cast<std::size_t>(n) / sizeof(T));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    if (!f) test::fail_at(__FILE__, __LINE__, "short read " + p.string());
    return out;
}

float bf16_to_f32_bits(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct GpuFixture {
    gpu::Facts facts{};
    gpu::Paths paths{};
    cuda::OwnedStream stream;
    GpuFixture() {
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        facts.sms = sms;
        facts.has_fp8 = false;
        stream = cuda::OwnedStream::create();
    }
};

template <class T>
void upload(T* ptr, std::size_t bytes, Stream stream) {
    (void)ptr;
    (void)bytes;
    (void)stream;
}

void test_patch_embed_assemble() {
    GpuFixture gf;
    const auto g0 = read_bin<float>("pos_g0.f32");
    const auto g1 = read_bin<float>("pos_g1.f32");
    const auto table = read_bin<float>("pos_table.f32");
    const auto gold_u16 = read_bin<std::uint16_t>("pos_out.bf16");
    SEPPIA_TEST_EQ(g0.size(), std::size_t(24 * 8));
    SEPPIA_TEST_EQ(table.size(), std::size_t(1024 * 8));
    SEPPIA_TEST_EQ(gold_u16.size(), std::size_t(24 * 8));
    cuda::DeviceBuffer dg0(g0.size() * 4), dg1(g1.size() * 4), dt(table.size() * 4),
        dout(gold_u16.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dg0.data(), g0.data(), dg0.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dg1.data(), g1.data(), dg1.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dt.data(), table.data(), dt.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    vk::patch_embed_assemble(static_cast<const float*>(dg0.data()),
                             static_cast<const float*>(dg1.data()),
                             static_cast<const float*>(dt.data()), 4, 6, 8,
                             static_cast<std::uint16_t*>(dout.data()), gf.stream.get());
    std::vector<std::uint16_t> got(gold_u16.size());
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dout.data(), dout.bytes(), cudaMemcpyDeviceToHost,
                               gf.stream.get()));
    cuda::sync_setup(gf.stream.get());
    float max_diff = 0.0f;
    int exact = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] == gold_u16[i]) ++exact;
        max_diff = std::max(max_diff,
                            std::fabs(bf16_to_f32_bits(got[i]) - bf16_to_f32_bits(gold_u16[i])));
    }
    std::printf("  patch_embed_assemble: exact=%d/%zu max_abs=%.6g\n", exact, got.size(), max_diff);
    SEPPIA_TEST_CHECK(max_diff <= 0.02f);
}

void test_rope() {
    GpuFixture gf;
    const auto qlin = read_bin<float>("rope_qlin.f32");
    const auto klin = read_bin<float>("rope_klin.f32");
    const auto bq = read_bin<float>("rope_bq.f32");
    const auto bk = read_bin<float>("rope_bk.f32");
    const auto pos_w = read_bin<std::int32_t>("rope_pos_w.i32");
    const auto pos_h = read_bin<std::int32_t>("rope_pos_h.i32");
    const auto inv = read_bin<float>("rope_inv_freq.f32");
    const auto gold_q = read_bin<std::uint16_t>("rope_qout.bf16");
    const auto gold_k = read_bin<std::uint16_t>("rope_kout.bf16");
    cuda::DeviceBuffer dq(qlin.size() * 4), dk(klin.size() * 4), dbq(bq.size() * 4),
        dbk(bk.size() * 4), dpw(pos_w.size() * 4), dph(pos_h.size() * 4), dinv(inv.size() * 4),
        dqo(gold_q.size() * 2), dko(gold_k.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dq.data(), qlin.data(), dq.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dk.data(), klin.data(), dk.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dbq.data(), bq.data(), dbq.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dbk.data(), bk.data(), dbk.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dpw.data(), pos_w.data(), dpw.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dph.data(), pos_h.data(), dph.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dinv.data(), inv.data(), dinv.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    vk::bias_rope_from_f32(static_cast<const float*>(dq.data()),
                           static_cast<const float*>(dbq.data()),
                           static_cast<const std::int32_t*>(dpw.data()),
                           static_cast<const std::int32_t*>(dph.data()),
                           static_cast<const float*>(dinv.data()), 3, 16, 96,
                           static_cast<std::uint16_t*>(dqo.data()), gf.stream.get());
    vk::bias_rope_from_f32(static_cast<const float*>(dk.data()),
                           static_cast<const float*>(dbk.data()),
                           static_cast<const std::int32_t*>(dpw.data()),
                           static_cast<const std::int32_t*>(dph.data()),
                           static_cast<const float*>(dinv.data()), 3, 16, 96,
                           static_cast<std::uint16_t*>(dko.data()), gf.stream.get());
    std::vector<std::uint16_t> gq(gold_q.size()), gk(gold_k.size());
    CUDA_CHECK(cudaMemcpyAsync(gq.data(), dqo.data(), dqo.bytes(), cudaMemcpyDeviceToHost,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(gk.data(), dko.data(), dko.bytes(), cudaMemcpyDeviceToHost,
                               gf.stream.get()));
    cuda::sync_setup(gf.stream.get());
    float max_diff = 0.0f;
    int exact = 0;
    for (std::size_t i = 0; i < gq.size(); ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            const auto& got = (j == 0) ? gq : gk;
            const auto& gold = (j == 0) ? gold_q : gold_k;
            if (got[i] == gold[i]) ++exact;
            max_diff = std::max(
                max_diff, std::fabs(bf16_to_f32_bits(got[i]) - bf16_to_f32_bits(gold[i])));
        }
    }
    std::printf("  bias_rope: exact=%d/%zu max_abs=%.6g\n", exact, gq.size() * 2, max_diff);
    SEPPIA_TEST_CHECK(max_diff <= 0.02f);
}

void test_online_attention() {
    GpuFixture gf;
    const auto qf = read_bin<float>("attn_q.bf16.f32");
    const auto kf = read_bin<float>("attn_k.bf16.f32");
    const auto vf = read_bin<float>("attn_v.bf16.f32");
    const auto segs = read_bin<std::int32_t>("attn_segments.i32");
    const auto gold = read_bin<std::uint16_t>("attn_out.bf16");
    const int rows = 12;
    SEPPIA_TEST_EQ(qf.size(), std::size_t(rows * 1536));
    std::vector<std::uint16_t> qb(qf.size()), kb(kf.size()), vb(vf.size());
    for (std::size_t i = 0; i < qf.size(); ++i) {
        qb[i] = f32_to_bf16(qf[i]);
        kb[i] = f32_to_bf16(kf[i]);
        vb[i] = f32_to_bf16(vf[i]);
    }
    cuda::DeviceBuffer dq(qb.size() * 2), dk(kb.size() * 2), dv(vb.size() * 2),
        dout(gold.size() * 2), dseg(segs.size() * 4);
    CUDA_CHECK(cudaMemcpyAsync(dq.data(), qb.data(), dq.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dk.data(), kb.data(), dk.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dv.data(), vb.data(), dv.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(dseg.data(), segs.data(), dseg.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    vk::OnlineAttentionArgs args{};
    args.q = static_cast<const std::uint16_t*>(dq.data());
    args.k = static_cast<const std::uint16_t*>(dk.data());
    args.v = static_cast<const std::uint16_t*>(dv.data());
    args.out = static_cast<std::uint16_t*>(dout.data());
    args.seg_offsets = static_cast<const std::int32_t*>(dseg.data());
    args.num_segments = 2;
    args.max_seg_len = 7;
    args.heads = 16;
    args.head_dim = 96;
    args.rows = rows;
    args.scale = 1.0f / std::sqrt(96.0f);
    vk::online_attention(args, gf.stream.get());
    std::vector<std::uint16_t> got(gold.size());
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dout.data(), dout.bytes(), cudaMemcpyDeviceToHost,
                               gf.stream.get()));
    cuda::sync_setup(gf.stream.get());
    float max_diff = 0.0f;
    int exact = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] == gold[i]) ++exact;
        max_diff = std::max(max_diff,
                            std::fabs(bf16_to_f32_bits(got[i]) - bf16_to_f32_bits(gold[i])));
    }
    std::printf("  online_attention: exact=%d/%zu max_abs=%.6g\n", exact, got.size(), max_diff);
    SEPPIA_TEST_CHECK(max_diff <= 0.02f);
}

void test_pixel_shuffle() {
    GpuFixture gf;
    const auto src_f = read_bin<float>("shuffle_src.bf16.f32");
    const auto gold = read_bin<std::uint16_t>("shuffle_out.bf16");
    SEPPIA_TEST_EQ(src_f.size(), std::size_t(24 * 16));
    SEPPIA_TEST_EQ(gold.size(), std::size_t(6 * 64));
    std::vector<std::uint16_t> src(src_f.size());
    for (std::size_t i = 0; i < src_f.size(); ++i) src[i] = f32_to_bf16(src_f[i]);
    cuda::DeviceBuffer ds(src.size() * 2), dout(gold.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(ds.data(), src.data(), ds.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    vk::pixel_shuffle_2x2(static_cast<const std::uint16_t*>(ds.data()),
                          static_cast<std::uint16_t*>(dout.data()), 4, 6, 16, gf.stream.get());
    std::vector<std::uint16_t> got(gold.size());
    CUDA_CHECK(cudaMemcpyAsync(got.data(), dout.data(), dout.bytes(), cudaMemcpyDeviceToHost,
                               gf.stream.get()));
    cuda::sync_setup(gf.stream.get());
    int diff = 0;
    for (std::size_t i = 0; i < got.size(); ++i) diff += (got[i] != gold[i]);
    std::printf("  pixel_shuffle_2x2: bit_mismatches=%d/%zu\n", diff, got.size());
    SEPPIA_TEST_EQ(diff, 0);
}

struct CpuMat {
    int rows = 0, cols = 0;
    std::vector<float> w;  // [rows, cols]
};

CpuMat load_mm_bf16_matrix(const checkpoint::Bundle& b, const char* name, int rows, int cols) {
    const auto& t = b.require(name);
    SEPPIA_TEST_CHECK(t.storage == weights::Storage::bf16);
    SEPPIA_TEST_EQ(t.shape.size(), std::size_t(2));
    SEPPIA_TEST_EQ(t.shape[0], int64_t(cols));
    SEPPIA_TEST_EQ(t.shape[1], int64_t(rows));
    SEPPIA_TEST_EQ(t.bytes, std::size_t(rows) * cols * 2);
    CpuMat m;
    m.rows = rows;
    m.cols = cols;
    m.w.resize(std::size_t(rows) * cols);
    const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
    for (std::size_t i = 0; i < m.w.size(); ++i) m.w[i] = bf16_to_f32_bits(p[i]);
    return m;
}

std::vector<float> cpu_linear(const std::vector<float>& x, int n, const CpuMat& w) {
    // x [n, w.cols], w [rows, cols] bf16 values as f32 -> y [n, rows] f32
    std::vector<float> y(std::size_t(n) * w.rows, 0.0f);
    for (int r = 0; r < w.rows; ++r) {
        const float* wr = w.w.data() + std::size_t(r) * w.cols;
        for (int t = 0; t < n; ++t) {
            const float* xr = x.data() + std::size_t(t) * w.cols;
            float acc = 0.0f;
            for (int c = 0; c < w.cols; ++c) acc = std::fmaf(xr[c], wr[c], acc);
            y[std::size_t(t) * w.rows + r] = acc;
        }
    }
    return y;
}

void cpu_gelu(std::vector<float>& x) {
    const float inv_sqrt2 = 0.70710678118654752440f;
    for (float& v : x) v = 0.5f * v * (1.0f + std::erff(v * inv_sqrt2));
}

void test_projector() {
    const std::string mmproj = default_mmproj();
    if (!std::filesystem::exists(mmproj)) {
        std::fprintf(stderr, "projector test skipped (missing mmproj)\n");
        return;
    }
    GpuFixture gf;
    MuseVisionEncoder enc(mmproj, gf.facts, gf.paths, gf.stream.get(), true);
    const int T = 3;
    std::vector<std::uint16_t> x_bits(std::size_t(T) * 6144);
    std::vector<float> x_f32(x_bits.size());
    // deterministic smooth input
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 6144; ++c) {
            const float v = std::sin(0.013f * (t + 1) * c + 0.7f * t) * 1.5f;
            const std::uint16_t bits = f32_to_bf16(v);
            x_bits[std::size_t(t) * 6144 + c] = bits;
            x_f32[std::size_t(t) * 6144 + c] = bf16_to_f32_bits(bits);
        }
    }
    cuda::DeviceBuffer dx(x_bits.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dx.data(), x_bits.data(), dx.bytes(), cudaMemcpyHostToDevice,
                               gf.stream.get()));
    cuda::DeviceBuffer out = enc.project_merged(static_cast<const std::uint16_t*>(dx.data()), T);
    std::vector<std::uint16_t> got_bits(std::size_t(T) * 6656);
    CUDA_CHECK(cudaMemcpy(got_bits.data(), out.data(), out.bytes(), cudaMemcpyDeviceToHost));

    // CPU FP32 reference from the same BF16 mm weights, no intermediate rounding.
    const checkpoint::Bundle bundle(mmproj);
    const CpuMat w0 = load_mm_bf16_matrix(bundle, "mm.0.weight", 4096, 6144);
    const CpuMat w1 = load_mm_bf16_matrix(bundle, "mm.1.weight", 4096, 4096);
    const CpuMat w2 = load_mm_bf16_matrix(bundle, "mm.2.weight", 6656, 4096);
    std::vector<float> h = cpu_linear(x_f32, T, w0);
    cpu_gelu(h);
    h = cpu_linear(h, T, w1);
    cpu_gelu(h);
    h = cpu_linear(h, T, w2);
    for (int t = 0; t < T; ++t) {
        float* row = h.data() + std::size_t(t) * 6656;
        float ms = 0.0f;
        for (int c = 0; c < 6656; ++c) ms += row[c] * row[c];
        ms /= 6656.0f;
        const float inv = 1.0f / std::sqrt(ms + 1e-5f);
        for (int c = 0; c < 6656; ++c) row[c] *= inv;
    }
    float max_abs = 0.0f;
    double dot = 0.0, ng = 0.0, nr = 0.0, sq = 0.0;
    for (std::size_t i = 0; i < got_bits.size(); ++i) {
        const float g = bf16_to_f32_bits(got_bits[i]);
        const float r = h[i];
        max_abs = std::max(max_abs, std::fabs(g - r));
        dot += double(g) * r;
        ng += double(g) * g;
        nr += double(r) * r;
        sq += double(g - r) * (g - r);
    }
    const double cos = dot / std::sqrt(ng * nr);
    const double rel = std::sqrt(sq / nr);
    std::printf("  projector vs CPU FP32: max_abs=%.6g cosine=%.8f relL2=%.6g\n", max_abs, cos,
                rel);
    SEPPIA_TEST_CHECK(max_abs <= 0.06f);
    SEPPIA_TEST_CHECK(cos >= 0.9995);
    SEPPIA_TEST_CHECK(rel <= 0.01);
}

void test_full_encoder() {
    const std::string mmproj = default_mmproj();
    if (!std::filesystem::exists(mmproj)) {
        std::fprintf(stderr, "full encoder test skipped (missing mmproj)\n");
        return;
    }
    GpuFixture gf;
    MuseVisionEncoder enc(mmproj, gf.facts, gf.paths, gf.stream.get(), true);
    SEPPIA_TEST_CHECK(enc.is_resident());
    SEPPIA_TEST_EQ(enc.host_bytes(), std::size_t(0));
    SEPPIA_TEST_CHECK(enc.weight_bytes() > std::size_t(3500) << 20);

    // 28x28 deterministic pattern (same pattern as full_ref_f32_28x28.f32).
    const int H = 28, W = 28;
    std::vector<std::uint8_t> rgb(std::size_t(H) * W * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                rgb[(std::size_t(y) * W + x) * 3 + c] =
                    static_cast<std::uint8_t>((x * 7 + y * 13 + c * 41) & 255);
            }
        }
    }
    cuda::DeviceBuffer out = enc.encode(rgb.data(), H, W);
    SEPPIA_TEST_EQ(enc.last_tokens(), 1);
    SEPPIA_TEST_EQ(enc.last_grid_h(), 2);
    SEPPIA_TEST_EQ(enc.last_grid_w(), 2);
    SEPPIA_TEST_EQ(out.bytes(), std::size_t(6656 * 2));
    std::vector<std::uint16_t> bits(std::size_t(6656));
    CUDA_CHECK(cudaMemcpy(bits.data(), out.data(), out.bytes(), cudaMemcpyDeviceToHost));

    // Repeat determinism.
    cuda::DeviceBuffer out2 = enc.encode(rgb.data(), H, W);
    std::vector<std::uint16_t> bits2(std::size_t(6656));
    CUDA_CHECK(cudaMemcpy(bits2.data(), out2.data(), out2.bytes(), cudaMemcpyDeviceToHost));
    int rep_diff = 0;
    for (std::size_t i = 0; i < bits.size(); ++i) rep_diff += (bits[i] != bits2[i]);
    SEPPIA_TEST_EQ(rep_diff, 0);

    // RMSNorm output check: weightless RMSNorm(1e-5) => per-row RMS ~ 1 (BF16).
    float ms = 0.0f;
    bool finite = true;
    for (std::uint16_t b : bits) {
        const float v = bf16_to_f32_bits(b);
        finite = finite && std::isfinite(v);
        ms += v * v;
    }
    SEPPIA_TEST_CHECK(finite);
    const float rms = std::sqrt(ms / static_cast<float>(bits.size()));
    SEPPIA_TEST_NEAR(rms, 1.0f, 0.02f);

    // Compare against the CPU FP32 reference golden (documents BF16 activation sensitivity).
    const auto gold = read_bin<float>("full_ref_f32_28x28.f32");
    SEPPIA_TEST_EQ(gold.size(), std::size_t(6656));
    double dot = 0.0, ng = 0.0, nr = 0.0, sq = 0.0;
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < gold.size(); ++i) {
        const float g = bf16_to_f32_bits(bits[i]);
        const float r = gold[i];
        max_abs = std::max(max_abs, std::fabs(g - r));
        dot += double(g) * r;
        ng += double(g) * g;
        nr += double(r) * r;
        sq += double(g - r) * (g - r);
    }
    const double cos = dot / std::sqrt(ng * nr);
    const double rel = std::sqrt(sq / nr);
    std::printf("  full 28x28 vs CPU FP32: max_abs=%.6g cosine=%.6f relL2=%.6g (%.1f ms)\n",
                max_abs, cos, rel, enc.last_encode_ms());
    SEPPIA_TEST_CHECK(cos >= 0.995);
    SEPPIA_TEST_CHECK(rel <= 0.08);
    SEPPIA_TEST_CHECK(max_abs <= 1.0f);

    // Non-square 56x84 fixture (grid 4x6 -> 6 merged tokens), and encode_patches parity.
    MuseVisionEncoder enc_dyn(mmproj, gf.facts, gf.paths, gf.stream.get(), false,
                              gpu::VisionFormat::bf16);
    SEPPIA_TEST_CHECK(!enc_dyn.is_resident());
    SEPPIA_TEST_CHECK(enc_dyn.host_bytes() > std::size_t(3500) << 20);
    const auto rgb56 = read_bin<std::uint8_t>("prep_b_56x84.rgb");
    cuda::DeviceBuffer out56 = enc_dyn.encode(rgb56.data(), 56, 84);
    SEPPIA_TEST_EQ(enc_dyn.last_tokens(), 6);
    SEPPIA_TEST_EQ(out56.bytes(), std::size_t(6 * 6656 * 2));
    std::vector<std::uint16_t> bits56(std::size_t(6 * 6656));
    CUDA_CHECK(cudaMemcpy(bits56.data(), out56.data(), out56.bytes(), cudaMemcpyDeviceToHost));
    int finite56 = 1;
    for (int t = 0; t < 6; ++t) {
        float rms_t = 0.0f;
        for (int c = 0; c < 6656; ++c) {
            const float v = bf16_to_f32_bits(bits56[std::size_t(t) * 6656 + c]);
            finite56 = finite56 && std::isfinite(v);
            rms_t += v * v;
        }
        rms_t = std::sqrt(rms_t / 6656.0f);
        SEPPIA_TEST_NEAR(rms_t, 1.0f, 0.02f);
    }
    SEPPIA_TEST_CHECK(finite56 != 0);

    // encode_patches on preprocessed fixture from golden matches encode(rgb) bitwise.
    const auto prep = vision::preprocess_image(rgb56.data(), 56, 84);
    cuda::DeviceBuffer out56p = enc_dyn.encode_patches(prep.patches.data(), prep.grid_h, prep.grid_w);
    std::vector<std::uint16_t> bits56p(std::size_t(6 * 6656));
    CUDA_CHECK(cudaMemcpy(bits56p.data(), out56p.data(), out56p.bytes(), cudaMemcpyDeviceToHost));
    int pdiff = 0;
    for (std::size_t i = 0; i < bits56p.size(); ++i) pdiff += (bits56p[i] != bits56[i]);
    SEPPIA_TEST_EQ(pdiff, 0);

    // Resident and dynamic outputs must match bitwise on the same input.
    cuda::DeviceBuffer out56r = enc.encode(rgb56.data(), 56, 84);
    std::vector<std::uint16_t> bits56r(std::size_t(6 * 6656));
    CUDA_CHECK(cudaMemcpy(bits56r.data(), out56r.data(), out56r.bytes(), cudaMemcpyDeviceToHost));
    int rdiff = 0;
    for (std::size_t i = 0; i < bits56r.size(); ++i) rdiff += (bits56r[i] != bits56[i]);
    SEPPIA_TEST_EQ(rdiff, 0);
    std::printf("  full 56x84: 6 tokens resident/dynamic bitwise match, encode %.1f ms dyn %.1f ms\n",
                enc.last_encode_ms(), enc_dyn.last_encode_ms());
}

}  // namespace

int main() {
    return test::run("kernels_muse_glimmer_vision", [] {
        test_patch_embed_assemble();
        test_rope();
        test_online_attention();
        test_pixel_shuffle();
        test_projector();
        test_full_encoder();
    });
}
