#include "models/muse_glimmer/internal.h"

#include "core/log.h"
#include "kernels/dense/dense.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

constexpr std::size_t k_align_bytes = 256;

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1) / a * a;
}

std::size_t dense_bytes(const weights::Dense& d) {
    if (d.format == weights::DenseFormat::bf16) {
        return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols) * 2u;
    }
    const auto spec = weights::dense_spec(d.format);
    if (spec.qk <= 0 || spec.block_bytes == 0 || (d.cols % spec.qk) != 0) {
        throw std::runtime_error("muse_glimmer: unsupported dense format for weight size");
    }
    return static_cast<std::size_t>(d.rows) * (static_cast<std::size_t>(d.cols) / spec.qk) *
           spec.block_bytes;
}

bool repack_eligible(const weights::Dense& d) noexcept {
    return d.layout == weights::DenseLayout::row_major && d.scales == nullptr &&
           d.zeros == nullptr && d.row_map == nullptr &&
           kernels::dense::s8tc_matrix_bytes(d.format, d.rows, d.cols) > 0;
}

std::size_t stored_dense_bytes(const weights::Dense& d) {
    if (repack_eligible(d)) {
        return kernels::dense::s8tc_matrix_bytes(d.format, d.rows, d.cols);
    }
    return dense_bytes(d);
}

bool fuse_qkvg_eligible(const weights::Dense& q, const weights::Dense& k, const weights::Dense& v,
                        const weights::Dense& g) {
    if (!repack_eligible(q) || !repack_eligible(k) || !repack_eligible(v) ||
        !repack_eligible(g)) {
        return false;
    }
    if (q.format != k.format || q.format != v.format || q.format != g.format ||
        q.cols != k.cols || q.cols != v.cols || q.cols != g.cols) {
        return false;
    }
    if ((q.rows % 16) != 0 || (k.rows % 16) != 0 || (v.rows % 16) != 0 || (g.rows % 16) != 0) {
        return false;
    }
    const int rows = q.rows + k.rows + v.rows + g.rows;
    const std::size_t sum = stored_dense_bytes(q) + stored_dense_bytes(k) +
                            stored_dense_bytes(v) + stored_dense_bytes(g);
    return kernels::dense::s8tc_matrix_bytes(q.format, rows, q.cols) == sum;
}

void upload_dense_tensor(const checkpoint::Bundle& bundle, std::string_view name,
                         const weights::Dense& src, bool permute_qk_rows, int n_heads,
                         Stream stream, void* dst_dev) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    const std::size_t src_bytes = dense_bytes(src);
    if (t.bytes != src_bytes) {
        throw std::runtime_error("muse_glimmer: tensor '" + std::string(name) +
                                 "' byte size mismatch (expected " + std::to_string(src_bytes) +
                                 ", got " + std::to_string(t.bytes) + ")");
    }

    std::vector<std::byte> fallback;
    const std::byte* src_ptr = t.data;
    if (src_ptr == nullptr) {
        fallback = bundle.read_bytes(name);
        src_ptr = fallback.data();
    }

    if (!permute_qk_rows) {
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_ptr, t.bytes, cudaMemcpyHostToDevice, stream));
        if (!fallback.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        }
        return;
    }

    const int rows = src.rows;
    const int heads = n_heads;
    if (heads <= 0 || rows % heads != 0) {
        throw std::runtime_error("muse_glimmer: invalid Q/K head geometry for rope unpermute");
    }
    const int head_dim = rows / heads;
    if ((head_dim & 1) != 0) {
        throw std::runtime_error("muse_glimmer: unsupported odd Q/K head dim for rope");
    }
    const int half = head_dim / 2;
    const std::size_t row_bytes = t.bytes / static_cast<std::size_t>(rows);
    if (row_bytes * static_cast<std::size_t>(rows) != t.bytes) {
        throw std::runtime_error("muse_glimmer: Q/K tensor rows are not byte aligned");
    }
    std::vector<std::byte> stage(t.bytes);
    // GGUF interleaved layout stores row 2*j+half = HF row half*half + j.
    // Reorder to HF split-half layout (rows 0..half-1 then half..head_dim-1) so the
    // attention kernel's split-half RoPE pairs (j, j+half) match the HF reference.
    for (int h = 0; h < heads; ++h) {
        for (int s = 0; s < head_dim; ++s) {
            const int gguf_row = h * head_dim + s;
            const int half_idx = s & 1;
            const int j = s >> 1;
            const int hf_row = h * head_dim + half_idx * half + j;
            std::memcpy(stage.data() + static_cast<std::size_t>(hf_row) * row_bytes,
                        src_ptr + static_cast<std::size_t>(gguf_row) * row_bytes, row_bytes);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage.data(), t.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

const float* upload_norm_tensor(const checkpoint::Bundle& bundle, std::string_view name, int elems,
                                bool add_one, Stream stream, void* dst_dev) {
    std::vector<float> vals = bundle.read_f32(name);
    if (static_cast<int>(vals.size()) != elems) {
        throw std::runtime_error("muse_glimmer: norm tensor '" + std::string(name) +
                                 "' element count mismatch");
    }
    if (add_one) {
        for (float& v : vals) v += 1.0f;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, vals.data(),
                               static_cast<std::size_t>(elems) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    return static_cast<const float*>(dst_dev);
}

std::string tensor_name(weights::Container container, TensorRole role, int layer) {
    return container == weights::Container::gguf ? gguf_tensor_name(role, layer)
                                                 : safetensors_tensor_name(role, layer);
}

uint64_t hash_model(const RuntimeConfig& cfg) {
    uint64_t h = 1469598103934665603ULL;
    const std::string path = cfg.model_path.string();
    for (unsigned char c : path) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    std::error_code ec;
    const auto size = std::filesystem::is_regular_file(cfg.model_path, ec)
                          ? std::filesystem::file_size(cfg.model_path, ec)
                          : std::uintmax_t{0};
    h ^= static_cast<uint64_t>(size);
    h *= 1099511628211ULL;
    return h;
}

nn::Linear make_linear(const weights::Dense& w, const RuntimeConfig& cfg) noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.bias = nullptr;
    lin.facts = &cfg.facts;
    lin.paths = &cfg.profile.precision.paths;
    return lin;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream) {
    checkpoint::Bundle bundle(cfg.model_path, cfg.extra_weights);
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("muse_glimmer: Pack v3 SHA-256 verification failed");
    }
    auto mw_storage = std::make_unique<MuseGlimmerWeights>(load_muse_glimmer(bundle));
    const MuseGlimmerWeights& mw = *mw_storage;
    const bool is_gguf = bundle.container() == weights::Container::gguf;
    const bool permute_qk = is_gguf && mw.config.qk_layout == QkLayout::interleaved;
    const int hidden = k_hidden;
    const int q_rows = k_q_heads * k_head_dim;
    const int kv_rows = k_kv_heads * k_head_dim;

    // Total aligned VRAM for every text tensor retained by the runtime.
    std::size_t total = 0;
    std::size_t raw_stage_need = 0;
    auto reserve_bytes = [&](std::size_t bytes) {
        total += align_up(bytes, k_align_bytes);
    };
    auto note_raw_stage = [&](const weights::Dense& d) {
        if (repack_eligible(d)) raw_stage_need = std::max(raw_stage_need, dense_bytes(d));
    };
    reserve_bytes(dense_bytes(mw.embed));
    reserve_bytes(static_cast<std::size_t>(hidden) * sizeof(float));
    reserve_bytes(stored_dense_bytes(mw.lm_head));
    note_raw_stage(mw.lm_head);
    for (int l = 0; l < k_layers; ++l) {
        const LayerWeights& lw = mw.layers[static_cast<std::size_t>(l)];
        reserve_bytes(static_cast<std::size_t>(hidden) * sizeof(float) * 4u);
        const weights::Dense* mats[8] = {&lw.attn_q, &lw.attn_k, &lw.attn_v, &lw.attn_output,
                                         &lw.attn_gate, &lw.ffn_gate, &lw.ffn_up,
                                         &lw.ffn_down};
        for (const weights::Dense* d : mats) note_raw_stage(*d);
        const bool fuse_qkvg =
            fuse_qkvg_eligible(lw.attn_q, lw.attn_k, lw.attn_v, lw.attn_gate);
        if (fuse_qkvg) {
            const std::size_t sum = stored_dense_bytes(lw.attn_q) +
                                    stored_dense_bytes(lw.attn_k) +
                                    stored_dense_bytes(lw.attn_v) +
                                    stored_dense_bytes(lw.attn_gate);
            reserve_bytes(sum);
        } else {
            reserve_bytes(stored_dense_bytes(lw.attn_q));
            reserve_bytes(stored_dense_bytes(lw.attn_k));
            reserve_bytes(stored_dense_bytes(lw.attn_v));
            reserve_bytes(stored_dense_bytes(lw.attn_gate));
        }
        reserve_bytes(stored_dense_bytes(lw.attn_output));
        reserve_bytes(stored_dense_bytes(lw.ffn_gate));
        reserve_bytes(stored_dense_bytes(lw.ffn_up));
        reserve_bytes(stored_dense_bytes(lw.ffn_down));
    }

    auto w = std::make_unique<Weights>();
    w->storage = cuda::DeviceBuffer(total);
    auto* base = static_cast<std::byte*>(w->storage.data());
    std::size_t cursor = 0;
    auto alloc_dst = [&](std::size_t bytes) -> void* {
        cursor = align_up(cursor, k_align_bytes);
        void* out = base + cursor;
        cursor += align_up(bytes, k_align_bytes);
        if (cursor > total) {
            throw std::runtime_error("muse_glimmer: weight arena overflow");
        }
        return out;
    };
    cuda::DeviceBuffer raw_stage(raw_stage_need);

    auto upload_raw_into = [&](TensorRole role, int layer, const weights::Dense& proto,
                               int heads_or_zero, void* dst) {
        const std::string name = tensor_name(bundle.container(), role, layer);
        upload_dense_tensor(bundle, name, proto, permute_qk && heads_or_zero > 0, heads_or_zero,
                            stream, dst);
    };
    auto upload_repacked_into = [&](TensorRole role, int layer, const weights::Dense& proto,
                                    int heads_or_zero, void* dst) {
        upload_raw_into(role, layer, proto, heads_or_zero, raw_stage.data());
        kernels::dense::repack_to_s8tc(raw_stage.data(), proto.format, proto.rows, proto.cols,
                                       dst, stream);
    };
    auto upload_matrix = [&](TensorRole role, int layer, const weights::Dense& proto,
                             int heads_or_zero) {
        const bool repack = repack_eligible(proto);
        const std::size_t bytes = stored_dense_bytes(proto);
        void* dst = alloc_dst(bytes);
        if (repack) {
            upload_repacked_into(role, layer, proto, heads_or_zero, dst);
        } else {
            upload_raw_into(role, layer, proto, heads_or_zero, dst);
        }
        weights::Dense out = proto;
        out.data = dst;
        if (repack) out.layout = weights::DenseLayout::s8tc_16x32;
        return out;
    };

    {
        void* dst = alloc_dst(dense_bytes(mw.embed));
        upload_raw_into(TensorRole::embed, -1, mw.embed, 0, dst);
        w->embed.table = mw.embed;
        w->embed.table.data = dst;
    }
    w->embed.norm_w = nullptr;
    w->embed.paths = &cfg.profile.precision.paths;
    w->embed.norm_eps = model.rms_norm_eps;

    const bool shift_layer_norms = !is_gguf;
    w->final_norm = upload_norm_tensor(
        bundle, tensor_name(bundle.container(), TensorRole::final_norm, -1), hidden, false,
        stream, alloc_dst(static_cast<std::size_t>(hidden) * sizeof(float)));

    w->head.w = upload_matrix(TensorRole::lm_head, -1, mw.lm_head, 0);
    w->head.facts = &cfg.facts;
    w->head.paths = &cfg.profile.precision.paths;

    w->layers.resize(k_layers);
    for (int l = 0; l < k_layers; ++l) {
        const LayerWeights& lw = mw.layers[static_cast<std::size_t>(l)];
        LayerParams& lp = w->layers[static_cast<std::size_t>(l)];

        lp.attn_norm = upload_norm_tensor(
            bundle, tensor_name(bundle.container(), TensorRole::attn_norm, l), hidden,
            shift_layer_norms, stream, alloc_dst(static_cast<std::size_t>(hidden) * sizeof(float)));
        lp.post_attn_norm = upload_norm_tensor(
            bundle, tensor_name(bundle.container(), TensorRole::post_attention_norm, l), hidden,
            shift_layer_norms, stream, alloc_dst(static_cast<std::size_t>(hidden) * sizeof(float)));
        lp.ffn_norm = upload_norm_tensor(
            bundle, tensor_name(bundle.container(), TensorRole::ffn_norm, l), hidden,
            shift_layer_norms, stream, alloc_dst(static_cast<std::size_t>(hidden) * sizeof(float)));
        lp.post_ffw_norm = upload_norm_tensor(
            bundle, tensor_name(bundle.container(), TensorRole::post_ffw_norm, l), hidden,
            shift_layer_norms, stream, alloc_dst(static_cast<std::size_t>(hidden) * sizeof(float)));

        weights::Dense dq{};
        weights::Dense dk{};
        weights::Dense dv{};
        weights::Dense dgate{};
        weights::Dense dqkv{};
        if (fuse_qkvg_eligible(lw.attn_q, lw.attn_k, lw.attn_v, lw.attn_gate)) {
            const std::size_t qb = stored_dense_bytes(lw.attn_q);
            const std::size_t kb = stored_dense_bytes(lw.attn_k);
            const std::size_t vb = stored_dense_bytes(lw.attn_v);
            const std::size_t gb = stored_dense_bytes(lw.attn_gate);
            auto* dst = static_cast<std::byte*>(alloc_dst(qb + kb + vb + gb));
            upload_repacked_into(TensorRole::attn_q, l, lw.attn_q, k_q_heads, dst);
            upload_repacked_into(TensorRole::attn_k, l, lw.attn_k, k_kv_heads, dst + qb);
            upload_repacked_into(TensorRole::attn_v, l, lw.attn_v, 0, dst + qb + kb);
            upload_repacked_into(TensorRole::attn_gate, l, lw.attn_gate, 0, dst + qb + kb + vb);
            dq = lw.attn_q;
            dq.data = dst;
            dq.layout = weights::DenseLayout::s8tc_16x32;
            dk = lw.attn_k;
            dk.data = dst + qb;
            dk.layout = weights::DenseLayout::s8tc_16x32;
            dv = lw.attn_v;
            dv.data = dst + qb + kb;
            dv.layout = weights::DenseLayout::s8tc_16x32;
            dgate = lw.attn_gate;
            dgate.data = dst + qb + kb + vb;
            dgate.layout = weights::DenseLayout::s8tc_16x32;
            dqkv = lw.attn_q;
            dqkv.rows = lw.attn_q.rows + lw.attn_k.rows + lw.attn_v.rows + lw.attn_gate.rows;
            dqkv.data = dst;
            dqkv.layout = weights::DenseLayout::s8tc_16x32;
        } else {
            dq = upload_matrix(TensorRole::attn_q, l, lw.attn_q, k_q_heads);
            dk = upload_matrix(TensorRole::attn_k, l, lw.attn_k, k_kv_heads);
            dv = upload_matrix(TensorRole::attn_v, l, lw.attn_v, 0);
            dgate = upload_matrix(TensorRole::attn_gate, l, lw.attn_gate, 0);
        }
        const weights::Dense dout = upload_matrix(TensorRole::attn_output, l, lw.attn_output, 0);
        const weights::Dense dfgate = upload_matrix(TensorRole::ffn_gate, l, lw.ffn_gate, 0);
        const weights::Dense dfup = upload_matrix(TensorRole::ffn_up, l, lw.ffn_up, 0);
        const weights::Dense dfdown = upload_matrix(TensorRole::ffn_down, l, lw.ffn_down, 0);
        if (dq.rows != q_rows || dk.rows != kv_rows || dv.rows != kv_rows) {
            throw std::runtime_error("muse_glimmer: unexpected attention projection shape");
        }

        lp.q = make_linear(dq, cfg);
        lp.k = make_linear(dk, cfg);
        lp.v = make_linear(dv, cfg);
        lp.out = make_linear(dout, cfg);
        lp.gate = make_linear(dgate, cfg);
        if (dqkv.rows > 0) lp.qkv_fused = make_linear(dqkv, cfg);
        lp.mlp.fc1 = make_linear(dfgate, cfg);
        lp.mlp.up = make_linear(dfup, cfg);
        lp.mlp.fc2 = make_linear(dfdown, cfg);
        lp.mlp.act = nn::Activation::swiglu;
        lp.full_attention = model.layer_is_full_attention(l);
        lp.use_rope = model.layer_uses_rope(l);
        lp.window = lp.full_attention ? 0 : model.sliding_window;
    }

    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    w->resolved_policy = cfg.policy;
    w->hash = hash_model(cfg);
    log::info("muse_glimmer: loaded " + std::to_string(total) + " weight bytes to device");
    return w;
}

}  // namespace seppia::models::muse_glimmer
