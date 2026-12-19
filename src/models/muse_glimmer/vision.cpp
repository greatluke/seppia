#include "models/muse_glimmer/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/nvfp4_reorder.h"
#include "models/muse_glimmer/vision_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {
namespace {

namespace vh = vision_host;
namespace vc = vision_cfg;
namespace vkern = vk;

constexpr const char* k_log_pfx = "muse vision";
constexpr const char* k_projector_type = "muse-glimmer-1.5";

bool storage_supported_weight(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::f32:
        case weights::Storage::f16:
        case weights::Storage::bf16:
        case weights::Storage::q4_1:
        case weights::Storage::q8_0:
        case weights::Storage::q4_k:
            return true;
        default:
            return false;
    }
}

bool storage_supported_vec(weights::Storage s) noexcept {
    return s == weights::Storage::f32 || s == weights::Storage::f16 ||
           s == weights::Storage::bf16;
}

std::string dims_text(const std::vector<int64_t>& sh) {
    std::string out = "[";
    for (std::size_t i = 0; i < sh.size(); ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(sh[i]);
    }
    out += "]";
    return out;
}

struct ExpectedTensor {
    std::string name;
    std::vector<int64_t> shape;
    bool is_matrix = false;  // allows quantized weights
};

std::vector<ExpectedTensor> expected_tensors() {
    std::vector<ExpectedTensor> out;
    out.reserve(vc::k_num_tensors);
    auto add = [&](std::string n, std::initializer_list<int64_t> sh, bool matrix = false) {
        out.push_back(ExpectedTensor{std::move(n), std::vector<int64_t>(sh), matrix});
    };
    add("v.patch_embd.weight", {14, 14, 3, 1536});
    add("v.patch_embd.weight.1", {14, 14, 3, 1536});
    add("v.position_embd.weight", {1536, 1024});
    add("v.pre_ln.weight", {1536});
    add("v.pre_ln.bias", {1536});
    for (int i = 0; i < vc::k_layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        add(p + "ln1.weight", {1536});
        add(p + "ln1.bias", {1536});
        add(p + "ln2.weight", {1536});
        add(p + "ln2.bias", {1536});
        add(p + "attn_q.weight", {1536, 1536}, true);
        add(p + "attn_q.bias", {1536});
        add(p + "attn_k.weight", {1536, 1536}, true);
        add(p + "attn_k.bias", {1536});
        add(p + "attn_v.weight", {1536, 1536}, true);
        add(p + "attn_v.bias", {1536});
        add(p + "attn_out.weight", {1536, 1536}, true);
        add(p + "attn_out.bias", {1536});
        add(p + "ffn_up.weight", {1536, 8960}, true);
        add(p + "ffn_up.bias", {8960});
        add(p + "ffn_down.weight", {8960, 1536}, true);
        add(p + "ffn_down.bias", {1536});
    }
    add("v.post_ln.weight", {1536});
    add("v.post_ln.bias", {1536});
    add("mm.0.weight", {6144, 4096}, true);
    add("mm.1.weight", {4096, 4096}, true);
    add("mm.2.weight", {4096, 6656}, true);
    return out;
}

void validate_bundle(const checkpoint::Bundle& bundle, VisionValidationReport& rep) {
    const auto& expected = expected_tensors();
    // Metadata first.
    const gguf::File* gf = bundle.gguf();
    if (gf == nullptr) {
        rep.metadata_errors.push_back("not a GGUF file");
        return;
    }
    auto read_str = [&](std::string_view key, std::string_view what) {
        const auto v = gf->kv_string(key);
        if (!v) {
            rep.metadata_errors.push_back(std::string(what) + ": missing key " + std::string(key));
            return std::string{};
        }
        return std::string(*v);
    };
    auto read_u64 = [&](std::string_view key, std::string_view what, int& out) {
        const auto v = gf->kv_u64(key);
        if (!v) {
            rep.metadata_errors.push_back(std::string(what) + ": missing key " + std::string(key));
            return;
        }
        out = static_cast<int>(*v);
    };
    rep.architecture = read_str("general.architecture", "metadata");
    if (!rep.architecture.empty() && rep.architecture != "clip") {
        rep.metadata_errors.push_back("general.architecture must be \"clip\", got \"" +
                                      rep.architecture + "\"");
    }
    const auto general_type = gf->kv_string("general.type");
    if (!general_type || *general_type != "mmproj") {
        rep.metadata_errors.push_back("general.type must be \"mmproj\"");
    }
    if (gf->kv_bool("clip.has_vision_encoder").value_or(false) != true) {
        rep.metadata_errors.push_back("clip.has_vision_encoder must be true");
    }
    rep.projector_type = read_str("clip.vision.projector_type", "metadata");
    if (!rep.projector_type.empty() && rep.projector_type != k_projector_type) {
        rep.metadata_errors.push_back(std::string("clip.vision.projector_type must be \"") +
                                      k_projector_type + "\", got \"" + rep.projector_type + "\"");
    }
    read_u64("clip.vision.embedding_length", "metadata", rep.embedding_length);
    read_u64("clip.vision.feed_forward_length", "metadata", rep.feed_forward_length);
    read_u64("clip.vision.block_count", "metadata", rep.block_count);
    read_u64("clip.vision.attention.head_count", "metadata", rep.head_count);
    read_u64("clip.vision.projection_dim", "metadata", rep.projection_dim);
    read_u64("clip.vision.patch_size", "metadata", rep.patch_size);
    read_u64("clip.vision.spatial_merge_size", "metadata", rep.spatial_merge_size);
    auto check_eq = [&](int got, int want, const char* key) {
        if (got != want) {
            rep.metadata_errors.push_back(std::string(key) + " must be " + std::to_string(want) +
                                          ", got " + std::to_string(got));
        }
    };
    check_eq(rep.embedding_length, vc::k_hidden, "clip.vision.embedding_length");
    check_eq(rep.feed_forward_length, vc::k_inter, "clip.vision.feed_forward_length");
    check_eq(rep.block_count, vc::k_layers, "clip.vision.block_count");
    check_eq(rep.head_count, vc::k_heads, "clip.vision.attention.head_count");
    check_eq(rep.projection_dim, vc::k_out_hidden, "clip.vision.projection_dim");
    check_eq(rep.patch_size, vc::k_patch_px, "clip.vision.patch_size");
    check_eq(rep.spatial_merge_size, vc::k_merge, "clip.vision.spatial_merge_size");
    if (const auto img_sz = gf->kv_u64("clip.vision.image_size")) {
        if (*img_sz != 896) {
            rep.metadata_errors.push_back("clip.vision.image_size must be 896, got " +
                                          std::to_string(*img_sz));
        }
    } else {
        rep.metadata_errors.push_back("metadata: missing key clip.vision.image_size");
    }
    if (const auto eps = gf->kv_f64("clip.vision.attention.layer_norm_epsilon")) {
        if (!(std::fabs(*eps - 1e-5) <= 1e-7)) {
            rep.metadata_errors.push_back("clip.vision.attention.layer_norm_epsilon must be 1e-5");
        }
    } else {
        rep.metadata_errors.push_back(
            "metadata: missing key clip.vision.attention.layer_norm_epsilon");
    }

    rep.tensor_count = bundle.size();
    std::set<std::string_view> expected_names;
    for (const auto& e : expected) expected_names.insert(e.name);
    for (const auto& e : expected) {
        const auto* t = bundle.find(e.name);
        if (t == nullptr) {
            rep.missing.push_back(e.name);
            continue;
        }
        if (t->source_container != weights::Container::gguf) {
            rep.dtype_errors.push_back(e.name + ": expected GGUF tensor");
        }
        if (t->shape != e.shape) {
            rep.shape_errors.push_back(e.name + ": shape " + dims_text(t->shape) +
                                       " != expected " + dims_text(e.shape));
        }
        bool dtype_ok = e.is_matrix ? storage_supported_weight(t->storage)
                                    : storage_supported_vec(t->storage);
        if (!dtype_ok) {
            rep.dtype_errors.push_back(e.name + ": unsupported storage type " +
                                       std::to_string(static_cast<int>(t->storage)));
        }
        ++rep.storage_counts[t->storage];
    }
    for (std::string_view name : bundle.names()) {
        if (expected_names.find(name) == expected_names.end()) {
            rep.unexpected.push_back(std::string(name));
        }
    }
    // Duplicate names cannot survive Bundle construction; count mismatch check.
    if (rep.tensor_count != vc::k_num_tensors) {
        rep.metadata_errors.push_back("tensor count " + std::to_string(rep.tensor_count) +
                                      " != expected " + std::to_string(vc::k_num_tensors));
    }
    rep.ok = rep.inventory_ok();
}

void load_checked(const checkpoint::TensorInfo& t,
                  std::size_t row_elems, std::size_t rows, std::size_t pad_elems,
                  uint16_t* dst) {
    if (t.source_container != weights::Container::gguf || t.data == nullptr) {
        throw std::runtime_error(std::string(k_log_pfx) + ": tensor " + t.name +
                                 " is not a readable GGUF tensor");
    }
    const std::size_t row_bytes = weights::storage_bytes(t.storage, row_elems, 1).value_or(0);
    if (row_bytes == 0 || row_bytes * rows != t.bytes) {
        throw std::runtime_error(std::string(k_log_pfx) + ": tensor " + t.name +
                                 " has inconsistent byte size");
    }
    const std::size_t dst_stride = row_elems + pad_elems;
    const auto* base = reinterpret_cast<const uint8_t*>(t.data);
    std::vector<float> tmp;
    if (t.storage == weights::Storage::q4_1 || t.storage == weights::Storage::q8_0 ||
        t.storage == weights::Storage::q4_k || t.storage == weights::Storage::q5_1 ||
        t.storage == weights::Storage::q4_0 || t.storage == weights::Storage::q5_0 ||
        t.storage == weights::Storage::q2_k || t.storage == weights::Storage::q3_k ||
        t.storage == weights::Storage::q6_k || t.storage == weights::Storage::q2_0 ||
        t.storage == weights::Storage::q5_k) {
        tmp.resize(row_elems);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const uint8_t* src = base + r * row_bytes;
        uint16_t* out = dst + r * dst_stride;
        switch (t.storage) {
            case weights::Storage::f32: {
                float v;
                for (std::size_t c = 0; c < row_elems; ++c) {
                    std::memcpy(&v, src + c * 4, 4);
                    out[c] = f32_to_bf16(v);
                }
                break;
            }
            case weights::Storage::bf16: {
                std::memcpy(out, src, row_elems * 2);
                break;
            }
            case weights::Storage::f16: {
                const auto* p = reinterpret_cast<const uint16_t*>(src);
                for (std::size_t c = 0; c < row_elems; ++c) {
                    out[c] = f32_to_bf16(f16_to_f32(p[c]));
                }
                break;
            }
            default: {
                if (tmp.empty()) {
                    throw std::runtime_error(std::string(k_log_pfx) + ": unsupported storage for " +
                                             t.name);
                }
                model::dequant_row_f32(t.storage, src, static_cast<int>(row_elems), tmp.data());
                for (std::size_t c = 0; c < row_elems; ++c) out[c] = f32_to_bf16(tmp[c]);
                break;
            }
        }
        for (std::size_t c = row_elems; c < dst_stride; ++c) out[c] = 0;
    }
}

void load_matrix(const checkpoint::Bundle& bundle, const char* name, std::size_t rows,
                 std::size_t cols, std::size_t pad_cols, std::byte* dst) {
    const auto& t = bundle.require(name);
    load_checked(t, cols, rows, pad_cols, reinterpret_cast<uint16_t*>(dst));
}

void load_matrix_f32(const checkpoint::Bundle& bundle, const char* name, std::size_t rows,
                     std::size_t cols, float* dst) {
    const auto& t = bundle.require(name);
    const std::size_t row_bytes = weights::storage_bytes(t.storage, cols, 1).value_or(0);
    if (row_bytes == 0 || row_bytes * rows != t.bytes) {
        throw std::runtime_error(std::string(k_log_pfx) + ": tensor " + name +
                                 " has inconsistent byte size");
    }
    const auto* base = reinterpret_cast<const uint8_t*>(t.data);
    std::vector<float> tmp(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const uint8_t* src = base + r * row_bytes;
        float* out = dst + r * cols;
        switch (t.storage) {
            case weights::Storage::f32:
                std::memcpy(out, src, cols * 4);
                break;
            case weights::Storage::bf16: {
                const auto* p = reinterpret_cast<const uint16_t*>(src);
                for (std::size_t c = 0; c < cols; ++c) out[c] = bf16_to_f32(p[c]);
                break;
            }
            case weights::Storage::f16: {
                const auto* p = reinterpret_cast<const uint16_t*>(src);
                for (std::size_t c = 0; c < cols; ++c) out[c] = f16_to_f32(p[c]);
                break;
            }
            default:
                model::dequant_row_f32(t.storage, src, static_cast<int>(cols), tmp.data());
                std::memcpy(out, tmp.data(), cols * 4);
                break;
        }
    }
}

void load_vec_f32(const checkpoint::Bundle& bundle, const char* name, std::size_t expected_numel,
                  std::byte* dst) {
    const auto& t = bundle.require(name);
    const std::size_t row_bytes = weights::storage_bytes(t.storage, expected_numel, 1).value_or(0);
    if (row_bytes == 0 || row_bytes != t.bytes) {
        throw std::runtime_error(std::string(k_log_pfx) + ": tensor " + name +
                                 " has unexpected byte size");
    }
    auto* out = reinterpret_cast<float*>(dst);
    const auto* src = reinterpret_cast<const uint8_t*>(t.data);
    switch (t.storage) {
        case weights::Storage::f32:
            std::memcpy(out, src, expected_numel * 4);
            break;
        case weights::Storage::bf16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (std::size_t i = 0; i < expected_numel; ++i) out[i] = bf16_to_f32(p[i]);
            break;
        }
        case weights::Storage::f16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (std::size_t i = 0; i < expected_numel; ++i) out[i] = f16_to_f32(p[i]);
            break;
        }
        default: {
            std::vector<float> tmp(expected_numel);
            model::dequant_row_f32(t.storage, src, static_cast<int>(expected_numel), tmp.data());
            std::memcpy(out, tmp.data(), expected_numel * 4);
            break;
        }
    }
}

void plan_offsets(MuseVisionWeights& w) {
    constexpr std::size_t k_h = vc::k_hidden;
    constexpr std::size_t k_inter = vc::k_inter;
    using vh::alloc_off;
    {
        Bump b = Bump::measure();
        w.prologue.patch_w0 = alloc_off(b, k_h * vc::k_patch_dim_padded * sizeof(uint16_t));
        w.prologue.patch_w1 = alloc_off(b, k_h * vc::k_patch_dim_padded * sizeof(uint16_t));
        w.prologue.pos_table = alloc_off(b, vc::k_pos_embeddings * k_h * sizeof(float));
        w.prologue.pre_ln_w = alloc_off(b, k_h * sizeof(float));
        w.prologue.pre_ln_b = alloc_off(b, k_h * sizeof(float));
        w.prologue.inv_freq = alloc_off(b, vc::k_rope_freqs * sizeof(float));
        w.prologue_bytes = b.used_bytes(vh::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return alloc_off(b, n * sizeof(float)); };
        w.layer.ln1_w = f32(k_h);
        w.layer.ln1_b = f32(k_h);
        w.layer.ln2_w = f32(k_h);
        w.layer.ln2_b = f32(k_h);
        w.layer.q_w = alloc_off(b, k_h * k_h * sizeof(uint16_t));
        w.layer.k_w = alloc_off(b, k_h * k_h * sizeof(uint16_t));
        w.layer.v_w = alloc_off(b, k_h * k_h * sizeof(uint16_t));
        w.layer.o_w = alloc_off(b, k_h * k_h * sizeof(uint16_t));
        w.layer.q_b = f32(k_h);
        w.layer.k_b = f32(k_h);
        w.layer.v_b = f32(k_h);
        w.layer.o_b = f32(k_h);
        w.layer.up_w = alloc_off(b, k_inter * k_h * sizeof(uint16_t));
        w.layer.up_b = f32(k_inter);
        w.layer.down_w = alloc_off(b, k_h * k_inter * sizeof(uint16_t));
        w.layer.down_b = f32(k_h);
        w.layer_stride_bytes = b.used_bytes(vh::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        w.epilogue.post_ln_w = alloc_off(b, k_h * sizeof(float));
        w.epilogue.post_ln_b = alloc_off(b, k_h * sizeof(float));
        w.epilogue.mm0_w = alloc_off(b, vc::k_projector_hidden * vc::k_merged * sizeof(uint16_t));
        w.epilogue.mm1_w =
            alloc_off(b, vc::k_projector_hidden * vc::k_projector_hidden * sizeof(uint16_t));
        w.epilogue.mm2_w = alloc_off(b, vc::k_out_hidden * vc::k_projector_hidden * sizeof(uint16_t));
        w.epilogue_bytes = b.used_bytes(vh::k_align_bytes);
    }
    Bump total = Bump::measure();
    w.prologue_off = alloc_off(total, w.prologue_bytes);
    w.layers_off = alloc_off(total, static_cast<std::size_t>(vc::k_layers) * w.layer_stride_bytes);
    w.epilogue_off = alloc_off(total, w.epilogue_bytes);
    w.total_bytes = total.used_bytes(vh::k_align_bytes);
}

void validate_config(const MuseVisionConfig& cfg) {
    const MuseVisionConfig std{};
    SEPPIA_CHECK(cfg.layers == std.layers && cfg.hidden == std.hidden && cfg.inter == std.inter &&
                     cfg.heads == std.heads && cfg.head_dim == std.head_dim &&
                     cfg.patch_px == std.patch_px && cfg.merge_size == std.merge_size &&
                     cfg.pos_grid == std.pos_grid && cfg.merged == std.merged &&
                     cfg.projector_hidden == std.projector_hidden && cfg.out_hidden == std.out_hidden &&
                     cfg.norm_eps == std.norm_eps && cfg.rope_theta == std.rope_theta,
                 "muse vision: only the fixed 1.5-30B vision geometry is supported");
    SEPPIA_CHECK(cfg.max_tokens > 0 && cfg.max_tokens <= std.max_tokens,
                 "muse vision: max_tokens out of range");
}

void fill_weights(MuseVisionWeights& w, const checkpoint::Bundle& bundle) {
    constexpr std::size_t k_h = vc::k_hidden;
    constexpr std::size_t k_inter = vc::k_inter;
    std::byte* base = w.storage.alloc_host(w.total_bytes, "muse vision weights unpinned", false);

    std::byte* pb = base + w.prologue_off;
    load_matrix(bundle, "v.patch_embd.weight", k_h, vc::k_patch_slab_dim,
                vc::k_patch_dim_padded - vc::k_patch_slab_dim, pb + w.prologue.patch_w0);
    load_matrix(bundle, "v.patch_embd.weight.1", k_h, vc::k_patch_slab_dim,
                vc::k_patch_dim_padded - vc::k_patch_slab_dim, pb + w.prologue.patch_w1);
    load_matrix_f32(bundle, "v.position_embd.weight", vc::k_pos_embeddings, k_h,
                    reinterpret_cast<float*>(pb + w.prologue.pos_table));
    load_vec_f32(bundle, "v.pre_ln.weight", k_h, pb + w.prologue.pre_ln_w);
    load_vec_f32(bundle, "v.pre_ln.bias", k_h, pb + w.prologue.pre_ln_b);
    auto* inv = reinterpret_cast<float*>(pb + w.prologue.inv_freq);
    for (int i = 0; i < vc::k_rope_freqs; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(vc::k_head_dim / 2);
        inv[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(vc::k_rope_theta), exponent));
    }
    w.quantized_source_bytes += bundle.require("v.patch_embd.weight").bytes;
    w.quantized_source_bytes += bundle.require("v.patch_embd.weight.1").bytes;
    w.quantized_source_bytes += bundle.require("v.position_embd.weight").bytes;

    auto load_layer = [&](int i) {
        std::byte* lb = base + w.layers_off + static_cast<std::size_t>(i) * w.layer_stride_bytes;
        const std::string p = "v.blk." + std::to_string(i) + ".";
        auto name = [&](const char* s) { return p + s; };
        load_vec_f32(bundle, name("ln1.weight").c_str(), k_h, lb + w.layer.ln1_w);
        load_vec_f32(bundle, name("ln1.bias").c_str(), k_h, lb + w.layer.ln1_b);
        load_vec_f32(bundle, name("ln2.weight").c_str(), k_h, lb + w.layer.ln2_w);
        load_vec_f32(bundle, name("ln2.bias").c_str(), k_h, lb + w.layer.ln2_b);
        load_matrix(bundle, name("attn_q.weight").c_str(), k_h, k_h, 0, lb + w.layer.q_w);
        load_matrix(bundle, name("attn_k.weight").c_str(), k_h, k_h, 0, lb + w.layer.k_w);
        load_matrix(bundle, name("attn_v.weight").c_str(), k_h, k_h, 0, lb + w.layer.v_w);
        load_matrix(bundle, name("attn_out.weight").c_str(), k_h, k_h, 0, lb + w.layer.o_w);
        load_vec_f32(bundle, name("attn_q.bias").c_str(), k_h, lb + w.layer.q_b);
        load_vec_f32(bundle, name("attn_k.bias").c_str(), k_h, lb + w.layer.k_b);
        load_vec_f32(bundle, name("attn_v.bias").c_str(), k_h, lb + w.layer.v_b);
        load_vec_f32(bundle, name("attn_out.bias").c_str(), k_h, lb + w.layer.o_b);
        load_matrix(bundle, name("ffn_up.weight").c_str(), k_inter, k_h, 0, lb + w.layer.up_w);
        load_vec_f32(bundle, name("ffn_up.bias").c_str(), k_inter, lb + w.layer.up_b);
        load_matrix(bundle, name("ffn_down.weight").c_str(), k_h, k_inter, 0, lb + w.layer.down_w);
        load_vec_f32(bundle, name("ffn_down.bias").c_str(), k_h, lb + w.layer.down_b);
    };
    auto load_epilogue = [&]() {
        std::byte* eb = base + w.epilogue_off;
        load_vec_f32(bundle, "v.post_ln.weight", k_h, eb + w.epilogue.post_ln_w);
        load_vec_f32(bundle, "v.post_ln.bias", k_h, eb + w.epilogue.post_ln_b);
        load_matrix(bundle, "mm.0.weight", vc::k_projector_hidden, vc::k_merged, 0,
                    eb + w.epilogue.mm0_w);
        load_matrix(bundle, "mm.1.weight", vc::k_projector_hidden, vc::k_projector_hidden, 0,
                    eb + w.epilogue.mm1_w);
        load_matrix(bundle, "mm.2.weight", vc::k_out_hidden, vc::k_projector_hidden, 0,
                    eb + w.epilogue.mm2_w);
    };
    vision_host::run_parallel_load(vc::k_layers, load_layer, load_epilogue);
}

void run_projector_mlp(const std::byte* eb, const MuseVisionWeights& w, int tokens,
                       uint16_t* merged_bf, uint16_t* mid1_bf, uint16_t* mid2_bf, uint16_t* out_bf,
                       void* blas_ws, std::size_t blas_ws_bytes, Stream stream,
                       const gpu::Facts& facts, const gpu::Paths& paths) {
    const auto gemm = [&](const void* x, int k, const void* wt, int n_out, void* y, bool y_f32,
                          int m) {
        kernels::blas::bf16_gemm(x, k, wt, k, y, n_out, y_f32, m, n_out, k, blas_ws,
                                 blas_ws_bytes, stream, paths.prefill_gemm, facts.sms);
    };
    gemm(merged_bf, vc::k_merged, eb + w.epilogue.mm0_w, vc::k_projector_hidden, mid1_bf, false,
         tokens);
    kernels::norm::gelu_exact(reinterpret_cast<__nv_bfloat16*>(mid1_bf),
                              static_cast<std::size_t>(tokens) * vc::k_projector_hidden, stream);
    gemm(mid1_bf, vc::k_projector_hidden, eb + w.epilogue.mm1_w, vc::k_projector_hidden, mid2_bf,
         false, tokens);
    kernels::norm::gelu_exact(reinterpret_cast<__nv_bfloat16*>(mid2_bf),
                              static_cast<std::size_t>(tokens) * vc::k_projector_hidden, stream);
    gemm(mid2_bf, vc::k_projector_hidden, eb + w.epilogue.mm2_w, vc::k_out_hidden, out_bf, false,
         tokens);
    kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(out_bf),
                            static_cast<const float*>(nullptr), tokens, vc::k_out_hidden,
                            vc::k_norm_eps, reinterpret_cast<__nv_bfloat16*>(out_bf), stream);
}

void compute_window_order(int grid_h, int grid_w, std::vector<int32_t>& perm,
                          std::vector<int32_t>& seg_lens) {
    vision::window_order(grid_h, grid_w, perm, seg_lens);
}

}  // namespace

VisionValidationReport validate_vision_mmproj(const std::filesystem::path& path) {
    VisionValidationReport rep;
    rep.path = path;
    try {
        if (path.empty() || !std::filesystem::exists(path)) {
            rep.metadata_errors.push_back("file does not exist");
            return rep;
        }
        const checkpoint::Bundle bundle(path);
        validate_bundle(bundle, rep);
    } catch (const std::exception& e) {
        rep.metadata_errors.push_back(std::string("open/parse failed: ") + e.what());
        rep.ok = false;
    }
    return rep;
}

bool is_muse_glimmer_mmproj(const std::filesystem::path& path) noexcept {
    try {
        if (path.empty() || !std::filesystem::exists(path)) return false;
        const checkpoint::Bundle bundle(path);
        VisionValidationReport rep;
        validate_bundle(bundle, rep);
        return rep.ok;
    } catch (...) {
        return false;
    }
}

std::optional<std::filesystem::path> find_muse_glimmer_mmproj(
    const std::filesystem::path& model_path) {
    std::error_code ec;
    if (model_path.empty()) return std::nullopt;
    if (std::filesystem::exists(model_path, ec)) {
        if (!std::filesystem::is_directory(model_path, ec) && is_muse_glimmer_mmproj(model_path)) {
            return model_path;
        }
    }
    const std::filesystem::path dir =
        std::filesystem::is_directory(model_path, ec) ? model_path : model_path.parent_path();
    auto scan_dir = [&](const std::filesystem::path& d) -> std::optional<std::filesystem::path> {
        std::error_code e2;
        if (d.empty() || !std::filesystem::is_directory(d, e2)) return std::nullopt;
        std::vector<std::filesystem::path> matches;
        for (const auto& entry : std::filesystem::directory_iterator(d, e2)) {
            if (e2 || !entry.is_regular_file(e2)) continue;
            const std::string name = parse::ascii_lower(os::path_utf8(entry.path().filename()));
            if (name.find("mmproj") != std::string::npos && name.size() > 5 &&
                name.compare(name.size() - 5, 5, ".gguf") == 0) {
                matches.push_back(entry.path());
            }
        }
        std::sort(matches.begin(), matches.end());
        for (const auto& cand : matches) {
            if (is_muse_glimmer_mmproj(cand)) return cand;
        }
        return std::nullopt;
    };
    if (auto found = scan_dir(dir)) return found;
    if (dir.has_parent_path()) {
        if (auto found = scan_dir(dir.parent_path())) return found;
    }
    return std::nullopt;
}

MuseVisionWeights load_vision_weights(const std::filesystem::path& path, const gpu::Facts& facts,
                                      const gpu::Paths& paths, gpu::VisionFormat format,
                                      Stream stream, bool allow_resident,
                                      MuseVisionConfig config) {
    (void)facts;
    (void)paths;
    validate_config(config);
    if (format == gpu::VisionFormat::auto_pick) format = gpu::VisionFormat::bf16;
    if (format != gpu::VisionFormat::bf16) {
        throw std::runtime_error(
            "muse vision: only bf16 weight format is implemented in phase 1");
    }
    const checkpoint::Bundle bundle(path);
    VisionValidationReport rep;
    validate_bundle(bundle, rep);
    if (!rep.ok) {
        std::string msg = "muse vision: invalid mmproj " + os::path_utf8(path) + ": ";
        auto add = [&](const std::vector<std::string>& v, const char* label) {
            if (!v.empty()) msg += std::string(label) + "=" + v.front() + "; ";
        };
        add(rep.metadata_errors, "metadata");
        add(rep.missing, "missing");
        add(rep.unexpected, "unexpected");
        add(rep.shape_errors, "shape");
        add(rep.dtype_errors, "dtype");
        if (msg.size() > 512) msg.resize(512);
        throw std::runtime_error(msg);
    }
    MuseVisionWeights w;
    w.format = format;
    w.config = config;
    plan_offsets(w);
    fill_weights(w, bundle);
    if (allow_resident) {
        (void)w.storage.try_promote_resident(stream);
    }
    return w;
}

MuseVisionEncoder::MuseVisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                                     const gpu::Paths& paths, Stream stream, bool allow_resident,
                                     gpu::VisionFormat format, MuseVisionConfig config)
    : stream_(stream),
      facts_(facts),
      paths_(paths),
      weights_(load_vision_weights(path, facts, paths, format, stream, allow_resident, config)) {}

cuda::DeviceBuffer MuseVisionEncoder::encode(const std::uint8_t* rgb, int height_px,
                                             int width_px) {
    const vision::PreprocessedImage prep = vision::preprocess_image(
        rgb, height_px, width_px, weights_.config.max_tokens);
    return encode_patches(prep.patches.data(), prep.grid_h, prep.grid_w);
}

cuda::DeviceBuffer MuseVisionEncoder::encode_patches(const float* patches, int grid_h,
                                                     int grid_w) {
    const auto t_start = std::chrono::steady_clock::now();
    if (patches == nullptr || grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 ||
        (grid_w % 2) != 0) {
        throw std::invalid_argument("MuseVisionEncoder::encode_patches: invalid arguments");
    }
    const int n = grid_h * grid_w;
    if (n > max_patches()) {
        throw std::invalid_argument("MuseVisionEncoder::encode_patches: image exceeds max patches");
    }
    const int T = n / 4;
    const int hidden = vc::k_hidden;
    const int inter = vc::k_inter;
    const int out_hidden = vc::k_out_hidden;
    const MuseVisionWeights& w = weights_;
    Stream stream = stream_;
    SEPPIA_CHECK(w.format == gpu::VisionFormat::bf16, "muse vision: unsupported weight format");

    // Host-side geometry: window permutation, segments, 1-indexed positions, inv_freq.
    std::vector<int32_t> window_perm;
    std::vector<int32_t> seg_lens;
    compute_window_order(grid_h, grid_w, window_perm, seg_lens);
    if (static_cast<int>(window_perm.size()) != n) {
        throw std::runtime_error("muse vision: internal window permutation mismatch");
    }
    std::vector<int32_t> pos_w(static_cast<std::size_t>(n));
    std::vector<int32_t> pos_h(static_cast<std::size_t>(n));
    int max_seg_len = 0;
    for (int i = 0; i < n; ++i) {
        const int orig = window_perm[static_cast<std::size_t>(i)];
        pos_w[static_cast<std::size_t>(i)] = (orig % grid_w) + 1;
        pos_h[static_cast<std::size_t>(i)] = (orig / grid_w) + 1;
    }
    for (int l : seg_lens) max_seg_len = std::max(max_seg_len, l);
    std::vector<int32_t> win_offsets;
    win_offsets.reserve(seg_lens.size() + 1);
    win_offsets.push_back(0);
    for (int l : seg_lens) win_offsets.push_back(win_offsets.back() + l);
    std::vector<int32_t> full_offsets = {0, n};
    const int num_win_segs = static_cast<int>(seg_lens.size());

    // Prepare patch input bf16 [n, 592]: first 588 columns from temporal slab 0
    // (still image duplicates the frame across both temporal slabs).
    std::vector<uint16_t> patch_in_host(static_cast<std::size_t>(n) * vc::k_patch_dim_padded, 0);
    for (int p = 0; p < n; ++p) {
        const float* src = patches + static_cast<std::size_t>(p) * vc::k_patch_dim;
        uint16_t* dst = patch_in_host.data() + static_cast<std::size_t>(p) * vc::k_patch_dim_padded;
        for (int c = 0; c < vc::k_patch_slab_dim; ++c) dst[c] = f32_to_bf16(src[c]);
    }
    std::vector<float> inv_freq_host(vc::k_rope_freqs);
    for (int i = 0; i < vc::k_rope_freqs; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(vc::k_head_dim / 2);
        inv_freq_host[static_cast<std::size_t>(i)] =
            static_cast<float>(1.0 / std::pow(static_cast<double>(vc::k_rope_theta), exponent));
    }

    // Device buffers.
    const std::size_t gemm_f32_elems =
        std::max<std::size_t>(static_cast<std::size_t>(n) * inter,
                              static_cast<std::size_t>(n) * hidden);
    cuda::DeviceBuffer patch_in_dev(patch_in_host.size() * sizeof(uint16_t));
    cuda::DeviceBuffer patch_g0_dev(static_cast<std::size_t>(n) * hidden * sizeof(float));
    cuda::DeviceBuffer patch_g1_dev(static_cast<std::size_t>(n) * hidden * sizeof(float));
    cuda::DeviceBuffer x_dev(static_cast<std::size_t>(n) * hidden * sizeof(uint16_t));
    cuda::DeviceBuffer xn_dev(static_cast<std::size_t>(n) * hidden * sizeof(uint16_t));
    cuda::DeviceBuffer q_dev(static_cast<std::size_t>(n) * hidden * sizeof(uint16_t));
    cuda::DeviceBuffer k_dev(static_cast<std::size_t>(n) * hidden * sizeof(uint16_t));
    cuda::DeviceBuffer v_dev(static_cast<std::size_t>(n) * hidden * sizeof(uint16_t));
    cuda::DeviceBuffer attn_dev(static_cast<std::size_t>(n) * hidden * sizeof(uint16_t));
    cuda::DeviceBuffer act_dev(static_cast<std::size_t>(n) * inter * sizeof(uint16_t));
    cuda::DeviceBuffer gemm_f32_dev(gemm_f32_elems * sizeof(float));
    cuda::DeviceBuffer blas_ws(vision_host::k_blas_ws_bytes);
    cuda::DeviceBuffer perm_dev(static_cast<std::size_t>(n) * sizeof(int32_t));
    cuda::DeviceBuffer pos_w_dev(static_cast<std::size_t>(n) * sizeof(int32_t));
    cuda::DeviceBuffer pos_h_dev(static_cast<std::size_t>(n) * sizeof(int32_t));
    cuda::DeviceBuffer inv_freq_dev(vc::k_rope_freqs * sizeof(float));
    cuda::DeviceBuffer win_off_dev(win_offsets.size() * sizeof(int32_t));
    cuda::DeviceBuffer full_off_dev(full_offsets.size() * sizeof(int32_t));
    cuda::DeviceBuffer merged_dev(static_cast<std::size_t>(T) * vc::k_merged * sizeof(uint16_t));
    cuda::DeviceBuffer mid1_dev(static_cast<std::size_t>(T) * vc::k_projector_hidden * sizeof(uint16_t));
    cuda::DeviceBuffer mid2_dev(static_cast<std::size_t>(T) * vc::k_projector_hidden * sizeof(uint16_t));
    cuda::DeviceBuffer out_dev(static_cast<std::size_t>(T) * out_hidden * sizeof(uint16_t));

    auto h2d = [&](cuda::DeviceBuffer& dst, const void* src, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), src, bytes, cudaMemcpyHostToDevice, stream));
    };
    h2d(patch_in_dev, patch_in_host.data(), patch_in_host.size() * sizeof(uint16_t));
    h2d(perm_dev, window_perm.data(), window_perm.size() * sizeof(int32_t));
    h2d(pos_w_dev, pos_w.data(), pos_w.size() * sizeof(int32_t));
    h2d(pos_h_dev, pos_h.data(), pos_h.size() * sizeof(int32_t));
    h2d(inv_freq_dev, inv_freq_host.data(), inv_freq_host.size() * sizeof(float));
    h2d(win_off_dev, win_offsets.data(), win_offsets.size() * sizeof(int32_t));
    h2d(full_off_dev, full_offsets.data(), full_offsets.size() * sizeof(int32_t));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::byte* stage_slots[2] = {nullptr, nullptr};
    const std::size_t stage_bytes =
        std::max({w.prologue_bytes, std::size_t{2} * w.layer_stride_bytes, w.epilogue_bytes});
    cuda::DeviceBuffer stage_dev(w.is_resident() ? 0u : stage_bytes);
    if (!w.is_resident()) {
        std::byte* base = static_cast<std::byte*>(stage_dev.data());
        stage_slots[0] = base;
        stage_slots[1] = base + w.layer_stride_bytes;
        streamer_.begin_prologue_and_layer0(w.storage, stage_slots[1], stage_slots[0],
                                            w.prologue_off, w.prologue_bytes, w.layers_off,
                                            w.layer_stride_bytes, stream);
    }
    const std::byte* pro_base =
        w.is_resident() ? (w.storage.resident_base() + w.prologue_off) : stage_slots[1];

    auto gemm = [&](const void* x, int k, const void* wt, int n_out, void* y, bool y_f32,
                    int m) {
        kernels::blas::bf16_gemm(x, k, wt, k, y, n_out, y_f32, m, n_out, k, blas_ws.data(),
                                 blas_ws.bytes(), stream, paths_.prefill_gemm, facts_.sms);
    };

    const uint16_t* patch_w0 =
        reinterpret_cast<const uint16_t*>(pro_base + w.prologue.patch_w0);
    const uint16_t* patch_w1 =
        reinterpret_cast<const uint16_t*>(pro_base + w.prologue.patch_w1);
    const float* pos_table = reinterpret_cast<const float*>(pro_base + w.prologue.pos_table);
    const float* inv_freq = reinterpret_cast<const float*>(inv_freq_dev.data());

    // Patch embedding: two temporal slabs -> f32 partial GEMMs -> sum + pos -> bf16.
    gemm(patch_in_dev.data(), vc::k_patch_dim_padded, patch_w0, hidden, patch_g0_dev.data(), true,
         n);
    gemm(patch_in_dev.data(), vc::k_patch_dim_padded, patch_w1, hidden, patch_g1_dev.data(), true,
         n);
    vkern::patch_embed_assemble(
        static_cast<const float*>(patch_g0_dev.data()),
        static_cast<const float*>(patch_g1_dev.data()), pos_table, grid_h, grid_w, hidden,
        static_cast<uint16_t*>(x_dev.data()), stream);
    if (!w.is_resident()) streamer_.finish_prologue(w.storage, stream);

    // ln_pre then window permutation.
    kernels::norm::layer_norm(reinterpret_cast<const __nv_bfloat16*>(x_dev.data()),
                              reinterpret_cast<const float*>(pro_base + w.prologue.pre_ln_w),
                              reinterpret_cast<const float*>(pro_base + w.prologue.pre_ln_b), n,
                              hidden, vc::k_norm_eps,
                              reinterpret_cast<__nv_bfloat16*>(xn_dev.data()), stream);
    vkern::gather_rows_bf16(static_cast<const uint16_t*>(xn_dev.data()),
                            static_cast<uint16_t*>(x_dev.data()),
                            static_cast<const int32_t*>(perm_dev.data()), n, hidden, stream);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(vc::k_head_dim));
    auto* x_bf = static_cast<uint16_t*>(x_dev.data());
    auto* xn_bf = static_cast<uint16_t*>(xn_dev.data());
    auto* q_bf = static_cast<uint16_t*>(q_dev.data());
    auto* k_bf = static_cast<uint16_t*>(k_dev.data());
    auto* v_bf = static_cast<uint16_t*>(v_dev.data());
    auto* attn_bf = static_cast<uint16_t*>(attn_dev.data());
    auto* act_bf = static_cast<uint16_t*>(act_dev.data());
    auto* gf32 = static_cast<float*>(gemm_f32_dev.data());

    for (int l = 0; l < vc::k_layers; ++l) {
        const std::byte* lb = streamer_.acquire_layer(w.storage, l, vc::k_layers, stage_slots,
                                                      w.layers_off, w.layer_stride_bytes, stream);
        const float* ln1_w = reinterpret_cast<const float*>(lb + w.layer.ln1_w);
        const float* ln1_b = reinterpret_cast<const float*>(lb + w.layer.ln1_b);
        const float* ln2_w = reinterpret_cast<const float*>(lb + w.layer.ln2_w);
        const float* ln2_b = reinterpret_cast<const float*>(lb + w.layer.ln2_b);
        const float* q_b = reinterpret_cast<const float*>(lb + w.layer.q_b);
        const float* k_b = reinterpret_cast<const float*>(lb + w.layer.k_b);
        const float* v_b = reinterpret_cast<const float*>(lb + w.layer.v_b);
        const float* o_b = reinterpret_cast<const float*>(lb + w.layer.o_b);
        const float* up_b = reinterpret_cast<const float*>(lb + w.layer.up_b);
        const float* down_b = reinterpret_cast<const float*>(lb + w.layer.down_b);

        kernels::norm::layer_norm(reinterpret_cast<const __nv_bfloat16*>(x_bf), ln1_w, ln1_b, n,
                                  hidden, vc::k_norm_eps,
                                  reinterpret_cast<__nv_bfloat16*>(xn_bf), stream);

        gemm(xn_bf, hidden, lb + w.layer.q_w, hidden, gf32, true, n);
        vkern::bias_rope_from_f32(gf32, q_b, static_cast<const int32_t*>(pos_w_dev.data()),
                                  static_cast<const int32_t*>(pos_h_dev.data()), inv_freq, n,
                                  vc::k_heads, vc::k_head_dim, q_bf, stream);
        gemm(xn_bf, hidden, lb + w.layer.k_w, hidden, gf32, true, n);
        vkern::bias_rope_from_f32(gf32, k_b, static_cast<const int32_t*>(pos_w_dev.data()),
                                  static_cast<const int32_t*>(pos_h_dev.data()), inv_freq, n,
                                  vc::k_heads, vc::k_head_dim, k_bf, stream);
        gemm(xn_bf, hidden, lb + w.layer.v_w, hidden, gf32, true, n);
        vkern::bias_from_f32(gf32, v_b, v_bf, n, hidden, false, stream);

        const bool full = vc::is_full_attention_layer(l);
        vk::OnlineAttentionArgs aa{};
        aa.q = q_bf;
        aa.k = k_bf;
        aa.v = v_bf;
        aa.out = attn_bf;
        aa.seg_offsets = static_cast<const int32_t*>(full ? full_off_dev.data() : win_off_dev.data());
        aa.num_segments = full ? 1 : num_win_segs;
        aa.max_seg_len = full ? n : max_seg_len;
        aa.heads = vc::k_heads;
        aa.head_dim = vc::k_head_dim;
        aa.rows = n;
        aa.scale = attn_scale;
        vkern::online_attention(aa, stream);

        gemm(attn_bf, hidden, lb + w.layer.o_w, hidden, gf32, true, n);
        vkern::bias_residual_from_f32(gf32, o_b, x_bf, n, hidden, stream);

        kernels::norm::layer_norm(reinterpret_cast<const __nv_bfloat16*>(x_bf), ln2_w, ln2_b, n,
                                  hidden, vc::k_norm_eps,
                                  reinterpret_cast<__nv_bfloat16*>(xn_bf), stream);
        gemm(xn_bf, hidden, lb + w.layer.up_w, inter, gf32, true, n);
        vkern::bias_from_f32(gf32, up_b, act_bf, n, inter, true, stream);
        gemm(act_bf, inter, lb + w.layer.down_w, hidden, gf32, true, n);
        vkern::bias_residual_from_f32(gf32, down_b, x_bf, n, hidden, stream);
        streamer_.release_layer(w.storage, l, stream);
    }

    // Epilogue: unpermute to raster order, ln_post, 2x2 pixel shuffle, projector.
    std::byte* stage_base = static_cast<std::byte*>(stage_dev.data());
    const std::byte* eb = streamer_.acquire_epilogue(w.storage, vc::k_layers, stage_base,
                                                     w.epilogue_off, w.epilogue_bytes, stream);
    vkern::scatter_rows_bf16(x_bf, q_bf, static_cast<const int32_t*>(perm_dev.data()), n, hidden,
                             stream);
    kernels::norm::layer_norm(reinterpret_cast<const __nv_bfloat16*>(q_bf),
                              reinterpret_cast<const float*>(eb + w.epilogue.post_ln_w),
                              reinterpret_cast<const float*>(eb + w.epilogue.post_ln_b), n,
                              hidden, vc::k_norm_eps,
                              reinterpret_cast<__nv_bfloat16*>(xn_bf), stream);
    auto* merged_bf = static_cast<uint16_t*>(merged_dev.data());
    auto* mid1_bf = static_cast<uint16_t*>(mid1_dev.data());
    auto* mid2_bf = static_cast<uint16_t*>(mid2_dev.data());
    auto* out_bf = static_cast<uint16_t*>(out_dev.data());
    vkern::pixel_shuffle_2x2(xn_bf, merged_bf, grid_h, grid_w, hidden, stream);

    run_projector_mlp(eb, w, T, merged_bf, mid1_bf, mid2_bf, out_bf, blas_ws.data(),
                      blas_ws.bytes(), stream, facts_, paths_);
    streamer_.finish_epilogue(w.storage, stream);

    cuda::sync_setup(stream);
    last_encode_ms_ = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_start)
                          .count();
    last_tokens_ = T;
    last_grid_h_ = grid_h;
    last_grid_w_ = grid_w;
    last_workspace_bytes_ = stage_bytes;
    // Keep output buffer alive past the sync above; returned by move.
    return out_dev;
}

cuda::DeviceBuffer MuseVisionEncoder::project_merged(const std::uint16_t* merged_bf16_dev,
                                                     int tokens) {
    if (merged_bf16_dev == nullptr || tokens <= 0) {
        throw std::invalid_argument("MuseVisionEncoder::project_merged: invalid arguments");
    }
    const MuseVisionWeights& w = weights_;
    Stream stream = stream_;
    cuda::DeviceBuffer eb_dev;
    const std::byte* eb = nullptr;
    if (w.is_resident()) {
        eb = w.storage.resident_base() + w.epilogue_off;
    } else {
        eb_dev = cuda::DeviceBuffer(w.epilogue_bytes);
        CUDA_CHECK(cudaMemcpyAsync(eb_dev.data(), w.storage.host_base() + w.epilogue_off,
                                   w.epilogue_bytes, cudaMemcpyHostToDevice, stream));
        eb = static_cast<const std::byte*>(eb_dev.data());
    }
    const std::size_t T = static_cast<std::size_t>(tokens);
    cuda::DeviceBuffer mid1_dev(T * vc::k_projector_hidden * sizeof(uint16_t));
    cuda::DeviceBuffer mid2_dev(T * vc::k_projector_hidden * sizeof(uint16_t));
    cuda::DeviceBuffer out_dev(T * vc::k_out_hidden * sizeof(uint16_t));
    cuda::DeviceBuffer blas_ws(vision_host::k_blas_ws_bytes);
    run_projector_mlp(eb, w, tokens, const_cast<uint16_t*>(merged_bf16_dev),
                      static_cast<uint16_t*>(mid1_dev.data()),
                      static_cast<uint16_t*>(mid2_dev.data()),
                      static_cast<uint16_t*>(out_dev.data()), blas_ws.data(), blas_ws.bytes(),
                      stream, facts_, paths_);
    cuda::sync_setup(stream);
    return out_dev;
}

}  // namespace seppia::models::muse_glimmer
