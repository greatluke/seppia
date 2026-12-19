#pragma once

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "models/common/nvfp4_reorder.h"
#include "seppia/weights.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::dflash2 {

inline std::optional<std::string> gguf_tensor_name(std::string_view canonical) {
    static constexpr std::pair<std::string_view, std::string_view> k_top_level[] = {
        {"fc.weight", "fc.weight"},
        {"hidden_norm.weight", "enc.output_norm.weight"},
        {"norm.weight", "output_norm.weight"},
        {"candidate_selector.hidden_projection.weight", "selector_hidden.weight"},
        {"candidate_selector.predecessor_codebook", "selector_predecessor.weight"},
        {"candidate_selector.successor_codebook", "selector_successor.weight"},
    };
    for (const auto& [hf, gguf] : k_top_level) {
        if (canonical == hf) return std::string(gguf);
    }

    constexpr std::string_view k_layer_prefix = "layers.";
    if (!canonical.starts_with(k_layer_prefix)) return std::nullopt;
    std::size_t pos = k_layer_prefix.size();
    const std::size_t digits_begin = pos;
    while (pos < canonical.size() && canonical[pos] >= '0' && canonical[pos] <= '9') ++pos;
    if (pos == digits_begin || pos >= canonical.size() || canonical[pos] != '.') return std::nullopt;
    const std::string_view layer = canonical.substr(digits_begin, pos - digits_begin);
    const std::string_view suffix = canonical.substr(pos + 1);
    static constexpr std::pair<std::string_view, std::string_view> k_layer_suffixes[] = {
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "ffn_norm.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
        {"attention_conv.base_kernel", "attn_conv_base"},
        {"attention_conv.kernel_projection.weight", "attn_conv_proj.weight"},
        {"mlp_conv.base_kernel", "ffn_conv_base"},
        {"mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight"},
    };
    for (const auto& [hf, gguf] : k_layer_suffixes) {
        if (suffix == hf) {
            std::string out("blk.");
            out.append(layer);
            out.push_back('.');
            out.append(gguf);
            return out;
        }
    }
    return std::nullopt;
}

inline const checkpoint::TensorInfo* find_checkpoint_tensor(const checkpoint::Bundle& bundle,
                                                             std::string_view canonical) {
    if (const auto* t = bundle.find(canonical)) return t;
    const std::string prefixed = "model." + std::string(canonical);
    if (const auto* t = bundle.find(prefixed)) return t;
    if (canonical == "fc.weight") {
        if (const auto* t = bundle.find("encoder.fc.weight")) return t;
    } else if (canonical == "hidden_norm.weight") {
        if (const auto* t = bundle.find("encoder.output_norm_enc.weight")) return t;
    }
    std::string_view base = canonical;
    constexpr std::string_view k_model_prefix = "model.";
    if (base.starts_with(k_model_prefix)) base.remove_prefix(k_model_prefix.size());
    if (const std::optional<std::string> alias = gguf_tensor_name(base)) {
        if (const auto* t = bundle.find(*alias)) return t;
    }
    return nullptr;
}

inline const checkpoint::TensorInfo& require_checkpoint_tensor(const checkpoint::Bundle& bundle,
                                                                std::string_view canonical) {
    if (const auto* t = find_checkpoint_tensor(bundle, canonical)) return *t;
    std::string msg = "dflash2: missing required tensor ";
    msg.append(canonical);
    if (const std::optional<std::string> alias = gguf_tensor_name(canonical)) {
        msg += " (or alias " + *alias + ")";
    }
    throw std::runtime_error(msg);
}

inline bool checkpoint_shape_matches(const checkpoint::TensorInfo& info,
                                      std::initializer_list<int64_t> logical_shape) {
    if (info.shape.size() != logical_shape.size()) return false;
    const std::vector<int64_t> expected(logical_shape);
    const bool reverse = info.source_container == weights::Container::gguf;
    std::size_t i = 0;
    for (int64_t want : expected) {
        const std::size_t src = reverse ? (expected.size() - 1u - i) : i;
        if (info.shape[src] != want) return false;
        ++i;
    }
    return true;
}

inline std::string shape_string(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out.push_back(']');
    return out;
}

inline void check_checkpoint_shape(const checkpoint::TensorInfo& info,
                                   std::initializer_list<int64_t> logical_shape,
                                   std::string_view canonical) {
    if (checkpoint_shape_matches(info, logical_shape)) return;
    const std::vector<int64_t> expected(logical_shape);
    throw std::runtime_error("dflash2: tensor shape mismatch for '" + std::string(canonical) +
                             "' (source '" + info.name + "', expected logical " +
                             shape_string(expected) + (info.source_container == weights::Container::gguf
                                                            ? " with GGUF reversed order"
                                                            : "") +
                             ", got " + shape_string(info.shape) + ")");
}

inline std::size_t checkpoint_row_bytes(weights::Storage storage, int cols, const char* what) {
    if (cols <= 0) throw std::runtime_error(std::string(what) + ": non-positive column count");
    const std::optional<std::size_t> bytes =
        weights::storage_bytes(storage, static_cast<std::size_t>(cols), 1);
    if (!bytes.has_value() || *bytes == 0) {
        throw std::runtime_error(std::string(what) + ": row width " + std::to_string(cols) +
                                 " incompatible with storage type");
    }
    return *bytes;
}

inline void validate_checkpoint_matrix_bytes(const checkpoint::TensorInfo& info, int total_rows,
                                             int cols, const char* what) {
    if (total_rows <= 0 || cols <= 0) {
        throw std::runtime_error(std::string(what) + ": invalid matrix dimensions");
    }
    const std::size_t row_bytes = checkpoint_row_bytes(info.storage, cols, what);
    const std::size_t expected = row_bytes * static_cast<std::size_t>(total_rows);
    if (info.bytes != expected) {
        throw std::runtime_error(std::string(what) + ": tensor '" + info.name +
                                 "' byte size mismatch (expected " +
                                 std::to_string(expected) + ", got " +
                                 std::to_string(info.bytes) + ")");
    }
    if (info.data == nullptr) {
        throw std::runtime_error(std::string(what) + ": tensor '" + info.name +
                                 "' has no mapped data");
    }
}

inline void convert_checkpoint_rows_to_bf16(const checkpoint::TensorInfo& info, int total_rows,
                                            int cols, int row_offset, int row_count,
                                            uint16_t* out) {
    validate_checkpoint_matrix_bytes(info, total_rows, cols, "dflash2");
    SEPPIA_CHECK(row_offset >= 0 && row_count > 0 && row_offset + row_count <= total_rows,
                 "dflash2: source row range out of bounds");
    SEPPIA_CHECK(out != nullptr, "dflash2: null bf16 destination");
    const std::size_t row_bytes = checkpoint_row_bytes(info.storage, cols, "dflash2");
    const auto* src = static_cast<const std::byte*>(info.data);
    if (info.storage == weights::Storage::bf16) {
        std::memcpy(out, src + static_cast<std::size_t>(row_offset) * row_bytes,
                    static_cast<std::size_t>(row_count) * row_bytes);
        return;
    }

    std::vector<float> f32_row;
    const bool quantized = info.storage != weights::Storage::f32 &&
                           info.storage != weights::Storage::f16;
    if (quantized) f32_row.resize(static_cast<std::size_t>(cols));

    for (int r = 0; r < row_count; ++r) {
        const std::byte* row =
            src + static_cast<std::size_t>(row_offset + r) * row_bytes;
        uint16_t* dst = out + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
        if (info.storage == weights::Storage::f32) {
            const auto* values = reinterpret_cast<const float*>(row);
            for (int c = 0; c < cols; ++c) {
                dst[c] = f32_to_bf16(values[c]);
            }
        } else if (info.storage == weights::Storage::f16) {
            const auto* values = reinterpret_cast<const uint16_t*>(row);
            for (int c = 0; c < cols; ++c) {
                dst[c] = f32_to_bf16(f16_to_f32(values[c]));
            }
        } else {
            model::dequant_row_f32(info.storage, row, cols, f32_row.data());
            for (int c = 0; c < cols; ++c) {
                dst[c] = f32_to_bf16(f32_row[static_cast<std::size_t>(c)]);
            }
        }
    }
}

}
