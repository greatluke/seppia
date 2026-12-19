#pragma once

#include "core/memory.h"
#include "core/stream.h"
#include "models/common/vision.h"
#include "models/muse_glimmer/vision_config.h"
#include "models/muse_glimmer/vision_processor.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace seppia::models::muse_glimmer {

namespace vision_cfg = muse_glimmer::vision_cfg;

struct MuseVisionConfig {
    int layers = vision_cfg::k_layers;
    int hidden = vision_cfg::k_hidden;
    int inter = vision_cfg::k_inter;
    int heads = vision_cfg::k_heads;
    int head_dim = vision_cfg::k_head_dim;
    int patch_px = vision_cfg::k_patch_px;
    int merge_size = vision_cfg::k_merge;
    int pos_grid = vision_cfg::k_pos_grid;
    int merged = vision_cfg::k_merged;
    int projector_hidden = vision_cfg::k_projector_hidden;
    int out_hidden = vision_cfg::k_out_hidden;
    int max_tokens = vision_cfg::k_max_image_tokens;
    float norm_eps = vision_cfg::k_norm_eps;
    float rope_theta = vision_cfg::k_rope_theta;

    static constexpr MuseVisionConfig standard_50l() noexcept { return {}; }
    constexpr bool operator==(const MuseVisionConfig&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<MuseVisionConfig>);

struct MuseVisionGridInfo {
    int patch_px = vision_cfg::k_patch_px;
    int merge_size = vision_cfg::k_merge;
    int tile_px = vision_cfg::k_tile_px;
    int max_image_tokens = vision_cfg::k_max_image_tokens;
    int max_patches = vision_cfg::k_max_patches;
    int image_token_id = 200092;
    int video_token_id = 200091;
    float norm_mean = 0.5f;
    float norm_std = 0.5f;
};

constexpr MuseVisionGridInfo vision_grid_info() noexcept { return {}; }

struct VisionValidationReport {
    bool ok = false;
    std::filesystem::path path;
    std::string architecture;
    std::string projector_type;
    int embedding_length = 0;
    int feed_forward_length = 0;
    int block_count = 0;
    int head_count = 0;
    int projection_dim = 0;
    int patch_size = 0;
    int spatial_merge_size = 0;
    std::size_t tensor_count = 0;
    std::map<weights::Storage, std::size_t> storage_counts;
    std::vector<std::string> missing;
    std::vector<std::string> unexpected;
    std::vector<std::string> shape_errors;
    std::vector<std::string> dtype_errors;
    std::vector<std::string> metadata_errors;

    bool inventory_ok() const noexcept {
        return missing.empty() && unexpected.empty() && shape_errors.empty() &&
               dtype_errors.empty() && metadata_errors.empty();
    }
};

// Header/metadata/tensor inventory validation against the exact 810-tensor
// Muse-Glimmer 1.5 mmproj map. Never reads tensor bodies or allocates device memory.
VisionValidationReport validate_vision_mmproj(const std::filesystem::path& path);

// Strong signature check: metadata projector_type == "muse-glimmer-1.5" plus the
// canonical tensor names/shapes (safe against other families' mmproj files).
bool is_muse_glimmer_mmproj(const std::filesystem::path& path) noexcept;

// Look for the Muse-Glimmer mmproj at `model_path` itself, next to it, or one parent
// up, preferring filenames that contain "mmproj" and validate as Muse-Glimmer.
std::optional<std::filesystem::path> find_muse_glimmer_mmproj(
    const std::filesystem::path& model_path);

struct VisionPrologueOffsets {
    std::size_t patch_w0 = 0;  // bf16 [hidden, patch_dim_padded] (temporal slab 0)
    std::size_t patch_w1 = 0;  // bf16 [hidden, patch_dim_padded] (temporal slab 1)
    std::size_t pos_table = 0;  // f32 [pos_embeddings, hidden]
    std::size_t pre_ln_w = 0;   // f32 [hidden]
    std::size_t pre_ln_b = 0;   // f32 [hidden]
    std::size_t inv_freq = 0;   // f32 [rope_freqs]
};

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;  // f32 [hidden]
    std::size_t ln1_b = 0;
    std::size_t ln2_w = 0;
    std::size_t ln2_b = 0;
    std::size_t q_w = 0;  // bf16 [hidden, hidden]
    std::size_t k_w = 0;
    std::size_t v_w = 0;
    std::size_t o_w = 0;
    std::size_t q_b = 0;  // f32 [hidden]
    std::size_t k_b = 0;
    std::size_t v_b = 0;
    std::size_t o_b = 0;
    std::size_t up_w = 0;  // bf16 [inter, hidden]
    std::size_t up_b = 0;  // f32 [inter]
    std::size_t down_w = 0;  // bf16 [hidden, inter]
    std::size_t down_b = 0;  // f32 [hidden]
};

struct VisionEpilogueOffsets {
    std::size_t post_ln_w = 0;  // f32 [hidden]
    std::size_t post_ln_b = 0;
    std::size_t mm0_w = 0;  // bf16 [projector_hidden, merged]
    std::size_t mm1_w = 0;  // bf16 [projector_hidden, projector_hidden]
    std::size_t mm2_w = 0;  // bf16 [out_hidden, projector_hidden]
};

struct MuseVisionWeights {
    gpu::VisionFormat format = gpu::VisionFormat::bf16;
    MuseVisionConfig config{};
    vision_host::WeightStorage storage;
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
    std::size_t prologue_off = 0;
    std::size_t prologue_bytes = 0;
    std::size_t layers_off = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t epilogue_off = 0;
    std::size_t epilogue_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t quantized_source_bytes = 0;

    bool is_resident() const noexcept { return storage.is_resident(); }
    std::size_t host_bytes() const noexcept { return is_resident() ? 0 : total_bytes; }
};

// Load and dequantize the full mmproj into BF16 (format must be bf16 or auto_pick
// which resolves to bf16). Supports Q4_1, Q8_0, Q4_K, F32 and BF16 source tensors
// via model::dequant_row_f32. When allow_resident is true the host copy is promoted
// to device and released; otherwise it stays host-side for LayerStreamer streaming.
MuseVisionWeights load_vision_weights(const std::filesystem::path& path,
                                      const gpu::Facts& facts, const gpu::Paths& paths,
                                      gpu::VisionFormat format, Stream stream,
                                      bool allow_resident = true,
                                      MuseVisionConfig config = MuseVisionConfig{});

class MuseVisionEncoder {
  public:
    MuseVisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                      const gpu::Paths& paths, Stream stream, bool allow_resident = true,
                      gpu::VisionFormat format = gpu::VisionFormat::bf16,
                      MuseVisionConfig config = MuseVisionConfig{});
    ~MuseVisionEncoder() noexcept = default;

    MuseVisionEncoder(const MuseVisionEncoder&) = delete;
    MuseVisionEncoder& operator=(const MuseVisionEncoder&) = delete;

    // Encodes one still RGB image (interleaved uint8, HWC). Preprocesses with HF
    // smart_resize/LANCZOS/normalize/patchify, runs the 50-layer vision tower and
    // 3-layer projector, returns BF16 rows [last_tokens(), out_hidden] on device.
    cuda::DeviceBuffer encode(const std::uint8_t* rgb, int height_px, int width_px);

    // Same, starting from HF-layout pixel_values [grid_h*grid_w, 1176] in float32
    // (e.g. produced by vision::preprocess_image / patchify).
    cuda::DeviceBuffer encode_patches(const float* patches, int grid_h, int grid_w);

    // Runs only the epilogue projector (fc1 6144->4096 GELU -> fc2 4096->4096 GELU
    // -> projection 4096->6656 -> weightless RMSNorm 1e-5) on device BF16 rows
    // [tokens, 6144]. Returns BF16 rows [tokens, 6656]. Useful for tests and for
    // reusing the projector on cached pixel-shuffled features.
    cuda::DeviceBuffer project_merged(const std::uint16_t* merged_bf16_dev, int tokens);

    const MuseVisionConfig& config() const noexcept { return weights_.config; }
    gpu::VisionFormat format() const noexcept { return weights_.format; }
    bool is_resident() const noexcept { return weights_.is_resident(); }
    std::size_t host_bytes() const noexcept { return weights_.host_bytes(); }
    std::size_t weight_bytes() const noexcept { return weights_.total_bytes; }
    int max_tokens() const noexcept { return weights_.config.max_tokens; }
    int max_patches() const noexcept {
        return weights_.config.max_tokens * weights_.config.merge_size * weights_.config.merge_size;
    }
    double last_encode_ms() const noexcept { return last_encode_ms_; }
    int last_tokens() const noexcept { return last_tokens_; }
    int last_grid_h() const noexcept { return last_grid_h_; }
    int last_grid_w() const noexcept { return last_grid_w_; }
    std::size_t last_peak_workspace_bytes() const noexcept { return last_workspace_bytes_; }

    static std::pair<int, int> smart_resize(int height_px, int width_px,
                                            int max_tokens = vision_cfg::k_max_image_tokens) {
        return vision::smart_resize(height_px, width_px, vision_cfg::k_patch_px,
                                    vision_cfg::k_merge, max_tokens);
    }

  private:
    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    MuseVisionWeights weights_;
    vision_host::LayerStreamer streamer_;
    double last_encode_ms_ = 0.0;
    int last_tokens_ = 0;
    int last_grid_h_ = 0;
    int last_grid_w_ = 0;
    std::size_t last_workspace_bytes_ = 0;
};

}  // namespace seppia::models::muse_glimmer
