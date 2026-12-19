#pragma once

#include "models/muse_glimmer/vision_config.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace seppia::models::muse_glimmer::vision {

// HF `smart_resize(height, width, patch_size=patch_px*merge, max_tokens=max_tokens)`.
// Returns the resized pixel size `(target_height, target_width)` which is always a
// multiple of `patch_px * merge`. Reproduces the Python reference exactly, including
// the CPython small-set candidate iteration order that decides exact tie cases.
std::pair<int, int> smart_resize(int height_px, int width_px,
                                 int patch_px = vision_cfg::k_patch_px,
                                 int merge = vision_cfg::k_merge,
                                 int max_tokens = vision_cfg::k_max_image_tokens);

// Same as HF `get_number_of_image_patches`: (H/14)*(W/14) for the resized target.
int num_patches_for_image(int height_px, int width_px,
                          int patch_px = vision_cfg::k_patch_px,
                          int merge = vision_cfg::k_merge,
                          int max_tokens = vision_cfg::k_max_image_tokens);

// Separable Lanczos-3 antialiased resize (torchvision/PyTorch float semantics).
// Input: interleaved RGB uint8 [height_px, width_px, 3].
// Output: interleaved RGB float32 [out_height_px, out_width_px, 3] clamped to [0,255].
std::vector<float> resize_lanczos_rgb_f32(const std::uint8_t* rgb, int height_px, int width_px,
                                          int out_height_px, int out_width_px);

// Reproduces HF's actual CPU uint8 torchvision>=0.27 LANCZOS path: PyTorch
// antialias weights quantized to int16 with per-axis precision selection, two
// separable passes (horizontal W first, then vertical H), intermediate uint8
// clamp+round between passes. Used by preprocess_image.
std::vector<std::uint8_t> resize_lanczos_rgb_u8(const std::uint8_t* rgb, int height_px,
                                                int width_px, int out_height_px,
                                                int out_width_px);

// HF alpha handling for still inputs: RGBA is composited onto opaque WHITE
// (not checkerboard); grayscale is replicated to RGB; LA replicates gray after
// white compositing. `channels` may be 1, 2 (gray+alpha), 3, or 4.
std::vector<std::uint8_t> convert_to_rgb_white(const std::uint8_t* pixels, int height_px,
                                               int width_px, int channels);

// Normalize uint8 RGB HWC with HF fused rescale+normalize: (x - 127.5) / 127.5.
std::vector<float> normalize_rgb_u8(const std::uint8_t* rgb, int height_px, int width_px);

// Patchify normalized RGB float [H, W, 3] into HF `pixel_values` layout
// [grid_h*grid_w, temporal(2)*channel(3)*patch(14)*patch(14)] flattened
// (temporal, channel, ph, pw). Stills duplicate the single frame on both temporal slabs.
std::vector<float> patchify(const float* rgb_norm, int height_px, int width_px,
                            int patch_px = vision_cfg::k_patch_px,
                            int temporal_patch = vision_cfg::k_temporal);

// HF get_vision_window_index order for one still image grid (window = 32x32
// patches = 448px). `perm[new_pos] = original_raster_patch_index`, grouped by
// window-row (outer), window-col, local-row, local-col; `seg_lens` holds each
// non-empty window's token count (exact multiples of 32 add an empty padded band
// in HF which is dropped, so 64x64 -> four 1024-token windows, 32x32 -> one).
void window_order(int grid_h, int grid_w, std::vector<std::int32_t>& perm,
                  std::vector<std::int32_t>& seg_lens);

struct PreprocessedImage {
    int orig_height_px = 0;
    int orig_width_px = 0;
    int target_height_px = 0;  // resized pixel height (multiple of 28)
    int target_width_px = 0;
    int grid_h = 0;  // target_height_px / 14
    int grid_w = 0;  // target_width_px / 14
    int num_patches = 0;  // grid_h * grid_w
    std::vector<float> patches;  // [num_patches, 1176]

    int merged_h() const noexcept { return grid_h / vision_cfg::k_merge; }
    int merged_w() const noexcept { return grid_w / vision_cfg::k_merge; }
    int tokens() const noexcept { return merged_h() * merged_w(); }
};

// Full HF MuseGlimmerImageProcessor preprocessing for one still RGB image.
PreprocessedImage preprocess_image(const std::uint8_t* rgb, int height_px, int width_px,
                                   int max_tokens = vision_cfg::k_max_image_tokens);

}  // namespace seppia::models::muse_glimmer::vision
