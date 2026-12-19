# Muse-Glimmer 1.5-30B vision tower + projector (Phase 2)

Owner files (new; CMake integration is intentionally left to the integrator):

- `src/models/muse_glimmer/vision_config.h` — fixed geometry constants and
  full-attention layer schedule (`3,7,...,47,49`).
- `src/models/muse_glimmer/vision_processor.h/.cpp` — CPU preprocessing matching HF
  `MuseGlimmerImageProcessor`: HF `smart_resize` (including CPython set-order tie
  behavior), torchvision>=0.27 CPU uint8 LANCZOS antialias path (two int16-weight
  passes with per-axis precision and intermediate uint8 clamp), normalize
  `(x-127.5)/127.5`, still patchify `(temporal,channel,ph,pw)` = 1176, HF window
  ordering and 1-based position ids, white-background alpha helper.
- `src/models/muse_glimmer/vision.h` — public API: `VisionValidationReport`,
  `validate_vision_mmproj`, `is_muse_glimmer_mmproj`, `find_muse_glimmer_mmproj`,
  `MuseVisionWeights`, `load_vision_weights`, `MuseVisionEncoder`
  (`encode(rgb,H,W)`, `encode_patches`, `project_merged`), grid constants.
- `src/models/muse_glimmer/vision.cpp` — mmproj inventory (810 tensors) + host
  dequant to BF16 (`model::dequant_row_f32` for Q4_1/Q8_0/Q4_K, plus F32/F16/BF16),
  resident or `WeightStorage`/`LayerStreamer` streaming, full 50-layer encode and
  projector epilogue.
- `src/models/muse_glimmer/vision_kernels.h/.cu` — CUDA kernels: online-softmax
  non-causal per-segment attention (one warp/query, head_dim=96), bias+interleaved
  2D RoPE from f32 GEMM output, bias/GELU/residual fusion, patch-embed slab sum +
  HF bilinear position interpolation, row gather/scatter permutation, 2x2 channel-
  major pixel shuffle.

## Integration notes

- `encode()` returns BF16 `[n_tokens, 6656]` on the current stream with
  `n_tokens = (grid_h/2)*(grid_w/2)`, where `grid = (resized_px/14)`. It already
  includes the final **weightless RMSNorm(1e-5)** (`perception_emb_norm`). Do not
  apply text embedding norm to these rows, and do not apply it a second time.
- GGUF vision Q/K weights are already in interleaved NORM layout; the kernel
  implements the matching adjacent-pair RoPE directly (no load-time unpermute).
- HF rank-4 alpha is composited onto **WHITE**. Use
  `vision::convert_to_rgb_white(rgba,h,w,4)` (or the equivalent in `image.cpp`)
  instead of Seppia's checkerboard `AlphaBg::checkerboard` for Muse-Glimmer images.
- Preprocessing was verified bit-exact against the numpy reference mirror of HF
  `smart_resize` + torchvision>=0.27 uint8 LANCZOS on 40x40, 31x29, 56x84
  fixtures. HF tie policy is pinned (40x40 -> 28x28, 500x500 -> 476x476; llama.cpp
  mtmd picks larger token side on ties and differs there).
- Non-square position embedding lookup reproduces the literal HF call
  `get_vision_interpolation_indices_and_weights(grid_thw[:, [0,2,1]])` including
  its rectangular-grid flat-index permutation (verified by the 4x6 fixture exact
  match). llama.cpp 1.5 sets `swap_pos_wh=false`; check parity separately.
- HF window ordering is pinned: 64x64 -> 4 windows of 1024; 32x32 -> 1 window;
  33x33 -> segments 1024,32,32,1.
- Pathological size: `max_image_tokens=4096` merged tokens = 16384 patches
  (e.g. 1792x1792) is supported; BF16 weights are 3,849,152,768 bytes (3.585 GiB);
  peak encode workspace at max grid is ~1.5 GiB (resident total < 6 GiB).
  Measured resident encode: 896x896 (4096 patches/1024 tokens) ~0.58 s;
  1792x1792 (16384 patches/4096 tokens) ~5.0 s.
- Loader supports source Q4_1/Q8_0/Q4_K/F32/F16/BF16 -> BF16 only in phase 1.
  Other `gpu::VisionFormat` values throw. Video (temporal slab1 for distinct
  frames, `video_pool_factor=2` / 56px grid) is deferred; `encode_patches` assumes
  the still duplicated-frame layout.

## Numeric precision notes

- Individual kernels match the CPU/Python references essentially bitwise:
  `patch_embed_assemble` exact 192/192, `bias_rope_from_f32` exact 9216/9216,
  `online_attention` 18431/18432 (remaining 1 BF16 ULP = 3e-8), `pixel_shuffle`
  exact, projector vs CPU FP32 max_abs=0.053, cosine=0.9999965, relL2=0.0026.
- Full 50 layers use BF16 activations (matching HF BF16) and differ from the CPU
  FP32 reference by cosine 0.9988 / relL2 0.050 on the 28x28 fixture. The
  residual hidden state grows to rms ~1e3 by layer 49 (layer 45/49 ln2 weights
  reach rms 8-10); BF16 rounding perturbations are amplified by this high-gain
  residual tower. A BF16 Python reference differs from CPU FP32 by cosine
  ~0.9994, and our C++ matches the BF16 reference through layer 0 nearly
  bitwise. Keep this in mind for tight `max_abs<=2e-2` parity gates against F32
  engines; an FP32-activation mode would be the follow-up if required.

## How the tests were built/run (standalone, CMake untouched)

From the worktree root, after building base libs with
`cmake --preset sm120 -DSEPPIA_BUILD_TESTS=OFF -DSEPPIA_BUILD_CLI=OFF && cmake --build build/sm120 --target seppia_models_common_host seppia_gpu_cuda seppia_core_cuda seppia_kernels_blas seppia_kernels_norm seppia_gpu_host seppia_core_host seppia_kernels_common -j 12`:

```bash
OBJ=/tmp/opencode/mgv_build; mkdir -p $OBJ
INC="-Iinclude -Isrc -isystem third_party -isystem /opt/cuda/targets/x86_64-linux/include"
LIBS="-Lbuild/sm120 -Lbuild/sm120/third_party/spdlog -Wl,--start-group -lseppia_models_common_host -lseppia_gpu_host -lseppia_core_host -lseppia_kernels_norm -lseppia_kernels_blas -lseppia_gpu_cuda -lseppia_core_cuda -lseppia_kernels_common -lseppia_edit_host -lseppia_weights -lseppia_third_party_spdlog -Wl,--end-group -L/opt/cuda/lib64 -lcudart -lcublasLt -lcublas -ldl -lpthread"

g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror=switch -Werror=return-type $INC -c src/models/muse_glimmer/vision_processor.cpp -o $OBJ/vision_processor.o
g++ -std=c++20 -O3 -DNDEBUG -DSEPPIA_HAS_CUDA=1 -DSEPPIA_HAS_SM120A=1 -DSEPPIA_HAS_SM120F=1 $INC -isystem /opt/cuda/targets/x86_64-linux/include/cccl -c src/models/muse_glimmer/vision.cpp -o $OBJ/vision.o
g++ -std=c++20 -O3 -DNDEBUG -DSEPPIA_HAS_CUDA=1 $INC -isystem /opt/cuda/targets/x86_64-linux/include/cccl -c src/models/common/vision.cpp -o $OBJ/common_vision.o
nvcc -forward-unknown-to-host-compiler -DSEPPIA_HAS_CUDA=1 -Iinclude -Isrc -isystem third_party -isystem /opt/cuda/targets/x86_64-linux/include -O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_120,code=[compute_120,sm_120] -x cu -c src/models/muse_glimmer/vision_kernels.cu -o $OBJ/vision_kernels.o

g++ -std=c++20 -O2 -DSEPPIA_HAS_CUDA=1 -Iinclude -Isrc -Itests/common $INC \
  tests/cpu/models_muse_glimmer_vision.cpp $OBJ/vision.o $OBJ/vision_processor.o \
  $OBJ/vision_kernels.o $OBJ/common_vision.o $LIBS -o $OBJ/test_vision_cpu
$OBJ/test_vision_cpu

g++ -std=c++20 -O3 -DNDEBUG -DSEPPIA_HAS_CUDA=1 -Iinclude -Isrc -Itests/common $INC \
  tests/muse_glimmer/vision/test_vision_gpu.cpp $OBJ/vision.o $OBJ/vision_processor.o \
  $OBJ/vision_kernels.o $OBJ/common_vision.o $LIBS -o $OBJ/test_vision_gpu
$OBJ/test_vision_gpu
```

Regenerate fixtures: `python tests/muse_glimmer/vision/generate_fixtures.py` and
`python tests/muse_glimmer/vision/reference_mmproj_f32.py`.
