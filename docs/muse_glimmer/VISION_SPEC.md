# Muse-Glimmer 1.5-30B vision encoder — exact spec (Phase 2)

Status: verified against the released config/processor artifacts and actual source on
2026-12-19.  "Verified" = read from the cited source or the local GGUF.  "Unresolved" is
marked explicitly.

## Sources

HF Transformers `main` at commit `71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405`
(2026-12-18):

- `src/transformers/models/muse_glimmer/modeling_muse_glimmer.py`
  <https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py>
- `image_processing_muse_glimmer.py`
  <https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/models/muse_glimmer/image_processing_muse_glimmer.py>
- `processing_muse_glimmer.py`
  <https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/models/muse_glimmer/processing_muse_glimmer.py>
- `video_processing_muse_glimmer.py`
  <https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/models/muse_glimmer/video_processing_muse_glimmer.py>
- `configuration_muse_glimmer.py`
- `vision_utils.py`
  <https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/vision_utils.py>
- `image_processing_backends.py`, `image_transforms.py`

llama.cpp `master` at commit `f35cbcac1201cf73000ad5ad808ee16d8b1e87ed`
(2026-12-19):

- `tools/mtmd/models/muse-glimmer.cpp`
  <https://github.com/ggml-org/llama.cpp/blob/f35cbcac1201cf73000ad5ad808ee16d8b1e87ed/tools/mtmd/models/muse-glimmer.cpp>
- `tools/mtmd/mtmd-image.cpp`, `tools/mtmd/mtmd-graph.cpp`,
  `tools/mtmd/mtmd-subcontext.cpp`, `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/mtmd.cpp`
- `conversion/muse_glimmer.py`

PyTorch/torchvision `main` (for resize semantics):

- `aten/src/ATen/native/cpu/UpSampleKernel.cpp` (`HelperInterpLanczos`, int16 uint8 path)
- `aten/src/ATen/native/UpSample.h` (`area_pixel_compute_scale`)
- `torchvision/transforms/v2/functional/_geometry.py` (`resize_image`)

Released artifacts: `docs/muse_glimmer/reference_artifacts/config.json`,
`processor_config.json`, and local
`/mnt/avd/seppia/models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.

---

## 1. Preprocessing (input image → `pixel_values`)

### 1.1 Conversion to RGB / alpha

`MuseGlimmerImageProcessor` inherits `TorchvisionBackend`; for PIL inputs it calls
`convert_to_rgb_pil(image, return_numpy=True)` (`image_transforms.py::convert_to_rgb`).
**RGBA is composited onto opaque WHITE, not onto a checkerboard**:

```python
# image_transforms.py::convert_to_rgb (PIL branch)
if has_alpha:
    image = image.convert("RGBA")
    background = PIL.Image.new("RGBA", image.size, (255, 255, 255, 255))
    image_rgb = PIL.Image.alpha_composite(background, image).convert("RGB")
else:
    image_rgb = image.convert("RGB")
```

For numpy/torch RGBA inputs, the same function uses
`alpha = image[..., 3:4] / 255; composite = alpha * RGB + (1-alpha) * 255` then
`np.round(...)` (integer dtypes).  Grayscale is replicated to 3 channels.
Seppia's `image.cpp::composite_to_rgb` checkerboard alpha behavior is **not** HF
parity for RGBA fixtures.

### 1.2 `smart_resize`

HF `image_processing_muse_glimmer.py::smart_resize` (patch size passed is
`patch_size * merge_size = 14 * 2 = 28`, `max_tokens = max_image_tokens = 4096`):

```python
ideal_h = H / patch_size            # patch_size = 28 here
ideal_w = W / patch_size
ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
if ideal_h * ideal_w > max_tokens:
    ideal_h = (max_tokens / ratio) ** 0.5
    ideal_w = ideal_h * ratio
candidates = list(set(itertools.product(
    [math.floor(ideal_h), math.ceil(ideal_h)],
    [math.floor(ideal_w), math.ceil(ideal_w)])))
candidates = [(ph, pw) for ph, pw in candidates
              if ph >= 1 and pw >= 1 and ph * pw <= max_tokens]
if not candidates:
    candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - H / W))
return ph * 28, pw * 28
```

Exact consequences:

- Returned size is `(target_h, target_w)` in pixels, multiples of 28.  Raw patch
  grid is `(gh, gw) = (target_h/14, target_w/14) = (2*ph, 2*pw)`; merged LLM tokens
  = `ph*pw <= 4096`, raw patches `<= 16384`.  Processor output `image_grid_thw` is
  `[[1, gh, gw]]` (temporal, height, width in **patches**, not merged tokens).
- **Tie behavior (important):** two candidates can have exactly equal aspect-ratio
  error (`abs(ph/pw - H/W)`), most commonly square images where both
  `(floor,floor)` and `(ceil,ceil)` have error 0.  HF takes `min` over
  `list(set(itertools.product(...)))`; CPython 3.12 set iteration order makes it
  pick **floor** for some sizes and **ceil** for others, deterministically for a
  given Python build.  Verified golden values with minenv Python 3.12.4:
  `40x40 -> 28x28`, `29x29 -> 28x28`, `100x100 -> 112x112`,
  `150x150 -> 168x168`, `300x300 -> 280x280`, `500x500 -> 476x476`,
  `896x896 -> 896x896`, `2048x2048 -> 1792x1792`.
- **llama.cpp differs on ties.** `mtmd-image.cpp::muse_glimmer_grid_size` loops
  candidates in deterministic order and breaks exact ties by preferring the larger
  token count: `if (d == best_d && n_tokens > best_n_tokens)`.  It therefore
  returns `56x56` for `40x40`/`29x29` and `504x504` for `500x500` where HF returns
  `28x28` and `476x476`.  On non-tie sizes the two agree (e.g. `320x80 -> 336x84`,
  `896x896 -> 896x896`, `3000x1000 -> 3024x1008`).  Pin Seppia against whichever
  reference (HF processor vs llama.cpp mtmd) you claim parity with; do not assume
  they are bit-identical for all sizes.
- llama.cpp also uses `std::lround` in the no-candidate fallback while HF uses
  Python `round` (half-even); only reachable for degenerate sizes (e.g. extreme
  aspect/cap combinations).

### 1.3 LANCZOS resize

HF `MuseGlimmerImageProcessor(TorchvisionBackend)`, `resample = 1
(PILImageResampling.LANCZOS)`, calls:

```python
tvF.resize(image, (resized_h, resized_w),
           interpolation=tvF.InterpolationMode.LANCZOS, antialias=True)
```

on a CHW **uint8** tensor (CPU).  Facts:

- **torchvision >= 0.27 is required** for `LANCZOS`; in `TorchvisionBackend.resize`,
  if torchvision < 0.27 or tensor is non-CPU it logs a warning and silently falls
  back to `InterpolationMode.BICUBIC` (`image_processing_backends.py` lines
  ~260-285).  Generate HF goldens with torchvision >= 0.27 and CPU image tensors.
- `resize_image` sets `align_corners = False` for LANCZOS and requires
  `antialias=True`.
- PyTorch `HelperInterpLanczos` (`UpSampleKernel.cpp`):
  - `interp_size = 6`, filter `sinc(x) * sinc(x/3)` for `|x| < 3`, else 0,
    `sinc(x) = sin(pi*x)/(pi*x)` (0 -> 1).
  - separable: horizontal (W) pass first, then vertical (H) pass, each 1D pass
    independently normalized to weights summing to 1.
  - scale `s = in_size / out_size`; for antialias `support = (3*s)` if `s >= 1`
    else `3`; `invscale = 1/s` if `s >= 1` else 1.
  - per output `i`: `center = s*(i+0.5)`,
    `xmin = max(int(center - support + 0.5), 0)`,
    `xmax = min(int(center + support + 0.5), in_size)`,
    weight at input `j` = normalized `kernel((j + xmin - center + 0.5) * invscale)`.
  - CPU uint8 goes through the native integer path: weights are rescaled to `int16`
    with precision bits chosen from the max weight (`_convert_weights_to_int16`),
    each pass accumulates `1 << (prec-1) + sum(pixel * i16_weight)` and outputs
    `clamp(acc >> prec, 0, 255)`; the horizontal pass is rounded to uint8 before
    the vertical pass.  Float inputs use float accumulation and `.round_()` after
    both passes.
- llama.cpp `mtmd-image.cpp::resize_pillow` implements a separate Pillow-compatible
  fixed-point (`22` fractional bits, `int32` weights) separable Lanczos-3 with
  support 3 * scale and edge handling; it is **not** bit-identical to PyTorch's
  uint8 int16 path.  For tolerance-based parity vs HF use float32/rounding
  tolerance, or compare each implementation to its own golden.
- Downsampling and upsampling both use the same filter; no crop/padding (HF
  stretches to the exact `smart_resize` target).

### 1.4 Rescale + normalize

`processor_config.json` has `rescale_factor = 1/255`, `image_mean = image_std =
[0.5, 0.5, 0.5]` (class default is ImageNet mean/std, **overridden by the released
processor config**).  `TorchvisionBackend.rescale_and_normalize` fuses rescale +
normalize: `mean' = std' = 0.5 / 0.00392156862745098 = 127.5`, then
`tvF.normalize(x.to(float32), mean', std')` = `(x - 127.5) / 127.5`
(algebraically `2*x/255 - 1`, computed as one float32 subtract/divide).

### 1.5 Patchify layout and temporal duplication

HF `image_processing_muse_glimmer.py::patchify` (still image):

```python
patches = images.view(B, C, grid_h, patch_size, grid_w, patch_size)
patches = patches.permute(0, 2, 4, 1, 3, 5)   # (B, grid_h, grid_w, C, ph, pw)
flat = patches.unsqueeze(3).expand(-1, -1, -1, temporal_patch_size, -1, -1, -1)
flat = flat.reshape(B, grid_h * grid_w,
                    temporal_patch_size * C * patch_size * patch_size)
```

- Still image: single frame duplicated across `temporal_patch_size = 2`; each row is
  `1176 = 2*3*14*14` floats.  Flat feature order is
  `(temporal, channel, patch_h, patch_w)`; for patch grid `(y, x)` raster (y outer),
  linear feature index `((t*3 + c)*14 + py)*14 + px`.
- Video (`video_processing_muse_glimmer.py::patchify`): pads `num_frames` to a
  multiple of 2 by repeating the last frame, groups frames into `grid_t =
  num_frames/2`; each temporal slab holds frame `2g` (t=0) and frame `2g+1` (t=1)
  for the same spatial patch.  `grid_thw = [grid_t, gh, gw]`.
- Processor outputs `pixel_values` `[sum(total_patches), 1176]` and
  `image_grid_thw` `[num_images, 3]` = `[1, gh, gw]` per still image.
- HF `MuseGlimmerVisionPatchEmbedder` applies a single `nn.Linear(1176, 1536,
  bias=False)`.  GGUF splits the weight by temporal slab into
  `v.patch_embd.weight` (t=0) and `v.patch_embd.weight.1` (t=1), both GGUF shape
  `[14,14,3,1536]` (ggml `ne0=pw, ne1=ph, ne2=C, ne3=out`), i.e. each memory copy
  is a `[1536, 588]` matrix in `in = c*196 + py*14 + px` order.  A still image
  therefore computes `(W0 + W1) * x`; llama.cpp `build_inp_temporal_merge` does
  `conv2d(W0, img) + conv2d(W1, img)` for `n_batch==1`, and for a 2-frame video
  pair `conv2d(W0, frame0) + conv2d(W1, frame1)`.

---

## 2. Patch embedder position embedding

HF `MuseGlimmerVisionPatchEmbedder.forward` (lines ~667-695):

```python
embeddings = self.patch_embedding(pixel_values)   # [N, 1536], no bias
interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
    grid_thw[:, [0, 2, 1]], num_grid_per_side=32, mode="bilinear",
    align_corners=False, spatial_merge_size=1, padding="zeros")
pos_embeds = (self.position_embedding_table(interp_indices) *
              interp_weights[:, :, None]).sum(1)
return embeddings + pos_embeds
```

`grid_thw` is `[t, gh, gw]`; it is **swapped to `[t, gw, gh]`** before calling the
generic helper (`self.spatial_merge_size = 1`, `self.num_grid_per_side = 32`).
The helper (`vision_utils.py::get_vision_interpolation_indices_and_weights` and
`_interpolation_axis_taps_weights`) for a row passed as `(t, H', W') = (t, gw, gh)`:

1. Per patch flat index `u` within a frame (`heights = gw`, `widths = gh`):
   `row = u // gh`, `col = u % gh` (for merge=1).
2. For each axis (`index` in `{row, col}`, `size` in `{gw, gh}`, `side=32`):
   - `src = (index + 0.5) * side / size - 0.5` (`align_corners=False`).
   - `fl = floor(src)`; taps `raw_taps = [fl, fl+1]`; clamped taps `clip(raw_taps, 0, 31)`.
   - weights `w = clip(1 - abs(src - raw_taps), 0, inf)`;
   - for `padding="zeros"`, zero any weight whose `raw_tap` is outside `[0,31]`.
3. 2D outer product: 4 taps per patch, flattened in row-then-col order:
   `indices = h_tap*32 + w_tap`, `weights = h_weight * w_weight`.
   (Here "h" = `row` axis sized to `gw`, "w" = `col` axis sized to `gh`.)
4. Table `position_embedding_table.weight` is `[1024, 1536]` row-major; GGUF
   `v.position_embd.weight` is `[1536,1024]` with same contiguous memory (ggml
   `ne0=1536`, so position index outer).

**Verified quirk:** because `pixel_values` rows are raster `y*gh + x` over
`(gh, gw)` but the helper is called with swapped dimensions `(t, gw, gh)`, the
helper decodes flat index as `row = u // gh, col = u % gh` and interpolates `row`
to extent `gw`, `col` to extent `gh`.  For square grids this is the ordinary
`table[y,x]` lookup; for non-square grids it permutes the lookup relative to
`(height,width)` raster (for `grid_thw=[1, gh=2, gw=4]`, flat token 1 (y=0,x=1)
decodes to helper row=0, col=1 on axes (height'=gw=4, width'=gh=2), whereas the
unswapped helper would decode y=0,x=1 on axes (height=2,width=4)).  Thus the 2×4
fixture has a distinct tap order from the naive `(y,x)` mapping.
Reproduce the exact helper call for HF parity and pin a **rectangular** image
fixture against both HF and llama.cpp mtmd.  llama.cpp
`tools/mtmd/models/muse-glimmer.cpp` has a `swap_pos_wh` conditional that is
`true` only for non-1.5 `PROJECTOR_TYPE_MUSE_GLIMMER` and `false` for
`MUSE_GLIMMER_1_5`, using `ggml_interpolate(..., BILINEAR)`; verify this on a
non-square fixture because it may not reproduce HF's swapped-grid flat order for
rectangular inputs.

`use_ij_pos_encoding = true` in the config is read by
`conversion/muse_glimmer.py` to choose `projector_type="muse-glimmer-1.5"` and
assert `video_compression_ratio == 4`; `modeling_muse_glimmer.py` does not branch
on it directly.

---

## 3. Vision layer schedule and attention segmentation

- 50 layers, hidden 1536, 16 heads × head_dim 96, FFN 8960, exact erf GELU,
  LayerNorm eps 1e-5 with weight+bias (`ln_pre`, `ln_post`, and per-layer
  `norm1`/`norm2`; `MuseGlimmerVisionEncoderLayer` hardcodes `eps=1e-5` for
  `norm1`/`norm2`, whereas `ln_pre`/`ln_post` use `config.layer_norm_eps`, both
  1e-5 in the released config).
- Full-attention layers (13): `[3,7,11,15,19,23,27,31,35,39,43,47,49]` (the final
  layer 49 is an extra full layer; 37 window layers are the rest).  HF
  `layer_types` list matches this exactly.  llama.cpp uses
  `is_global = (il == n_layer-1) || ((il+1) % 4 == 0)` with `n_layer=50`.
- Window size: `window_size = pos_emb_height * patch_size = 32*14 = 448` px; in
  `get_vision_window_index` `spatial_merge_size = 1` and `patch_size = 14`, so
  `window blocks = 448 // 1 // 14 = 32` patches per side (1024 patches/window).
- Full-attention `cu_seqlens`: `get_vision_cu_seqlens(grid_thw, merge_temporal=False)`
  = `[0, cumsum(repeat_interleave(h*w, t))]`; for a still image `[0, gh*gw]`.
  Every temporal group (`grid_t` dimension) is its own segment; video frames in
  the same temporal patch group (2 frames) are one segment.  Non-causal attention
  within each segment.
- Window-attention `window_index` / `cu_window_seqlens`
  (`get_vision_window_index`, spatial_merge_size=1):
  - For each grid entry `(t, h, w)` (in patches):
    `pad_h = 32 - (h % 32)`, `pad_w = 32 - (w % 32)`,
    `nwh = (h+pad_h)//32`, `nww = (w+pad_w)//32`;
    `index = arange(t*h*w).reshape(t,h,w)`; pad with `-100` to `(t, h+pad_h,
    w+pad_w)`; reshape `(t,nwh,32,nww,32)`; permute `(0,1,3,2,4)` →
    `(t, nwh*nww, 32, 32)`.
  - Window order: frame `t` outer, then window row `wy` outer / window col `wx`
    inner, then local row `ly` inner / local col `lx` innermost.  `window_index`
    is the surviving original raster indices (offset by previous entries/frames),
    skipping `-100` padded cells.  Order per window is local raster
    `ly*32 + lx`.
  - `seqlens = sum(valid mask over 32x32)`; `cu` appends
    `cumsum(seqlens)*1 + previous`; then `torch.unique_consecutive(cu)` removes
    zero-length duplicate boundaries.  Note `pad = 32 - (dim % 32)` gives a full
    32-patch padded band when the dimension is an exact multiple of 32; those
    windows have length 0 and drop out.  Verified: `[1,64,64]` -> 4 windows of
    1024 in order `(wy=0,wx=0), (0,1), (1,0), (1,1)`,
    `cu=[0,1024,2048,3072,4096]`; `[1,32,32]` -> 1 window `[0,1024]`.
  - HF applies `hidden = hidden[window_index]` **after** `ln_pre` (token-wise), and
    `position_ids = get_vision_position_ids(...).flip(-1)+1[window_index]`; after
    all 50 layers it restores raster order with
    `hidden = hidden[torch.argsort(window_index)]` before `ln_post` and pixel
    shuffle.
  - llama.cpp precomputes `muse_glimmer_sp_perm` / `inv_perm` with the same
    window loop in `mtmd-subcontext.cpp` (`win = pgrid = 32`, loops `wy,wx`
    then `hh,ww`), applies permutation after pos-embed, unpermutes after blocks,
    and builds a dense `[n_tok,n_tok]` block-diagonal mask for window layers
    (all-to-all within each window; full layers get `nullptr` mask).

### 3.1 Vision attention math (each layer)

```text
n = LayerNorm(x; ln1.weight, ln1.bias, eps=1e-5)          # per token
q = n @ wq^T + bq ; k = n @ wk^T + bk ; v = n @ wv^T + bv   # [T,1536], 16 heads x 96
# axial 2D RoPE on q,k (see §3.2)
scores = (q @ k^T) / sqrt(96)                               # per segment, non-causal
a = softmax_f32(scores) @ v                                 # over allowed segment tokens
o = a @ wo^T + bo                                           # wo [1536,1536], bo [1536]
x1 = x + o
m = fc2(GELU_exact(fc1(LayerNorm(x1; ln2.weight, ln2.bias, 1e-5))))
x2 = x1 + m                                                 # fc1 [8960,1536]+b, fc2 [1536,8960]+b
```

All linear layers in vision have bias (`nn.Linear` defaults), including
q/k/v/proj and MLP fc1/fc2; patch embedding linear and all projector linears are
`bias=False`.  GELU is `ACT2FN["gelu"] = erf` exact, not tanh approximation.
Attention scaling is `head_dim**-0.5 = 1/sqrt(96)`; there is no QK norm.  HF
eager path computes softmax in float32 and casts back to activation dtype.
Window layers split into windows using `cu_window_seqlens`; full layers split per
`cu_seqlens`.

### 3.2 Axial 2D RoPE (exact)

HF `MuseGlimmerVisionRotaryEmbedding`:

```text
head_dim = 96; spatial_dim = head_dim // 2 = 48
inv_freq[i] = 1 / 10000 ** ((2*i) / 48),  i = 0..23
position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1).flip(-1) + 1
  # get_vision_position_ids: per frame meshgrid(arange(gh), arange(gw), indexing='ij')
  # -> stack([hpos, wpos]); repeat for t frames; raster y-major
  # flip(-1)+1 => columns (wpos+1, hpos+1), 1-based per-frame coordinates
freqs = position_ids[..., None] * inv_freq        # [N, 2, 24]
flat = freqs.flatten(1)                           # [N, 48] = [w_freq(24), h_freq(24)]
recon = cat([flat, flat], dim=-1)                 # [N, 96]
cos = cos(recon); sin = sin(recon)
# position_ids indexed by window_index (same permutation as tokens)
q_embed = q * cos[:,None,:] + rotate_half(q) * sin[:,None,:]
```

- `rotate_half` pairs dims `d` and `d+48` (`[-x2,x1]`).  Recomposed cos/sin has
  `[w(24), h(24), w(24), h(24)]`, so dims 0..23 paired with 48..71 use **width+1**
  frequencies, dims 24..47 paired with 72..95 use **height+1** frequencies.
  Positions are per-frame patch coordinates, not global token/window indices, and
  are 1-based (`+1`).
- HF weight layout for vision `attn.q_proj`/`attn.k_proj` is rotate-half.  llama.cpp
  conversion `conversion/muse_glimmer.py` lines 124-126 applies
  `_unpermute_for_rope(data_torch, n_heads=16)` to both, producing NORM
  interleaved-pair GGUF tensors.  `tools/mtmd/models/muse-glimmer.cpp` then uses
  `build_rope_2d(ctx0, cur, pos_w, pos_h, 10000, interleave_freq=false)`:
  dims `[0,48)` rotated with `pos_w` (pos_w+1), dims `[48,96)` rotated with
  `pos_h` (pos_h+1), each with the same 24 frequencies and adjacent-pair NORM
  rotation.  `reference_phase2_vision.py::apply_rope_2d_llama_interleaved`
  verifies equality with HF rotate-half after converting the vector layout.
  **Loader implication:** GGUF vision tensors are already in NORM layout; do not
  unpermute them again.  If loading HF safetensors instead, either implement
  rotate-half RoPE or apply `_unpermute_for_rope` at load.

---

## 4. Post-encoder: `ln_post`, pixel shuffle, projector

### 4.1 `ln_post` and pixel shuffle

- Unpermute to raster order (or rely on token-wise `ln_post` commuting, but pixel
  shuffle requires raster order); apply `LayerNorm(ln_post.weight, ln_post.bias,
  eps=1e-5)`.
- `get_vision_pixel_shuffle_index(grid_thw, merge_size=2)` per grid entry
  `(frames, h, w)` in patches:
  - `perm = arange(h*w).reshape(h/2, 2, w/2, 2).permute(0,2,1,3).reshape(-1)`
    (outer block row, outer block col, inner row `ry`, inner col `rx`);
    for `frames > 1`, add per-frame offset `arange(frames)*h*w` and flatten; add
    global entry offset.  For `grid_thw=[1,gh,gw]` this is the raster 2×2 block
    gather order.
  - `hidden = hidden[perm]` then
    `.view(-1, 4, 1536).permute(0,2,1).reshape(-1, 6144)`:
    `out[block, c*4 + s] = hidden[perm[block*4 + s], c]` with `s` order
    TL, TR, BL, BR (`ry*2+rx`).  Feature channel dimension is **channel-major
    outer** (`c*4+s`), not patch-major.
- Input to projector is `[total_merged_tokens, 6144]` float/bf16.

### 4.2 Projector (`vision_adapter` + `vision_projection` + `perception_emb_norm`)

```text
h = GELU_exact(x @ fc1^T)          # fc1 [4096, 6144], no bias
h = GELU_exact(h @ fc2^T)          # fc2 [4096, 4096], no bias
h = h @ vision_projection^T        # [6656, 4096], no bias
out = weightless_RMSNorm(h, eps=1e-5)  # MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
```

- Double exact erf GELU (`act(fc2(act(fc1(x))))`), all three linear layers
  bias-free.  `MuseGlimmerRMSNorm` computes in float32:
  `h * (mean(h^2, -1, keepdim=True) + 1e-5) ** -0.5`, no learnable weight, then
  casts back to model dtype (BF16 on released model).
- Output layout from HF `get_image_features`: one `[6656]` vector per merged
  image token (`tokens = sum(img_h*w/4)`), concatenated across images/videos;
  BF16 `[n_tokens, 6656]`.  It is inserted directly into the text sequence at
  `<|patch|>` (image token id 200092) / video token positions; text embedding
  norm is not applied again to these rows in HF.
- **llama.cpp folding note:** `mtmd_graph_muse_glimmer::build()` ends with
  `mm.2.weight` and does **not** emit a separate RMSNorm (the mmproj GGUF has no
  perception norm tensor).  The target model graph `llama_model_muse_glimmer::graph`
  applies `inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)` to all
  embedding rows after `build_inp_embd`; text rows are raw `token_embd` lookups
  (equivalent to HF's normed embedding) and image rows are raw `mm.2` projection
  outputs (equivalent to HF's `perception_emb_norm`).  So if a standalone vision
  encoder is expected to output HF `get_image_features`, it **must** include the
  weightless RMSNorm; if Seppia injects raw projector output into a graph that
  applies a row-wise weightless norm to all rows, do not apply it twice.

### 4.3 GGUF tensor map (`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`)

Verified metadata: `general.architecture="clip"`, `general.type="mmproj"`,
`clip.vision.projector_type="muse-glimmer-1.5"`, `projection_dim=6656`,
`image_size=896`, `patch_size=14`, `embedding_length=1536`,
`feed_forward_length=8960`, `block_count=50`, `attention.head_count=16`,
`spatial_merge_size=2`, `image_mean=image_std=[0.5,0.5,0.5]`,
`attention.layer_norm_epsilon=1e-5`.  No video compression ratio key in this file.

810 tensors, exact inventory:

- Prologue (10): `v.patch_embd.weight`, `v.patch_embd.weight.1` `[14,14,3,1536]`
  F32; `v.position_embd.weight` `[1536,1024]` F32; `v.pre_ln.{weight,bias}`,
  `v.post_ln.{weight,bias}` `[1536]` F32.
- Per layer `i=0..49` (16 tensors, 800 total): `v.blk.i.ln1.{weight,bias}`,
  `ln2.{weight,bias}` `[1536]` F32; `attn_q.weight` `[1536,1536]` **Q4_1**,
  `attn_q.bias` `[1536]` F32; `attn_k.weight` Q4_1 + bias; `attn_v.weight`
  **Q8_0** + bias; `attn_out.weight` Q4_1 + bias; `ffn_up.weight`
  `[1536,8960]` Q4_1 + bias `[8960]`; `ffn_down.weight` `[8960,1536]` Q8_0 +
  bias `[1536]`.  (GGUF linear shape is `[in, out]` in ggml `ne` order; contiguous
  memory is `out` rows of `in` = PyTorch `[out,in]`.)
- Epilogue (3): `mm.0.weight` `[6144,4096]` BF16 (fc1), `mm.1.weight`
  `[4096,4096]` BF16 (fc2), `mm.2.weight` `[4096,6656]` BF16 (projection).
- Type counts verified: 200 Q4_1, 100 Q8_0, 507 F32, 3 BF16.
- Quant block sizes: Q4_1 32 elems/20 bytes, Q8_0 32/34, BF16 2 bytes, F32 4
  bytes; file size exactly `data_start + sum(tensor bytes)` (verified in
  `reference_phase2_gguf_test.py`).

---

## 5. Video notes (deferred but important for plan corrections)

- HF `MuseGlimmerVideoProcessor`: `fps=2.0`, `num_frames=600` (config; class
  default 96), `max_video_frame_tokens=256` (config; class default 144),
  `patch_size=14`, `temporal_patch_size=2`, `merge_size=2`, smart_resize called
  with `patch_size*merge_size=28`, max tokens 256; resample LANCZOS antialias;
  pads frames to even by repeating last; `video_grid_thw = [grid_t, gh, gw]`;
  **no spatial average pooling inside HF main's video processor/patchify**.
- llama.cpp `mtmd-model.cpp` for `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` sets
  `video_pool_factor = 2`, `video_max_frame_tokens = 256`,
  `video_max_frames = 600`; `muse_glimmer_grid_size` for video uses
  `patch_hw = patch_size * merge_size * pf = 56`; after blocks it applies a 2×2
  average pool (`pf=2`, `ggml_pool_2d AVG`) on the raster patch grid before the
  2×2 pixel shuffle.  This is an **unresolved difference** vs HF main's video
  processor: verify with a video fixture/upstream model before claiming video
  parity.  HF prompt processing inserts `<|vid_start|>`, per-group timestamp
  strings (`Time: {timestamp:.1f}s`), `<|video|>` tokens and
  `<|vid_frame_separator|>`/`<|vid_end|>`.

---

## 6. Corrections / flags for `VISION_AND_DRAFTING_PLAN.md`

1. **RGBA/alpha:** plan does not say which alpha behavior; HF composites onto
   **white** (PIL `alpha_composite` over white / numpy blend to 255), not
   Seppia's checkerboard.  Must change or explicitly reject RGBA for parity.
2. **LANCZOS:** plan says torchvision/HF semantics; pin **torchvision >= 0.27**.
   Older torchvision in HF `TorchvisionBackend` silently falls back to BICUBIC.
   PyTorch CPU uint8 path uses int16 quantized weights and intermediate uint8
   rounding (two-pass); llama.cpp `resize_pillow` uses a different 22-bit fixed
   point implementation, so cross-engine pixel parity is tolerance-based unless
   replicating the same path.
3. **smart_resize ties:** plan assumes "replicate Python's candidate/tie behavior
   explicitly" is enough; it is deterministic but picks floor vs ceil inconsistently
   for square/near-square images (verified `40x40` HF `28x28` vs llama.cpp
   `56x56`; `500x500` HF `476x476` vs llama.cpp `504x504`).  Decide which
   reference is canonical for Seppia parity and pin both tables.
4. **Position-embedding swap quirk:** plan says "width-first coordinate flip";
   exact HF code calls `get_vision_interpolation_indices_and_weights` with
   `grid_thw[:, [0,2,1]]` while `pixel_values` is raster (height-major).  For
   non-square patch grids this permutes the interpolation; for square grids it is
   the normal `(y,x)` table lookup.  Reproduce the helper call exactly and use a
   rectangular fixture to verify (llama.cpp's `swap_pos_wh` is false for 1.5;
   check whether it matches HF on non-square input).
5. **Vision Q/K RoPE layout:** plan mentions `use_ij_pos_encoding`/flip but not
   that GGUF vision Q/K weights are unpermuted to NORM/interleaved layout by
   `conversion/muse_glimmer.py` (`_unpermute_for_rope`), while HF safetensors are
   rotate-half.  Exact coordinate assignment: first 48 dims = width+1 frequencies,
   second 48 = height+1, each 24 frequencies; do not confuse with text model's
   QK scale factor (vision has no qk_scale_factor and no QK norm).
6. **Perception norm folding:** plan lists `perception_emb_norm` in projector
   (correct for HF), but llama.cpp `mtmd_graph_muse_glimmer::build()` has no
   explicit final norm: it relies on the target text graph's weightless
   `embd_norm` applied to all embedding rows.  Do not double-apply or omit when
   integrating into Seppia's text embedding path.
7. **Video pooling `pf`:** plan calls `video_compression_ratio=4` / `pf` factor
   unresolved.  llama.cpp 1.5 sets `video_pool_factor=2` (2×2 avg pool) and
   sizes video frames with patch cell 56px; HF main video processor has no pool.
   Treat video parity as unresolved until a fixture is checked; image path has
   `pf=1` (no pool).
8. **Window exact-multiple behavior:** plan says windows are 32×32 patch blocks;
   it omits the `pad = 32 - (dim % 32)` empty-band behavior for dimensions that
   are exact multiples of 32 and `unique_consecutive` removal.  Verified
   `64×64` -> 4 windows of 1024, `32×32` -> 1 window of 1024; include in unit
   tests.
9. **Patchifier:** plan says "sum the temporal slabs for still images" — correct,
   but the exact split is `v.patch_embd.weight` = HF `slabs[:,0]` and `.1` =
   `slabs[:,1]` with GGUF shape `[14,14,3,1536]` (GGUF dims reversed from HF
   `[1536,2,3,14,14]`); the feature flatten order is `(t, c, ph, pw)`, in-slab
   order `(c, ph, pw)` with `pw` fastest.  Make loader tests use distinct values
   per temporal slab.
10. **Position grid shape:** `v.position_embd.weight` is `[1536,1024]` in GGUF,
    same contiguous memory as HF `[1024,1536]`; do not transpose incorrectly.
11. **Full/window layer schedule:** correct in plan (`37/13`, full at
    `3,7,...,47,49`); note layer 49 extra full means last layer is global, and
    there are no consecutive full layers.
12. **Norm eps:** `ln_pre/ln_post` use `config.layer_norm_eps` (1e-5) while
    per-block `norm1/norm2` are hardcoded `eps=1e-5` in modeling; both 1e-5 in
    released config.  Projector output norm uses `text_config.rms_norm_eps=1e-5`.
