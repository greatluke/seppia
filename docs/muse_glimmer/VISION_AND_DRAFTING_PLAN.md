# Muse-Glimmer 1.5-30B — vision & DFlash-2 integration plan for Seppia

Sources: facts in `docs/muse_glimmer/ARCHITECTURE.md` (HF `modeling_muse_glimmer.py`,
`image_processing_muse_glimmer.py`, `processing_muse_glimmer.py`, `config.json`,
`processor_config.json`, assistant `config.json`; llama.cpp `conversion/muse_glimmer.py`,
`tools/mtmd/models/muse-glimmer.cpp`, `src/models/dflash.cpp`/`dflash2.cpp`), and direct
inspection of the local GGUF tensors plus current Seppia files. Estimates are engineering
planning estimates, not measured.

## Part A — Vision encoder + projector

### A.1 Exact model facts that drive the design

- Vision tower: hidden 1536, 16 heads × head_dim 96 (`1/sqrt(96)` attention scale), FFN
  8960 with **exact erf GELU**, 50 layers, `layer_norm_eps=1e-5`, **LayerNorm with
  weight+bias** (not RMSNorm) for `ln_pre`, `ln_post`, and per-block `norm1`/`norm2`.
  Every vision linear except the patch embedder has a bias (q/k/v/o, fc1/fc2).
- 50 layer schedule: window attention on 37 layers, full attention on 13 layers at
  `[3,7,11,15,19,23,27,31,35,39,43,47,49]` (last layer 49 is full too). Window size is
  `pos_emb_height * patch_size = 32 * 14 = 448 px` = 32×32 patch blocks; full attention
  spans the whole image/video grid (per sequence `cu_seqlens`); attention is non-causal.
- 2D axial RoPE theta 10000: head_dim 96 split into h/w 48-dim halves, inv_freq has 24
  values, frequencies recomposed to 96; positions from HF vision utils flipped +1
  (`use_ij_pos_encoding=true`; coordinate order flipped because of width-first/meshgrid
  convention). `MuseGlimmerVisionRotaryEmbedding` explicitly rejects non-"axial" rope.
- Patch embedder: Linear 1176 → 1536 (no bias) over patches flattened
  `(temporal=2, channel=3, 14, 14)`, plus bilinearly interpolated 32×32 learned position
  table (`align_corners=false`, zero padding). Patch output sequence is permuted into
  sparse window-block order before the layers and unpermuted afterwards; `ln_pre`/`ln_post`
  are token-wise.
- After `ln_post`, 2×2 pixel shuffle gathers 2×2 spatial blocks and concatenates channels:
  `1536*4 = 6144` channels, one vector per 2×2 patch block. Projector:
  `fc1 6144→4096` (no bias) → **exact GELU** → `fc2 4096→4096` (no bias) → **exact
  GELU** → `vision_projection 4096→6656` (no bias) → **weightless RMSNorm eps 1e-5**
  (`perception_emb_norm`). Output is one 6656-vector per merged image token (one LLM
  token per 2×2 patches).
- Image token id is 200092 (`<|patch|>`), video 200091 (`<|video|>`). Processor config:
  patch 14, merge 2, temporal patch 2, resample=1 (LANCZOS), normalize mean/std 0.5,
  max_image_tokens 4096 (in merged/LLM tokens; patch grid <= 16,384 patches at cap),
  nominal image 896×896 = 64×64 patches = 4096 patches = 1024 merged tokens.
- `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`: 1.66 GB, 810 tensors; 200 Q4_1 (q/k/out/up
  weights), 100 Q8_0 (v/down weights), 507 F32 (biases/LayerNorm/patch/pos), 3 BF16
  (`mm.0`=fc1, `mm.1`=fc2, `mm.2`=projection). `v.patch_embd.weight` and `.1` are two
  [14,14,3,1536] F32 temporal slabs; `v.position_embd.weight` is [1536,1024] F32.

### A.2 What Seppia already has (and what cannot be reused directly)

Reusable host infrastructure (in `src/models/common/vision.h/.cpp`):
- `vision_host::WeightStorage`: pinned-host or device-resident weight blob with
  `try_promote_resident(Stream, headroom)`.
- `vision_host::LayerStreamer`: double-buffered host→device layer prefetch using
  `OwnedStream` and `Event`s.
- `vision_host::pack_matrix`, `quantize_row_*`, `find_first`/`require_first`,
  `read_f32`, `run_parallel_load` (8-thread host packing helper).
- `checkpoint::Bundle`: already reads GGUF and safetensors tensor metadata/bytes, but
  `Bundle::read_f32` / `decode_scalar_f32` **only decode f32/f16/bf16/fp8**, not
  Q4_1/Q8_0/Q4_K (throws "cannot be decoded as scalar f32").

Existing model implementations are geometry-specialized and should be treated as
patterns, not directly reused:
- `src/models/common/qwen_vision.{h,cpp}` + `qwen_vision_kernels.{h,cu}`: hardcoded
  `q_layers=27, hidden=1152, heads=16, head_dim=72, patch=16, tile=32, mlp=4304,
  pos_grid=48, llm_hidden=2048`, shared fused QKV with bias, single merger/projection,
  qwen vision RoPE, no LayerNorm-on-every-linear-bias variant. Its `VisionEncoder::encode`
  returns BF16 rows per tile; useful as the integration template for streaming,
  `has_vision_weights`/`find_vision_weights` scanning (`mmproj*.gguf` with `mm.2.weight`),
  and `PrefillRequest.images` plumbing.
- `src/models/inkling2/vision.{h,cpp}`: same `vision_host` pattern, BF16 backbone with
  separate kernels, useful as a second small example but different geometry.
- `src/image/image.{h,cpp}` and `resize.cpp`: decode PNG/JPEG/WebP/GIF/BMP to RGB uint8;
  `GridSpec` computes `rows=ceil(H/tile_px)`, `cols=ceil(W/tile_px)`,
  `tokens=rows*cols+extras`; resizing is area `reduce` (`ResizePolicy::area_u8`) or
  deferred float path; `fit` scales only if over token cap with a sqrt area rule; no
  HF `smart_resize` patched-multiple logic and no LANCZOS resize.
- Engine plumbing: `serve/openai.cpp::expand_images` decodes images through
  `image::decode(limits)` then replaces each placeholder token with
  `img.tokens()` negative synthetic ids and fills `PromptImage{token_pos,height_px,
  width_px,rgb}`. `engine/loop.cpp`/`plan.cpp` use `vision_grid.tokens(height_px,width_px)`
  on the **post-resize** `PromptImage` dims to validate spans and split prefill chunks.
  `engine/loop.cpp::plan_prefill_split` avoids splitting an image span when
  `!supports_sliced_vision()`. `serve/chat.cpp` caps `image` `limits.max_tokens` to
  `prefill_chunk_tokens`.

### A.3 Proposed design and exact seams

#### A.3.1 Image preprocessing and geometry (shared files; coordinate with scaffold owner)

1. Extend image preprocessing in `src/image/image.cpp` + `src/image/resize.cpp`
   (and `include/seppia/engine.h` `GridSpec`/`ResizePolicy`):
   - Add a Muse-Glimmer layout mode (or a small family-independent `GridSpec` policy
     field) with `patch_px=14`, `merge=2`, `tile_px=28`, `max_image_tokens=4096`,
     deterministic `smart_resize` exactly matching HF:
     `ideal_patches_h = H/28, ideal_patches_w = W/28`; if product > 4096, scale both by
     `sqrt(4096 / product)` preserving ratio; test the 4 floor/ceil candidates and pick
     the one closest to `H/W` (replicate Python's candidate/tie behavior explicitly and
     add golden tests; note candidate tie-order is deterministic in Python but should be
     pinned by fixtures).
   - Resize RGB to `28*ph × 28*pw` using **LANCZOS with antialias** (torchvision/HF
     semantics) before normalize. Existing `reduce`/`resize_bicubic_opencv` are not
     bit-compatible. Add a `resize_lanczos` path (float accumulation) and test against
     HF `MuseGlimmerImageProcessor` outputs on small fixtures; preserve alpha handling
     decision (HF `do_convert_rgb` vs Seppia's checkerboard compositing in
     `image.cpp::composite_to_rgb` — pick/verify against HF for RGBA fixtures).
   - Normalize `(rgb/255 - 0.5)/0.5` (i.e. `(x*2/255)-1`) and patchify with layout
     `(temporal=2, channel=3, 14, 14)` flattened; for stills duplicate the single frame
     across both temporal slabs. Because `image::decode` is called before
     `PromptImage`, ensure `img.height_px/width_px` are the resized dimensions and
     `vision_grid.tokens(h,w)` on those dims returns `(h/28)*(w/28)` (equals
     `(h/14)*(w/14)/4`); update `image::Image::tokens()`/`GridSpec::dims` accordingly.
   - `expand_images` already works for a single `<|patch|>` placeholder per image part:
     template renders one `<|patch|>` (id 200092) per image part; `expand_images`
     replaces it with `img.tokens()` negative token ids. Set
     `ChatDialect.image_placeholder="<|patch|>"` and `fallback_image_placeholder_id=200092`
     in the Muse Glimmer dialect. Ensure `prefill_chunk_tokens >= 4096` **or**
     implement `supports_sliced_vision()`/image embedding span splitting; otherwise
     `plan_prefill_split`/`plan::validate` reject images with > chunk tokens. Start
     with chunk >=4096 for image tests and add `supports_sliced_vision` only if needed.

#### A.3.2 New vision module (owned by future vision implementation)

Add under `src/models/muse_glimmer/` (new files; add to CMake):
- `vision.h/.cpp`: `MuseGlimmerVisionConfig` constants (1536, 8960, 50 layers, 16×96,
  patch14×2, merge2, 32×32 pos grid, eps 1e-5, rope10000), `VisionWeights` offset layout,
  `VisionEncoder` with `encode(const uint8_t* rgb, int height_px, int width_px) ->
  cuda::DeviceBuffer` returning BF16 `[n_tokens, 6656]` (n_tokens = resized tokens,
  optionally padded to 16 for kernels), `has_vision_weights` /
  `find_muse_glimmer_mmproj`.
- Loader in `vision.cpp` or `vision_load.cpp`:
  - Use `checkpoint::Bundle` aliases for HF names and GGUF names:
    `v.patch_embd.weight`/`.1` (F32), `v.position_embd.weight` (F32),
    `v.pre_ln.{weight,bias}`, per-layer `v.blk.i.{ln1,ln2}.{weight,bias}`,
    `v.blk.i.attn_{q,k,v,out}.{weight,bias}`, `v.blk.i.ffn_{up,down}.{weight,bias}`,
    `v.post_ln.{weight,bias}`, `mm.{0,1,2}.weight` (BF16), plus HF aliases
    `model.vision_tower.*`, `vision_adapter.*`, `vision_projection.*`.
  - Host dequant of GGUF Q4_1/Q8_0 before packing into the chosen `gpu::VisionFormat`
    (`bf16`/`int8`/`fp8`): expose a reusable host helper around
    `model::dequant_row_f32` (currently in `src/models/common/nvfp4_reorder.cpp`; it
    already decodes Q4_1, Q8_0, Q4_K, Q5_K, etc.). Budget for mmproj: 1.66 GB disk
    Q4_1/Q8_0; BF16 ~3.8 GB, int8/fp8 ~1.9 GB; default dynamic host-streamed or resident
    int8/fp8 as VRAM plan allows. Support `--vision dynamic`/resident via existing
    `gpu::VisionMode`.
  - For still images, either keep both temporal slabs and sum the two patch projections
    (`W0*img + W1*img`), or fold the two slabs into one [1536,588] matrix during load
    (`W0+W1`); keep video path capable of using both slabs separately.
  - Projector weights `mm.0/1/2` BF16 -> BF16 (or FP8 if chosen); final
    `perception_emb_norm` is weightless RMSNorm eps 1e-5 (no weight tensor in GGUF).

- Kernels (`src/models/muse_glimmer/kernels/vision*.cu` or `vision_kernels.cu`):
  Existing `qwen_vision_kernels.*` primitives are hardcoded to qwen dimensions and fused
  QKV/one-stage merger; write Muse-Glimmer equivalents. Missing primitives:
  1. `patchify_embed`: resized RGB uint8/float -> normalized patch vectors -> patch
     linear (two temporal slabs) -> add bilinear-interpolated 32×32 learned position
     embedding. Can precompute bilinear interpolation indices/weights on host (HF
     `get_vision_interpolation_indices_and_weights`) or implement GPU bilinear sampling
     with zero padding, `align_corners=false`, width-first coordinate flip; test against a
     Python/CPU reference on non-square/small fixtures.
  2. Window permutation gather/scatter: 32×32-patch windows (`window_px=448px`), ordering
     by window blocks and `cu_seqlens` for window/full layers; unpermute after layer 49.
  3. Vision attention block: LayerNorm eps1e-5 (weight+bias), separate q/k/v projections
     (or packed QKV with all three biases; q/k/v/o all have biases), 2D axial RoPE
     (24 frequencies each for h/w, recomposed to 96), non-causal attention with
     per-window/per-image `cu_seqlens` (window layers) or whole sequence (full layers),
     scale 1/sqrt(96), output projection + bias, residual; exact erf GELU MLP fc1/bias →
     GELU → fc2/bias; residuals. For images up to 16,384 patches, do **not** materialize
     full N×N masks/logits; use flash-attention style streaming per window/full sequence
     (or cap phase-1 support to the nominal 4096-patch/1024-token limit and add
     chunked/flash full-attention before enabling 4096-token images). Note llama.cpp
     mtmd materializes a dense [n_tok,n_tok] block-diagonal window mask; avoid copying
     that memory blowup in Seppia.
  4. Post `ln_post` + 2×2 pixel-shuffle gather (`[tokens/4, 6144]`); optional video
     average pool `pf×pf` before shuffle (phase later; `video_compression_ratio=4` in
     config; exact `pf` factor is unresolved — see risks).
  5. Projector MLP: fc1 6144→4096 (no bias) → exact GELU → fc2 4096→4096 (no bias) →
     exact GELU → projection 4096→6656 (no bias) → weightless RMSNorm eps1e-5. Output
     BF16 `[n_tokens, 6656]`.
  6. Optional chunking of full-attention layers to bound memory for max 16,384 patches;
     per-image max 4096 merged tokens means 16,384 patches, and `n_tokens` output is
     4096.

#### A.3.3 Runtime integration seams

- `src/models/muse_glimmer/muse_glimmer.cpp` constructor: mirror `qwen35.cpp`:
  when `cfg_.vision_mode != VisionMode::off`, resolve `cfg_.vision_path` or discover
  `mmproj*.gguf` (reuse pattern from `qwen_vision::find_vision_weights`, but verify it
  doesn't choose a wrong mmproj; prefer a model-specific finder checking `mm.2.weight` +
  `clip.vision.projector_type=muse-glimmer-1.5`/shape 6144/4096/6656), construct
  `MuseGlimmerVisionEncoder`; `has_vision()` returns `vision_ != nullptr`;
  `vision_grid()` returns `GridSpec` for Muse Glimmer (tile 28, max 4096, new resize
  policy).
- Embedding and image injection (`forward.cpp`/`state.cpp`):
  - Text token embedding must be `embed_tokens` lookup + **weightless** RMSNorm(1e-5).
    Existing `nn::Embedding` supports only weighted norm (`norm_w != nullptr`); either
    allocate a device `ones[6656]` and pass it as `norm_w` with `norm_eps=1e-5` (exact
    weightless equivalent), or add a weightless-norm option in `nn::Embedding`.
  - For image spans: do **not** run text `embed_norm` on vision vectors. Following HF
    `MuseGlimmerModel.forward`, text embeddings (including placeholder rows) are computed
    with the normed embedding, then the vision projector outputs overwrite the rows of
    each image span. Mirror `qwen35/forward.cpp`'s `vision_embeds_dev`/`vision_dst_rows`
    scatter mechanism; call `vision_->encode(im.rgb->data(), im.height_px, im.width_px)`
    and copy rows into the image span before layer 0. Verify image token order matches
    `PromptImage.token_pos..token_pos+n_tokens-1` and no embed norm is applied twice.
- Prompt/dialect: image part returns `<|patch|>` (200092); processor/expand_images handles
  count; tool/reasoning template handling is the scaffold worker's dialect; `vision_grid`
  max tokens cap must match `image_processor.max_image_tokens=4096`.
- Vision tests to add:
  - `tests/cpu/image_muse_glimmer.cpp`: smart_resize table (1×1, 40×40, 320×80, 896×896,
    1792×1792, 3000×1000 near cap, non-square, exact multiple), LANCZOS output vs HF
    fixtures (hash/tolerance), RGBA behavior, patchify layout, pos interpolation indices.
  - `tests/l0/kernels_muse_glimmer_vision.cpp`: one vision block against host float32
    reference from HF/python (LayerNorm/GELU/RoPE/window mask/full mask), projector vs
    `reference_math.vision_projector`, pixel shuffle vs `reference_math`.
  - `tests/l1/model_vision.cpp` style image contract: 40×40 and 896×896 PNG, token count
    `(H/28)*(W/28)`, greedy answer parity vs llama.cpp `mtmd` on same mmproj/main, VRAM
    with vision off/dynamic/resident.

#### A.3.4 Vision phased effort (estimates)

| Phase | Work | Effort |
| --- | --- | --- |
| V0 | `GridSpec`/smart_resize/LANCZOS preprocessing + HF golden tests; dial/placeholder/expand_images wiring | 2–3 engineer-days |
| V1 | Reusable host GGUF dequant (Q4_1/Q8_0) + mmproj loader/exact tensor map + unit tests | 3–4 days |
| V2 | Vision CUDA kernels (patchify/pos, LayerNorm, separate QKV + 2D RoPE, window/full attention, GELU MLP, pixel shuffle, 3-layer projector + weightless norm) | 8–12 days |
| V3 | Runtime create/encode/inject/staging/VRAM modes; end-to-end image parity tests; max-token/chunk handling | 3–5 days |
| V4 | Video: frame grouping/timestamps, temporal slab path, video pooling (`video_compression_ratio`), video prompt expansion and tests | 5–8 days |

## Part B — DFlash-2 drafter sidecar

### B.1 Exact model facts

- GGUF `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.88 GB, 81 tensors): arch `dflash`,
  5 layers, hidden 6656, FFN 19968 (SwiGLU), 32 Q / 8 KV heads (4:1 GQA), head_dim 128,
  `attention.causal=false`, all 5 layers `sliding_window=2048` + RoPE theta 500000 +
  rms norm eps 1e-5; block_size 16 (15 draft tokens), conv kernel 2 / group 16,
  selector rank 256 / top_k 16, mask token 201818; target taps GGUF
  `target_layers=[2,14,26,38,50]` (HF assistant config `target_layer_ids=[1,13,25,37,49]`
  = output layers, 0-based).
- Tensors: `fc.weight` [33280,6656] Q4_K (5 taps×6656 -> 6656), `enc.output_norm.weight`
  [{6656}] F32 (= HF `hidden_norm.weight`), `output_norm.weight` [6656] F32 (= HF
  `norm.weight`), `selector_hidden.weight` [6656,256] BF16,
  `selector_{predecessor,successor}.weight` [256,202048] BF16; per layer: norms
  `attn_norm`/`ffn_norm` (= HF input/post_attention layernorm), real learned
  `attn_q_norm`/`attn_k_norm` [128] F32 (not constant), q/k/v/o Q4_K, ffn gate/up/down
  Q4_K, `attn_conv_base`/`ffn_conv_base` [6656,2,2] F32 and `attn_conv_proj.weight`/
  `ffn_conv_proj.weight` [6656,1664] BF16. No drafter embed or lm_head inside the file:
  reuse target `token_embd.weight` and untied `output.weight`.
- HF assistant `config.json` has no `output_multiplier`/`final_logit_softcapping` or
  `selector_softcap_mode`; GGUF has no `dflash.vocab_size` key either (derive 202048
  from tokenizer/target config), and GGUF conv/projection tensors are in ggml layout
  (linear `ne=[in,out]` with rows `out` × cols `in` in memory = PyTorch `[out,in]`).

### B.2 What Seppia already has — and the gaps

Existing generic drafter infrastructure in `src/models/common/`:
- `dflash2_config.cpp`: `Config` fields (hidden/FFN/layers/heads/kv/head_dim/vocab/
  block_size/mask/conv/selector/target_layer_ids/softcap/output_multiplier/
  softcap_mode...), `parse_config_json`, `load_config(dir)` reading `config.json`,
  `is_dflash2_checkpoint(dir)` checking `config.json` architectures/structure,
  `discover_checkpoint(model_path)` scanning directories named `dflash2` /
  `<stem>-dflash2`; `wants_hybrid_dflash2`.
- `dflash2.cpp`/`dflash2_slots.cpp`/`dflash2_kernels.cu`: a complete, tuned BF16/int8/
  int4 DFlash-2 runtime: `LayerWeights` (norms, qkv_proj, kv_proj, o_proj, mlp, conv
  base/proj), `fused_qkv_norm_rope` (NEOX/rotate-half rope, head_dim 64/128), non-causal
  block attention with sliding-window ring, `grouped_conv`/`grouped_conv_add_norm`,
  selector topk/automaton, suffix hybrid mixin, batch slot graphs. It already supports
  `cfg.is_causal=false`, `use_sliding_window`, `conv_kernel_size=2/group=16`,
  `selector_rank=256`, `selector_top_k=16`, `head_dim=128`, `q4_k` target `unembed`
  in `q4_lm_head_topk`/repack (see `supports_compact_q4_head_base`), and NEOX rope
  matching DFlash GGUF weights (which are **not** unpermuted, per
  `conversion/muse_glimmer.py`).
- **Loader is safetensors + directory only**: `DFlash2` constructor calls
  `resolve_dflash2_path`, `load_config(dir)`, then `safetensors::Bundle bundle(dir)`
  and `require_tensor`/`load_dense_matrix`/`load_stacked_dense`/`load_codebook_to_host`
  use `safetensors::Entry`; `dense_slice_bytes` supports only bf16/int8/fp8/int4 (not
  q4_k) for drafter internal weights; `load_config` expects `config.json`; discovery
  excludes GGUF drafter files. Target embedding path: `nn::Embedding` with
  `embed_norm_dev`; **for Muse Glimmer DFlash, embed must be raw token embeddings
  without the target's weightless embed norm** (HF comment in
  `MuseGlimmerTextNormedEmbedding`: “Dflash implem needs to embed without the norm”), so
  `embed_norm_dev = nullptr`.

### B.3 Proposed design and exact seams

#### B.3.1 Config/discovery for GGUF

- `src/models/common/dflash2_config.cpp`:
  - Add `Config parse_gguf_config(const gguf::File&)` reading keys:
    `dflash.block_count`→num_layers=5, `embedding_length`→6656,
    `feed_forward_length`→19968, `attention.head_count`→32, `head_count_kv`→8,
    `key_length`/`value_length`→head_dim=128, `attention.causal`→false, `rope.freq_base`
    →500000, `attention.layer_norm_rms_epsilon`→1e-5, `attention.sliding_window`→2048,
    `attention.sliding_window_pattern`→all true/use_sliding_window,
    `block_size`→16, `conv_kernel_size`→2, `conv_group_size`→16, `selector_rank`→256,
    `selector_top_k`→16, `target_layers`→`[2,14,26,38,50]` → subtract 1 →
    `target_layer_ids=[1,13,25,37,49]`, mask token from
    `tokenizer.ggml.mask_token_id` (201818), vocab_size from tokenizer token array length
    or target model config (202048), no softcap/multiplier keys (defaults 1.0/0; see
    numeric question below). Validate via existing `Config::validate()`.
  - `load_config(path)`: if `path` is a `.gguf` file, open `gguf::File` and call
    `parse_gguf_config`; if directory, existing JSON path.
  - `is_dflash2_checkpoint(path)`: accept `.gguf` file when `general.architecture ==
    "dflash"` (or required `dflash.*` keys exist), alongside existing safetensors dirs.
  - `discover_checkpoint(model_path)`: keep existing directory search, and if
    `model_path` is a directory/file also scan for `dflash*.gguf` / `*dflash*.gguf`
    whose arch is `dflash` (for the local filename `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`);
    make `wants_hybrid_dflash2` / `resolve_dflash2_path` accept file paths.
  - `resolve_dflash2_path` currently returns directory and `load_config` assumes dir;
    change callers to accept a resolved **checkpoint path** (file or dir); keep a helper
    `is_gguf_path`.

#### B.3.2 Loader refactor to `checkpoint::Bundle` + GGUF aliases

- In `src/models/common/dflash2.cpp`:
  - Replace `safetensors::Bundle bundle(dir)` with `checkpoint::Bundle bundle(resolved)`
    (already supports GGUF+safetensors and directory paths).
  - Add an alias resolver used by all tensor reads (`name` = existing safetensors/HF
    name, returns `checkpoint::TensorInfo` from first existing alias):
    | Existing/HF tensor name | GGUF name |
    | --- | --- |
    | `fc.weight` | `fc.weight` |
    | `hidden_norm.weight` | `enc.output_norm.weight` |
    | `norm.weight` | `output_norm.weight` |
    | `candidate_selector.hidden_projection.weight` | `selector_hidden.weight` |
    | `candidate_selector.predecessor_codebook` | `selector_predecessor.weight` |
    | `candidate_selector.successor_codebook` | `selector_successor.weight` |
    | `layers.i.input_layernorm.weight` | `blk.i.attn_norm.weight` |
    | `layers.i.post_attention_layernorm.weight` | `blk.i.ffn_norm.weight` |
    | `layers.i.self_attn.q_norm.weight` | `blk.i.attn_q_norm.weight` |
    | `layers.i.self_attn.k_norm.weight` | `blk.i.attn_k_norm.weight` |
    | `layers.i.self_attn.q_proj.weight` | `blk.i.attn_q.weight` |
    | `layers.i.self_attn.k_proj.weight` | `blk.i.attn_k.weight` |
    | `layers.i.self_attn.v_proj.weight` | `blk.i.attn_v.weight` |
    | `layers.i.self_attn.o_proj.weight` | `blk.i.attn_output.weight` |
    | `layers.i.mlp.gate_proj.weight` | `blk.i.ffn_gate.weight` |
    | `layers.i.mlp.up_proj.weight` | `blk.i.ffn_up.weight` |
    | `layers.i.mlp.down_proj.weight` | `blk.i.ffn_down.weight` |
    | `layers.i.attention_conv.base_kernel` | `blk.i.attn_conv_base` |
    | `layers.i.attention_conv.kernel_projection.weight` | `blk.i.attn_conv_proj.weight` |
    | `layers.i.mlp_conv.base_kernel` | `blk.i.ffn_conv_base` |
    | `layers.i.mlp_conv.kernel_projection.weight` | `blk.i.ffn_conv_proj.weight` |
    Shape checks must use the right convention: for GGUF linear tensors `shape` is
    `(in, out)` and memory row-major is `out rows × in cols`, matching existing
    `load_dense_matrix(rows=out, cols=in)`; compare HF `layers.i.mlp.gate_proj.weight`
    [19968,6656] with GGUF `ffn_gate.weight` shape [6656,19968] → rows=19968, cols=6656.
    Conv bases are [2,2,6656] in HF vs [6656,2,2] GGUF; verify memory order (ggml ne0
    contiguous = hidden contiguous per 2×2 tap = same element order as [2,2,6656]).
  - Generic source upload: existing `upload_tensor_as_bf16` only handles safetensors;
    write a `checkpoint::TensorInfo`-based loader path that dequantizes rows to BF16:
    - For BF16/F32/FP16: direct conversion/upload.
    - For Q4_K/Q4_1/Q8_0: use host row dequant (reuse/factor
      `model::dequant_row_f32` from `nvfp4_reorder.cpp` into a shared helper) into a
      bounded staging buffer (process rows in chunks), then feed existing
      `load_stacked_dense`/`quantize_dense_bf16` to produce requested
      `settings.weight_format` (bf16/int8/int4). This lets a 1.75 GB GGUF load without
      a 5.6 GB peak host buffer if chunked. For exact Q4_K fidelity, an optional later
      extension can teach `dense_slice_bytes` + `mlp_run`/linear paths native Q4_K
      (existing `nn::linear` already handles Q4_K; DFlash2's own kernels/row-slice
      helpers currently reject it).
  - For TF32/BF16 target `fc.weight` tap matrix: same alias/orientation; note
    `fc.weight` GGUF [33280,6656] -> logical rows 6656, cols 33280.
  - Fingerprint/logging should include source kind (gguf/safetensors) and format.
  - Add unit tests in `tests/cpu/models_dflash2.cpp` / new `models_muse_glimmer_dflash.cpp`:
    parse assistant GGUF metadata into `Config` (all fields); alias resolution shapes;
    reject unknown/missing tensors; `is_dflash2_checkpoint("...dflash...gguf")` true;
    `discover_checkpoint(model_dir)` finds local drafter; no regression for existing
    safetensors fixtures.

#### B.3.3 Target sharing and runtime tap wiring

- In `src/models/muse_glimmer/muse_glimmer.cpp` (or `state.cpp`):
  - `shared_drafter_weights()` returns:
    - `embed = weights_->embed` (target `token_embd.weight`, Q4_K; supported by
      `nn::Embedding` dequant gather; if target policy `embed_on_host` is set, existing
      DFlash2 `forward_host` requires BF16 table — either keep drafter target embed on
      device or extend `forward_host`/convert);
    - `embed_norm_dev = nullptr` (DFlash embeds **without** the target's weightless
      accounting norm; HF explicitly separates these);
    - `unembed = weights_->lm_head` (target `output.weight`, Q4_K; existing
      DFlash2 `q4_lm_head_topk`/compact q4 supports `q4_k` row-major);
    - `valid_vocab_size = 202048`; `image_placeholder_token_id = 200092` (or 0 if
      unused); `embed_on_host = weights_->embed_on_host` (must be false if embed Q4_K).
  - `bind_drafter`: existing pattern sets `tap_slot_[requested_layer]`; Muse Glimmer
    forward must capture hidden states after layers 1,13,25,37,49 (output of those
    layers = input to next layer) into `tap_slot` ordering matching
    `target_layer_ids=[1,13,25,37,49]`; implement `record_taps` in prefill and decode
    paths (`PrefillRequest.record_taps`, `taps_out` buffer shape
    `[rows, num_taps * hidden]` BF16), and call `drafter_->note_prompt`,
    `emit_graph_draft_step`, `advance`/`finish_round` hooks exactly like qwen4/inkling2.
  - `supports_bg_context_proj`, `emit_graph_context_proj`,
    `note_context_preprojected` can be inherited from DFlash2 behavior (`run_commit_proj`
    applies `fc` then `enc.output_norm`); ensure Muse Glimmer runtime calls
    `emit_graph_context_proj` asynchronously if supported or falls back cleanly.
  - Memory plan: add drafter footprint (`probe_standard_footprint`/`dflash2` weight
    estimate); local Q4_K_M drafter is 1.75 GiB; at 1M ctx/28 GiB plan ensure memory
    planner includes drafter reserve and chooses `--drafter auto`/`--drafter none`.
  - `default_drafter_kind()` for Muse Glimmer should be `none` unless a drafter path is
    found / requested? Existing engine `resolve_drafter_kind` uses `find_dflash2` and
    `default_drafter_kind`; existing family patterns default MTP when present; decide
    profile default (`auto` discovery) without changing existing models.

#### B.3.4 Numeric questions to settle by parity tests

- **Selector/logit scaling**: `assistant/config.json` has no `output_multiplier`,
  `final_logit_softcapping`, or `selector_softcap_mode`; the Muse Glimmer target applies
  `0.196116135` and tanh softcap 20 at its lm_head. Existing `dflash2::Config` defaults
  output_multiplier=1.0, softcap=0, softcap_mode=before_correction. Determine from
  reference (llama.cpp `src/models/dflash2.cpp` / HF DFlash2 implementation or numerical
  comparison of selector top-k candidates on a fixed prompt) whether candidate logits use
  raw target logits, scaled-only, or scaled+softcapped logits; set Config fields (or add
  a target-head wrapper) accordingly. Add a test comparing drafter candidate top-k and
  draft token probabilities/confidences against reference on fixed taps before trusting
  speculative decode.
- **DSL/softcap order**: verify `softcap_mode` (`before_correction` vs
  `after_correction`) against reference selector confidence; existing Inkling uses
  `after_correction` with cap 30, Qwen4 has cap 0; Muse likely cap 0/20 — do not guess.
- **`vocab_size`/mask token**: no `dflash.vocab_size` key; derive 202048; mask 201818 is
  a reserved special token (`<|reserved_special_token_1818|>`) present in target vocab;
  test mask row lookup from shared target embed (not own table).
- **Q4_K drafter weights**: host dequant + requant to int4 group128 (existing default for
  `weight_format=int4` and dims 6656/4096/19968 all divisible by 128) vs native Q4_K.
  Validate acceptance rate/perplexity/draft length vs llama.cpp with the original Q4_K
  drafter; if requant degrades, add native Q4_K drafter dense path (`dense_slice_bytes`
  + `linear_forward`/`mlp_run` already have Q4_K in `nn::linear`, but DFlash2's
  int4-only fast paths need a generic Q4_K path). For BF16 setting, Q4_K drafter dequant
  is ~5.6 GB VRAM; only use with headroom or keep Q4/int4.

#### B.3.5 DFlash phased effort (estimates)

| Phase | Work | Effort |
| --- | --- | --- |
| D0 | GGUF config parser, checkpoint detection/discovery, metadata/tests | 2–3 engineer-days |
| D1 | `DFlash2` loader to `checkpoint::Bundle` + GGUF aliases + chunked host dequant/requant + tests | 4–6 days |
| D2 | Muse-Glimmer runtime `shared_drafter_weights`, tap capture (layers 1/13/25/37/49), prefill/decode hooks, memory plan | 3–5 days |
| D3 | Selector/softcap/scale parity vs llama.cpp, draft acceptance tests, hybrid suffix mode, performance/VRAM tuning | 4–6 days |

## Part C — Shared risks / unresolved questions

1. Vision `smart_resize` candidate tie-break and LANCZOS/alpha handling must be pinned
   against HF processor outputs on small fixtures; decide how to represent dynamic grid
   in shared `GridSpec` without breaking Qwen/Inkling/Qwen35 image token math.
2. `qwen_vision::find_vision_weights`/`has_vision_weights` are generic enough to find
   `mmproj-Muse-Glimmer...gguf` (`mm.2.weight` present), but `mmproj` files are
   `Q4_1/Q8_0` which `checkpoint::Bundle::read_f32` cannot decode; shared host dequant is
   a prerequisite for both vision and GGUF drafter. Decide whether to expose
   `model::dequant_row_f32` from a core/common helper or implement native quant vision
   kernels; initial plan: host dequant + pack to existing `gpu::VisionFormat`.
3. Vision max image tokens 4096 = up to 16,384 patch tokens; full attention layers need
   flash/chunked attention or a documented smaller phase-1 cap; llama.cpp materializes
   dense masks/might also be memory-heavy at the cap. Confirm actual max patch size
   processed by upstream and memory budget on 5090 (28 GiB plan ceiling).
4. Video (`patch_temporal=2`, `video_compression_ratio=4`, `max_video_frame_tokens=256`,
   `num_frames=600`, `fps=2.0`, frame timestamps/separators) is deferred to V4; exact
   `pf` pooling factor and timestamp formatting need source/fixture verification.
5. DFlash selector logit scaling/softcap and output-multiplier semantics are unverified
   for Muse Glimmer (config omits them); resolve with reference parity before enabling
   speculative decoding by default. Also verify GGUF conv-base memory layout and
   `fc.weight`/projector orientation against a single drafter layer oracle.
6. DFlash `--embed-host` with Q4_K target embed currently violates `forward_host` BF16
   requirement; either extend `nn::Embedding::forward_host` to dequant Q4_K or force
   embed device-resident for Muse Glimmer.
7. `DFlash2` targets `shared_.unembed` with Q4_K; `q4_lm_head_topk` supports Q4_K in
   row-major, but verify `supports_compact_q4_head_base` repack path for Q4_K on the
   target head at 202048 vocab and whether target pruned-unembed policy interferes
   (`pruned_unembed` currently Qwen/other path; Muse Glimmer may keep full Q4_K head).
8. The `mmproj` GGUF tensor list uses `v.blk.N` and `mm.0/1/2` names shared with other
   reusing scanners; ensure `has_vision_weights` cannot falsely accept another family's
   mmproj (check `clip.vision.projector_type == "muse-glimmer-1.5"` and shapes).
