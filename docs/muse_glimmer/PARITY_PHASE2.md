# Muse-Glimmer 1.5-30B Phase-2 parity / golden plan (vision + DFlash2)

Date: 2026-12-19.  Phase-2 audit commit is on branch `mg2-ref` (base `b0ab5e1`).
All paths below are relative to the repo worktree unless absolute.  Model files are
never modified.

## 0. Local artifacts and reference checks

```bash
PY=/home/tmmh/.virtualenvs/minenv/bin/python
WT=/mnt/avd/seppia/worktrees/mg2-ref
MODEL_DIR=/mnt/avd/seppia/models/muse-glimmer
MAIN=$MODEL_DIR/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
MMPROJ=$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
DRAFT=$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

Run the phase-2 CPU reference + real-GGUF descriptor tests:

```bash
cd "$WT"
$PY tests/muse_glimmer/reference_phase2_verify.py -v      # 58 tests
# run all phase-1 + phase-2 reference tests:
$PY tests/muse_glimmer/reference_phase2_verify.py --all -v
# skip real-GGUF tests (CI without models):
$PY tests/muse_glimmer/reference_phase2_verify.py --no-gguf -v
```

Emit deterministic tiny JSON fixtures for C++/CUDA kernel pinning:

```bash
$PY tools/muse_glimmer_phase2_golden.py \
    --out /tmp/opencode/mg_phase2_fixtures.json
```

Self-contained unit coverage added in this audit:

- `reference_phase2_vision_test.py`: 30 tests — `smart_resize` HF table vs
  llama.cpp tie-break, LANCZOS antialias (bicubic float/uint8 cross-checked
  against installed torchvision CPU path), alpha white composite, normalize,
  patchify still/video, position embedding bilinear/swap quirk, window order and
  `cu_seqlens`, full/frame `cu_seqlens`, axial 2D RoPE HF rotate-half ↔ llama
  interleaved, pixel shuffle layout, projector double-GELU + weightless RMSNorm,
  segment-independent non-causal vision attention, and tiny vision layer residual.
- `reference_phase2_dflash_test.py`: 18 tests — tap concat/fc/norm,
  GGUF aliases/`target_layers` shift, conv layout/both sides/block reset/group
  broadcast/base tensor transpose, bidirectional SWA mask semantics, GQA
  non-causal attention, NEOX RoPE, tiny layer residual/context-KV behavior,
  selector top-k/lattice packing/predecessor-dependent walk/greedy/probabilistic
  sampling, raw-vs-scaled logits and pre/post softcap ordering.
- `reference_phase2_gguf_test.py`: 10 tests — exact 810/81 tensor inventories,
  shapes/types/quant counts, 32-byte aligned offsets and byte-exact file layout
  (mmproj 1,664,293,824 B; dflash 1,883,987,232 B), DFlash2 metadata absence of
  logit scale/softcap keys, learned (non-constant) DFlash2 Q/K norm weights,
  assistant config ↔ GGUF tap/mask correspondence.

## 1. Real local GGUF facts verified (metadata only; no weight loading)

### Vision mmproj (`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, 1,664,293,824 B)

- `general.architecture="clip"`, `general.type="mmproj"`,
  `clip.vision.projector_type="muse-glimmer-1.5"`, projection_dim 6656,
  image_size 896, patch_size 14, embedding_length 1536, feed_forward_length
  8960, block_count 50, attention.head_count 16, spatial_merge_size 2,
  image_mean=image_std=[0.5,0.5,0.5], layer_norm_epsilon≈1e-5.
- 810 tensors (type counts Q4_1 200, Q8_0 100, F32 507, BF16 3):
  - non-layer 10: `v.patch_embd.weight` / `.weight.1` F32 `[14,14,3,1536]`,
    `v.position_embd.weight` F32 `[1536,1024]`, `v.pre_ln.{weight,bias}` F32
    `[1536]`, `v.post_ln.{weight,bias}` F32 `[1536]`, `mm.0.weight` BF16
    `[6144,4096]`, `mm.1.weight` BF16 `[4096,4096]`, `mm.2.weight` BF16
    `[4096,6656]`.
  - each `v.blk.i` (i=0..49, 16 each): `ln1/ln2.{weight,bias}` F32 `[1536]`;
    `attn_q/k/out.weight` Q4_1 `[1536,1536]` + F32 bias `[1536]`;
    `attn_v.weight` Q8_0 `[1536,1536]` + F32 bias `[1536]`;
    `ffn_up.weight` Q4_1 `[1536,8960]` + bias `[8960]`;
    `ffn_down.weight` Q8_0 `[8960,1536]` + bias `[1536]`.
- data_start=46016; tensor bytes = data_start + sum = file size exactly;
  offsets contiguous, 32-byte aligned.  Key quant blocks: Q4_1 32 elems /
  20 bytes, Q8_0 32 / 34, BF16 1 / 2, F32 1 / 4.

### DFlash2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, 1,883,987,232 B)

- `general.architecture="dflash"`, block_count 5, context_length 1048576,
  embedding_length 6656, feed_forward_length 19968, head_count 32,
  head_count_kv 8, key/value_length 128, causal=false,
  rope.freq_base=500000, rms eps≈1e-5, sliding_window=2048,
  sliding_window_pattern=[true]*5, block_size=16, conv_kernel_size=2,
  conv_group_size=16, selector_rank=256, selector_top_k=16,
  target_layers=[2,14,26,38,50], tokenizer.ggml.mask_token_id=201818.
- **Absent keys:** `dflash.logit_scale`, `dflash.final_logit_softcapping`,
  `dflash.selector_softcap_mode`, `dflash.selector_softcap_after_correction`,
  `dflash.vocab_size`, `dflash.qk_scale_factor`.
- 81 tensors: 36 Q4_K, 32 F32, 13 BF16:
  - `fc.weight` Q4_K `[33280,6656]`; `enc.output_norm.weight` F32 `[6656]`;
    `output_norm.weight` F32 `[6656]`; `selector_hidden.weight` BF16
    `[6656,256]`; `selector_predecessor.weight` / `selector_successor.weight`
    BF16 `[256,202048]`.
  - per `blk.i` (i=0..4, 15 each): `attn_norm/ffn_norm.weight` F32 `[6656]`;
    `attn_q_norm/attn_k_norm.weight` F32 `[128]` (real learned weights, not
    constant); `attn_q.weight` Q4_K `[6656,4096]`, `attn_k.weight` `[6656,1024]`,
    `attn_v.weight` `[6656,1024]`, `attn_output.weight` `[4096,6656]`,
    `ffn_gate/up.weight` `[6656,19968]`, `ffn_down.weight` `[19968,6656]`;
    `attn_conv_base` / `ffn_conv_base` F32 `[6656,2,2]`;
    `attn_conv_proj.weight` / `ffn_conv_proj.weight` BF16 `[6656,1664]`.
- No drafter `token_embd.weight` or `output.weight`; shares target weights.
- data_start=13084960; contiguous aligned offsets, byte sum matches file size
  exactly.  Q4_K block = 256 elems / 144 bytes, BF16 1/2, F32 1/4.
- Assistant HF safetensors (81 BF16 tensors, no __metadata__) uses HF names and
  has close but not bit-identical values to the GGUF (likely converter revision
  difference); use safetensors for HF parity and GGUF for llama.cpp parity.

## 2. Vision golden/parity commands

### 2.1 HF preprocessing golden (torchvision >= 0.27 CPU)

Current minenv has `transformers==4.57.6` (no `muse_glimmer`) and
`torchvision==0.26.0` (no LANCZOS).  Create a throwaway venv for HF goldens;

```bash
uv venv /tmp/opencode/hf-mg --python 3.12
V=/tmp/opencode/hf-mg/bin/python
uv pip install --python "$V" \
  "git+https://github.com/huggingface/transformers@71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405" \
  "torchvision>=0.27" torch pillow numpy
```

Generate deterministic RGBA/RGB fixtures and run the real HF processor (from the
local `processor_config.json` or Hub):

```bash
mkdir -p /tmp/opencode/mg_fixtures
$V - <<'EOF'
from PIL import Image
import numpy as np
rng = np.random.default_rng(123)
for name, w, h in [("rect_320x80",320,80), ("rect_320x81",320,81),
                   ("nominal_896",896,896), ("tall_80x320",80,320)]:
    Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8)).save(f"/tmp/opencode/mg_fixtures/{name}.png")
# RGBA white-composite fixture
rgba = np.zeros((4,4,4),dtype=np.uint8); rgba[...,3]=128
Image.fromarray(rgba, "RGBA").save("/tmp/opencode/mg_fixtures/rgba_half.png")
EOF

$V - <<'EOF'
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor
ip = AutoImageProcessor.from_pretrained("meta-models/Muse-Glimmer-1.5-30B")
for name in ["rect_320x80","rect_320x81","nominal_896","tall_80x320","rgba_half"]:
    img = Image.open(f"/tmp/opencode/mg_fixtures/{name}.png")
    out = ip(img, return_tensors="pt")
    print(name, tuple(out["pixel_values"].shape), out["image_grid_thw"].tolist(),
          float(out["pixel_values"].abs().sum()))
    np.save(f"/tmp/opencode/mg_fixtures/{name}_pv.npy", out["pixel_values"].numpy())
EOF
```

Compare with our distilled pipeline for the same image:
- `smart_resize_hf(W,H)` must equal `image_grid_thw` -> target dims (`gh*14, gw*14`).
  For `40x40`, HF gives `28x28`; llama.cpp gives `56x56`.  Use `rect_320x80`
  (both agree `336x84`), `320x81` (non-multiple), and `80x320` to test both axes;
  keep a `40x40` fixture specifically to lock the chosen tie policy.
- On the resized-to-float pipeline, compare `pixel_values` to
  `normalize_hf(resize_antialias(rgb_u8, target_h, target_w, mode="lanczos"))`
  then `patchify_hf_still` flattened; expected tolerance for same torchvision
  uint8 path is exact or <=1 LSB if using float reference; cross-engine
  (HF vs llama.cpp Pillow fixed point) expectation is tolerance ~`2/255` in
  normalized units / max abs `1e-3` to `2e-3` on uint8 before norm, not bit-equal.
- Alpha: `rgba_half.png` must composite to white (~128 gray channels), never
  checkerboard black/gray; check exact PIL `alpha_composite` vs numpy `round`.

### 2.2 llama.cpp mtmd vision parity

Build llama.cpp at pinned commit (CPU build is enough for preprocessing/vision
descriptor checks; CUDA for speed):

```bash
git clone https://github.com/ggml-org/llama.cpp /tmp/opencode/llama.cpp
cd /tmp/opencode/llama.cpp
git checkout f35cbcac1201cf73000ad5ad808ee16d8b1e87ed
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j --target llama-mtmd-cli llama-mtmd-debug llama-server llama-speculative
```

Useful diagnostics with the local mmproj:

```bash
# Per-op encode debug: prints intermediate tensors via cb_eval callback.
# Callback names in tools/mtmd/models/muse-glimmer.cpp:
#   "after_posemb", "after_sp_perm", "after_inv_perm", "encoder_out",
#   "projected"; build_vit also tags pre_ln/layer norms/attn.
build/bin/llama-mtmd-debug -m "$MAIN" --mmproj "$MMPROJ" \
    -p encode --image white -n 64 -ngl 999 > /tmp/opencode/mtmd_white.log 2>&1
grep -n "after_posemb\|after_sp_perm\|encoder_out\|projected" /tmp/opencode/mtmd_white.log

# Preprocessing pass:
build/bin/llama-mtmd-debug -m "$MAIN" --mmproj "$MMPROJ" \
    -p preproc --image cb -n 64

# Image end-to-end greedy:
build/bin/llama-mtmd-cli -m "$MAIN" --mmproj "$MMPROJ" \
    --image /tmp/opencode/mg_fixtures/rect_320x80.png \
    -p "Describe the image." -n 32 --temp 0 -ngl 999
```

Note `mtmd-debug -p encode` supplies f32 tensor values directly (its white/black
modes use 0/1 f32), so for preprocessing comparison use `-p preproc` or the HF
processor path above.

Specific llama.cpp checks for Seppia parity:

1. **Geometry/token count:** for each fixture, compare Seppia `vision_grid.tokens`
   `(H/28)*(W/28)` with `mtmd` (or HF) target grid; pin `40x40` behavior
   intentionally (HF 1 merged token @28x28 vs llama.cpp 4 merged tokens @56x56).
2. **Per-op vision dumps:** same input image (or same f32 pixel_values) through
   Seppia debug dump and `llama-mtmd-debug -p encode`; compare `after_posemb`
   (patch linear + interpolated position), `after_sp_perm` (window permutation),
   `encoder_out` (post pixel-shuffle 6144-dim per merged token), and `projected`
   (mm.2 output **before** perception RMSNorm).  If comparing against HF
   `get_image_features`, apply weightless RMSNorm(eps=1e-5) to llama.cpp
   `projected` (see VISION_SPEC §4.2 folding note).  BF16 tolerance:
   `max_abs <= 2e-2`, cosine >= 0.9999 (or tighter `2e-3` for FP32 host slices).
3. **Rectangular fixture:** verify position interpolation and pixel shuffle on
   `320x80` (336x84 pixels -> 24x6 patch grid -> 12x3 merged tokens = 36 tokens);
   this catches the HF swapped-grid quirk and `swap_pos_wh` difference in
   `tools/mtmd/models/muse-glimmer.cpp`.
4. **`llama-mtmd-cli` vs Seppia serving** on the same image+prompt, greedy
   (`--temp 0`/temperature 0): outputs must match; record in
   `tests/golden/muse_glimmer/` once runtime exists.

## 3. DFlash2 golden/parity commands

### 3.1 Python reference fixtures

```bash
$PY - <<'EOF'
import sys, numpy as np
sys.path.insert(0, "/mnt/avd/seppia/worktrees/mg2-ref/tests/muse_glimmer")
import reference_phase2_dflash as df
# unit golden emitted by tools/muse_glimmer_phase2_golden.py; compare C++/CUDA
# fc -> rms_norm, conv side 0/1, selector lattice rows against these arrays.
EOF
$PY tools/muse_glimmer_phase2_golden.py --out /tmp/opencode/mg_phase2_fixtures.json
```

### 3.2 llama.cpp DFlash2 end-to-end (text-only and image+DFlash)

```bash
cd /tmp/opencode/llama.cpp

# Text-only speculative decode; llama.cpp infers draft-dflash2 from GGUF
# metadata (selector_hidden/selector_rank) or pass --spec-type explicitly.
build/bin/llama-speculative -m "$MAIN" -md "$DRAFT" \
    --spec-type draft-dflash2 --spec-draft-n-max 15 \
    -p "The meaning of life is" -n 64 --temp 0 -ngl 999 -ngld 999 \
    > /tmp/opencode/llama_spec_dflash2.log 2>&1

# Baseline without drafter (must generate identical greedy tokens):
build/bin/llama-speculative -m "$MAIN" -p "The meaning of life is" \
    -n 64 --temp 0 -ngl 999 > /tmp/opencode/llama_spec_base.log 2>&1

# Image + DFlash2 (server path per released GETTING_STARTED; see README):
build/bin/llama-server -m "$MAIN" --mmproj "$MMPROJ" \
    --model-draft "$DRAFT" --spec-type draft-dflash2 \
    --spec-draft-n-max 15 -ngld 999 -ngl 999 --fa on \
    --image-max-tokens 4096 --port 8089 > /tmp/opencode/llama_mg_server.log 2>&1 &
# then request /completion with temperature 0 and compare to Seppia server.
```

Note released GETTING_STARTED llama.cpp command uses `--spec-type draft-dflash`
(the older alias) and `-ngld 999`; the local GGUF has `dflash.selector_rank/shape`
so llama.cpp's DFlash2 implementation handles the lattice.  Use
`--spec-type draft-dflash2` if you want to pin the implementation explicitly.
Check draft acceptance/probabilistic behavior with `--spec-draft-sampling
probabilistic` (greedy path is deterministic and must match target output
exactly as a correctness invariant).

### 3.3 Per-layer / selector oracle plan with llama.cpp

The exact DFlash2 layer names are already instrumented with `cb(...)` in
`src/models/dflash.cpp` and `src/models/dflash2.cpp`:
`inp_noise_embd`, `noise_norm`, `attn_conv_in`, `Qcur`, `Kcur`, `Vcur`,
`attn_conv_out`, `ffn_inp`, `ffn_norm`, `ffn_conv_in`, `ffn_out`,
`ffn_conv_out`, `l_out`, `result_norm`, `result_output`, `dflash2_lattice`.
For an exact oracle, build a tiny out-of-tree harness in `/tmp/opencode` that
loads `MAIN` and `DRAFT` with `common_params`, registers a `cb_eval` callback
like `tools/mtmd/mtmd-debug.cpp` (gated by tensor name), runs:

1. inject batch: target hidden taps at GGUF `target_layers` (or use a synthetic
   hidden row) -> check `fc_out` and `enc_norm_out` vs
   `reference_phase2_dflash.context_features`;
2. decoder batch with `B=16` tokens `[anchor, mask*15]` and fixed context K/V ->
   check `noise_norm`, `attn_conv_in/out`, `Qcur/Kcur/Vcur`, `ffn_conv_in/out`,
   `l_out`, `result_norm`, and `dflash2_lattice` row layout against
   `df.selector_lattice` / `df.selector_walk`.
Use a synthetic tiny context (e.g. 4 tokens from target `token_embd` rows) and
a fixed seed; because the full model is 30B/1.8B, compare one layer/tap at a time
with identical dequantized BF16 inputs or tolerance `2e-2` for quantized paths.

For the deployed selector parity, assert:
- `dflash2_lattice` row `i=1..15` starts with top-k token ids equal to
  `reference_phase2_dflash.selector_lattice(...)["packed"]` (same candidate
  ordering may vary due to `ggml_top_k`; compare as sets/sorted pairs and check
  `scores` per token id).
- scores equal `unary + succ · (gate ⊙ pred)` with **raw** lm_head logits (no
  `0.196116` scale, no `20*tanh` cap) for local GGUF, and packed rows pad with
  zeros from offset `top_k + top_k^2 = 272` to `6656`.
- greedy walk tokens equal the deterministic target greedy tokens when the
  drafter is accepted; probabilistic walk respects `p_min`/temperature and
  draft length <= 15.

HF-side checks possible today:
- `DFlashTokenCandidateGenerator` + `MuseGlimmerAssistantModel` in Transformers
  main implement only the DFlash1-style base (no conv/selector) and do not match
  the 81-tensor released assistant safetensors; do **not** use that model as a
  DFlash2 golden oracle.  For DFlash1-base math (taps, fc, norm, attention
  context concat, q/k norm, RoPE NEOX, non-causal bidirectional mask) the HF
  source is the reference and is mirrored in
  `reference_phase2_dflash.py`; compare against a tiny-config HF
  `MuseGlimmerAssistantModel` (random weights) if desired.
- Target `MuseGlimmerForConditionalGeneration` (HF main) can be used only for
  target logits/taps or end-to-end greedy with `assistant_model` once the
  released DFlash2 assistant architecture is supported upstream; currently the
  assistant checkpoint's `DFlash2DraftModel` class is not in
  `transformers==71c2a8c...`, so end-to-end HF speculative parity is blocked on
  upstream support (use llama.cpp as the executable reference).

### 3.4 Seppia-side tests to add when workers land

1. **Vision:** `tests/cpu/image_muse_glimmer.cpp` / L0 vision kernel tests using
   `reference_phase2_vision` golden values; verify image token placeholder
   expansion `<|image_start|><|patch|>*N<|image_end|>` (N=(gh/2)*(gw/2)); compare
   Seppia logits/image description vs `llama-mtmd-cli` greedy and compare
   intermediate `after_posemb`/`after_sp_perm`/`encoder_out`/`projected` dumps
   vs `llama-mtmd-debug`.
2. **DFlash2:** `tests/cpu/models_dflash2_muse.cpp` config parse/GGUF aliases;
   L0 single-layer vs `reference_phase2_dflash`; loader GGUF descriptor tests
   can reuse `tests/muse_glimmer/reference_phase2_gguf_test.py` expected
   inventory; end-to-end `seppia validate --compare-logits` vs llama.cpp greedy
   on fixed prompts, plus acceptance metrics with `--drafter` enabled and
   disabled (greedy outputs must match), VRAM smoke (drafter ~1.88 GB disk;
   BF16 dequant ~5.6 GB if selected).
3. **Taps:** verify target layer outputs captured at layers `1,13,25,37,49`
   (0-based output layers) / GGUF `target_layers` `[2,14,26,38,50]`; compare
   Seppia tap dump rows against llama.cpp `t_layer_inp` callback at ids
   2/14/26/38/50 or against reference `context_features`; order must be
   ascending `[1,13,25,37,49]`, concatenated last-dim before `fc`.

## 4. Current status / blocks

- PASS: all 58 phase-2 reference/artifact tests pass on minenv Python 3.12.4;
  local GGUF metadata/tensor/offset/quant-block checks pass.
- ISSUES (documented in `VISION_SPEC.md`/`DFLASH2_SPEC.md`): HF vs llama.cpp
  smart_resize ties (`40x40`, `500x500`), HF non-square pos-embedding swap quirk
  vs llama.cpp `swap_pos_wh`, alpha white vs checkerboard, torchvision>=0.27
  LANCZOS requirement, DFlash2 scaling/softcap absence resolved (raw logits),
  HF main assistant model lacks DFlash2 conv/selector.
- BLOCKED (downstream, expected): running full HF Muse-Glimmer/assistant models
  requires upstream class support (main has vision/text model classes but not
  DFlash2 assistant `DFlash2DraftModel`) and torchvision>=0.27; end-to-end
  llama.cpp parity requires building llama.cpp at the pinned commit on a GPU
  host (not done here; only metadata/CPU reference tests run).
