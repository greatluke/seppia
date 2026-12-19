# Muse-Glimmer 1.5-30B → Seppia port plan

Status: in progress. Base commit `e0e19aaa5840de29f63d4482ab63c35673edeac5` (Seppia `main`).
Upstream feature request: https://github.com/sfumato-ai/seppia/issues/368 (Backlog, unassigned).

## Goal

Native Seppia runtime for `meta-models/Muse-Glimmer-1.5-30B` (Apache-2.0, dense 30B
text + 1.9B vision): text decoder + GGUF/Safetensors load + DFlash2 drafting + vision,
exposed through existing OpenAI/Anthropic server and router. Keep every existing model
working; do not regress Qwen4/Inkling-2.

## Target architecture (from issue #368 + HF model card)

Text decoder (`model_type: muse_glimmer_text`, GGUF arch `muse-glimmer`):

- 52 dense layers, hidden 6656, FFN 19968 (`silu` SwiGLU), vocab 202048, untied embeddings
- 32 query heads / 2 KV heads / head_dim 128 (16:1 GQA)
- `layer_types`: 39 × `sliding_attention` (window 2048, RoPE θ=500000),
  13 × `full_attention` (NoPE — `layer_rope_theta[i]=0`, global, max pos 1048576)
- Gated attention, `qk_scale_factor=3.87`, `output_multiplier=0.19611613513818404`
  (`1/sqrt(26)`), `rms_norm_eps=1e-5`, `post_norm_eps=1e-8`,
  `final_logit_softcapping=20.0`
- Chat/reasoning effort: `low | medium | high | xhigh` (default xhigh upstream)
- Vision (phase 2): ~1.9B Perception Encoder ViT-G/14 (hidden 1536, FFN 8960, GELU,
  50 layers with 3:1 window/full, merge_size 2, projector 6144→4096→6656,
  image token 200092 / video token 200091)
- Drafter: DFlash2 sidecar (Q4_K_M 1.75 GiB / Q8_0 2.76 GiB)
- KV: only 13 global layers keep a growing cache; 2 KV heads × 128 dim;
  full 1M context target on 32 GiB card.
- Reference artifacts: `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B`.
  Local copy being downloaded to `/mnt/avd/seppia/models/muse-glimmer/`
  (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `dflash-...-Q4_K_M.gguf`, `mmproj-...-Q4_K_M.gguf`).

## Parallel workstreams (disjoint file ownership)

Each worker has its own git worktree + branch. **Do not edit files outside your ownership**;
base-file edits belong to the scaffold worker so merges stay conflict-free. Report PASS /
ISSUES / BLOCKED with commit SHA, files changed, and what was verified.

### 1. `mg-scaffold` — model family, config, probe, chat dialect, build registration
Worktree: `/mnt/avd/seppia/worktrees/mg-scaffold` — branch `mg-scaffold`
Owns:
- `include/seppia/model_config.h` (add `ModelConfig::muse_glimmer_15_30b()` and needed
  fields: local/full layer schedule or NoPE mask, qk scale, output multiplier,
  post-norm eps, final softcap; keep existing aggregate initializers working)
- `src/models/common/model.h` (`ArchFamily::muse_glimmer`, name table)
- `src/models/common/registry.cpp` (register `muse_glimmer::family()` and factory)
- `src/models/muse_glimmer/probe.h`, `probe.cpp`, `dialect.*` (or `src/text/` additions if
  required by existing pattern), `arch.h`
- `src/engine/live.cpp` (`muse_glimmer::register_family()` call if runtime stub exists)
- `CMakeLists.txt` (host target + source lists; add new files from other workers behind
  their expected names: `src/models/muse_glimmer/load.cpp`, `forward.cpp`, `state.cpp`,
  `batch.cpp`, `muse_glimmer.cpp`; use `#if`-free placeholders? Coordinate by keeping
  CMake additions minimal until files exist)
- tests for config JSON/GGUF parsing and arch detection (`tests/...`)
Deliverable: branch builds (host/tests at minimum), detects GGUF arch `muse-glimmer`
and JSON `muse_glimmer_text`, parses target fields, registers family; `open_model` may
report unsupported until runtime lands. Do not implement kernels/loader/vision.

### 2. `mg-attn` — attention kernels for Muse-Glimmer geometry
Worktree: `/mnt/avd/seppia/worktrees/mg-attn` — branch `mg-attn`
Owns new files only, e.g. `src/kernels/attn/muse_glimmer_*.h/.cu/.cuh` and
`tests/muse_glimmer/attn_*`; do **not** edit shared CMake/base files.
Task: inspect existing `kernels/attn/gqa_qsa.*`, `qwen4/kernels/*`, `inkling2/kernels/*`
and `nn/attn.*`; design + implement minimal correct CUDA primitives for:
- GQA 32 Q / 2 KV / head_dim 128 (`16:1`), BF16 activations / FP16-or-BF16 KV first
- sliding-window 2048 causal attention with RoPE on local layers
- full causal attention NoPE on global layers
- gated attention + `qk_scale_factor` (3.87) + output gate
- prefill and decode (batch-friendly layout if feasible); KV formats can start BF16 only
Provide exact interfaces, standalone compile/test (`nvcc`/small CUDA test or Python
reference comparison), and document formulas/assumptions. If full performance tuning is
out of scope, deliver a working reference kernel + integration notes. Report PASS/ISSUES/BLOCKED.

### 3. `mg-loader` — weights loader and tensor mapping
Worktree: `/mnt/avd/seppia/worktrees/mg-loader` — branch `mg-loader`
Owns new files under `src/models/muse_glimmer/load*`, e.g. `load_muse.h/.cpp`,
`names.*`, and `docs/muse_glimmer/TENSOR_MAP.md`; no shared base-file edits.
Task: inspect `src/core/gguf.*`, `src/core/safetensors.*`, `src/weights/**`,
`src/models/qwen35/load.cpp`, `src/models/inkling2/load.cpp` and the downloaded GGUF
metadata; define a `MuseGlimmerWeights` struct and map all tensors (embed, 52 layers:
q/k/v/o/gate, SwiGLU gate/up/down, norms, post norms; head; any final norm/softcap params).
Support GGUF (at least Q4_K/UD-Q4_K_XL; note quant types present) and stubs for
Safetensors if feasible. Include a small manifest/extension-check tool or unit test that
lists missing/unexpected tensors from the GGUF without allocating VRAM. Report exact
mapping and PASS/ISSUES/BLOCKED.

### 4. `mg-reference` — reference math, tokenizer/chat template, verification harness, vision/DFlash2 notes
Worktree: `/mnt/avd/seppia/worktrees/mg-reference` — branch `mg-reference`
Owns `docs/muse_glimmer/*`, `tests/muse_glimmer/reference_*`, `tools/muse_glimmer_*`; no
production source edits.
Task:
- Pull exact config/chat_template/generation_config from
  `meta-models/Muse-Glimmer-1.5-30B` (HF) and inspect the downloaded GGUF metadata/tokenizer;
  document layer schedule, norm placement, RoPE per layer, gated attention details,
  softcap/output multiplier, prompt format, `reasoning_effort` mapping.
- Build a small reference checker (Python/numpy or CPU) for the residual/MLP/RMSNorm math
  and, if possible, load one-layer weights from the GGUF with available tools (`gguf`
  python or parse header) to produce shape/scale checks. Produce golden test descriptions
  for logits/needle tests (no GPU allocation).
- Document Vision (Perception Encoder) integration plan against `src/models/common/qwen_vision.*`
  and `src/image/*`, and DFlash2 adaptation plan against `src/models/common/dflash2*`.
- Report factual findings and any plan corrections (PASS/ISSUES/BLOCKED).

## Integration schedule (after parallel pass)

1. Merge scaffold + kernel spec + loader in dependency order; resolve CMake.
2. Implement `ModelRuntime` (`muse_glimmer.cpp`, `forward.cpp`, `state.cpp`, `batch.cpp`,
   `prompt.cpp`) reusing primitives; text-only single-slot first, then paged KV/batching/
   CUDA graphs, then serve/cache/drafting.
3. Validate: tokenizer roundtrip, config parse, layer parity vs llama.cpp/reference,
   greedy output sanity, 1M context fill/VRAM, perf vs llama.cpp; then vision and DFlash2.
4. Wire `muse-glimmer-1.5` into `/mnt/avd/router/engine_router.py`, OpenCode/opencodex,
   and LongContext proxy if applicable; only after Seppia serves it cleanly.
5. Never replace installed `/mnt/avd/seppia/bin/seppia` until a tested build passes.

## Constraints

- Seppia is BUSL-1.1; personal fork/use is fine; keep upstream notices.
- Preserve existing model behavior; build with `CMakePresets.json` (CUDA 13.5 / Ninja on
  this machine); tests must not require downloading weights unless explicitly gated.
- Avoid touching `/home/tmmh` OpenCode/router configs from workers; integration owner does that.
- Workers must not modify `/mnt/avd/seppia/bin/seppia` or running services.
