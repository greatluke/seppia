# Muse-Glimmer Phase 2 — vision tower + DFlash2 (parallel workstreams)

Base commit: `b0ab5e1` on `muse-glimmer-port`. Reference design: `docs/muse_glimmer/VISION_AND_DRAFTING_PLAN.md`
with facts in `docs/muse_glimmer/ARCHITECTURE.md`, `TENSOR_MAP.md`, and `tests/muse_glimmer/reference_*`.

Workers run in isolated worktrees/branches and must not edit outside their ownership.

## 1. `mg2-vision` — vision tower (mmproj loader + preprocessing + encoder)
Worktree `/mnt/avd/seppia/worktrees/mg2-vision`.
Owns new files `src/models/muse_glimmer/vision*.{h,cpp,cu,cuh}` (all `vision*` files),
new tests under `tests/muse_glimmer/vision/` / `tests/cpu/models_muse_glimmer_vision.cpp`,
and (only if needed) Muse vision-resize helpers. Do not edit `src/models/muse_glimmer/forward.cpp`,
`state.cpp`, `muse_glimmer.cpp`, `probe.cpp`, CMake, or `src/models/common/*`.
Deliver: mmproj GGUF parser/loader (use `model::dequant_row_f32` from
`models/common/nvfp4_reorder.h` for Q4_1/Q8_0/Q4_K rows), exact HF smart_resize/LANCZOS
preprocess helper, CUDA vision encoder for Perception Encoder (50 layers, 16×96 heads,
exact GELU, biased LayerNorm/linears, axial 2D RoPE, window/full schedule, 2×2 pixel
shuffle, 3-layer projector + weightless RMSNorm) producing BF16 `[n_tokens, 6656]`.
Provide a clean `MuseVisionEncoder` API that the main runtime can call with RGB bytes and
dims. Reference tests on small shapes and a real mmproj load/manifest check.

## 2. `mg2-dflash` — DFlash2 GGUF config/discovery/loader + Muse drafter model
Worktree `/mnt/avd/seppia/worktrees/mg2-dflash`.
Owns `src/models/common/dflash2*`, `src/models/common/draft_make.cpp` (only if needed),
and new tests `tests/cpu/models_muse_glimmer_dflash.cpp` etc. Do not edit
`src/models/muse_glimmer/*` or CMake.
Deliver: GGUF config parsing (`dflash.*` metadata, target_layers−1, mask token,
vocab 202048), GGUF checkpoint detection/discovery including `dflash-*.gguf` files,
`checkpoint::Bundle`-based loader with GGUF tensor alias table and chunked host dequant
(via `model::dequant_row_f32`) for `fc`, norms, selector, 5 layers (incl. Q4_K/Q4_1
weights and conv tensors), preserving existing safetensors DFlash2 behavior. Add
unit/integration tests with the real local
`/mnt/avd/seppia/models/muse-glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` and synthetic
metadata validation. Document any selector/softcap unknowns.

## 3. `mg2-taps` — Muse runtime tap capture + shared drafter wiring
Worktree `/mnt/avd/seppia/worktrees/mg2-taps`.
Owns existing `src/models/muse_glimmer/{internal.h,forward.cpp,state.cpp,batch.cpp,muse_glimmer.cpp,probe.cpp,load.cpp,ops.*}`
and new tap tests under `tests/muse_glimmer/`. Do not edit `src/models/muse_glimmer/vision*`
or `src/models/common/dflash2*` or CMake.
Deliver: `shared_drafter_weights()` exposing target Q4_K `embed` (no embed norm),
`unembed`, valid vocab 202048, image token id; `bind_drafter` map of requested target
layers `[1,13,25,37,49]`; tap capture in prefill and decode into BF16
`[rows, num_taps*hidden]` matching Seppia's existing `PrefillResult`/`BatchResult` tap
conventions (`verified_taps_bf16_dev`, `tap_row_stride_elems`); verify against
qwen4/inkling2 runtime patterns and `draft::Drafter` API; enable `has_drafter`,
`default_drafter_kind` behavior as appropriate; update memory footprint for drafter
weight size in `probe_footprint`; keep text-only behavior intact. Add CPU/unit tests
where possible and document hooks required from `draft::Drafter` (`observe_slot`,
`record_taps`, etc.).

## 4. `mg2-ref` — Phase 2 reference/parity harness and spec audit
Worktree `/mnt/avd/seppia/worktrees/mg2-ref`.
Owns new files only under `docs/muse_glimmer/` and `tests/muse_glimmer/reference_*`,
`tools/muse_glimmer_*`. No production edits.
Deliver: exact source-verified spec for vision preprocessing/encoder (including window
schedule, block order, RoPE convention, pos-embed interpolation, pixel shuffle,
projector) and DFlash2 drafter forward/selector semantics (including logit scale/softcap
and conv layout), CPU/Python reference helpers + tests for vision projector / DFlash2
selector, and concrete parity commands/checklists for integration.
