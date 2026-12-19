# DFlash-2 GGUF config/discovery/loader notes (Phase 2)

Scope: `src/models/common/dflash2_config.cpp`, `src/models/common/dflash2.cpp`,
`src/models/common/dflash2_checkpoint.h`. Tests are in `tests/cpu/models_dflash2.cpp`.
No Muse runtime/tap files are changed by this workstream.

Local artifact checked: `/mnt/avd/seppia/models/muse-glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
(1,883,987,232 bytes, 81 tensors, GGUF v3, arch `dflash`).

## 1. GGUF metadata -> `dflash2::Config`

`parse_gguf_config(const gguf::File&)` requires `general.architecture == "dflash"`.
`load_config(path)` accepts a `.gguf` file (or any path recognized as GGUF by magic/extension)
and directories containing `config.json`; `parse_config_json` behavior is unchanged.

| Config field | GGUF key | Value for Muse-Glimmer assistant | Notes |
| --- | --- | --- | --- |
| `hidden_size` | `dflash.embedding_length` | 6656 | required |
| `intermediate_size` | `dflash.feed_forward_length` | 19968 | required |
| `num_layers` | `dflash.block_count` | 5 | required |
| `num_attention_heads` | `dflash.attention.head_count` | 32 | required |
| `num_kv_heads` | `dflash.attention.head_count_kv` | 8 | default = `head_count` |
| `head_dim` | `dflash.attention.key_length` / `value_length` | 128 | both must match if present; fallback `hidden / heads` |
| `is_causal` | `dflash.attention.causal` | `false` | default `false` |
| `rope_theta` | `dflash.rope.freq_base` | 500000.0 | default 10000 |
| `rms_norm_eps` | `dflash.attention.layer_norm_rms_epsilon` | 1e-5 | default 1e-6 |
| `sliding_window` | `dflash.attention.sliding_window` | 2048 | default 0 |
| `use_sliding_window` | `dflash.attention.sliding_window_pattern` | all `true` | array length must equal `num_layers`; mixed patterns are rejected because `Config` has one global flag; absent -> `sliding_window > 0` |
| `block_size` | `dflash.block_size` | 16 | required, 2..16 |
| `mask_token_id` | `tokenizer.ggml.mask_token_id` (fallback `dflash.mask_token_id`) | 201818 | required; checked `< embed.rows` and `< vocab_size` |
| `conv_kernel_size` | `dflash.conv_kernel_size` | 2 | default 0 |
| `conv_group_size` | `dflash.conv_group_size` | 16 | default 0; must divide `hidden_size` |
| `selector_rank` | `dflash.selector_rank` | 256 | required |
| `selector_top_k` | `dflash.selector_top_k` | 16 | default 16 |
| `target_layer_ids` | `dflash.target_layers` | [2,14,26,38,50] -> [1,13,25,37,49] | required array of positive 1-based layer indices; subtract 1; checked non-negative |
| `vocab_size` | `tokenizer.ggml.tokens` count (or `dflash.vocab_size`) | 202048 | token array count is used when present; explicit key is the fallback |
| `valid_vocab_size` | optional `dflash.valid_vocab_size` | 0 | unset in real file; shared target `unembed.rows` / `shared.valid_vocab_size` drive the effective valid vocab (202048) |
| `final_logit_softcapping` | optional `dflash.final_logit_softcapping` | 0.0 | absent in Muse GGUF; resolved spec: raw lm_head logits, NO softcap; target `muse-glimmer.*` keys are never read |
| `output_multiplier` | optional `dflash.output_multiplier` or `dflash.logit_scale` | 1.0 | absent in Muse GGUF; resolved spec: NO target `logit_scale` inheritance |
| `softcap_mode` | optional `dflash.selector_softcap_mode` or `dflash.selector_softcap_after_correction` | `before_correction` | absent in Muse GGUF; selector scores also uncapped |
| `shift_label` | optional `dflash.shift_label` | false | not present in Muse GGUF |
| `num_target_layers` | optional `dflash.num_target_layers` | 0 | metadata only; unused by drafter |

`Config::validate()` runs after GGUF parsing. The Muse JSON `num_target_layers=52` is not
present as a DFlash GGUF key and is not required by the drafter.

## 2. Checkpoint discovery/resolution

- `is_gguf_path(path)` is `checkpoint::is_gguf_file(path)` (regular file with `.gguf` or GGUF magic).
- `is_dflash2_checkpoint(path)`:
  - GGUF file: true iff `general.architecture == "dflash"` (or, if no arch key, `dflash.block_count`
    / `dflash.selector_rank` exists).
  - Directory / `config.json`: existing JSON architecture (`DFlash2DraftModel`,
    `DFlash2BeamDraftModel`, `MiniMaxDFlash2DraftModel`) or `dflash_config.selector_rank > 0` behavior
    preserved.
- `resolve_checkpoint_dir(path)` unchanged (directory containing `config.json`).
- `resolve_checkpoint_path(path)` returns:
  - a dflash `.gguf` file itself;
  - a dflash JSON directory (or `config.json` / safetensors file inside it);
  - if given a plain directory containing a `dflash*.gguf` with arch `dflash`, that GGUF file.
- `discover_checkpoint(model_path)`:
  - returns `model_path` itself if it is already a dflash checkpoint;
  - keeps the existing `dflash2`, `<stem>-dflash2`, `<stem>_dflash2` directory search;
  - scans the model directory for `*.gguf` whose lowercase filename contains `dflash` and whose
    arch is `dflash` (deterministic filename sort);
  - also scans the parent directory for `stem-(_|-)dflash*` or dflash filenames containing the model
    stem.
- `resolve_dflash2_path` accepts a GGUF file or directory through `resolve_checkpoint_path`, then falls
  back to `discover_checkpoint(model_path)` (which finds the sibling
  `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` for the local model directory/file).
- `wants_hybrid_dflash2` therefore works with `settings.weights_path` pointing at a `.gguf` file.

## 3. Exact HF/safetensors <-> GGUF tensor alias map

Resolver `require_checkpoint_tensor(bundle, canonical)` tries: canonical name, `model.`-prefixed name,
existing legacy safetensors aliases (`fc.weight` -> `encoder.fc.weight`;
`hidden_norm.weight` -> `encoder.output_norm_enc.weight`), then the GGUF alias below (also after
stripping a leading `model.`).

| Canonical/HF/safetensors name | GGUF name |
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

### Shape and memory conventions

`check_checkpoint_shape(t, logical_shape)` takes the HF/PyTorch row-major logical shape:
- GGUF (`source_container == gguf`): checkpoint `shape` is ggml `ne`, i.e. reversed relative to the
  logical shape. Matrix logical `[rows=out, cols=in]` -> GGUF `ne=[in, out]`.
- Safetensors: logical shape is compared directly.

Verified against the real Muse drafter:
- `fc.weight`: logical `[6656, 33280]`, GGUF `[33280, 6656]` Q4_K.
- `selector_hidden.weight`: logical `[256, 6656]`, GGUF `[6656, 256]` BF16.
- `selector_{predecessor,successor}.weight`: logical `[202048, 256]`, GGUF `[256, 202048]` BF16.
- `blk.i.ffn_gate/up`: logical `[19968, 6656]`, GGUF `[6656, 19968]` Q4_K.
- `blk.i.ffn_down`: logical `[6656, 19968]`, GGUF `[19968, 6656]` Q4_K.
- Conv bases: logical `[side=2, tap=2, hidden=6656]` (HF `[2, 2, 6656]`), GGUF
  `ne=[6656, 2, 2]`. ggml ne0 is contiguous, so the linear byte order is identical to HF
  `[2,2,6656]` (hidden contiguous per 2x2 tap/side); the loader shape-checks the reversed
  logical shape and uploads the bytes without reordering.

## 4. Loader streaming path (`src/models/common/dflash2.cpp`)

`DFlash2` now constructs `checkpoint::Bundle(checkpoint_path)` (GGUF or safetensors) instead of
`safetensors::Bundle(dir)`.

- BF16/F16/F32/quantized source tensors are converted through
  `dflash2_checkpoint.h::convert_checkpoint_rows_to_bf16` using
  `model::dequant_row_f32` for Q4_K/Q4_1/Q8_0 etc.
- BF16 sources upload directly as mapped-file `UploadSlice`s.
- Non-BF16 sources convert in bounded 16 MiB BF16 row chunks (host peak is one chunk plus one
  float scratch row for quantized formats), uploaded to the BF16 destination (for `bf16` target
  format) or to the existing device staging buffer before `quantize_int4_g128/g32`,
  `quantize_int8_rows`, or `quantize_fp8_rows`.
- Host codebooks (when enabled by VRAM policy) convert/copy in bounded chunks into the existing
  pinned host staging buffer; BF16 codebooks use direct `Uploader::read_host` from the mapping.
- The existing safetensors behavior, staging buffer, requant paths, and `load_codebook_to_host`
  layout are preserved.
- The loader log includes `source=gguf|safetensors`; the fingerprint now also hashes
  `weights::Container` source kind in addition to config dimensions and resolved weight format.
- `validate_shared_weights` additionally rejects `embed_on_host == true` with non-BF16 embed format
  (Q4_K target embeds must stay device-resident for the BF16 host embed path).

## 5. Muse shared-target assumptions (for runtime/tap worker)

`DFlash2` expects `draft::SharedWeights` from `MuseGlimmerRuntime::shared_drafter_weights()`:
- `embed = weights_->embed` (target `token_embd.weight`, Q4_K, `embed_on_host=false`);
- `embed_norm_dev = nullptr` (Muse DFlash embeds raw tokens; no weightless target embed norm in the
  drafter path);
- `unembed = weights_->lm_head` (target `output.weight`, Q4_K, rows=202048, cols=6656);
- `valid_vocab_size = 202048`;
- `image_placeholder_token_id = 200092` (optional for drafter; provided by runtime).
- `requested_tap_layers()` returns `[1, 13, 25, 37, 49]`; Muse forward must capture the output of
  those 0-based target layers (input to layers 2,14,26,38,50) into the tap buffer in that order.
  Context concat is ascending `[T, 5*6656] = [T, 33280]`, then `fc` (no bias) then weighted RMSNorm
  `enc.output_norm.weight` (eps 1e-5). There is no per-tap `fc_norm`.
- Conv layout (exact from `DFLASH2_SPEC.md` §2.3): each layer has two conv sites; dynamic
  coefficient projection output per token has layout `(groups, kernel, 2)` with linear index
  `g + groups*(tap + kernel*side)` (groups=416, kernel=2, 2 sides); base GGUF `[hidden,2,2]`
  has memory index `h + hidden*(tap + kernel*side)` = HF `[2,2,hidden]` transposed `(2,1,0)`.
  Loader uploads the GGUF bytes flat (no reorder) and shape-checks the transposed logical shape.
  Conv is block-local, broadcasts dynamic coefficients over each group of 16 hidden channels,
  and zeroes taps with `pos < tap`.
- Mask semantics: all 5 layers are non-causal sliding-window 2048; HF/spec predicate is
  `abs(q_idx - kv_idx) <= 2048` inclusive (2049-position span), not causal `kv_idx > q_idx-2048`
  and not `q_idx - kv_idx < 2048`. Existing shared `dflash2_kernels.cu::block_attention` uses
  `k_lo = q_pos - (sliding_window - 1)` (2048 span) for its ring lower bound; for contexts
  <=2047 tokens this is equivalent, but a >2048-context fixture should verify/align the
  inclusive boundary before trusting parity (see gaps).
- `q4_lm_head_topk` / `repack_to_q4_tiles` / `supports_compact_q4_head` accept
  `DenseFormat::q4_k` row-major with cols=6656 (`cols % 256 == 0`) and `row_map == nullptr`;
  the constructor also measures compact-Q4 scratch for Q4_K unembed descriptors.

Constructor/loader notes:
- **Selector scaling/softcap resolved (see `DFLASH2_SPEC.md` §3.1):** Muse DFlash2 consumes
  **raw target `output.weight` logits** with `output_multiplier=1.0` and
  `final_logit_softcapping=0`; selector transition scores are not softcapped either. Do not
  inherit the target model's `muse-glimmer.logit_scale` (0.196116...) or
  `muse-glimmer.final_logit_softcapping` (20). `Config` keeps the existing defaults and
  `parse_gguf_config` reads only explicit `dflash.*` keys if a future checkpoint carries them;
  target-prefixed keys are ignored (covered by a synthetic test).
- Memory policy still needs to account for dequantized drafter VRAM:
  Q4_K -> BF16 ~5.6 GB VRAM; int8/int4 staging/requant is smaller. With Muse profile defaults the
  engine currently selects bf16 when target dense is bf16, otherwise int8 unless
  `--quant drafter=int4|int8|bf16` overrides.

## 6. Tests added (all in `tests/cpu/models_dflash2.cpp`)

- `test_gguf_config_parsing_and_validation`: synthetic Muse metadata GGUF parsing of every field,
  target_layers 1-based -> 0-based conversion, tokenizer-count vocab and `dflash.vocab_size`
  fallback, rejection of wrong arch / missing target_layers / mixed sliding pattern / missing mask /
  invalid 0 target index.
- `test_gguf_checkpoint_discovery`: `is_dflash2_checkpoint` for GGUF file and JSON directory,
  `resolve_checkpoint_path`, sibling GGUF discovery from model directory and model file path,
  `wants_hybrid_dflash2` with GGUF `weights_path`, wrong-arch rejection.
- `test_gguf_aliases_shapes_and_row_conversion`: assertions for the complete alias table, synthetic
  GGUF with reversed shapes (including conv base `[hidden,2,2]`), missing tensor rejection, wrong
  shape rejection, BF16 row conversion bounds.
- `test_muse_shared_q4_validation`: Muse Q4_K shared embed/unembed validation, `embed_norm_dev=null`,
  host-Q4_K rejection, bf16 host embed acceptance, bad mask/unembed rejection.
- `test_real_muse_glimmer_dflash_gguf`: when the local `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  exists, validates all parsed config fields, discovery from its directory, all 81 tensor aliases
  and storage types/shapes, and dequantizes 2 rows of `fc.weight` from Q4_K to host BF16.
- CUDA-only additions in `test_nn_ctx_measure_sizing`: Q4_K `supports_compact_q4_head`,
  `supports_q4_lm_head_topk` for Muse shape (202048x6656), compact scratch measurement for Muse
  config.

Commands used to verify are recorded in the handoff report; the CPU test suite target
`test_models_dflash2` was built with the `cpu-tests` preset.

## 7. Resolved reference facts and remaining gaps / unknowns

Resolved by reference worker (`DFLASH2_SPEC.md` / `PARITY_PHASE2.md`, commit `5786585`):
1. **Selector scaling/softcap**: raw target `output.weight` logits; `output_multiplier=1.0`,
   no final softcap, no selector score softcap. Existing `Config` defaults match; target
   metadata keys are ignored. No longer an unresolved blocker for DFlash2 selection.
2. **Conv layout**: base GGUF `[hidden,2,2]` memory is HF `[2,2,hidden]` transposed `(2,1,0)`;
   dynamic output per token is `(groups, kernel, 2)` with index
   `g + groups*(tap + kernel*side)`; two sides (pre/post submodule), block-local zero padding
   for `pos < tap`, group broadcast across 16 hidden channels. Loader shape check matches this
   transpose and preserves byte order.
3. **Mask**: HF/spec is bidirectional SWA `abs(q_idx-kv_idx) <= 2048` inclusive (2049 span);
   all 5 layers sliding/non-causal. Existing shared kernel ring lower bound is
   2048-span (`q_pos-(W-1)`) so long-context (>2047 tokens) boundary needs parity verification.
4. **Taps**: HF target output layers `[1,13,25,37,49]`; GGUF `target_layers=[2,14,26,38,50]`
   subtract 1; concat ascending, `fc` no bias, weighted RMSNorm `enc.output_norm` eps 1e-5,
   no per-tap norm. Shared target embed raw (no embed norm); mask row 201818.
5. **HF main assistant limitation**: Transformers main's `MuseGlimmerAssistantModel` is
   DFlash1-style (no conv/selector); use llama.cpp as the executable DFlash2 reference.

Remaining gaps/unknowns:
1. **Native Q4_K drafter storage was not added.** Internal drafter weights (including `fc`,
   projections, MLP, conv projections) are dequantized to BF16 and requantized to the requested
   int8/int4 (or kept BF16). This is functionally compatible but not bit-identical to llama.cpp's
   native Q4_K matvecs; acceptance/perplexity parity still needs D3 testing.
2. **Full `DFlash2` constructor / GPU load was not run in this phase** (shared GPU, 30B target not
   loaded here). Host config/discovery/alias/shape validation and row dequant were tested; the
   `src/models/common/dflash2.cpp` loader was compile-checked by the CUDA build target. End-to-end
   drafter load with target `embed`/`unembed` Q4_K and `embed_norm_dev=nullptr` needs runtime
   integration testing once Muse `shared_drafter_weights()` is wired.
3. **`--embed-host` with Q4_K target embed** remains unsupported (explicit validation error);
   Muse runtime must keep the target embed on device or extend host embedding to dequantize Q4_K.
4. **Q4_K compact head kernels** are metadata/shape-capable in the CPU/CUDA checks above, but the
   actual target Q4_K unembed repack/topk path has not been numerically validated against a 202048
   vocab target.
5. **Real GGUF has no `dflash.vocab_size`**; vocab 202048 comes from `tokenizer.ggml.tokens` count.
   The explicit `dflash.vocab_size` key exists only as a fallback for synthetic/minimal files.
6. **Conv base layout and non-causal sliding-window boundary** need a single-layer and
   long-context (>2048 tokens) oracle against llama.cpp in D3; loader shape/byte order is
   validated but the shared `block_attention` window predicate is off by one relative to the
   HF/spec inclusive `abs <= 2048` predicate at the lower context edge.
7. **No full target/drafter end-to-end run** exists yet; `seppia validate --compare-logits` and
   draft acceptance parity versus llama.cpp remain for D2/D3.
