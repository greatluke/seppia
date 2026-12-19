# Muse-Glimmer 1.5-30B → Seppia verification plan

Scope: concrete parity and kill-gate tests for the port described in
`docs/MUSE_GLIMMER_PORT_PLAN.md` and the facts in `docs/muse_glimmer/ARCHITECTURE.md`.
Tiers are ordered so a failure at a low tier is caught before allocating the 30B model.

> Status of the reference harness in this worktree: **implemented and passing** —
> `tests/muse_glimmer/reference_verify.py` (30 tests: reference math, HF/GGUF artifact facts,
> real local GGUF metadata/tensors, tokenizer/template goldens). Full-model logits and
> runtime tests below are the next gates after the scaffold/loader/kernel/model workers land.

## 0. Artifacts and aliases used below

```text
MODEL_DIR=/mnt/avd/seppia/models/muse-glimmer
MAIN_GGUF=$MODEL_DIR/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
MMPROJ_GGUF=$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
DRAFT_GGUF=$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
REF_ART=docs/muse_glimmer/reference_artifacts
PY=/home/tmmh/.virtualenvs/minenv/bin/python
```

Expected config fingerprints (recorded in `tests/muse_glimmer/reference_golden.json`):
- base HF revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
- `chat_template.jinja` sha256 `ea996e9c…` (`REF_ART/chat_template.jinja`, 17,034 bytes; GGUF
  copy is byte-identical)
- `tokenizer.json` sha256 `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`
  (28,129,897 bytes; not committed — fetch once or point `MUSE_GLIMMER_TOKENIZER_JSON` at it)

## 1. Tier 0 — CPU reference checks (implemented here)

Run the self-contained suite:

```bash
cd /mnt/avd/seppia/worktrees/mg-reference
MUSE_GLIMMER_TOKENIZER_JSON=/tmp/mg_tokenizer.json \
  $PY tests/muse_glimmer/reference_verify.py
```

Optional `--no-gguf` skips the real local GGUF tests; without the tokenizer path the
tokenizer roundtrip test skips while all other tests run. Pass criteria: 30/30 OK.

What it already gates:
- `reference_math_test.py` (16 tests): RMSNorm/CenteredRMSNorm/LayerNorm formulas,
  qk-scale 3.87, HF rotate-half vs GGUF-interleaved RoPE equivalence after
  `unpermute_for_rope`, sliding-window mask (`kv_idx > q_idx - 2048`), local vs NoPE
  layer behavior, GQA/gate math, SwiGLU, HF-centered vs GGUF-shifted norm equivalence,
  logits multiplier+softcap, normed embedding, exact GELU/projector/pixel-shuffle.
- `reference_artifacts_test.py` facts: all SHA-256s, config fields, layer schedule,
  vision `37 window / 13 full` schedule, assistant config/taps, processor config,
  chat template reasoning map/default, chat template golden renders (low/medium/high/
  xhigh), invalid effort rejection, tokenizer golden encode/decode samples.
- `reference_gguf_test.py`: synthetic parser test + metadata/tensor inventories for all
  three local GGUF files (main 731 tensors Q4_K/F32, mmproj 810 tensors
  Q4_1/Q8_0/F32/BF16, drafter 81 tensors Q4_K/F32/BF16); all 104 synthesized
  `attn_q_norm=3.87`, `attn_k_norm=1.0` weights.

Any change to reference math or artifact interpretation must keep these green.

## 2. Tier 1 — C++ host tests: config, probe, loader, tokenizer, template, dialect

Add CPU-only C++ tests under `tests/cpu/`/`tests/l0` as the workers land (names are a
plan; use the final test target names):

1. **Config/detection** (`models_muse_glimmer.cpp`):
   - HF `config.json` parses top-level `model_type=muse_glimmer`, nested text/vision config;
     all numeric fields from §1 of ARCHITECTURE.md; layer schedule round-trips 39/13;
     `layer_rope_theta=0` mask exactly `[3,7,…,51]`; vision 37/13 mask.
   - GGUF probe accepts arch `muse-glimmer`; rejects wrong arch; key checks for
     `logit_scale=0.196116…`, `final_logit_softcapping=20.0`, `sliding_window_pattern`,
     no `qk_scale_factor` key, `rms_norm_eps=1e-5`; loader must use `post_norm_eps=1e-8`.
2. **GGUF loader tensor map** (`models_muse_glimmer_loader.cpp` / existing `models_*`):
   - Assert exact 731/810/81 tensor names/shapes/types, no missing/extra tensors.
   - Assert 104 synthesized q/k norm tensors are constant 3.87/1.0 and that Q/K weights
     are loaded without double-scaling and with the GGUF interleaved layout; verify the
     loader does **not** add +1 to norms again (GGUF already shifted).
   - Assert `dflash.target_layers=[2,14,26,38,50]` maps to 0-based taps
     `[1,13,25,37,49]` in the drafter config.
3. **Tokenizer/template roundtrip** (`models_muse_glimmer_chat.cpp`):
   - `Tokenizer::from_gguf` and JSON tokenizer: samples in `reference_golden.json`
     encode/decode exactly (`ids_no_special`, `ids_with_special`, tokens, decoded strings);
     special ids 200000/200001/200007/200008/200018/200022/200023/200080..200092;
     `tokenizer.ggml.pre=="inkling2"` uses the o200k split rule (explicit regression).
   - Template: render the four golden conversations byte-for-byte with fixed
     `cutoff_date=2026-02-28`, `current_date=2026-12-19`; default effort xhigh gives
     `Reasoning strength: 512.`; low/medium/high give 8/32/256; invalid `none` errors;
     tool definitions render JSON schema blocks and tool-call ATEM markup; escaping
     `<|`→`< |` etc.; consecutive same-role `<|eom|>` behavior; final prompt ends with
     `<|start|>assistant` when `add_generation_prompt=true`.
   - **Known Seppia gap to fix before template test passes**: `src/text/chat.cpp`
     `k_generation_tags` lists `{%- generation -%}`/`{% generation %}` variants but not
     the released template's `{%- generation %}` and `{%- endgeneration %}` (space before
     `%}`). Extend stripping (or support the extension) and add an exact regression test
     on the released template bytes. Also decide whether to inject `current_date`
     (template defaults to none when `strftime_now` is undefined; upstream defines it).
   - Tool calls: template requires `tool_call.function.arguments` to be a JSON object;
     test OpenAI-compatible string arguments are parsed before render or rejected with the
     documented error; test reasoning_content ↔ `to=self` roundtrip and stop at
     `<|eot|>`/`<|eom|>`.
4. **Vision preprocessing/loader unit tests**:
   - `smart_resize` matches HF for a table of sizes (including cap 4096 merged tokens);
   - patchify layout `(temporal, channel, patch_h, patch_w)` and temporal slab sum for
     images; pixel-shuffle mapping matches reference_math;
   - GGUF Q4_1/Q8_0/F32/BF16 mmproj loader once host dequant/packing exists.

## 3. Tier 2 — Per-layer and small-slice mathematical parity

Goal: localize any numerical bug to a projection, norm, RoPE, mask, gate, or logits step
before running the 30B model.

1. **Layer 0 Python reference from real GGUF slice** (optional but recommended):
   - Add a small Python dequantizer (Q4_K/Q4_1/Q8_0 via existing formulas in
     `src/models/common/nvfp4_reorder.cpp::dequant_row_f32` or `gguf` Python package) that
     reads only one layer's tensors from `$MAIN_GGUF` (approx 456M params; dequantized
     float32 ~1.8 GB host RAM).
   - Feed deterministic hidden states `x` (e.g. 4 tokens from embedding rows) through
     `reference_math.decoder_layer(..., centered_norms=False, use_hf_rope=False)` using
     GGUF layout (norms already +1; q_norm weight 3.87/k_norm 1.0; no RoPE on full layer
     3). Compare against Seppia layer debug dump (add an env-gated host/device dump in
     the model runtime or a small L0 test kernel that runs one layer on the same `x`):
     target `max_abs <= 2e-2` BF16/quant vs BF16 compute for Q4_K weights, or
     `rtol <= 1e-3, atol <= 1e-3` when both sides use identical dequantized FP32/BF16
     operands.
   - Do this for layer 0 (sliding+RoPE) and layer 3 (full+NoPE); compare intermediate
     `h` after input norm, attention output after gate/o_proj, MLP output, and residual
     outputs. Also add an attention-mask unit test on sequence length 4096 with keys
     outside `[q-2047, q]` set to poison values.
2. **Rotary/normalization unit tests**: already in `reference_math_test.py`; C++ kernel
   tests must compare against same values (HF vs GGUF layout, 3.87 folded vs weightless,
   NoPE no position dependence).
3. **Vision layer slice**: same approach for one vision block (hidden 1536, 16 heads×96,
   exact erf GELU, LayerNorm eps1e-5, axial 2D RoPE) and projector (6144→4096→4096→6656
   with double GELU + weightless RMSNorm), comparing host float32 reference vs device
   BF16 within BF16 tolerance (`max_abs <= 2e-2`, cosine >= 0.9999).

## 4. Tier 3 — Full-model logits and greedy parity

Full 30B BF16 HF inference is ~60 GB weights and is not feasible on the 32 GB RTX 5090
alone. The available independent reference is llama.cpp master, which already has
`conversion/muse_glimmer.py` and `src/models/muse-glimmer.cpp`, and consumes the exact
local Q4_K GGUF. (No llama.cpp binary is installed on this host; build it separately or
use a trusted GPU host. HF `transformers` main also has `MuseGlimmerForConditionalGeneration`
but requires a larger VRAM/CPU-offload setup and the local `transformers==4.57.6` does not
contain the class.)

### 4.1 Fixed prompt suite

Create `tests/golden/muse_glimmer/prompts.json` (small, committed) with deterministic
entries (format accepted by `seppia validate --prompts`):

```json
[
  {"name": "user_hello_xhigh", "prompt": "Hello"},
  {"name": "user_hello_low", "prompt": "Hello", "effort": "low"},
  {"name": "user_math", "prompt": "What is 84 * 3 / 2?"},
  {"name": "user_code", "prompt": "Write a Python function that returns the n-th Fibonacci number.\nAnswer with code only."},
  {"name": "long_context_parity", "prompt": "<~1500-token deterministic synthetic text ending in a question>"},
  {"name": "chat_tools", "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
   "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}
]
```

Record expected greedy tokens / full-vocab logits from the independent reference (llama.cpp
on the same Q4_K GGUF, and if available a BF16 HF run for quality reference). For full logits,
convert llama.cpp logits into Seppia's `SEPLOG1\0` file (`src/cli/validate.cpp`); gate:

```bash
# Seppia build under test (after serving exists); record once from accepted reference build or convert llama.cpp logits
./build/sm120/seppia validate <MODEL_FLAGS> --prompts tests/golden/muse_glimmer/prompts.json \
    --record-logits /tmp/mg_ref.bin --decode-steps 8
# Candidate implementation:
./build/sm120/seppia validate <MODEL_FLAGS> --prompts tests/golden/muse_glimmer/prompts.json \
    --compare-logits /tmp/mg_ref.bin --max-kl 0.15 --max-mean-kl 0.02 --min-top1 0.99 --json /tmp/mg_compare.json
# Greedy full-sequence comparison:
./build/sm120/seppia validate <MODEL_FLAGS> --prompts tests/golden/muse_glimmer/prompts.json \
    --gen-tokens 64 --temperature 0 --json /tmp/mg_gen.json
```

Acceptance: default `--compare-logits` thresholds pass at every stage (`top1 >= 0.99`,
per-stage KL ≤ 0.15, mean KL ≤ 0.02); prompt prefills and 8+ decode steps; greedy outputs
match first 32 tokens exactly for `temperature=0` recording. If Seppia loads the identical
Q4_K GGUF and uses BF16 math, differences should be far below these ceilings; log every
stage's max_diff/RMSE/cosine from `compare_full_logits` and investigate any stage KL > 0.05.

### 4.2 Greedy sanity prompts

Record expected outputs from llama.cpp first (never hard-code guessed model answers).
Suggested smoke prompts from the HF model card plus agentic checks:

- `Hello` / `What is 84 * 3 / 2?` → finite logits, stop at EOS/EOT, deterministic under
  temperature 0.
- `Write a short haiku about rain.` → non-empty coherent output; no `<|start|>`/`<|message|>`
  leaked into `content`.
- Tool-call prompt with `get_weather("Paris")` → emits
  `<|start|>assistant to=get_weather<|message|><atem:function_calls>…` or `to=user`
  reasoning+answer; server parser returns valid OpenAI tool_calls/JSON.
- Reasoning effort sweep: same prompt with low/high/xhigh produces distinct system
  strength (`8/256/512`) and reasoning_content separated from content.
- Media prompt (phase 2): 40×40 / 320×80 / 896×896 PNG fixtures → correct `<|patch|>` count
  `(H/28)*(W/28)` after smart_resize, image_start/end framing, no cross-image attention.

### 4.3 Integration/regression tests (existing Seppia gates)

- `ctest` CPU/host tests for new parser/tokenizer/chat config; existing `text_*`,
  `serve_*`, `models_*` unchanged.
- Add `muse_glimmer` model contract test (l0) analogous to `tests/l0/model_contract.cpp`
  for width-1 eager vs CUDA-graph decode bit identity and solo vs batched (`check_serve_identity.py`).
- Keep Qwen4/Inkling/Qwen35 existing golden tests green (no shared-behavior regression;
  e.g. chat template stripping change must not alter other dialects).

## 5. Tier 4 — 1M context, sliding-window, needle, and VRAM ceiling

Model geometry: only the 13 global full layers (3,7,…,51) keep a growing KV cache; the
39 SWA layers keep a fixed 2048-token ring. With 2 KV heads × 128 dim × (K+V):

| Cache | Bytes/token/layer | 13 global layers, 1,048,576 tokens | 39 SWA rings (2048 tokens) |
| --- | ---: | ---: | ---: |
| BF16/FP16 KV | 1,024 B | 13,312 MiB (13.00 GiB) | 78 MiB |
| 8-bit K+V (incl. scale approx) | ~512–544 B | ~6,656–7,072 MiB (6.50–6.91 GiB) | ~39–41 MiB |
| 4-bit K+V (grouped, scale/zero overhead) | ~256–300 B | ~3,328–3,900 MiB (3.25–3.81 GiB) | ~20–24 MiB |

Model/vision/drafter weights on disk: 14.61 GiB (main UD-Q4_K_XL) + 1.55 GiB (mmproj
Q4_K_M) + 1.75 GiB (drafter Q4_K_M) = 17.91 GiB. Add runtime workspaces/activations and
the **28 GiB VRAM budget ceiling** (RTX 5090 physically reports 32,607 MiB = 31.84 GiB;
plan constraint is to stay ≤ 28 GiB usable/reserved): at 1M tokens, BF16 global KV
(13.0 GiB) cannot fit the 28 GiB ceiling together with all weights (≈32+ GiB total);
8-bit global KV (~6.5–7 GiB) is borderline/feasible (~26–27 GiB with ~1–2 GiB workspace);
4-bit global KV (~3.3–3.8 GiB) gives comfortable headroom (~23–24 GiB), matching the
model card's hybrid KV design. If vision is only dynamic/on-demand with the mmproj on
host RAM, budget ≤28 GiB even with less quantized KV; verify the actual mode chosen.

VRAM/kv tests:

```bash
# Memory plan must show constraints before loading
./build/sm120/seppia plan <MODEL_FLAGS> --ctx 1048576 --vision off --drafter none --json
./build/sm120/seppia plan <MODEL_FLAGS> --ctx 1048576 --json   # with chosen KV profile/drafter/vision
# Ceiling gate on 5090 (peak VRAM <= 28 GiB; also no leaks with repeat)
python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 -- \
  ./build/sm120/seppia bench <MODEL_FLAGS> --ctx 1048576 ...
```

Acceptance:
- `plan` fits `context_length=1048576` (no >1,048,576 positions; position max
  1,048,575); if the resolved profile cannot fit under 28 GiB, it must reject or choose a
  smaller fitted context rather than silently over-allocate.
- Peak VRAM observed via `nvidia-smi`/`profile_mem.py` ≤ 28 GiB (28672 MiB) on the 5090
  for the configured profile; at least one 1M-capable profile must fit (expect 4-bit
  global KV or equivalent). Report exact profile and peak for 1M.
- KV correctness at long context: decode logits at 4K/32K/128K/512K/1M vs llama.cpp
  reference on a **needle** prompt (place a unique fact at start/middle/end and ask for
  it; compare greedy answer and full logits at final prompt position). Also a direct SWA
  mask test: at 4096 tokens, perturbing tokens older than 2048 must change only global
  layer outputs, not the local path; use per-layer debug comparison.

Long-context prompt generation helper (sketch; keep out of GPU): build ~1M-token prompt
from repeated deterministic text with a unique needle token sequence and final question;
run `seppia validate --gen-tokens 16 --prompts ... --effort high` after prefill, or
`seppia serve` request with `max_tokens`. Measure TTFT and decode tok/s; record VRAM in
the PR.

## 6. Phase 2 (vision) and Phase 3 (DFlash2) gates

- Vision: loader tensor check (§2.4), single-block projector parity (§3.3), image
  placeholders count/order, `<|image_start|><|patch|>*N<|image_end|>` prompt rendering,
  greedy image tests against llama.cpp `mtmd` on 16×16/896×896 and mixed text+image
  prompts; then video (`<|vid_start|>`, timestamps, separator/end) later. See
  `VISION_AND_DRAFTING_PLAN.md`.
- DFlash2: config parse + GGUF alias mapping, tokenizer mask id 201818, target tap parity
  (`[1,13,25,37,49]` output layers), non-causal block attention/sliding window test,
  drafter contributes only accepted tokens; compare greedy output with drafter disabled
  (must be identical distribution/tokens under temperature 0); verify selector logits vs
  reference selector on fixed hidden taps; measure draft acceptance and VRAM.
- Bundle/CPU gates: `python3 scripts/premerge_gate.py --build build/sm120 --mode lint`,
  `cmake --workflow --preset cpu-tests`, then live `scripts/check_serve_identity.py` and
  `scripts/check_nsys_budget.py` on final merged runtime.

## 7. Known gaps that will block these commands until fixed

1. `src/text/chat.cpp::strip_generation_tags` does not match `{%- generation %}` /
   `{%- endgeneration %}` in the released template (needs fix + regression test).
2. `Tokenizer::from_gguf` has no `inkling2` `pre` branch; default o200k matches, but add
   explicit handling/test to avoid silent drift.
3. `checkpoint::Bundle::read_f32` / `decode_scalar_f32` rejects Q4_1/Q8_0/Q4_K; mmproj
   Q4_K_M and GGUF drafter/main loading need host dequant (existing decoders live in
   `src/models/common/nvfp4_reorder.cpp::dequant_row_f32`) or native quant paths.
4. Positional args/CLI in the commands above use `<MODEL_FLAGS>` placeholders; replace
   with the `muse-glimmer-1.5` family/preset wiring once `mg-scaffold` lands. The exact
   profile/KV format for 1M must be selected from the memory plan; 28 GiB is a hard
   acceptance ceiling on the 5090 even though `nvidia-smi` shows 32,607 MiB.
