# Muse-Glimmer 1.5-30B DFlash-2 drafter — exact spec (Phase 2)

Status: verified against the released `Muse-Glimmer-1.5-30B-assistant` config/safetensors
header, local `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, HF Transformers `main`, and
llama.cpp `master` on 2026-12-19.  Items not exercised numerically are marked unresolved.

## Sources

HF Transformers `main` @ `71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405`:

- `src/transformers/models/muse_glimmer_assistant/modeling_muse_glimmer_assistant.py`
  <https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/models/muse_glimmer_assistant/modeling_muse_glimmer_assistant.py>
- `configuration_muse_glimmer_assistant.py`, `modular_muse_glimmer_assistant.py`
- `src/transformers/generation/candidate_generator.py`
  (`DFlashTokenCandidateGenerator`, ~lines 1567-1810; `_get_noise_embeds` strips
  target `embed_norm`; target hidden states from `hidden_states[i+1]` for
  `target_layer_ids`)
- `src/transformers/masking_utils.py` (`sliding_window_bidirectional_mask_function`,
  `bidirectional_mask_function`)
- `src/transformers/cache_utils.py` (`DFlashCache`)

llama.cpp `master` @ `f35cbcac1201cf73000ad5ad808ee16d8b1e87ed`:

- `conversion/muse_glimmer.py` (`MuseGlimmerAssistantModel.set_gguf_parameters`,
  `modify_tensors`)
- `src/models/dflash.cpp` (arch hparams, context injection, `build_layers`,
  `build_logits`, `build_dflash2_conv` caller order)
- `src/models/dflash2.cpp` (`build_dflash2_conv` lines 53-116,
  `build_dflash2_selector` lines 120-213, `graph_dflash2`)
- `common/speculative.cpp` (`common_speculative_impl_draft_dflash2`, lines 1687-1847;
  injection/walk)
- `src/models/muse-glimmer.cpp` (target tap inputs `res->t_layer_inp[il]`,
  graph-level weightless `embd_norm`)
- `src/llama-hparams.h`, `src/llama-model.cpp` (DFLASH rope type NEOX; default
  `f_logit_scale=0`, `f_final_logit_softcapping` reset to 0 in `load_arch_hparams`

Local artifacts:

- `docs/muse_glimmer/reference_artifacts/assistant/config.json`
  (HF `meta-models/Muse-Glimmer-1.5-30B-assistant`, revision `f8417c12...`)
- `Muse-Glimmer-1.5-30B-assistant/model.safetensors` header at HF revision
  `f8417c127ef82fd30337acd210ea2a89c9f9f65c` (81 tensors, all BF16)
- `/mnt/avd/seppia/models/muse-glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  (81 tensors: 36 Q4_K, 32 F32, 13 BF16, size 1,883,987,232 bytes)

**Important source gap:** HF Transformers main's
`MuseGlimmerAssistantModel` implements only the DFlash1-style context-attention
drafter (no `attention_conv` / `mlp_conv`, no `candidate_selector`).  Its
`MuseGlimmerAssistantConfig` defaults `model_type="muse_glimmer_assistant"` and has
no `dflash_config`.  The released assistant checkpoint instead has
`architectures=["DFlash2DraftModel"]`, `model_type="qwen3"`, and
`dflash_config` plus 81 tensors including selector/conv weights.  Therefore the
authoritative executable reference for DFlash2's conv/selector is llama.cpp
`src/models/dflash*.cpp` + `common/speculative.cpp`; no equivalent HF DFlash2
forward exists in Transformers main as of the cited commit.

---

## 1. Configuration / metadata

HF assistant `config.json` (`DFlash2DraftModel`):

| field | value |
| --- | --- |
| hidden_size | 6656 |
| intermediate_size | 19968 |
| num_hidden_layers | 5 |
| num_attention_heads / num_key_value_heads | 32 / 8 (GQA 4:1) |
| head_dim | 128 |
| vocab_size | 202048 |
| rms_norm_eps | 1e-5 |
| rope_parameters | `{"rope_theta": 500000.0, "rope_type": "default"}` |
| max_position_embeddings | 1048576 |
| hidden_act | `silu` (SwiGLU) |
| attention_bias / tie_word_embeddings | false / false |
| is_causal | false |
| num_target_layers | 52 |
| sliding_window / use_sliding_window | 2048 / true |
| max_window_layers | 5 |
| layer_types | `["sliding_attention"] * 5` |
| use_cache | false |
| dflash_config.block_size | 16 |
| dflash_config.mask_token_id | 201818 |
| dflash_config.target_layer_ids | `[1, 13, 25, 37, 49]` (output layers, 0-based) |
| dflash_config.conv_kernel_size | 2 |
| dflash_config.conv_group_size | 16 |
| dflash_config.selector_rank | 256 |
| dflash_config.selector_top_k | 16 |

Absent from both `config.json` and local GGUF metadata: `output_multiplier`,
`final_logit_softcapping`, `selector_softcap_mode`,
`selector_softcap_after_correction`, `qk_scale_factor`, `dflash.vocab_size`.

Local GGUF metadata: `general.architecture="dflash"`, `dflash.block_count=5`,
`dflash.context_length=1048576`, `dflash.embedding_length=6656`,
`dflash.feed_forward_length=19968`, `dflash.attention.head_count=32`,
`dflash.attention.head_count_kv=8`, `dflash.attention.key_length=value_length=128`,
`dflash.attention.causal=false`, `dflash.rope.freq_base=500000.0`,
`dflash.attention.layer_norm_rms_epsilon=1e-5`,
`dflash.attention.sliding_window=2048`,
`dflash.attention.sliding_window_pattern=[true]*5`, `dflash.block_size=16`,
`dflash.conv_kernel_size=2`, `dflash.conv_group_size=16`,
`dflash.selector_rank=256`, `dflash.selector_top_k=16`,
`dflash.target_layers=[2, 14, 26, 38, 50]` (1-based "input to layer" ids),
`tokenizer.ggml.mask_token_id=201818`, `tokenizer.ggml.eos_token_id=200001`,
`tokenizer.ggml.eot_token_id=200008`, `tokenizer.ggml.padding_token_id=200018`.
No `dflash.logit_scale` / `dflash.final_logit_softcapping`.

### 1.1 Target tap mapping

HF `MuseGlimmerAssistantConfig.target_layer_ids = [1,13,25,37,49]` refers to
**outputs** of those 0-based target layers:
`DFlashTokenCandidateGenerator` gathers
`model_outputs.hidden_states[i+1]` (since `hidden_states[0]` is the embedding
output) and concatenates along last dim in that order:
`[T, 5*6656] = [T, 33280]`.

llama.cpp `conversion/muse_glimmer.py`:
```python
# dflash.target_layers[k] refers to the inputs going into the ith layer,
# which come from the (i-1)th layer's output.
self.gguf_writer.add_target_layers([int(x) + 1 for x in h["target_layer_ids"]])
```
so GGUF `target_layers=[2,14,26,38,50]`.  In
`src/models/muse-glimmer.cpp`, each layer iteration sets
`res->t_layer_inp[il] = inpL` before layer `il`'s pre-attn norm, i.e.
`t_layer_inp[k]` = input to layer `k` = output of layer `k-1`; tapping ids
`[2,14,26,38,50]` yields outputs of layers `[1,13,25,37,49]`.  Seppia's
`target_layer_ids` convention uses 0-based output layers, so subtract 1 when
reading GGUF metadata: `[2,14,26,38,50] - 1 = [1,13,25,37,49]`.

---

## 2. DFlash2 forward (exact)

Let `H=6656`, `L=5`, `B=16` (block_size), `V=202048`, `eps=1e-5`,
`T_ctx` context tokens, and `T_noise = B = 16`.

### 2.1 Context fusion (`fc` + `enc.output_norm`)

HF assistant config tensor names ↔ GGUF names (verified local header/metadata):

| HF assistant safetensors | GGUF | shape (HF / GGUF ggml) | GGUF type |
| --- | --- | --- | --- |
| `fc.weight` | `fc.weight` | `[6656, 33280]` / `[33280, 6656]` | Q4_K |
| `hidden_norm.weight` | `enc.output_norm.weight` | `[6656]` / `[6656]` | F32 |
| `norm.weight` | `output_norm.weight` | `[6656]` / `[6656]` | F32 |
| `candidate_selector.hidden_projection.weight` | `selector_hidden.weight` | `[256, 6656]` / `[6656, 256]` | BF16 |
| `candidate_selector.predecessor_codebook` | `selector_predecessor.weight` | `[202048, 256]` / `[256, 202048]` | BF16 |
| `candidate_selector.successor_codebook` | `selector_successor.weight` | `[202048, 256]` / `[256, 202048]` | BF16 |

Per layer `i=0..4` (15 tensors):

| HF assistant | GGUF | HF shape / GGUF shape | GGUF type |
| --- | --- | --- | --- |
| `layers.i.input_layernorm.weight` | `blk.i.attn_norm.weight` | `[6656]` | F32 |
| `layers.i.post_attention_layernorm.weight` | `blk.i.ffn_norm.weight` | `[6656]` | F32 |
| `layers.i.self_attn.q_norm.weight` | `blk.i.attn_q_norm.weight` | `[128]` | F32 |
| `layers.i.self_attn.k_norm.weight` | `blk.i.attn_k_norm.weight` | `[128]` | F32 |
| `layers.i.self_attn.q_proj.weight` | `blk.i.attn_q.weight` | `[4096,6656]` / `[6656,4096]` | Q4_K |
| `layers.i.self_attn.k_proj.weight` | `blk.i.attn_k.weight` | `[1024,6656]` / `[6656,1024]` | Q4_K |
| `layers.i.self_attn.v_proj.weight` | `blk.i.attn_v.weight` | `[1024,6656]` / `[6656,1024]` | Q4_K |
| `layers.i.self_attn.o_proj.weight` | `blk.i.attn_output.weight` | `[6656,4096]` / `[4096,6656]` | Q4_K |
| `layers.i.mlp.gate_proj.weight` | `blk.i.ffn_gate.weight` | `[19968,6656]` / `[6656,19968]` | Q4_K |
| `layers.i.mlp.up_proj.weight` | `blk.i.ffn_up.weight` | `[19968,6656]` / `[6656,19968]` | Q4_K |
| `layers.i.mlp.down_proj.weight` | `blk.i.ffn_down.weight` | `[6656,19968]` / `[19968,6656]` | Q4_K |
| `layers.i.attention_conv.base_kernel` | `blk.i.attn_conv_base` | `[2,2,6656]` / `[6656,2,2]` | F32 |
| `layers.i.attention_conv.kernel_projection.weight` | `blk.i.attn_conv_proj.weight` | `[1664,6656]` / `[6656,1664]` | BF16 |
| `layers.i.mlp_conv.base_kernel` | `blk.i.ffn_conv_base` | `[2,2,6656]` / `[6656,2,2]` | F32 |
| `layers.i.mlp_conv.kernel_projection.weight` | `blk.i.ffn_conv_proj.weight` | `[1664,6656]` / `[6656,1664]` | BF16 |

GGUF is 36 Q4_K + 32 F32 + 13 BF16 = 81 tensors; there is **no drafter
embedding or lm_head** (`token_embd.weight`/`output.weight` are shared from the
target model).  GGUF quant block sizes: Q4_K=256 elems/144 bytes, BF16=2 bytes,
F32=4 bytes; offsets are 32-byte aligned and total bytes match file size exactly.

Context features:

```text
taps = concat([h_out[1], h_out[13], h_out[25], h_out[37], h_out[49]], dim=-1)  # [T_ctx, 5*6656]
ctx = fc @ ?  # PyTorch: ctx = taps @ fc.weight.T (fc.weight [6656, 33280], no bias)
ctx = RMSNorm_weighted(ctx, enc.output_norm.weight, eps=1e-5)                 # [T_ctx, 6656]
```

llama.cpp `build_inject_inp` confirms order: `build_lora_mm(model.fc, inp_target)`
then `build_norm(inp_g, model.output_norm_enc, NULL, LLM_NORM_RMS, -1)`.
No `fc_norm` per-tap norm exists in this checkpoint.

### 2.2 Noise block and embeddings

- One draft round encodes `B=16` noise token ids:
  `tokens = [anchor_id, mask_token_id, ..., mask_token_id]` (1 anchor + 15 masks).
  `anchor_id` is the last token from the target model (`input_ids[:, -1]`, the
  "bonus" token); `mask_token_id = 201818` (`<|reserved_special_token_1818|>`).
- **Embeddings are raw target `token_embd.weight` lookups, without the target's
  weightless embedding norm.**  HF `_get_noise_embeds` carefully bypasses
  `embed_norm`; llama.cpp DFlash graph does `ggml_get_rows(tok_embd, inp_tokens)`
  and `tok_norm` is null for this model.  (DFlash2 `build_dflash2_selector`
  uses `init(nextn_masked=false)` etc.; `nextn_masked` only controls reading
  h_nextn output rows.)
- Positions: noise block positions are `pos_last + 1 .. pos_last + B` where
  `pos_last` is the position of the anchor token (HF:
  `noise_position_ids = arange(B) + position_ids[..., -1:] + 1`; llama.cpp
  passes positions `n + i` for token `i=0..B-1` where `n=dp.pos0`).
- Output draft count = `B - 1 = 15` (position 0 is the anchor input; logits at
  positions 1..15 produce draft tokens).

### 2.3 DFlash2 convolutions (`attention_conv`, `mlp_conv`)

llama.cpp `src/models/dflash2.cpp::build_dflash2_conv` (lines 53-116), exact math.
For each layer, two conv sites:

- Attention: input `h = RMSNorm_weighted(x, attn_norm, 1e-5)` (standard weighted
  RMSNorm; weight from GGUF already trained, no +1 centered shift).
  - `dynamic = h @ attn_conv_proj.weight.T` where HF weight `[1664, 6656]`
    (GGUF `[6656,1664]`); `1664 = 2 (sides) * kernel(2) * groups(416)`.
  - `h_conv = conv(h, dynamic, attn_conv_base, side=0)`.
  - Q/K/V projections and attention use `h_conv`.
  - After attention output `o = o_proj(attn_out)` (no bias):
    `o_conv = conv(o, dynamic, attn_conv_base, side=1)`.
  - Residual: `x = x + o_conv`.
- MLP: `h = RMSNorm_weighted(x, ffn_norm, 1e-5)`.
  - `dynamic_mlp = h @ mlp_conv_proj.weight.T`.
  - `h_conv = conv(h, dynamic_mlp, mlp_conv_base, side=0)`.
  - `mlp_out = down_proj(silu(gate_proj(h_conv)) * up_proj(h_conv))`.
  - `mlp_conv = conv(mlp_out, dynamic_mlp, mlp_conv_base, side=1)`.
  - Residual: `x = x + mlp_conv`.

Conv math for one side `side ∈ {0,1}` and blocks of `block_size` tokens:

- `groups = hidden/group_size = 6656/16 = 416`.
- `dynamic` shape `[T, 2*2*416]`, laid out per token as ggml reshape
  `(groups, kernel, 2)` with linear index `g + groups*(tap + kernel*side)`
  (i.e. group fastest, then tap, then side).  Equivalently
  `delta[t, g, tap, side]` with axes `(side, tap, group)` outer-to-inner.
- `base` GGUF `[6656, 2, 2]` memory order `h + hidden*(tap + kernel*side)` =
  `base[h, tap, side]`; HF `[2,2,6656]` has axes `(side, tap, hidden)`; in numpy
  `base_gguf = np.transpose(hf_base, (2,1,0))`.
- For each token `t`, `pos = t % block_size`, `g = h // group_size`:
  ```text
  out[t,h] = sum_{tap=0..n_taps-1} [pos >= tap]
                 (base[h, tap, side] + delta[t, g, tap, side]) * x[t - tap, h]
  ```
  with `n_taps = min(kernel, block_size)` (here 2); taps with `pos < tap`
  contribute 0 (causal/left padding within each draft block; blocks are
  independent, no mixing across sequences/blocks).  The dynamic coefficient is
  broadcast across all 16 hidden channels in the group.
- Verified local GGUF: base kernel F32 `[6656,2,2]`, projection BF16
  `[6656,1664]`; `1664 = 2 sides * 2 taps * 416 groups`.

### 2.4 Attention

All 5 layers are `sliding_attention` with `sliding_window=2048`,
`attention.causal=false`.

```text
q = h_conv @ Wq^T ; k = h_conv @ Wk^T ; v = h_conv @ Wv^T   # no biases
q = reshape(q, T, 32, 128); k = reshape(k, T, 8, 128); v = reshape(v, T, 8, 128)
q = RMSNorm_weighted_per_head(q, attn_q_norm.weight, eps=1e-5)  # learned [128]
k = RMSNorm_weighted_per_head(k, attn_k_norm.weight, eps=1e-5)  # learned [128]
q = RoPE_NEOX_rotate_half(q, positions, theta=500000)
k = RoPE_NEOX_rotate_half(k, positions, theta=500000)
```

- **Q/K norms are real learned weights** (local GGUF F32 values vary; e.g. layer 0
  q_norm range ~[0.51, 1.81], k_norm ~[0.35, 1.76]; they are not constant
  3.87/1.0 like the target model's synthesized QK norms).  No `qk_scale_factor`
  exists; attention softmax scale is `1/sqrt(128)` (`head_dim**-0.5`), matching
  HF `MuseGlimmerAssistantAttention.scaling`.
- **RoPE is HF rotate-half (NEOX) layout**, theta 500000, all 5 layers (all
  sliding).  No permutation is applied by `conversion/muse_glimmer.py`:
  ```python
  # DFlash defaults to NEOX (rotate_half) rope, matching transformers HF layout
  # for Q/K, QK-norms, no permutation needed.
  ```
  llama.cpp `llama-model.cpp` returns `LLAMA_ROPE_TYPE_NEOX` for `LLM_ARCH_DFLASH`
  (except DSV4/MLA variants).
- **Context K/V**: context features `ctx` from §2.1 are projected per layer with
  the same `k_proj`/`v_proj`, K gets `k_norm` and RoPE at context positions,
  V is unnormalized; these are stored in the KV cache (llama.cpp `build_inject`
  lines 422-449).  In HF DFlash1 reference the attention concatenates
  `[context_hidden_states, hidden_states]` before `k_proj`/`v_proj` and applies
  `k_norm` to all keys.  Q comes only from the noise block.
- **Mask:** no causal mask.  HF layers use
  `create_bidirectional_sliding_window_mask` with `sliding_window=2048`, whose
  overlay is:
  ```python
  # masking_utils.py::sliding_window_bidirectional_overlay
  return abs(q_idx - kv_idx) <= sliding_window   # inclusive; 2049 positions span
  ```
  combined with padding mask; `bidirectional_mask_function` otherwise allows all
  keys.  So for short contexts (<=2048 span) **every noise query attends
  bidirectionally to all context + noise block keys**.  For longer contexts, the
  noise queries attend to context keys within absolute distance 2048 and all
  block keys (block size 16 << 2048).  llama.cpp sets
  `llama_set_causal_attn(ctx_dft, false)` and per-layer SWA 2048.  (Note: HF's
  bidirectional overlay differs from the causal text sliding window predicate
  `kv_idx > q_idx - 2048`; use `abs(q-kv) <= 2048` for HF-reference parity, and
  verify llama.cpp's non-causal SWA boundary on a >2048-context fixture because
  its cache mask code is shared with the causal path.)
- After attention, `o_proj` (`[6656,4096]`, no bias) then `attention_conv` side=1
  and residual (§2.3).  All 5 layers use GQA 32 Q heads : 8 KV heads (each KV head
  repeated 4×).

### 2.5 MLP and final norm

- SwiGLU: `down_proj(silu(gate_proj(h)) * up_proj(h))`, no biases,
  `intermediate_size=19968`; wrapped by `mlp_conv` side 0/1 and residual.
- After 5 layers: `h_final = RMSNorm_weighted(x, output_norm.weight, 1e-5)`
  (HF `norm.weight`; standard weighted RMSNorm).
- Target logits used by the drafter: `logits = h_final @ lm_head.weight.T` using
  the target model's `output.weight` (`lm_head` is shared; no drafter lm_head in
  the GGUF).  In llama.cpp `build_layers` sets `res->t_embd = cur` after final
  norm, then `build_logits` applies the shared lm_head to `cur`; selector gate
  uses `res->t_embd` (same post-norm hidden state).

---

## 3. DFlash2 selector and lattice walk

Authoritative source: `src/models/dflash2.cpp::build_dflash2_selector` and
`common/speculative.cpp::common_speculative_impl_draft_dflash2`.

### 3.1 Logit scaling / softcap resolution (plan question B.3.4)

**Verified answer for Muse-Glimmer 1.5: the selector consumes raw target
`lm_head` logits with output_multiplier = 1.0 and NO tanh softcap; selector
transition scores are also NOT softcapped.**

Evidence:

1. Released assistant `config.json` has no `output_multiplier`,
   `final_logit_softcapping`, or `selector_softcap_mode`; local drafter GGUF
   metadata likewise has no `dflash.logit_scale`,
   `dflash.final_logit_softcapping`, or
   `dflash.selector_softcap_after_correction` (verified by parsing all 81
   tensors/fields; only `tokenizer.ggml.mask_token_id` etc.).
2. llama.cpp `llama_model_dflash::load_arch_hparams`:
   `ml.get_key(LLM_KV_LOGIT_SCALE, hparams.f_logit_scale, false)` (optional,
   default `0.0f` in `llama_hparams`); `hparams.f_final_logit_softcapping = 0.0f`
   then optional `get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, ..., false)`.  With no
   keys, `build_logits` does `if (f_logit_scale != 0.0f) scale(...)` (skipped)
   and `if (f_final_logit_softcapping > 0.0f && !dflash_softcap_post)` (skipped).
   `dflash_softcap_post` defaults false (`ml.get_key(LLM_KV_DFLASH_SELECTOR_SOFTCAP_AFTER_CORRECTION, ..., false)`).
3. HF candidate generator calls the target `lm_head` linear directly on drafter
   hidden states (`self.main_model_output_embeddings(outputs.last_hidden_state)`),
   with no `output_multiplier`/softcap applied around it.  The target model's
   final decoding head applies `0.196116135 * logits` then
   `20 * tanh(x/20)` in `MuseGlimmerForConditionalGeneration`/text logits path,
   but that transform is **not** part of DFlash2's selector input for this
   checkpoint.
4. Seppia's existing `dflash2::Config` defaults
   `output_multiplier = 1.0`, `final_logit_softcapping = 0.0`,
   `softcap_mode = before_correction` therefore match the GGUF/llama.cpp
   behavior.  Do **not** inherit target `muse-glimmer.logit_scale` or
   `final_logit_softcapping` into `parse_gguf_config` for this drafter; if a
   future GGUF explicitly carries `dflash.logit_scale` /
   `final_logit_softcapping` / `selector_softcap_after_correction`, then
   `build_logits` applies scaling (and pre-cap if `!softcap_post`) before top-k,
   or post-cap after selector score addition if `softcap_post`.

### 3.2 Selector math (`build_dflash2_selector`)

Inputs: `t_logits` `[V, T]` (raw shared-lm_head logits for each token position
in the noise block, ggml col-major; `T=B=16`), `t_embd` `[H, T]` = final normed
hidden states, `tokens` input ids `[T]` (anchor at pos 0, masks at 1..15),
`top_k=16`, `rank=256`, `hparams` with no cap/scale.

1. `candidates = ggml_top_k(t_logits, top_k)` -> top-k token ids per position
   `[top_k, T]` (unordered in llama.cpp; no target scale/softcap).
2. `unary = get_rows(t_logits, candidates)` -> raw logit of each candidate at
   each position `[top_k, T]`.
3. `gate = selector_hidden @ t_embd` where `selector_hidden` is GGUF
   `[6656,256]` = HF `candidate_selector.hidden_projection.weight` `[256,6656]`
   (linear, no bias, no normalization): `gate[t, r] = Σ_h t_embd[t,h] *
   hidden_projection[r,h]`.
4. Codebooks: GGUF `selector_predecessor.weight` / `selector_successor.weight`
   are `[256, 202048]` = HF `[202048,256]` row-major; row token id `tok` gives
   vector `pred[tok, :]` / `succ[tok, :]` of length `rank=256`.
5. Lattice rows produced for token positions `i = 1 .. B-1` (15 rows; row 0 is
   unused/zero):
   - For `i = 1`, predecessor is the single anchor token id `anchor_id` (the
     target's last token); for each current candidate `c`:
     `score[c] = unary[1,c] + dot(succ[cand[1,c]], gate[1] ⊙ pred[anchor_id])`.
     In llama.cpp this 1-predecessor score is repeated across all `top_k`
     predecessor slots.
   - For `i >= 2`, for each previous candidate list index `p = 0..top_k-1`
     (token id `pred_id = cand[i-1,p]`) and current candidate `c`:
     `score[i, p, c] = unary[i,c] + dot(succ[cand[i,c]], gate[i] ⊙ pred[pred_id])`.
6. No softmax/normalization inside the graph; optional post-softcap (absent in
   released metadata) would be `cap * tanh(score / cap)` applied after adding
   unary if `dflash_softcap_post && cap > 0`.
7. Packed lattice row per position (width = `n_embd=6656`):
   - `row[0:top_k]` = current candidate token ids cast to f32 (integers 0..V-1).
   - `row[top_k : top_k + top_k*top_k]` = `score[i, p, c]` flattened with
     predecessor `p` outer (`offset = top_k + p*top_k + c`).
   - remaining `6656 - top_k - top_k^2 = 6656 - 272 = 6384` floats = 0.
   - Row 0 is all zeros (`$p` initial `predecessor=0`).
   `row_used = top_k + top_k*top_k`; llama.cpp asserts
   `n_embd >= top_k*(top_k+1)` (`dflash2.cpp` line 13).

### 3.3 Lattice walk in speculative decode (`common/speculative.cpp`)

`common_speculative_impl_draft_dflash2::draft`:
- Input batch per sequence: token `i=0` is `dp.id_last`, `i=1..n_max` are
  `mask_token_id` (total `n_draft+1 = block_size=16` when n_max=15).  The model
  emits packed lattice into `llama_get_embeddings_nextn(ctx_dft)`.
- Start `predecessor = 0`.  For `i = 1 .. n_block_tokens-1`:
  - `row = lattice[beg+i]`; `scores = row + top_k + predecessor*top_k`
    (current-position candidate scores conditioned on previous chosen candidate
    index `predecessor`); `best = argmax(scores[0:top_k])`; if probabilistic,
    compute softmax(scores/temp) at the argmax (temp = target temp for sampling,
    `1.0` for greedy), optionally break before emitting if
    `1 / sum(exp((scores - s_best)/temp)) < p_min` (i.e. best prob < p_min),
    then sample an index (`probs`) with RNG seeded per sequence; the draft emits
    `row[chosen_index]` (token id) and sets `predecessor = chosen_index` for the
    next position.
  - Greedy: `predecessor = argmax(scores)` then emits `row[predecessor]`.
  - Note candidate order from `ggml_top_k` is not guaranteed sorted; for
    probabilistic sampling the consumer sorts candidate indices by token id
    (`row[idx]`) to make RNG deterministic, while the greedy path uses the
    scores matrix directly.  The selector lattice output is independent of
    token tie order when scores are distinct.
- Result length ≤ `block_size - 1 = 15`.  In HF DFlash candidate generation
  (`DFlashTokenCandidateGenerator`), the candidate logits are obtained from
  hidden states `[:, 1:max_new_tokens+1]`, same 15-position shift (position 0 is
  anchor, positions 1..15 predict draft tokens).  HF's current assistant model
  does not implement the selector walk; llama.cpp is the reference for parity.
- `vocab_size = 202048` is not stored as a `dflash.*` key; it comes from the
  tokenizer/target vocab (`202048`) and `valid_vocab_size` for masking.  Mask
  token id `201818` is in target vocab; embed lookup uses shared target
  `token_embd` row 201818 (raw, no norm).

---

## 4. Differences: HF assistant safetensors vs local dflash GGUF

1. **Tensor set / layout**: assistant safetensors has 81 BF16 tensors using HF
   names (`layers.i.self_attn.*`, `layers.i.mlp.*`, `attention_conv.base_kernel`
   `[2,2,6656]`, `kernel_projection.weight` `[1664,6656]`,
   `candidate_selector.*`).  GGUF has same 81 logical tensors under
   `blk.i.*`/`enc.*`/`selector_*`, quantized (36 Q4_K, 13 BF16, 32 F32); no
   drafter embedding/head in either.  GGUF 2D linear shapes are reversed in
   ggml `ne` order (`[in,out]`) but contiguous memory is identical to PyTorch
   `[out,in]`; 3D conv base `[6656,2,2]` memory = HF `[2,2,6656]` transpose
   `(2,1,0)`; selector codebook GGUF `[256,202048]` memory = HF `[202048,256]`.
2. **Config scheme**: HF assistant config is a custom `DFlash2DraftModel` JSON
   (`model_type=qwen3`, `dflash_config`), not the `MuseGlimmerAssistantConfig`
   schema in HF Transformers main (which is the DFlash1-style model).  Tap ids
   shift by +1 in GGUF `target_layers` (`[2,14,26,38,50]` vs HF
   `[1,13,25,37,49]`).
3. **Values**: local GGUF values are close to but not bit-identical to the
   assistant BF16 safetensors sample values (e.g. `output_norm.weight` BF16
   `0.4277` vs GGUF F32 `0.4180`; `attn_q_norm.weight` ~0.01 differences; see
   `PARITY_PHASE2.md`).  Treat the two as different converter/quantization
   revisions: use assistant safetensors for HF-reference parity and GGUF for
   GGUF/llama.cpp parity; do not mix tensors between them.
4. **No scale/softcap metadata** in either assistant config or local GGUF;
   drafter selection uses raw target `output.weight` logits (see §3.1).
5. **HF main assistant code** lacks conv/selector entirely (see top of doc):
   `MuseGlimmerAssistantModel` has `input_layernorm` + `post_attention_layernorm`
   (pre-attn / pre-MLP), q/k norms, RoPE, non-causal context+noise attention, but
   no convs, no selector, no logits head; `convert_muse_glimmer_assistant_weight_to_hf.py`
   handles only the DFlash1 tensor names.  Do not use its `forward` as a DFlash2
   golden oracle for the released checkpoint.

---

## 5. Flags/corrections for `VISION_AND_DRAFTING_PLAN.md` (DFlash part)

- **Resolved B.3.4 scaling question:** do not apply target
  `output_multiplier=0.196116...` or `final_logit_softcapping=20` to DFlash2
  selector logits/scores for this checkpoint; llama.cpp uses raw logits and
  uncapped selector scores (no metadata keys).  Existing `dflash2::Config`
  defaults (`output_multiplier=1.0`, `final_logit_softcapping=0.0`) are correct;
  `parse_gguf_config` must leave them at defaults rather than reading target
  keys.
- **Conv layout omitted in plan:** plan only lists base `[6656,2,2]` and
  projection `[6656,1664]`; exact semantics are two sides (pre/post submodule),
  `delta` layout `(side, tap, group)` memory index `g + G*(tap + K*side)`,
  `base` layout `(tap, side)` per hidden index (HF axes `(side,tap,hidden)`),
  group broadcast and causal-within-block `pos>=tap` zero padding.  Write
  kernels/loader against this layout; local quantizer must preserve `base`
  memory order.
- **Mask semantics:** plan says `attention.causal=false` / all layers
  sliding_window=2048; exact HF bidirectional SWA is `abs(q_idx-kv_idx) <= 2048`
  (inclusive; 2049-token span), not causal `kv_idx > q_idx-2048`.  For short
  blocks this is full bidirectional over context+block; for long context, noise
  queries see last ~2048 context positions + all 16 block tokens.
- **Embedding norm:** plan correctly notes DFlash embeds without target embed
  norm; keep `embed_norm_dev=nullptr` (raw shared `token_embd` Q4_K rows).
- **KV mask/window and cache:** context K/V are projected per layer from
  `ctx` (§2.1); noise block K/V are appended during draft forward then dropped;
  there is no causal mask.  `DFlashCache` in HF main is DFlash1 helper; DFlash2
  selector walk is only in llama.cpp.  `block_size=16` yields 15 draft tokens,
  mask token 201818; no drafter lm_head tensor exists in GGUF.
- **Selector hidden state:** `selector_hidden` is applied to the **post
  `output_norm`** hidden state (`res->t_embd`), and top-k uses raw logits from
  `lm_head(post_output_norm_hidden)`; do not use pre-norm hidden for either.
- **`dflash.vocab_size` absent:** derive 202048 from target tokenizer/config;
  valid_vocab_size 202048; mask row 201818 from shared target embed.
- **Q4_K drafter internal weights:** all dense q/k/v/o/ffn/fc weights in local
  GGUF are Q4_K; conv bases/norms are F32; conv projections/selector/codebooks
  are BF16.  Plan's note about host dequant/requant vs native Q4_K remains valid;
  see `PARITY_PHASE2.md` for GGUF descriptors/checks.
- **HF assistant source caveat:** plan references "HF assistant config.json" but
  not that HF Transformers main's assistant modeling file is DFlash1-only while
  assistant safetensors is DFlash2 (81 tensors).  Do not assume upstream HF
  assistant `forward` produces selector outputs; use llama.cpp for selector
  parity.
