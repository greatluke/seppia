# Muse-Glimmer 1.5-30B — factual architecture & reference artifacts

Status: verified against the released HF config/tokenizer/template and the three local
GGUF files on 2026-12-19. Everything below is a file/source-code fact unless explicitly
marked **(inference/unresolved)**.

## Sources and local copies

Local verbatim HF artifacts (small files, `docs/muse_glimmer/reference_artifacts/`):

| File | Source (revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) |
| --- | --- |
| `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer_config.json`, `chat_template.jinja`, `README.md`, `GETTING_STARTED.md`, `USAGE_POLICY.md` | <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa> |
| `model.safetensors.index.json` | same repo/revision |
| `assistant/config.json`, `assistant/README.md` | <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c> |
| `qat_quantization_spec.json` | <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf> |

Reference implementation sources read for the formulas:

- HF Transformers `main` (2026-12-18):
  <https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py>,
  `configuration_muse_glimmer.py`, `modular_muse_glimmer.py`,
  `image_processing_muse_glimmer.py`, `processing_muse_glimmer.py`.
- llama.cpp `master` conversion/implementation:
  <https://github.com/ggml-org/llama.cpp/blob/master/conversion/muse_glimmer.py>,
  <https://github.com/ggml-org/llama.cpp/blob/master/src/models/muse-glimmer.cpp>,
  <https://github.com/ggml-org/llama.cpp/blob/master/common/parsers/muse-glimmer.cpp>,
  <https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/models/muse-glimmer.cpp>.
- HF model card and Getting Started guide (same base repo): architecture table, QAD INT4/NVFP4
  scheme, DFlash-2 description, sampling and reasoning-effort defaults.

Local GGUF files inspected metadata-only with `tests/muse_glimmer/reference_gguf.py`
(no giant tensors copied into git):

| File | Repo revision | Size (bytes) | GGUF |
| --- | --- | ---: | --- |
| `/mnt/avd/seppia/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | `unsloth/Muse-Glimmer-1.5-30B-GGUF@2dd5a0f81302c37277e463196ef0f0fe71d331ee` | 15,686,273,120 | v3, arch `muse-glimmer`, 731 tensors |
| `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | same | 1,664,293,824 | v3, arch `clip`, 810 tensors, `projector_type=muse-glimmer-1.5` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | same | 1,883,987,232 | v3, arch `dflash`, 81 tensors |

## 1. Configuration: exact fields

HF top-level `config.json` (`architectures=["MuseGlimmerForConditionalGeneration"]`):

- `model_type = "muse_glimmer"` (top level); nested `text_config.model_type =
  "muse_glimmer_text"`; nested `vision_config.model_type = "muse_glimmer_vision"`.
- `dtype = "bfloat16"`, `image_token_id = 200092` (`<|patch|>`),
  `video_token_id = 200091` (`<|video|>`), `out_hidden_size = 6144`,
  `projector_hidden_size = 4096`, `projector_hidden_act = "gelu"`.
- `generation_config.json`: `bos=200000`, `eos=[200001, 200008]`, `pad=200018`,
  `do_sample=true`, `temperature=1.0`, `top_p=0.95`, `top_k=64`.

`text_config`:

| Field | Value |
| --- | --- |
| `vocab_size` | 202048 |
| `hidden_size` | 6656 |
| `intermediate_size` | 19968 |
| `num_hidden_layers` | 52 |
| `num_attention_heads` / `num_key_value_heads` | 32 / 2 (16:1 GQA) |
| `head_dim` | 128 |
| `hidden_activation` | `silu` (SwiGLU) |
| `attention_bias` / `attention_dropout` | false / 0.0 |
| `max_position_embeddings` | 1048576 |
| `sliding_window` | 2048 |
| `layer_types` | 39 `sliding_attention`, 13 `full_attention` — `[L,L,L,F] × 13` |
| `layer_rope_theta` | 500000.0 on all sliding layers, `0` on the 13 full layers (NoPE) |
| `rope_parameters` | `{"rope_type":"default","rope_theta":500000.0}` |
| `rms_norm_eps` | 1e-5 |
| `post_norm_eps` | 1e-8 |
| `qk_scale_factor` | 3.87 |
| `output_multiplier` | 0.19611613513818404 (`1/sqrt(26) = 1/sqrt(6656/256)`) |
| `final_logit_softcapping` | 20.0 |
| `tie_word_embeddings` | false |
| `bos_token_id` / `eos_token_id` / `pad_token_id` | 200000 / 200001 / 200018 |

Layer order, all 52 layers (index: type / RoPE):

```text
0  L/SWA+RoPE   1  L/SWA+RoPE   2  L/SWA+RoPE   3  F/NoPE
4  L/SWA+RoPE   5  L/SWA+RoPE   6  L/SWA+RoPE   7  F/NoPE
8  L/SWA+RoPE   9  L/SWA+RoPE  10  L/SWA+RoPE  11  F/NoPE
12 L/SWA+RoPE  13  L/SWA+RoPE  14  L/SWA+RoPE  15  F/NoPE
16 L/SWA+RoPE  17  L/SWA+RoPE  18  L/SWA+RoPE  19  F/NoPE
20 L/SWA+RoPE  21  L/SWA+RoPE  22  L/SWA+RoPE  23  F/NoPE
24 L/SWA+RoPE  25  L/SWA+RoPE  26  L/SWA+RoPE  27  F/NoPE
28 L/SWA+RoPE  29  L/SWA+RoPE  30  L/SWA+RoPE  31  F/NoPE
32 L/SWA+RoPE  33  L/SWA+RoPE  34  L/SWA+RoPE  35  F/NoPE
36 L/SWA+RoPE  37  L/SWA+RoPE  38  L/SWA+RoPE  39  F/NoPE
40 L/SWA+RoPE  41  L/SWA+RoPE  42  L/SWA+RoPE  43  F/NoPE
44 L/SWA+RoPE  45  L/SWA+RoPE  46  L/SWA+RoPE  47  F/NoPE
48 L/SWA+RoPE  49  L/SWA+RoPE  50  L/SWA+RoPE  51  F/NoPE
```

Sliding indices (39): `0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,
32,33,34,36,37,38,40,41,42,44,45,46,48,49,50`.
NoPE/full indices (13): `3,7,11,15,19,23,27,31,35,39,43,47,51`.
GGUF stores this as `muse-glimmer.attention.sliding_window_pattern` (52 bools, `true` for
sliding) and `muse-glimmer.attention.sliding_window = 2048`.

### Vision config (`vision_config`)

| Field | Value |
| --- | --- |
| `hidden_size` / `intermediate_size` | 1536 / 8960 |
| `num_hidden_layers` | 50 |
| `num_attention_heads` | 16 (head_dim 96) |
| `patch_size` / `patch_temporal` / `merge_size` | 14 / 2 / 2 |
| `hidden_act` | `gelu` (exact erf, `ACT2FN["gelu"]`) |
| `layer_norm_eps` | 1e-5 |
| `pos_emb_height` / `pos_emb_width` | 32 / 32 (1024 learned positions) |
| `max_position_embeddings` | 1024 |
| `rope_parameters` | `{"rope_type":"default","rope_theta":10000.0}` (implemented as axial 2D RoPE) |
| `use_ij_pos_encoding` / `video_compression_ratio` | true / 4 |
| `layer_types` | 37 `window_attention` + 13 `full_attention` |

Vision full-attention layer indices are `3,7,11,15,19,23,27,31,35,39,43,47,49` (the last
layer 49 is full in addition to every 4th; so it is 37 window / 13 full, not a strict 3:1
pattern). All others are window attention.

`processor_config.json` / HF image processor:
- image preprocessing: `do_convert_rgb`, `do_resize`, `do_rescale` (1/255),
  `do_normalize` with mean `[0.5,0.5,0.5]`, std `[0.5,0.5,0.5]`, `resample=1`
  (`PILImageResampling.LANCZOS`), `patch_size=14`, `merge_size=2`,
  `temporal_patch_size=2`, `max_image_tokens=4096`.
- `smart_resize` resizes to multiples of `patch_size*merge_size = 28` preserving aspect
  ratio under the `max_image_tokens` cap; patch grid is `(H/14, W/14)`, and image LLM
  tokens after 2×2 merge are `(H/28)*(W/28) <= 4096`. The nominal 896×896 image gives
  64×64 patches = 4096 patches -> 1024 image tokens.
- patchify layout is `(temporal, channel, patch_h, patch_w)` flattened per patch; for an
  image the single frame is duplicated across `temporal_patch_size=2`.
- video processor: `fps=2.0`, `num_frames=600`, `max_video_frame_tokens=256`,
  `patch_size=14`, `merge_size=2`, `temporal_patch_size=2`,
  `video_compression_ratio=4`, `return_metadata=true`.

## 2. Text decoder math (verified against HF modeling source)

### 2.1 Embedding and norms

There is **no hyper-connection / residual scaling** in Muse Glimmer (plain residual
additions in both text and vision). Norm variants:

```text
RMSNorm(x; eps)            = x * (mean(x^2, last) + eps)^(-1/2)
Weighted RMSNorm(x,w;eps)  = RMSNorm(x;eps) * w
Centered RMSNorm(x,w;eps)  = RMSNorm(x;eps) * (1 + w)      # HF stores zero-init w
LayerNorm(x,w,b;eps)       = ((x - mean)/sqrt(var + eps)) * w + b  # vision
```

- `embed_tokens` is `MuseGlimmerTextNormedEmbedding`: embedding lookup followed by a
  **weightless** RMSNorm with `eps = rms_norm_eps = 1e-5` (no weight).
- Four **centered** RMSNorm modules per text layer, all stored as zero-centered weights:
  1. `input_layernorm` (pre-attention), eps 1e-5
  2. `post_attention_layernorm` (post-attention, before residual add), eps 1e-8
  3. `pre_feedforward_layernorm` (pre-MLP), eps 1e-5
  4. `post_feedforward_layernorm` (post-MLP, before residual add), eps 1e-8
- Weightless per-head Q/K RMSNorm (`qk_norm`, eps 1e-5) on Q and K.
- `model.norm` final norm is a **standard weighted** RMSNorm (weight not centered), eps 1e-5.
- HF weight norm conversion to GGUF adds `+1` to all four layer norms; the final norm is
  not shifted (verified in `conversion/muse_glimmer.py:norm_shift`). Do not add +1 twice.
- Vision also has a final weightless RMSNorm `perception_emb_norm` (eps 1e-5) after the
  vision projection (see §5).

### 2.2 Attention (gated GQA, QK-norm, local RoPE / global NoPE)

Per text layer with `hidden = 6656`, `q_heads = 32`, `kv_heads = 2`, `head_dim = 128`
(`q_dim = 4096`, `kv_dim = 256`), `attention_bias = false`:

```text
r    = x                               # residual
h    = CenteredRMSNorm(x, input_norm, 1e-5)
q    = h @ q_projᵀ                     # 6656 -> 4096
k    = h @ k_projᵀ                     # 6656 -> 256
v    = h @ v_projᵀ                     # 6656 -> 256
q    = RMSNorm_no_weight(q per head, 1e-5) * 3.87
k    = RMSNorm_no_weight(k per head, 1e-5)
if layer is sliding (39 layers):
    q,k = RoPE(q,k; positions, theta=500000)     # HF rotate-half / GGML interleaved after unpermute
else (full NoPE, 13 layers):
    q,k = unchanged (no positional rotation at all)
a    = Attention(q, k, v)              # GQA 32:2, softmax scale = 1/sqrt(128), causal
if sliding: mask allows kv_idx > q_idx - 2048 (up to 2048 tokens incl. self)
if full:    standard causal mask over the whole context
g    = sigmoid(h @ gate_projᵀ)         # gate_proj: 6656 -> 4096, no bias
a    = a * g elementwise               # output gate on the 4096-dim concatenated attn output
a    = a @ o_projᵀ                     # 4096 -> 6656
x    = r + CenteredRMSNorm(a, post_attention_norm, 1e-8)
```

Notes:
- `gate_proj` is applied to the **pre-attention normalized hidden state `h`**, not to the
  residual and not to the attention output. It gates the concatenated head output
  elementwise via `sigmoid` before `o_proj`.
- Q and K normalization is weightless in HF; in the released GGUF the converter synthesizes
  per-layer `attn_q_norm.weight = [3.87]*128` (F32) and `attn_k_norm.weight = [1.0]*128`
  (F32). This folds `qk_scale_factor` into the GGUF Q-norm weight. **Do not multiply Q by
  3.87 again when loading GGUF**, and do not expect a `qk_scale_factor` metadata key (there
  is none). For HF safetensors no `q_norm`/`k_norm` tensors exist in the index; apply the
  weightless norm + 3.87 in code or synthesize the same weights.
- `head_dim**-0.5 = 1/sqrt(128)` is the attention softmax scale in both HF and llama.cpp;
  effective QK scale is `3.87/sqrt(128)` because of the Q norm factor.
- HF stores Q/K projection weights in rotate-half layout; llama.cpp's converter applies
  `_unpermute_for_rope` to `q_proj`/`k_proj` (per head, interleaving first/second halves)
  and implements interleaved/NORM RoPE. `reference_math_test.py` proves both layouts give
  the same decoder-layer output (`test_rope_hf_vs_interleaved_unpermute`,
  `test_centered_hf_equals_gguf_converted_decoder_layer`).
- Sliding-window mask semantics (HF `sliding_window_overlay`): `kv_idx > q_idx -
  sliding_window`, with the causal mask also required. For `window=2048`, position `i`
  attends to `max(0, i-2047)..i` (2048 tokens including self).

### 2.3 MLP and residual

```text
r   = x
h   = CenteredRMSNorm(r, pre_feedforward_norm, 1e-5)
m   = (down_proj ∘ (silu ∘ gate_proj ⊙ up_proj))(h)
      # gate_proj/up_proj: 6656 -> 19968, down_proj: 19968 -> 6656, all bias-free
x   = r + CenteredRMSNorm(m, post_feedforward_norm, 1e-8)
```

### 2.4 Output head

```text
h      = RMSNorm(x, model.norm.weight, 1e-5)       # weighted, not centered
logits = lm_head(h)                                 # 6656 -> 202048, untied, no bias
logits = logits * 0.19611613513818404               # output_multiplier = 1/sqrt(26)
logits = 20.0 * tanh(logits / 20.0)                 # final_logit_softcapping = 20
```

GGUF stores `muse-glimmer.logit_scale = 0.1961161345243454` (f32) and
`muse-glimmer.final_logit_softcapping = 20.0`; the llama.cpp graph applies
`ggml_scale(logit_scale)` then optional softcap. There is no GGUF key for
`post_norm_eps`; runtime must use `1e-8` for post-attention / post-FFN norms.

### 2.5 Verified parity helpers

`tests/muse_glimmer/reference_math.py` implements these exact formulas (float32 numpy):
`rms_norm`, `centered_rms_norm`, `layer_norm`, `qk_norm`, `apply_rope_hf`,
`apply_rope_interleaved`, `unpermute_for_rope`, `swiglu`, `gqa_attention`,
`causal_mask`, `attention_output`, `decoder_layer`, `normed_embedding`, `final_logits`,
`vision_projector`, `vision_pixel_shuffle`, `gelu_exact`. The companion
`reference_math_test.py` checks closed-form values, GQA/gate behavior, schedule, and
HF-centered ↔ GGUF-converted equivalence.

## 3. GGUF metadata and tensor map

### 3.1 Main model (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`)

Metadata keys (exact): `general.architecture="muse-glimmer"`,
`muse-glimmer.block_count=52`, `context_length=1048576`, `embedding_length=6656`,
`feed_forward_length=19968`, `attention.head_count=32`, `attention.head_count_kv=2`,
`attention.key_length=128`, `attention.value_length=128`, `rope.freq_base=500000.0`,
`attention.layer_norm_rms_epsilon=1e-5`, `attention.sliding_window=2048`,
`attention.sliding_window_pattern` = the 52-bool pattern above,
`final_logit_softcapping=20.0`, `logit_scale=0.1961161345243454`,
`general.quantization_version=2`, `general.file_type=14`, `general.size_label="28B"`,
sampling top_k=64/top_p=0.95/temp=1.0, and tokenizer keys
(`tokenizer.ggml.model="gpt2"`, `pre="inkling2"`, `bos=200000`, `eos=200001`,
`padding=200018`, `eot=200008`, `add_bos_token=true`, `add_sep_token=false`,
`tokenizer.chat_template` byte-identical to HF `chat_template.jinja` sha256
`ea996e9c9830d740…`).

Tensor inventory: 731 tensors = 3 global + 52 × 14 per-layer. Types: 418 `Q4_K` +
313 `F32`. Non-layer: `token_embd.weight` [6656, 202048] Q4_K, `output.weight`
[6656, 202048] Q4_K, `output_norm.weight` [6656] F32. Per layer i:

| GGUF tensor | Shape (GGUF order) | Type | HF source |
| --- | --- | --- | --- |
| `blk.i.attn_norm.weight` | [6656] | F32 | `input_layernorm.weight` + 1 |
| `blk.i.post_attention_norm.weight` | [6656] | F32 | `post_attention_layernorm.weight` + 1 |
| `blk.i.ffn_norm.weight` | [6656] | F32 | `pre_feedforward_layernorm.weight` + 1 |
| `blk.i.post_ffw_norm.weight` | [6656] | F32 | `post_feedforward_layernorm.weight` + 1 |
| `blk.i.attn_q_norm.weight` | [128] | F32 | synthesized all `3.87` |
| `blk.i.attn_k_norm.weight` | [128] | F32 | synthesized all `1.0` |
| `blk.i.attn_q.weight` | [6656, 4096] | Q4_K | `self_attn.q_proj.weight` [4096,6656], unpermuted Q/K layout |
| `blk.i.attn_k.weight` | [6656, 256] | Q4_K | `self_attn.k_proj.weight` [256,6656], unpermuted |
| `blk.i.attn_v.weight` | [6656, 256] | Q4_K | `self_attn.v_proj.weight` [256,6656] |
| `blk.i.attn_output.weight` | [4096, 6656] | Q4_K | `self_attn.o_proj.weight` [6656,4096] |
| `blk.i.attn_gate.weight` | [6656, 4096] | Q4_K | `self_attn.gate_proj.weight` [4096,6656] |
| `blk.i.ffn_gate.weight` | [6656, 19968] | Q4_K | `mlp.gate_proj.weight` [19968,6656] |
| `blk.i.ffn_up.weight` | [6656, 19968] | Q4_K | `mlp.up_proj.weight` [19968,6656] |
| `blk.i.ffn_down.weight` | [19968, 6656] | Q4_K | `mlp.down_proj.weight` [6656,19968] |

GGUF tensor shapes use ggml `[ne0, ne1]` = `[in, out]` (reverse of PyTorch linear
`[out, in]`). Verified values: all 52 layers' `attn_q_norm` are 3.87 and `attn_k_norm` are
1.0; e.g. `blk.0.attn_norm` min/max/mean 0.125/4.4375/0.946 (post-shift), `output_norm`
min/max/mean -4.8125/5.40625/-0.011 (unshifted trained weight).

### 3.2 Vision projector (`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`)

Metadata: `general.architecture="clip"`, `general.type="mmproj"`,
`clip.has_vision_encoder=true`, `clip.vision.projection_dim=6656`,
`image_size=896`, `patch_size=14`, `embedding_length=1536`,
`feed_forward_length=8960`, `block_count=50`, `attention.head_count=16`,
`image_mean=image_std=[0.5,0.5,0.5]`, `projector_type="muse-glimmer-1.5"`,
`attention.layer_norm_epsilon=1e-5`, `spatial_merge_size=2`,
`general.size_label="1.9B"`. No explicit `video_compression_ratio` key in this file.

810 tensors: 200 `Q4_1` (attn q/k/out + ffn_up in each of 50 layers), 100 `Q8_0`
(attn_v + ffn_down), 507 `F32` (biases, LayerNorm weights/biases, patch/pos embeddings),
3 `BF16` (`mm.0/mm.1/mm.2`). Exact names:
- Prologue: `v.patch_embd.weight` and `v.patch_embd.weight.1` both [14,14,3,1536] F32
  (split temporal slabs of HF `patch_embedder.patch_embedding.weight` [1536,1176]);
  `v.position_embd.weight` [1536,1024] F32 (32×32 learned grid); `v.pre_ln.weight/bias`
  [1536] F32.
- Each `v.blk.i` (i=0..49), 16 tensors: `ln1.weight/bias`, `ln2.weight/bias` [1536] F32;
  `attn_q.weight/bias`, `attn_k.weight/bias`, `attn_out.weight/bias` [1536,1536]/[1536]
  (weights Q4_1 for q/k/out, attn_k also Q4_1; biases F32); `attn_v.weight` Q8_0,
  `attn_v.bias` F32; `ffn_up.weight` [1536,8960] Q4_1 + bias [8960]; `ffn_down.weight`
  [8960,1536] Q8_0 + bias [1536].
- Epilogue: `v.post_ln.weight/bias` [1536] F32; `mm.0.weight` [6144,4096] BF16;
  `mm.1.weight` [4096,4096] BF16; `mm.2.weight` [4096,6656] BF16. No projector biases.

### 3.3 DFlash-2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`)

Metadata: `general.architecture="dflash"`, `general.size_label="2.8B"`,
`dflash.block_count=5`, `context_length=1048576`, `embedding_length=6656`,
`feed_forward_length=19968`, `attention.head_count=32`, `attention.head_count_kv=8`
(4:1 GQA), `attention.key_length=value_length=128`, `attention.causal=false`,
`rope.freq_base=500000.0`, `attention.layer_norm_rms_epsilon=1e-5`,
`attention.sliding_window=2048`, `attention.sliding_window_pattern=[true]*5`,
`block_size=16`, `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`,
`selector_top_k=16`, `target_layers=[2,14,26,38,50]`,
`tokenizer.ggml.mask_token_id=201818`.

81 tensors: 36 `Q4_K`, 32 `F32`, 13 `BF16`:
- `fc.weight` [33280, 6656] Q4_K (5 taps × 6656 = 33280 input, 6656 output; HF
  `fc.weight` is [6656,33280], ggml [in,out] order), `enc.output_norm.weight` [6656] F32
  (HF `hidden_norm.weight`), `output_norm.weight` [6656] F32 (HF `norm.weight`).
- `selector_hidden.weight` [6656,256] BF16; `selector_predecessor.weight` [256,202048]
  BF16; `selector_successor.weight` [256,202048] BF16. No drafter embedding or lm_head
  weights in the GGUF: it reuses the target model's `token_embd` and `output` weights.
- Per layer i=0..4 (15 tensors): `blk.i.attn_norm.weight` [6656] F32;
  `blk.i.ffn_norm.weight` [6656] F32 (HF `post_attention_layernorm`);
  `blk.i.attn_q.weight` [6656,4096] Q4_K; `attn_k.weight` [6656,1024] Q4_K;
  `attn_v.weight` [6656,1024] Q4_K; `attn_output.weight` [4096,6656] Q4_K;
  `attn_q_norm.weight`/`attn_k_norm.weight` [128] F32 (real learned DFlash norms, not
  constant); `blk.i.attn_conv_base` [6656,2,2] F32; `blk.i.attn_conv_proj.weight`
  [6656,1664] BF16; `blk.i.ffn_conv_base` [6656,2,2] F32; `blk.i.ffn_conv_proj.weight`
  [6656,1664] BF16; `blk.i.ffn_gate/up.weight` [6656,19968] Q4_K;
  `blk.i.ffn_down.weight` [19968,6656] Q4_K.

Tap semantics: HF assistant `config.json` has `dflash_config.target_layer_ids =
[1,13,25,37,49]` (outputs of those 0-based layers). llama.cpp conversion adds 1:
`dflash.target_layers=[2,14,26,38,50]`, meaning "inputs going into the ith layer" =
previous layer's output. In Seppia's `target_layer_ids` convention (used by
`Qwen4Runtime::bind_drafter`), values are 0-based layer indices of the output tap, so
subtract 1 when reading GGUF (`[2,14,26,38,50] -> [1,13,25,37,49]`). This mapping was
verified against the assistant safetensors header and values (for example
`layers.0.input_layernorm.weight ↔ blk.0.attn_norm.weight`, `layers.0.post_attention_layernorm.weight ↔
blk.0.ffn_norm.weight`, `norm.weight ↔ output_norm.weight`, `hidden_norm.weight ↔
enc.output_norm.weight`; the GGUF values are close but not bit-identical to the current
assistant BF16 shard, likely a later quant/conversion).

## 4. Tokenizer and chat template

### Tokenizer

- 202,048 tokens = 200,000 base BPE tokens + 2,048 special/added tokens (ids 200000..202047).
- `tokenizer.json` sha256 `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`
  (28,129,897 bytes, identical to the `muse-inference` tokenizers/glimmer_1_5 copy).
  BPE model with 439,802 merges; no normalizer; pre-tokenizer = Split with the exact
  o200k/GPT-4 regex (matches Seppia's `k_o200k_split_pattern` byte-for-byte) + ByteLevel
  (`add_prefix_space=false`, `trim_offsets=true`, `use_regex=false`); decoder ByteLevel
  (`add_prefix_space=true`); `TemplateProcessing` prepends `<|begin_of_text|>` (id 200000)
  for single/pair inputs (`add_special_tokens=true`).
- GGUF tokenizer has `tokenizer.ggml.model="gpt2"`, `tokenizer.ggml.pre="inkling2"`,
  202048 strings and 439802 merges; token_type values observed are `1` (normal) for base
  tokens and `3` (control) for specials. `tokenizer.ggml.add_bos_token=true`.
- Special IDs verified from HF tokenizer.json and GGUF strings:
  `<|begin_of_text|>`=200000, `<|end_of_text|>`=200001, `<|eom|>`=200007, `<|eot|>`=200008,
  `<|finetune_right_pad|>`=200018, `<|start|>`=200022, `<|message|>`=200023,
  `<|image_start|>`=200080, `<|image_end|>`=200081, `<|vid_start|>`=200082,
  `<|vid_end|>`=200083, `<|vid_frame_separator|>`=200087, `<|image|>`=200090,
  `<|video|>`=200091, `<|patch|>`=200092; mask token id 201818 is
  `<|reserved_special_token_1818|>`.
- Example encodings (`add_special_tokens=False`): `"Hello, world!\n"` ->
  `[19873, 24, 3817, 2881]` (`['Hello', ',', 'Ġworld', '!Ċ']`);
  `"<|start|>assistant<|message|>Hi<|eot|>"` -> `[200022, 140680, 200023, 25181, 200008]`.
- Seppia `Tokenizer::from_gguf` has no special branch for `tokenizer.ggml.pre ==
  "inkling2"`; it falls through to the default `SplitRule::gpt4_o200k`, which matches the
  tokenizer.json regex. A regression test should still cover `inkling2` explicitly.

### Chat template (verbatim HF `chat_template.jinja`, 17,034 bytes, sha256 `ea996e9c…`)

- Defaults: `reasoning_effort='xhigh'`, `cutoff_date='2026-02-28'`, `current_date =
  strftime_now('%Y-%m-%d')` if the runtime defines `strftime_now` else none.
- `reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`. Anything
  else raises an error (`Unsupported reasoning_effort: ... Expected one of: low, medium,
  high, xhigh.`). The chosen integer is rendered in the system block as
  `Reasoning strength: N.` unless the system/developer instructions already contain
  `reasoning strength:` (case-insensitive after also rewriting the phrase "Reasoning
  effort" to "Reasoning strength" in those instructions).
- System block: `You are an open source large language model trained by Meta
  Superintelligence Labs` + `Knowledge cutoff: 2026-02-28.` + optional `Current date:
  YYYY-MM-DD.` + first system/developer message (if any) + tools block + optional JSON
  response-format sentence + reasoning strength + valid-recipient list. Separators are
  `\n\n`; the block is wrapped as `<|start|>system<|message|>...<|eot|>`.
- Roles / framing (matches llama.cpp `common/parsers/muse-glimmer.cpp`):
  - user: `<|start|>user<|message|>{content}<|eot|>`
  - tool: `<|start|>tool {name}<|message|><tool_output name="{escaped}">\n{content}\n</tool_output><|eot|>`
  - assistant reasoning: `<|start|>assistant to=self<|message|>{reasoning}<|eom|>` (from
    `reasoning_content` or legacy `reasoning` alias; escaping applied to `<|`, `<image>`,
    `<video>` in content)
  - assistant final: `<|start|>assistant to=user<|message|>{content}<|eot|>` (or another
    explicit recipient `to=commentary` / `to=self`; `end_turn` controls `<|eot|>` vs
    `<|eom|>`)
  - assistant tool call: `<|start|>assistant to={tool name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n<atem:parameter name="{k}">{v}</atem:parameter>\n...</atem:invoke>\n</atem:function_calls>{<|eot|> or <|eom|>}`
    (`arguments` must be a JSON object/mapping; template raises if it is a JSON string).
  - consecutive same-role messages use `<|eom|>` as the closing token for non-final
    messages in a run; otherwise `<|eot|>`.
  - add_generation_prompt appends exactly `<|start|>assistant` (no `to=...`, no
    `<|message|>`; the model emits its own recipient header).
- Tools: rendered as JSON-schema function definitions in the system block with the
  "In this environment you have access to a set of tools..." preamble, ATEM examples,
  deferred-loading/namespace support (`deferred_render_mode` default
  `tool_name_and_description`), and a sorted valid-recipient list.
- Media content parts in messages render `<|patch|>` (image) and `<|video|>` (video);
  the processor helpers (`MuseGlimmerProcessor.replace_image_token` /
  `replace_video_token`) expand them to `<|image_start|>` + N×`<|patch|>` +
  `<|image_end|>` (or `<|vid_start|>` + per-frame timestamp + video tokens separated by
  `<|vid_frame_separator|>` + `<|vid_end|>`).
- The assistant branch is wrapped in `{%- generation %}` … `{%- endgeneration %}` for
  assistant-token-mask tracking.
- Golden renders for `reasoning_effort` low/medium/high/xhigh with fixed dates are stored in
  `tests/muse_glimmer/reference_golden.json` and tested by `reference_artifacts_test.py`.

## 5. Vision encoder / projector details (see VISION_AND_DRAFTING_PLAN.md for wiring)

- HF `MuseGlimmerVisionPatchEmbedder`: linear `patch_temporal*3*patch_size^2 = 1176 ->
  1536` (no bias) on patches flattened `(temporal, channel, patch_h, patch_w)`, plus
  bilinearly resampled 32×32 learned position table (align_corners=False, zero padding),
  where HF passes grid coordinates `(t,h,w)` in width-first convention.
- `ln_pre` LayerNorm (eps 1e-5, weight+bias). Token order is permuted into sparse
  window blocks (`get_vision_window_index`, window_size = 32*14 = 448 px = 32×32 patches);
  window attention layers use per-window cu_seqlens, full layers use whole-image
  cu_seqlens. `ln_pre` is token-wise so it commutes with permutation; `ln_post` also
  token-wise.
- Each of 50 blocks: LayerNorm norm1 -> attention (biases on q/k/v/proj, 16 heads ×
  head_dim 96, no QK norm, axial 2D RoPE theta 10000: head dim split into 2 halves for
  h/w coordinates; `position_ids` from HF vision utils `.flip(-1)+1`), residual add;
  LayerNorm norm2 -> MLP fc1 1536→8960 (bias), exact erf GELU, fc2 8960→1536 (bias),
  residual add. Attention uses non-causal all-to-all within each sequence/window;
  scaling `1/sqrt(96)`. Full layers at 3,7,…,47,49; window layers at the remaining 37.
- `ln_post` LayerNorm (eps 1e-5) then 2×2 pixel shuffle: gathers 2×2 spatial blocks and
  concatenates channels -> `[tokens/4, 1536*4=6144]`.
- Projector: `vision_adapter.fc1` 6144→4096 (no bias) → exact GELU →
  `vision_adapter.fc2` 4096→4096 (no bias) → exact GELU → `vision_projection` 4096→6656
  (no bias) → `perception_emb_norm` **weightless RMSNorm eps 1e-5**. Note the double GELU
  (`act(fc2(act(fc1(x))))`); GGUF `mm.0/1/2` map to fc1/fc2/projection and stay BF16.
- Video (config `video_compression_ratio=4`): llama.cpp `mtmd` performs `pf`×`pf` spatial
  average pooling (pf for video; config ratio 4) before the 2×2 pixel shuffle and uses
  temporal `patch_temporal=2` slabs for exact frame-pair merging; processing adds
  `<|vid_start|>`, per-frame timestamp text, `<|vid_frame_separator|>`, `<|vid_end|>`.
- Plan note: `image_token_id=200092` is the merged image token; the vision encoder
  produces one projected vector per 2×2 patch block (4 patch tokens -> 1 LLM token).

## 6. Plan discrepancies vs issue #368 / `docs/MUSE_GLIMMER_PORT_PLAN.md`

1. **Model type nuance**: top-level HF `model_type` is `muse_glimmer`; `muse_glimmer_text`
   is only the nested `text_config.model_type` (`vision_config` is
   `muse_glimmer_vision`). GGUF arch `muse-glimmer` is correct.
2. **Norm placement was underspecified**: there are **four** centered RMSNorms per layer
   (input, post-attention, pre-FFN, post-FFN), with two epsilons (`1e-5` for pre-norms and
   all RMS norms, `1e-8` for post-attention/post-FFN), plus per-head weightless Q/K norms,
   a weightless embedding norm, a final weighted RMSNorm, and a weightless projector output
   norm (`perception_emb_norm`). The plan only mentions `rms_norm_eps`/`post_norm_eps`
   implicitly.
3. **Gated attention formula**: it is an elementwise sigmoid gate on the 4096-dim
   attention output, computed from the pre-attention normed input (`self_attn.gate_proj`,
   6656→4096), applied before `o_proj` — not a softmax/sink gate or a gate on values.
4. **`qk_scale_factor=3.87` is folded into GGUF `attn_q_norm.weight`; there is no GGUF
   qk scale key. `attn_k_norm.weight` is ones. `muse-glimmer.logit_scale` is
   `output_multiplier`, not an attention scale.** Plan should tell scaffold/loader/kernel
   workers not to double-apply 3.87 on GGUF and to synthesize/apply it for HF safetensors
   (which have no q_norm/k_norm tensors in the index).
5. **RoPE / NoPE**: confirmed 39 local SWA-2048 layers with RoPE theta 500000 and 13 full
   NoPE layers at `3,7,…,51`; NoPE layers receive no position embeddings at all. HF Q/K
   weights use rotate-half layout; GGUF conversion unpermutes Q/K to interleaved NORM
   layout. DFlash GGUF uses NEOX/rotate-half layout without unpermutation.
6. **Vision layer schedule**: plan says “50 layers with 3:1 window/full”; actual is
   **37 window + 13 full**, with full layers at `3,7,…,47,49` (last layer is an extra
   full layer; there are no consecutive full layers because 48 is window).
7. **Vision projector**: plan says `6144→4096→6656`; actual is three bias-free linears:
   `6144→4096 (GELU) → 4096→4096 (GELU) → 4096→6656`, then weightless RMSNorm
   `perception_emb_norm` (eps 1e-5). Vision uses LayerNorm (with bias), all linear biases
   present, exact erf GELU, axial 2D RoPE theta 10000, patch_temporal=2, pos grid 32×32
   resampled bilinearly, `use_ij_pos_encoding=true`, `video_compression_ratio=4`.
   `image_size=896` is nominal; dynamic resize caps image tokens at 4096 (merged tokens).
8. **DFlash-2 details missing from plan**: 5 layers, hidden 6656, FFN 19968, **32 Q / 8
   KV heads (4:1)**, head_dim 128, non-causal (`is_causal=false`), all 5 layers local
   SWA-2048, RoPE theta 500000, block_size 16, conv kernel 2 / group 16, selector rank
   256 / top_k 16, mask token 201818, taps at HF output layers `[1,13,25,37,49]` (GGUF
   `target_layers=[2,14,26,38,50]` = 1-based “input to layer” convention). No drafter
   embed/lm_head weights: shares target embed and untied lm_head. Drafter output head uses
   target weights? (assistant config has no output_multiplier/final_logit_softcapping;
   selector uses target lm_head logits, so target softcap/multiplier semantics must be
   checked in the drafter path — see VISION_AND_DRAFTING_PLAN).
9. **Tokenization/chat template details missing**: `eos=[200001,200008]` (generation
   config), default `reasoning_effort=xhigh`, exact map low/medium/high/xhigh =
   8/32/256/512 rendered as `Reasoning strength: N.`, cutoff date 2026-02-28, generation
   prompt is bare `<|start|>assistant`, and template uses `{%- generation %}` /
   `{%- endgeneration %}` tags with a space-before-`%}` variant that Seppia's current
   `strip_generation_tags` list in `src/text/chat.cpp` does **not** match. Also Seppia's
   GGUF tokenizer `pre` handling has no `inkling2` branch (default o200k matches here).
10. **GGUF quant notes**: main UD-Q4_K_XL is Q4_K weights + F32 norms only; mmproj Q4_K_M
    is Q4_1/Q8_0/F32/BF16; drafter Q4_K_M is Q4_K/F32/BF16. `checkpoint::Bundle::read_f32`
    /`decode_scalar_f32` currently rejects Q4_1/Q8_0/Q4_K; plan must budget host/GPU
    dequant work (existing `model::dequant_row_f32` in `nvfp4_reorder.cpp` has CPU
    decoders for Q4_1/Q8_0/Q4_K but is not wired into `Bundle::read_f32` or
    `qwen_vision`).

## 7. Unresolved / not yet verified

- The exact reason the released assistant safetensors and GGUF norm values differ slightly
  (mapping is unambiguous by first values/shape, but values are not bit-equal; likely
  different conversion source/revision). Use the GGUF weights themselves for GGUF parity.
- Video processor/timestamp formatting details and `video_compression_ratio` exact
  spatial pooling factor (`pf`) are taken from config/llama.cpp source, not exercised
  here; treat video as a later phase after image vision parity.
- `use_ij_pos_encoding` is a config flag consumed by conversion/mtmd; the HF
  `modeling_muse_glimmer.py` code comments describe the position-grid convention, but the
  exact `get_vision_position_ids`/interpolation utilities live in
  `transformers/vision_utils.py` and should be cross-checked when implementing vision.
- No full-model logits were computed here (model is 30B); reference goldens must be
  produced with a small runnable engine (llama.cpp or HF on GPU) as described in
  `VERIFICATION_PLAN.md`.
