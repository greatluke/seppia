# Muse-Glimmer 1.5-30B text decoder tensor map and loader

Owned by workstream `mg-loader`. Verified against the downloaded
`unsloth/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
(15,686,273,120 bytes, GGUF v3, 35 KV fields, 731 tensors) and the
`meta-models/Muse-Glimmer-1.5-30B` `config.json` / `model.safetensors.index.json`.

## Files

- `src/models/muse_glimmer/names.h` / `names.cpp` — role enum, exact GGUF and HF
  Safetensors names, logical shapes, inverse parsers, multimodal-ignore predicate.
- `src/models/muse_glimmer/load_muse.h` / `load_muse.cpp` — `MuseGlimmerConfig`,
  `parse_gguf_config`, `validate_muse_glimmer`, `load_muse_glimmer`,
  `MuseGlimmerWeights`, `NormWeight`, `LayerWeights`.
- `tests/cpu/models_muse_glimmer_loader.cpp` — names/specs, synthetic GGUF metadata
  and rejection tests, Safetensors stub validation, and an optional real-GGUF test
  (skips with CTest code 77 if the local file is absent).
- `tools/muse_glimmer_loader_check.py` — standalone stdlib-only GGUF header/metadata/
  tensor-index + norm-value checker that prints the mapping table and validates the
  file without CUDA or a full weight upload.

## Fixed geometry (Muse-Glimmer 1.5-30B text decoder)

| Field | Value |
| --- | --- |
| GGUF arch | `muse-glimmer` |
| HF model type | `muse_glimmer_text` (checkpoint wrapper `muse_glimmer`) |
| Layers | 52 dense |
| Hidden / FFN | 6656 / 19968 (`silu` SwiGLU) |
| Vocab | 202048, untied (`token_embd.weight` and `output.weight` both present) |
| Attention | 32 Q heads, 2 KV heads, head_dim 128 (4096 / 256 / 128) |
| Layer schedule | 39 `sliding_attention` (window 2048, RoPE θ=500000) + 13 `full_attention` (NoPE) |
| Pattern | sliding iff `layer % 4 != 3` (layers 3, 7, …, 51 are full/NoPE) |
| Norm eps | `rms_norm_eps = 1e-5`; `post_norm_eps = 1e-8` |
| Attention extras | gated output (`attn_gate`, sigmoid), QK-norm, `qk_scale_factor = 3.87` |
| Logit extras | `output_multiplier = 0.19611613513818404` (`1/sqrt(26)`), final softcap `20.0` |
| Context | `max_position_embeddings = 1048576` |
| Embedding norm | weightless RMSNorm after embedding lookup (`with_scale=False`, eps 1e-5) |

## GGUF metadata observed

All 35 KV fields in the target GGUF, excluding tokenizer arrays/template:

```text
general.architecture = "muse-glimmer"
general.type = "model"
general.sampling.top_k = 64
general.sampling.top_p = 0.95
general.sampling.temp = 1.0
general.size_label = "28B"
general.quantization_version = 2
general.file_type = 14
general.name = "Muse-Glimmer-1.5-30B"
muse-glimmer.block_count = 52
muse-glimmer.context_length = 1048576
muse-glimmer.embedding_length = 6656
muse-glimmer.feed_forward_length = 19968
muse-glimmer.attention.head_count = 32
muse-glimmer.attention.head_count_kv = 2
muse-glimmer.rope.freq_base = 500000.0
muse-glimmer.attention.layer_norm_rms_epsilon = 9.999999747378752e-06
muse-glimmer.attention.key_length = 128
muse-glimmer.attention.value_length = 128
muse-glimmer.final_logit_softcapping = 20.0
muse-glimmer.logit_scale = 0.1961161345243454
muse-glimmer.attention.sliding_window = 2048
muse-glimmer.attention.sliding_window_pattern = 52 × bool (true for i % 4 != 3)
tokenizer.ggml.model = "gpt2"
tokenizer.ggml.pre = "inkling2"
tokenizer.ggml.bos_token_id = 200000
tokenizer.ggml.eos_token_id = 200001
tokenizer.ggml.padding_token_id = 200018
tokenizer.ggml.eot_token_id = 200008
tokenizer.ggml.add_bos_token = true
tokenizer.ggml.add_sep_token = false
tokenizer.ggml.token_type / tokens / merges / chat_template present
```

Important metadata gaps/quirks:

- `muse-glimmer.attention.sliding_window_pattern` is encoded as a **bool array**
  (GGUF value type 7, `std::vector<bool>` in `gguf::Array`), not int32. Seppia's
  `kv_i32_array` cannot read it; the loader has a dedicated bool/integer array reader.
- There is **no** `qk_scale_factor` metadata key. The reference llama.cpp conversion
  folds `3.87` into synthesized `attn_q_norm.weight` (all elements `3.87`) and
  `attn_k_norm.weight` (all elements `1.0`). Verified in the downloaded file.
- There is **no** `post_norm_eps` metadata key. The loader defaults it to `1e-8`
  (matching llama.cpp's hard-coded `post_norm_eps`), and accepts optional
  `muse-glimmer.post_norm_eps` if a future converter adds it.
- `output_multiplier` is stored as `muse-glimmer.logit_scale`.
- `vocab_size` is not a metadata key; it is fixed at 202048 and validated from
  `token_embd.weight` / `output.weight` shapes.

## Tensor mapping

GGUF 2-D `ne` is `[cols, rows]` (ggml/llama.cpp order, input width first).
Logical `rows x cols` is `[out_features, in_features]` for linear weights and
`[vocab, hidden]` for embedding/head, matching `weights::Dense{rows, cols}`.
Safetensors stores 2-D tensors in logical `[rows, cols]` order.

| Role | Count | GGUF name | Safetensors name | Logical shape | Actual GGUF storage |
| --- | ---: | --- | --- | --- | --- |
| `embed` | 1 | `token_embd.weight` | `model.language_model.embed_tokens.weight` | 202048 × 6656 | Q4_K |
| `final_norm` | 1 | `output_norm.weight` | `model.language_model.norm.weight` | 6656 | F32 |
| `lm_head` | 1 | `output.weight` | `lm_head.weight` | 202048 × 6656 | Q4_K |
| `attn_norm` | 52 | `blk.N.attn_norm.weight` | `model.language_model.layers.N.input_layernorm.weight` | 6656 | F32 |
| `attn_q` | 52 | `blk.N.attn_q.weight` | `model.language_model.layers.N.self_attn.q_proj.weight` | 4096 × 6656 | Q4_K |
| `attn_k` | 52 | `blk.N.attn_k.weight` | `model.language_model.layers.N.self_attn.k_proj.weight` | 256 × 6656 | Q4_K |
| `attn_v` | 52 | `blk.N.attn_v.weight` | `model.language_model.layers.N.self_attn.v_proj.weight` | 256 × 6656 | Q4_K |
| `attn_output` | 52 | `blk.N.attn_output.weight` | `model.language_model.layers.N.self_attn.o_proj.weight` | 6656 × 4096 | Q4_K |
| `attn_gate` | 52 | `blk.N.attn_gate.weight` | `model.language_model.layers.N.self_attn.gate_proj.weight` | 4096 × 6656 | Q4_K |
| `attn_q_norm` | 52 | `blk.N.attn_q_norm.weight` | *(synthesized, no HF tensor)* | 128 | F32 (const 3.87) |
| `attn_k_norm` | 52 | `blk.N.attn_k_norm.weight` | *(synthesized, no HF tensor)* | 128 | F32 (const 1.0) |
| `post_attention_norm` | 52 | `blk.N.post_attention_norm.weight` | `model.language_model.layers.N.post_attention_layernorm.weight` | 6656 | F32 |
| `ffn_norm` | 52 | `blk.N.ffn_norm.weight` | `model.language_model.layers.N.pre_feedforward_layernorm.weight` | 6656 | F32 |
| `ffn_gate` | 52 | `blk.N.ffn_gate.weight` | `model.language_model.layers.N.mlp.gate_proj.weight` | 19968 × 6656 | Q4_K |
| `ffn_up` | 52 | `blk.N.ffn_up.weight` | `model.language_model.layers.N.mlp.up_proj.weight` | 19968 × 6656 | Q4_K |
| `ffn_down` | 52 | `blk.N.ffn_down.weight` | `model.language_model.layers.N.mlp.down_proj.weight` | 6656 × 19968 | Q4_K |
| `post_ffw_norm` | 52 | `blk.N.post_ffw_norm.weight` | `model.language_model.layers.N.post_feedforward_layernorm.weight` | 6656 | F32 |

Totals: `3 + 52 × 14 = 731` tensors for GGUF;
`3 + 52 × 12 = 627` text tensors for Safetensors (Q/K norm absent in HF,
synthesized by the loader as `NormWeight{weightless=true, synthesized=true}`).

Actual target GGUF storage counts: **418 × Q4_K** (`ggml_type = 12`, all 2-D
projections including embedding and head) and **313 × F32** (`ggml_type = 0`, all
1-D norms). UD-Q4_K_XL from this repo contains only Q4_K + F32; no Q6_K/IQ/FP8
tensors were present. Data offset = 13,123,680 after a 13,123,677-byte header.

## Conversion transformations that runtime must respect

These were verified in the downloaded GGUF and against the HF tensor bytes and the
reference conversion (`llama.cpp/conversion/muse_glimmer.py`):

1. **Layer RMSNorm weights are pre-shifted by +1 in GGUF.**
   HF uses `MuseGlimmerTextCenteredRMSNorm` (`y = norm(x) * (1 + w)`) for
   `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
   `post_feedforward_layernorm`. The GGUF conversion adds `1.0` to these four
   weights. Example layer-0 HF `input_layernorm.weight[0] = -0.41015625`, GGUF
   `blk.0.attn_norm.weight[0] = 0.58984375`. Runtime applies plain RMSNorm with the
   stored weight directly (`NormWeight.add_one == false`). The final norm is **not**
   shifted (HF `model.language_model.norm.weight` equals GGUF `output_norm.weight`).
   If loading Safetensors directly, the loader sets `NormWeight.add_one = true` for
   those four layer norms so runtime must multiply by `(1 + w)`; `final_norm` has
   `add_one = false`.
2. **QK-norm weights are synthesized in GGUF.**
   HF applies weightless RMSNorm to Q and K per head, then multiplies Q by
   `qk_scale_factor = 3.87` and leaves K unscaled. GGUF stores
   `blk.N.attn_q_norm.weight` = constant `3.87` and `blk.N.attn_k_norm.weight` =
   constant `1.0` (F32, length 128), so runtime applies the stored norm weight with
   no extra `qk_scale_factor` multiply. Manifest flag:
   `config.qk_scale_folded_into_q_norm == true` for GGUF, `false` for Safetensors
   (where `attn_q_norm`/`attn_k_norm` are `synthesized` weightless norms and runtime
   applies `config.qk_scale_factor` to Q only).
3. **Q/K projection rows are permutation-rewritten in GGUF.**
   HF stores Q/K in `rotate_half` layout; llama.cpp conversion calls
   `_unpermute_for_rope` to produce interleaved `ggml NORM` layout (adjacent pairs
   from the two half-vectors). For each head of width 128:
   `gguf_row = head*128 + 2*k + p` corresponds to
   `hf_row = head*128 + p*64 + k` (`k in 0..63`, `p in {0,1}`).
   Manifest flag: `config.qk_layout == QkLayout::interleaved` for GGUF;
   `QkLayout::rotate_half` for raw Safetensors. If runtime kernels implement only
   one RoPE layout, either branch on `qk_layout` or permute Safetensors Q/K rows at
   upload time.
4. **Embedding norm is weightless** in both formats (no tensor); runtime applies
   RMSNorm with `eps = config.rms_norm_eps` after embedding lookup, before layer 0.
5. **Post-attention / post-FFN norms use `post_norm_eps = 1e-8`**, while pre-attn,
   pre-FFN, Q/K, final norms use `rms_norm_eps = 1e-5`. `NormWeight.eps` carries the
   correct value per tensor.
6. **Output path**: `logits = linear(final_norm(h), lm_head)` then scale by
   `config.output_multiplier` (`0.19611613513818404`), then
   `softcap * tanh(logits / softcap)` with `softcap = 20.0`. Neither scalar is a
   tensor.
7. **Attention gate**: `attn_output = o_proj(attn_output * sigmoid(attn_gate(x)))`
   where `x` is the pre-attention normalized hidden state (input to Q/K/V), same as
   llama.cpp `muse-glimmer.cpp`.

## Loader API and runtime integration

```cpp
#include "models/muse_glimmer/load_muse.h"

checkpoint::Bundle bundle(model_path);                 // keep alive for manifest lifetime
models::muse_glimmer::ValidationReport rep =
    models::muse_glimmer::validate_muse_glimmer(bundle);
models::muse_glimmer::MuseGlimmerWeights w =
    models::muse_glimmer::load_muse_glimmer(bundle);
```

- `load_muse_glimmer` returns host-side descriptors only (`weights::Dense` for 2-D
  matrices, `NormWeight` for 1-D norms/scalars). `Dense.data` and `NormWeight.data`
  point into the mmap owned by `checkpoint::Bundle`; the bundle must outlive the
  manifest, or runtime must copy into VRAM before dropping it. No CUDA/VRAM is
  allocated by this component.
- `Dense` descriptors use `layout = row_major`, `scales/zeros = nullptr` for GGUF
  quantized formats (block scales/zeros are embedded in the Q4_K blocks), and
  `rows`/`cols` in logical `[out, in]` order. `validate_dense` is run for every
  2-D tensor during validation/load.
- `validate_muse_glimmer` returns a structured report (`missing`, `unexpected`,
  `shape_errors`, `dtype_errors`, `storage_counts`, `ignored` vision tensors) and
  never throws for missing/shape/dtype issues; malformed metadata throws.
  `load_muse_glimmer` throws `std::runtime_error` with a truncated error summary
  when the report is not ok.
- Safetensors support: `checkpoint::Bundle` over the HF directory/text shards maps
  the 627 text tensors by HF names, ignores the 809 known vision tensors under
  `model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`
  when `allow_multimodal_vision_tensors = true` (default), and validates BF16
  shapes. Full config JSON parsing is owned by scaffold `probe.cpp`; the loader
  fills the fixed 1.5-30B config defaults and sets Safetensors-specific flags
  (`qk_scale_folded_into_q_norm=false`, `qk_layout=rotate_half`,
  `NormWeight.add_one=true` on the four layer norms). An alternate text-only
  `model.` prefix is also accepted for lookup.

### Dtype / quant support

`weights::Dense` mappings come from `model::storage_to_dense` in
`src/models/common/weight_helpers.h`:

- Supported GGUF dense storages (via `storage_to_dense`): `bf16`, `q4_0`, `q4_1`,
  `q5_0`, `q5_1`, `q8_0`, `q2_0`, `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k`,
  `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq4_xs`,
  `iq4_nl`, `mxfp4`.
- **Verified present and supported:** `q4_k` (`DenseFormat::q4_k`, qk=256,
  block_bytes=144) for all 418 2-D tensors; `f32` norms as `NormWeight`.
- **Unsupported / missing DenseFormat mapping (clear dtype error):**
  `nvfp4_ggml` (`general.file_type` NVFP4 GGUF), `mxfp8_ggml`, `fp8_e4m3`,
  `fp8_e5m2`, `fp8_e8m0`, `f16`, `f32` for 2-D dense weights, integer types.
  Unsloth NVFP4/BF16 GGUFs are therefore not loadable through this component yet;
  BF16 safetensors are supported (`DenseFormat::bf16`). Adding a mapping requires
  extending `storage_to_dense` in the shared scaffold/weights layer.
- Norms accept `f32`, `f16`, `bf16`; target GGUF norms are `f32`.

## How to run checks

```bash
# Python manifest/value checker (no GPU, stdlib only)
python3 tools/muse_glimmer_loader_check.py \
  /mnt/avd/seppia/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf

# Build + run C++ test against a built seppia_core_host
g++ -std=c++20 -O2 -Wall -Wextra -Werror=switch -Werror=return-type \
  -Iinclude -Isrc -Itests/common \
  tests/cpu/models_muse_glimmer_loader.cpp \
  src/models/muse_glimmer/names.cpp src/models/muse_glimmer/load_muse.cpp \
  build/host-check/libseppia_core_host.a \
  build/host-check/third_party/spdlog/libseppia_third_party_spdlog.a \
  -lpthread -ldl -o build/host-check/test_muse_loader
build/host-check/test_muse_loader
```

Expected result on the target GGUF: `models_muse_glimmer_loader: PASS`, and Python
`VALIDATION: PASS` with 731/731 matched, `F32=313`, `Q4_K=418`, Q norm constant
`3.87`, K norm constant `1.0`.

## Integration notes / unresolved items

- Scaffold/CMake worker must register `src/models/muse_glimmer/names.cpp` and
  `load_muse.cpp` into the Muse-Glimmer host target/testing and add
  `tests/cpu/models_muse_glimmer_loader.cpp` (compiled manually here without editing
  `CMakeLists.txt`, per ownership rules).
- The runtime must use `config.qk_layout` / `qk_scale_folded_into_q_norm` and
  `NormWeight.add_one`/`eps` as described; do not assume HF semantics for GGUF norms.
- Vision (`mmproj` GGUF, `model.vision_*` safetensors) and DFlash2 drafter GGUF are
  intentionally rejected/ignored by this text-decoder loader and belong to later
  workstreams.
- `weights::Dense` for Q4_K points at raw `gguf` blocks; runtime dense kernels must
  accept `DenseFormat::q4_k` for embedding/lm_head as well as projections (no BF16
  dequantized copy is produced by this loader).
