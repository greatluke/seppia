# Muse-Glimmer attention kernels (`src/kernels/attn/muse_glimmer_attn.*`)

Status: standalone-verified reference module (BF16 KV). Not yet registered in
`CMakeLists.txt` (owned by the scaffold workstream); add
`src/kernels/attn/muse_glimmer_attn.cu` to the `seppia_kernels_attn` source list.

## Public API (`muse_glimmer_attn.h`)

All buffers are device pointers; BF16 tensors are passed as `uint16_t*` raw
BF16 bit patterns. Positions are contiguous: query token `t` in a call is at
global position `pos0 + t`.

### Geometry and layer schedule

| Constant | Value |
| --- | --- |
| `k_muse_glimmer_num_layers` | 52 |
| `k_muse_glimmer_q_heads` | 32 |
| `k_muse_glimmer_kv_heads` | 2 |
| `k_muse_glimmer_head_dim` | 128 |
| `k_muse_glimmer_gqa` | 16 |
| `k_muse_glimmer_window` | 2048 |
| `k_muse_glimmer_rope_theta` | 500000.0 |
| `k_muse_glimmer_qk_scale_factor` | 3.87 |
| `k_muse_glimmer_rms_norm_eps` | 1e-5 |

Layer selection in the released 52-layer config (`layer_types` /
`layer_rope_theta`):

- `layer_idx % 4 == 3` (layers 3, 7, 11, ..., 51; 13 layers) are
  `full_attention`, NoPE (`layer_rope_theta[layer_idx] == 0`), causal global
  attention over `[0, pos]`, growing linear KV cache, `window = 0`.
- All other layers (39 layers) are `sliding_attention`, RoPE with theta
  500000, causal window 2048 over `[max(0, pos - 2047), pos]`, ring KV cache,
  `window = 2048`.

Helpers `muse_glimmer_is_full_layer(i)`, `muse_glimmer_layer_rope_theta(i)`,
`muse_glimmer_layer_window(i)` encode this exact schedule. The runtime should
prefer the parsed config `layer_types` / `layer_rope_theta` when available and
treat `layer_rope_theta == 0` as NoPE.

### 1. `muse_glimmer_prep` (QK-norm + Q scale + optional RoPE, V copy)

Inputs/outputs are token-major contiguous BF16:

- `q`, `q_out`: `[tokens, 32, 128]` (flattened `[tokens, 4096]`).
- `k`, `k_out`, `v`, `v_out`: `[tokens, 2, 128]` (flattened `[tokens, 256]`).

Math per token at position `pos = pos0 + t`, per head:

1. `q = rms_norm_weightless(q_raw, eps=1e-5) * 3.87`
   `k = rms_norm_weightless(k_raw, eps=1e-5)`
   (no learnable scale; `rms_norm(x) = x * rsqrt(mean(x^2) + eps)` over the
   128 head dims, computed in FP32).
2. If `use_rope` (local layers): apply HF/Llama split-half RoPE with
   `inv_freq[j] = theta^(-2j/128), j = 0..63`, `angle = pos * inv_freq[j]`,
   pairing `(x[j], x[j+64])`:
   `out[j] = x[j]*cos - x[j+64]*sin`,
   `out[j+64] = x[j+64]*cos + x[j]*sin`.
   Full/NoPE layers pass `use_rope = false` (no rotation on either Q or K).
   Trig is computed in FP64 and rounded once to BF16 after rotation.
3. `v_out = v` unchanged.
4. `q_out`, `k_out`, `v_out` may alias `q`, `k`, `v` (in-place is tested).

Order matches HF Transformers `MuseGlimmerTextAttention.forward`: QK norm
happens before RoPE, Q is scaled before attention, and K is never scaled.

### 2. `muse_glimmer_pack_kv` (commit K/V to cache)

Inputs `k`, `v`: `[tokens, 2, 128]` BF16 (prepped `k_out`/`v_out`). Writes into
`k_cache` / `v_cache` laid out as `[capacity_tokens, 2, 128]` BF16, separated
K and V buffers. This is the same token-major per-head layout as
`kv::spec(kv::Format::bf16, 128)` (`kv_heads * head_dim * 2 = 512` bytes per
token per tensor, `1024` bytes per token for K+V).

Physical slot mapping for global position `pos`:

- `ring_cache == false`: `logical = pos`.
- `ring_cache == true`: `logical = pos % cache_capacity_tokens`
  (requires `cache_capacity_tokens >= window` for correctness).
- Optional paged mapping (`block_table != nullptr`, page size 16 tokens):
  `phys = block_table[logical >> 4]`, `slot = (phys << 4) | (logical & 15)`.
  For paged ring caches `cache_capacity_tokens` must be a multiple of 16 and
  `max_pages >= cache_capacity_tokens / 16`.

For a local ring call with `tokens > cache_capacity_tokens`, only the last
`cache_capacity_tokens` tokens are written (unique final ring slots, no race).

### 3. `muse_glimmer_attn` (prefill + decode, local + global, optional split-K)

`MuseGlimmerAttn` fields:

| Field | Meaning |
| --- | --- |
| `q` | prepped queries `[tokens, 32, 128]` BF16 (Q already `*3.87`) |
| `k_new`, `v_new` | prepped K/V for the current chunk `[tokens, 2, 128]` BF16 |
| `k_cache`, `v_cache` | prior history KV (`pos < pos0`), same layout as pack; may be null when `pos0 == 0` |
| `gate` | optional raw gate logits from `gate_proj(x)`, `[tokens, 32, 128]` BF16 |
| `gate_head_stride`, `gate_row_stride` | element strides; `0` means contiguous (`128`, `4096`) |
| `out` | gated attention output `[tokens, 32, 128]` BF16, input to `o_proj` |
| `tokens` | number of current query tokens `m` (`m = 1` for decode) |
| `pos0` | global position of token 0 in this call |
| `window` | `2048` local layers, `0` global layers |
| `cache_capacity_tokens` | tokens spanned by cache buffer (e.g. `2048` local ring, `>= ctx` global) |
| `ring_cache` | `true` for local ring cache, `false` for global linear cache |
| `block_table`, `max_pages` | optional paged mapping (page tokens 16) |
| `scale` | score scale; `<= 0` uses `1/sqrt(128)` (`q` already carries `3.87`) |
| `splits` | `1` or split-K count; `> 1` requires `scratch` |
| `scratch`, `scratch_bytes` | caller-owned split-K workspace; size via `muse_glimmer_attn_scratch_bytes(tokens, splits)` |

Formula:

```
attn_score(q, k) = dot(q, k) * (1 / sqrt(128))    # q already multiplied by 3.87
local mask:   max(0, pos - 2047) <= k_pos <= pos
global mask:  0 <= k_pos <= pos
out[pos, h] = softmax_k(attn_score(q[pos,h], k[kv_head=k/16])) @ v[kv_head=h/16]
if gate: out[pos, h] *= sigmoid(gate[pos, h])
```

Softmax is online (FlashAttention-style running max/sum, FP32 accumulation)
with no `O(N^2)` allocation. `splits > 1` writes per-split FP32 partials to
`scratch` and reduces them with a combine kernel before applying the gate.
`muse_glimmer_choose_splits(tokens, max_keys)` returns up to 64 splits for
`tokens <= 8` and keys `>= 128`, otherwise `1`.

## Call order per layer (important for local ring caches)

1. `q_raw = q_proj(x)`, `k_raw = k_proj(x)`, `v_raw = v_proj(x)`,
   `gate = gate_proj(x)` (no biases; all `[tokens, ...]` token-major; `x` is
   the layer input after input RMSNorm in the full model).
2. `muse_glimmer_prep` on the chunk -> prepped Q/K/V (can overwrite raw
   buffers).
3. `muse_glimmer_attn` with history cache (`pos < pos0`) plus `k_new/v_new` for
   the current chunk. For local layers this reads current-chunk keys only from
   `k_new/v_new`, so a ring cache is never corrupted during attention.
4. Multiply by `o_proj` and continue decoder (HF sandwich norms and residual
   are outside this module: `post_attention_layernorm` has `post_norm_eps=1e-8`,
   `input_layernorm`/pre/post-FFN norms use centered `1 + weight` RMSNorm with
   `rms_norm_eps=1e-5`).
5. `muse_glimmer_pack_kv` AFTER attention to commit the chunk to the cache.
   For a long prefill chunk only the final `min(tokens, capacity)` positions
   remain in a local ring cache, which is what subsequent decode needs.

Decode (`tokens = 1`, `pos0 = current_position`) is the same sequence: prep
the single token -> attention (history in cache, current token in k_new/v_new)
-> pack_kv for the next step. Multi-sequence batch decode is not part of this
module yet; launch per slot (each with its own pos0/cache).

## KV cache notes and remaining work

- Cache format is BF16 only. FP8, INT8, K8V4, FP4 and seal4/seal42/seal3/seal2
  formats used elsewhere in Seppia are not implemented here. To add them,
  dispatch on format and reuse the loads/codecs in `gqa_common.cuh` /
  `kv_codec.cuh` / `seal_codec.cuh`; `cache_slot` already provides the logical
  to physical addressing. FP8/quantized KV matters for the 13 global layers:
  BF16 K+V is 1 KiB per token per layer, so 1M context on 13 global layers is
  ~13 GiB of KV, leaving little room on a 32 GiB card with 4-bit weights.
- Local layers only need a ring of `window` tokens (2048 * 1 KiB * 39 layers
  ~= 78 MiB BF16).
- Performance is reference-grade, not tuned: scalar warp-shuffle dot products
  (no tensor cores/MMA), one CTA per `(kv_head, query_token, split)`, 64-key
  shared-memory tiles (32 KiB) reused across 16 query heads, and no
  query-row tiling in prefill (prefill reloads K/V per query token). For 1M
  prefill, add query tiling, tensor-core MMA, cached RoPE tables, fused
  prep/pack, and format-specific fast paths.
- No fused QK-norm+RoPE+pack kernel; currently separate launches. Prep
  computes 64 double-precision sin/cos per token block (accurate at 1M
  positions, tested at pos 1,048,000); precompute/cache tables for speed.
- No speculative-tree mask, DFlash2 draft attention, or vision attention in
  this module (vision is non-causal 16-head/96-dim; separate phase 2).
- Logit `output_multiplier` (`1/sqrt(26)`) and `final_logit_softcapping = 20`
  are applied in the LM head, not here; HF applies
  `logits = softcap * tanh(logits * output_multiplier / softcap)`.

## Standalone compile and test

```bash
nvcc -std=c++20 -O2 -arch=sm_120 -I src -I include -Xcompiler -Wall,-Wextra,-Werror \
  -c src/kernels/attn/muse_glimmer_attn.cu -o /tmp/opencode/mg_attn/muse_glimmer_attn.o
nvcc -std=c++20 -O2 -arch=sm_120 -I src -I include -Xcompiler -Wall,-Wextra,-Werror \
  tests/muse_glimmer/attn/test_muse_glimmer_attn.cu \
  /tmp/opencode/mg_attn/muse_glimmer_attn.o -o /tmp/opencode/mg_attn/test_muse_glimmer_attn
CUDA_VISIBLE_DEVICES=0 /tmp/opencode/mg_attn/test_muse_glimmer_attn
```

Or run `tests/muse_glimmer/attn/run.sh` (uses `ARCH=sm_120` by default).

Verified tests (all against a host FP32/FP64 reference with BF16 output
comparison, `atol=0.02`, `rtol=0.02` for attention; `0.05/0.02` for prep):

- layer schedule constants (13 full/NoPE, 39 local/RoPE, indices 3 and 51 full)
- `prep`: RoPE and NoPE Q/K/V vs reference; position 1,048,000; in-place
- global NoPE prefill with and without sigmoid gate
- local RoPE with `window=8` (short window to exercise sliding mask)
- global paged prefill: `pack_kv` first 60 tokens, then 4 new tokens with
  `splits=1` and `splits=8`; cache contents bit-exact
- decode loop 20 tokens with local RoPE, `window=8`, ring cache capacity 8,
  split-K active; compares all token outputs against full causal-window ref
- chunked prefill with ring cache across window wrap, then ring-pack check
- optional `block_table` physical page mapping (`page 0 -> physical page 1`)
