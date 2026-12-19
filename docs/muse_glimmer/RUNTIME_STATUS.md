# Muse-Glimmer runtime status (text-only MVP)

Branch: `muse-glimmer-port` in `seppia-src`. Upstream base `e0e19aa`.

## Implemented

- `ArchFamily::muse_glimmer`, GGUF/JSON probe, `ModelConfig::muse_glimmer_15_30b()`,
  chat dialect `muse_glimmer` (`reasoning_effort` low/medium/high/xhigh), and factory
  registration (`register_family()`).
- Text decoder runtime (`src/models/muse_glimmer/`):
  - GGUF loader for the full 731-tensor text map (`embed`, `output`, 52 × 14 tensors);
    Q/K rows are unpermuted from GGUF interleaved to HF split-half layout at load time.
  - 52 dense layers: centered RMSNorm sandwich (eps 1e-5 / 1e-8), ungated Q/K weightless
    RMSNorm with Q×3.87 (QK scale folded into the GGUF Q-norm constants), RoPE θ=500000
    on the 39 sliding layers, NoPE on the 13 full layers, sigmoid output gate, SwiGLU MLP,
    weighted final norm, output multiplier 0.196116 and logit softcap 20.
  - BF16 KV cache: 13 full layers use linear paged KV through Seppia's page table; 39
    sliding layers use a fixed 2048-token ring KV cache (78 MiB total). Radix prefix
    reuse is disabled via `min_prefix_align_tokens = ceil(max_ctx / 16) * 16` because
    local layers do not retain arbitrary prefix history; the single-slot idle-prefix
    cache path remains valid.
  - Prefill split internally into ≤512-token chunks; single-slot decode via `step_batch`;
    sampling/logprobs/penalties through Seppia's `models::Sampler`.
- Memory footprint report now reflects the hybrid KV layout and raw GGUF weights, so
  `--ctx` default (262144) plans as feasible on a 32 GiB card:
  KV reserve 3406 MiB, static weights 14.59 GiB.
- Verified with:
  - `seppia serve MODEL --drafter none --vision off`: coherent chat answers; default
    ctx 262144; ~23.0 GiB GPU used including ~4.3 GiB resident baseline (under the
    ~28 GiB ceiling); ~63 tok/s decode, ~380 tok/s at short prompts / >2k tok/s on
    a 4k prompt in this build.
  - PPL parity against llama.cpp nightly `b13494` using identical token IDs:
    - first 512-token chunk: 7.3226 vs 7.2071 (per-chunk cumulative 7.2071)
    - all 4 chunks (1020 scored tokens): 7.8482 vs 7.8359 (+0.16%)
    - 2600-token single chunk crossing the 2048 window wrap: 5.3577 vs 5.3461
  - 4141-token needle prompt recovered `ORCHID-42` in reasoning; no cache reuse.

## Not implemented yet

- Vision tower / mmproj (Perception Encoder + projector) — runtime reports
  `has_vision() == false` and rejects image prompts.
- DFlash2 drafter (shares no target weights yet; `shared_drafter_weights()` returns {}).
- Multi-slot batching / packed prefill / speculative decode / CUDA graphs.
- KV formats other than BF16 (FP8/INT8/seal formats would be needed for very long
  context or lower VRAM).
- Radix prefix cache reuse (disabled for ring-cache safety).
- Quantized embeds/head policy variants or LoRA/edit plans; loaded weights are raw
  GGUF blocks on device.

## Run

```bash
cd /mnt/avd/seppia/seppia-src
cmake --preset sm120
cmake --build build/sm120 --target seppia -j 16
build/sm120/seppia serve \
  /mnt/avd/seppia/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --drafter none --vision off --port 8005
```

The installed `/mnt/avd/seppia/bin/seppia`, services, and router were not modified.
