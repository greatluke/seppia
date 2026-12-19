"""Phase-2 CPU reference math for the Muse-Glimmer 1.5 DFlash2 drafter.

Distilled from the released assistant safetensors/config and the executable
reference implementation in llama.cpp (master @ f35cbcac1201cf73000ad5ad808ee16d8b1e87ed):

* conversion/muse_glimmer.py (MuseGlimmerAssistantModel, target_layers +1)
* src/models/dflash.cpp (arch hparams, context injection, build_layers, build_logits)
* src/models/dflash2.cpp (build_dflash2_conv, build_dflash2_selector)
* common/speculative.cpp (DFlash2 lattice walk / probabilistic sampling)
* src/models/muse-glimmer.cpp (target graph, tap input slots, embd_norm)
* HF main modeling_muse_glimmer_assistant.py (DFlash1-style base; no conv/selector)
  and generation/candidate_generator.py::DFlashTokenCandidateGenerator.

All functions use tiny synthetic numpy arrays in float32.  Tensor orientations
are documented explicitly; when converting GGUF tensors, remember GGUF `ne`
order is [in, out] for linear weights (same memory as PyTorch [out, in]).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Released config/GGUF metadata
DFLASH_LAYERS = 5
DFLASH_HIDDEN = 6656
DFLASH_INTERMEDIATE = 19968
DFLASH_Q_HEADS = 32
DFLASH_KV_HEADS = 8
DFLASH_HEAD_DIM = 128
DFLASH_VOCAB = 202048
DFLASH_RMS_EPS = 1e-5
DFLASH_ROPE_THETA = 500000.0
DFLASH_SLIDING_WINDOW = 2048
DFLASH_BLOCK_SIZE = 16
DFLASH_CONV_KERNEL = 2
DFLASH_CONV_GROUP = 16
DFLASH_SELECTOR_RANK = 256
DFLASH_SELECTOR_TOP_K = 16
DFLASH_MASK_TOKEN_ID = 201818
# HF output layer ids (0-based); GGUF target_layers = [x + 1 for x in this] = [2,14,26,38,50]
DFLASH_TARGET_LAYER_IDS = (1, 13, 25, 37, 49)
DFLASH_TARGET_LAYERS_GGUF = (2, 14, 26, 38, 50)

# GGUF tensor aliases: HF assistant safetensors name -> GGUF name
GGUF_ALIASES = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
    "layers.{i}.input_layernorm.weight": "blk.{i}.attn_norm.weight",
    "layers.{i}.post_attention_layernorm.weight": "blk.{i}.ffn_norm.weight",
    "layers.{i}.self_attn.q_norm.weight": "blk.{i}.attn_q_norm.weight",
    "layers.{i}.self_attn.k_norm.weight": "blk.{i}.attn_k_norm.weight",
    "layers.{i}.self_attn.q_proj.weight": "blk.{i}.attn_q.weight",
    "layers.{i}.self_attn.k_proj.weight": "blk.{i}.attn_k.weight",
    "layers.{i}.self_attn.v_proj.weight": "blk.{i}.attn_v.weight",
    "layers.{i}.self_attn.o_proj.weight": "blk.{i}.attn_output.weight",
    "layers.{i}.mlp.gate_proj.weight": "blk.{i}.ffn_gate.weight",
    "layers.{i}.mlp.up_proj.weight": "blk.{i}.ffn_up.weight",
    "layers.{i}.mlp.down_proj.weight": "blk.{i}.ffn_down.weight",
    "layers.{i}.attention_conv.base_kernel": "blk.{i}.attn_conv_base",
    "layers.{i}.attention_conv.kernel_projection.weight": "blk.{i}.attn_conv_proj.weight",
    "layers.{i}.mlp_conv.base_kernel": "blk.{i}.ffn_conv_base",
    "layers.{i}.mlp_conv.kernel_projection.weight": "blk.{i}.ffn_conv_proj.weight",
}


def rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float = DFLASH_RMS_EPS) -> np.ndarray:
    """Weighted standard RMSNorm (DFlash2 norms; not the target's centered norm)."""
    x32 = np.asarray(x, dtype=np.float32)
    out = x32 * np.power(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps),
                         np.float32(-0.5))
    if weight is not None:
        out = out * np.asarray(weight, dtype=np.float32)
    return out.astype(np.float32)


def dense(x: np.ndarray, weight_out_in: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """PyTorch Linear: weight is [out, in]."""
    y = np.asarray(x, dtype=np.float32) @ np.asarray(weight_out_in, dtype=np.float32).T
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


def share_target_taps(taps: list[np.ndarray]) -> np.ndarray:
    """Concatenate target hidden states along last dim in target_layer_ids order.

    HF: context_hidden_states = cat([hidden_states[i+1] for i in target_layer_ids], dim=-1)
    where hidden_states[i+1] is the output of 0-based layer i (shape [T, 6656]).
    Order matters: [1, 13, 25, 37, 49] -> 5*6656 = 33280 columns.
    """
    return np.concatenate([np.asarray(t, dtype=np.float32) for t in taps], axis=-1)


def context_features(taps: list[np.ndarray], fc_weight: np.ndarray, enc_output_norm_w: np.ndarray,
                     eps: float = DFLASH_RMS_EPS) -> np.ndarray:
    """Context encoder: fc (no bias) then weighted RMSNorm (HF hidden_norm / GGUF enc.output_norm).

    fc_weight orientation: HF [hidden=6656, in=33280]; GGUF fc.weight is [33280,6656]
    in ggml ne order, whose contiguous memory is rows=[6656] x cols=[33280].
    """
    cat = share_target_taps(taps)
    proj = dense(cat, fc_weight)
    return rms_norm(proj, enc_output_norm_w, eps=eps)


def df2_conv(x: np.ndarray, delta: np.ndarray, base: np.ndarray,
             kernel_size: int = DFLASH_CONV_KERNEL, group_size: int = DFLASH_CONV_GROUP,
             side: int = 0, block_size: int = DFLASH_BLOCK_SIZE) -> np.ndarray:
    """Exact llama.cpp build_dflash2_conv for one side.

    x:        [T, hidden] activations, blocks contiguous of block_size tokens
    delta:    [T, 2*kernel*groups] raw projection output (kernel_projection(x) is
              computed by caller before conv); per token layout matches ggml
              reshape (groups, kernel, 2): index g + groups*(tap + kernel*side)
    base:     [hidden, kernel, 2] float32 in GGUF memory order
              (base flat index h + hidden*(tap + kernel*side); HF
              base_kernel [2,2,hidden] has axes (side,tap,hidden), i.e.
              np.transpose(hf, (2,1,0)) gives this layout)
    side:     0 = pre-submodule conv, 1 = post-submodule conv
    Returns [T, hidden]:
      out[t,h] = sum_{tap=0..min(kernel,block_size)-1}, pos>=tap
                 (base[h,tap,side] + delta[t, g, tap, side]) * x[t-tap,h]
      g = h // group_size; x[t-tap] is zero when pos = t % block_size < tap.
    """
    x32 = np.asarray(x, dtype=np.float32)
    T, hidden = x32.shape
    if hidden % group_size != 0:
        raise ValueError("hidden must be divisible by group_size")
    groups = hidden // group_size
    if delta.shape != (T, 2 * kernel_size * groups):
        raise ValueError(f"delta shape {delta.shape} != {(T, 2 * kernel_size * groups)}")
    base32 = np.asarray(base, dtype=np.float32)
    if base32.shape != (hidden, kernel_size, 2):
        raise ValueError(f"base shape {base32.shape} != {(hidden, kernel_size, 2)}")
    dyn = np.asarray(delta, dtype=np.float32).reshape(T, groups, kernel_size, 2)
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    out = np.zeros_like(x32)
    n_taps = min(kernel_size, block_size)
    for t in range(T):
        pos = t % block_size
        acc = np.zeros(hidden, dtype=np.float32)
        for tap in range(n_taps):
            if pos < tap:
                continue
            coeff_group = dyn[t, :, tap, side]
            coeff = np.repeat(coeff_group, group_size)
            weight = base32[:, tap, side] + coeff
            acc += weight * x32[t - tap]
        out[t] = acc
    return out


def df2_conv_with_projection(x: np.ndarray, conv_proj_weight: np.ndarray, base: np.ndarray,
                             kernel_size: int = DFLASH_CONV_KERNEL, group_size: int = DFLASH_CONV_GROUP,
                             side: int = 0, block_size: int = DFLASH_BLOCK_SIZE) -> np.ndarray:
    """Convenience: delta = conv_proj_weight [2*k*G, hidden] @ x^T, then df2_conv."""
    delta = dense(x, conv_proj_weight)
    return df2_conv(x, delta, base, kernel_size, group_size, side, block_size)


def neox_rope(x: np.ndarray, positions: np.ndarray, theta: float = DFLASH_ROPE_THETA,
              head_dim: int | None = None) -> np.ndarray:
    """HF/llama.cpp DFlash RoPE: rotate-half (NEOX) layout, duplicated freqs.

    x: [T, heads, head_dim]; positions: [T] absolute token positions.
    inv_freq = theta ** (-arange(0, head_dim, 2) / head_dim); emb=[freqs,freqs];
    out = x*cos + rotate_half(x)*sin with rotate_half([x1,x2])=[-x2,x1].
    """
    x32 = np.asarray(x, dtype=np.float32)
    if head_dim is None:
        head_dim = x32.shape[-1]
    inv_freq = 1.0 / np.power(np.float32(theta),
                              np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim))
    freqs = np.asarray(positions, dtype=np.float32)[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb).astype(np.float32)[:, None, :], np.sin(emb).astype(np.float32)[:, None, :]
    half = head_dim // 2
    rot = np.concatenate([-x32[..., half:], x32[..., :half]], axis=-1)
    return (x32 * cos + rot * sin).astype(np.float32)


def df2_attention_mask(q_positions: np.ndarray, kv_positions: np.ndarray,
                       sliding_window: int | None = DFLASH_SLIDING_WINDOW,
                       valid_kv: np.ndarray | None = None) -> np.ndarray:
    """HF DFlash2 attention mask: bidirectional, sliding window |q-kv| <= W.

    HF all 5 layers are `sliding_attention`; create_bidirectional_sliding_window_mask
    uses sliding_window_bidirectional_overlay: abs(q_idx-kv_idx) <= sliding_window
    (inclusive, i.e. 2049 positions at W=2048), with no causal mask.  For short
    synthetic contexts (<=2048 span) every valid query attends to every valid key.
    llama.cpp sets attention.causal=false and per-layer SWA 2048.
    """
    q = np.asarray(q_positions, dtype=np.int64)
    k = np.asarray(kv_positions, dtype=np.int64)
    mask = np.ones((len(q), len(k)), dtype=bool)
    if valid_kv is not None:
        mask &= np.asarray(valid_kv, dtype=bool)[None, :]
    if sliding_window is not None:
        mask &= np.abs(q[:, None] - k[None, :]) <= int(sliding_window)
    return mask


def gqa_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray,
                  scale: float | None = None) -> np.ndarray:
    """Non-causal GQA attention in float32.

    q: [Tq, Hq, D]; k,v: [Tk, Hkv, D]; mask: bool [Tq, Tk] True = attend.
    Returns [Tq, Hq*D] flattened heads.
    """
    q32, k32, v32 = (np.asarray(a, dtype=np.float32) for a in (q, k, v))
    tq, hq, d = q32.shape
    tk, hkv, _ = k32.shape
    if hq % hkv:
        raise ValueError("Hq must be divisible by Hkv")
    rep = hq // hkv
    k_rep = np.repeat(k32, rep, axis=1)
    v_rep = np.repeat(v32, rep, axis=1)
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    scores = np.einsum("qhd,khd->hqk", q32, k_rep) * np.float32(scale)
    mask_b = np.asarray(mask, dtype=bool)
    if not np.all(mask_b.any(axis=-1)):
        raise ValueError("row with no allowed key")
    scores = np.where(mask_b[None, :, :], scores, np.float32(-np.inf))
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores.astype(np.float32))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    out = np.einsum("hqk,khd->qhd", probs, v_rep)
    return out.reshape(tq, hq * d).astype(np.float32)


def df2_layer_synthetic(x: np.ndarray, positions: np.ndarray, weights: dict,
                        block_size: int = DFLASH_BLOCK_SIZE,
                        sliding_window: int | None = DFLASH_SLIDING_WINDOW) -> np.ndarray:
    """One DFlash2 decoder layer on tiny synthetic shapes (all block-internal or
    pre-supplied context KV).  weights keys:
      attn_norm, ffn_norm, conv_proj_attn [2*k*G,H], conv_base_attn [H,k,2],
      conv_proj_ffn, conv_base_ffn, q [Hq*D,H], k [Hkv*D,H], v [Hkv*D,H],
      o [H,Hq*D], q_norm [D], k_norm [D], gate/up [F,H], down [H,F],
      optional k_ctx/v_ctx [Tctx,Hkv*D] and ctx_positions [Tctx].
    Q/K/V use the post-conv attn_norm activation; context K/V projected from the
    supplied context hidden states through the same k/v weights (+ k_norm + RoPE).
    """
    H = x.shape[-1]
    w = {k: np.asarray(v, dtype=np.float32) if isinstance(v, np.ndarray) else v for k, v in weights.items()}
    kernel = int(w.get("conv_kernel", DFLASH_CONV_KERNEL))
    group = int(w.get("conv_group", DFLASH_CONV_GROUP))
    # attention block
    h = rms_norm(x, w["attn_norm"])
    delta_a = dense(h, w["conv_proj_attn"])
    h = df2_conv(h, delta_a, w["conv_base_attn"], kernel, group, 0, block_size)
    q_dim, kv_dim = w["q"].shape[0], w["k"].shape[0]
    hq = q_dim // w["q_norm"].shape[0]
    hkv = kv_dim // w["k_norm"].shape[0]
    d = w["q_norm"].shape[0]
    q = dense(h, w["q"]).reshape(len(x), hq, d)
    k = dense(h, w["k"]).reshape(len(x), hkv, d)
    v = dense(h, w["v"]).reshape(len(x), hkv, d)
    q = rms_norm(q, w["q_norm"])  # broadcasts [D] across last axis
    k = rms_norm(k, w["k_norm"])
    q = neox_rope(q, positions)
    k = neox_rope(k, positions)
    if w.get("k_ctx") is not None:
        k_ctx = np.asarray(w["k_ctx"], dtype=np.float32).reshape(-1, hkv, d)
        v_ctx = np.asarray(w["v_ctx"], dtype=np.float32).reshape(-1, hkv, d)
        k_all = np.concatenate([k_ctx, k], axis=0)
        v_all = np.concatenate([v_ctx, v], axis=0)
        pos_ctx = np.asarray(w["ctx_positions"], dtype=np.int64)
        kv_pos = np.concatenate([pos_ctx, positions])
    else:
        k_all, v_all, kv_pos = k, v, positions
    mask = df2_attention_mask(positions, kv_pos, sliding_window)
    attn = gqa_attention(q, k_all, v_all, mask).reshape(len(x), q_dim)
    attn = dense(attn, w["o"])
    attn = df2_conv(attn, delta_a, w["conv_base_attn"], kernel, group, 1, block_size)
    x = x + attn
    # MLP block
    h = rms_norm(x, w["ffn_norm"])
    delta_m = dense(h, w["conv_proj_ffn"])
    h = df2_conv(h, delta_m, w["conv_base_ffn"], kernel, group, 0, block_size)
    mlp = dense(silu(dense(h, w["gate"])) * dense(h, w["up"]), w["down"])
    mlp = df2_conv(mlp, delta_m, w["conv_base_ffn"], kernel, group, 1, block_size)
    return (x + mlp).astype(np.float32)


# ---------------------------------------------------------------------------
# DFlash2 selector / lattice
# ---------------------------------------------------------------------------
def _topk(logits_row: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k (descending logit, tie by lower token id)."""
    row = np.asarray(logits_row, dtype=np.float32)
    if k > row.shape[-1]:
        raise ValueError("k exceeds vocabulary")
    # lexsort last key is primary: primary -logit, secondary token id
    order = np.lexsort((np.arange(row.shape[-1]), -row))[:k]
    return order.astype(np.int64), row[order].astype(np.float32)


def selector_lattice(logits: np.ndarray, hidden_normed: np.ndarray,
                     selector_hidden_w: np.ndarray, predecessor_cb: np.ndarray,
                     successor_cb: np.ndarray, anchor_token_id: int,
                     *, top_k: int = DFLASH_SELECTOR_TOP_K,
                     softcap: float = 0.0, output_multiplier: float = 1.0,
                     post_softcap: bool = False) -> dict:
    """Exact llama.cpp build_dflash2_selector math on synthetic shapes.

    logits:            [T, V] raw target lm_head logits of the drafter block
                       (T = block_size; only positions 1..T-1 produce lattice rows)
    hidden_normed:     [T, H] drafter hidden states AFTER final output_norm
                       (res->t_embd; selector_hidden.weight multiplies this)
    selector_hidden_w: [rank, H] (HF hidden_projection.weight; GGUF [H, rank])
    predecessor_cb:    [V, rank] (HF candidate_selector.predecessor_codebook)
    successor_cb:      [V, rank] (HF ...successor_codebook)
    anchor_token_id:   predecessor token id for position 1 (input_ids[-1])

    Returns dict with candidates [T,top_k], unary [T,top_k], gate [T,rank],
    scores [T,top_k,top_k] (scores[i,p,c] = transition from previous candidate
    index p to current candidate index c; for i=1 repeated across p), packed
    [T,H] rows [cand_ids f32 | scores.reshape(p-major) | zero pad], with row 0
    all zeros.

    Scaling: in the released assistant config/GGUF there is no logit_scale or
    softcap metadata, so llama.cpp defaults f_logit_scale=0 (no scale),
    f_final_logit_softcapping=0 (no cap), dflash_softcap_post=false: raw logits.
    The optional args reproduce llama.cpp if a future drafter GGUF carries them:
      pre  cap (not post_softcap): z = cap * tanh((mult*logits) / cap)
      post cap (post_softcap):     score = cap * tanh(score / cap)
    """
    logits32 = np.asarray(logits, dtype=np.float32)
    hidden32 = np.asarray(hidden_normed, dtype=np.float32)
    T, V = logits32.shape
    H = hidden32.shape[1]
    rank = selector_hidden_w.shape[0]
    pre = logits32 * np.float32(output_multiplier)
    if softcap > 0.0 and not post_softcap:
        pre = np.float32(softcap) * np.tanh(pre / np.float32(softcap))
    gate = hidden32 @ np.asarray(selector_hidden_w, dtype=np.float32).T  # [T, rank]
    cands = np.zeros((T, top_k), dtype=np.int64)
    unary = np.zeros((T, top_k), dtype=np.float32)
    for t in range(T):
        cands[t], unary[t] = _topk(pre[t], top_k)
    scores = np.zeros((T, top_k, top_k), dtype=np.float32)
    packed = np.zeros((T, H), dtype=np.float32)
    row_used = top_k + top_k * top_k
    if row_used > H:
        raise ValueError("hidden size too small for selector lattice row")
    pred_cb = np.asarray(predecessor_cb, dtype=np.float32)
    succ_cb = np.asarray(successor_cb, dtype=np.float32)
    for i in range(1, T):
        succ_vec = succ_cb[cands[i]]  # [top_k, rank]
        sc = np.zeros((top_k, top_k), dtype=np.float32)
        if i == 1:
            pred_vec = pred_cb[int(anchor_token_id)][None, :]  # single anchor
            cond = pred_vec * gate[i][None, :]  # [1, rank]
            sc_vec = succ_vec @ cond.T  # [top_k, 1]
            sc[:] = sc_vec.T  # repeated across predecessor index p
        else:
            for p in range(top_k):
                pred_id = cands[i - 1, p]
                cond = pred_cb[pred_id] * gate[i]  # [rank]
                sc[p] = succ_vec @ cond
        sc = sc + unary[i][None, :]
        if softcap > 0.0 and post_softcap:
            sc = np.float32(softcap) * np.tanh(sc / np.float32(softcap))
        scores[i] = sc
        row = np.zeros(H, dtype=np.float32)
        row[:top_k] = cands[i].astype(np.float32)
        row[top_k:row_used] = sc.reshape(-1)
        packed[i] = row
    return {"candidates": cands, "unary": unary, "gate": gate,
            "scores": scores, "packed": packed}


def selector_walk(packed: np.ndarray, top_k: int = DFLASH_SELECTOR_TOP_K, *,
                  temp: float = 1.0, p_min: float = 0.0,
                  probabilistic: bool = False, rng: np.random.Generator | None = None):
    """Walk selector lattice like llama.cpp common/speculative.cpp::draft.

    Row i (i=1..T-1) layout: [cand_ids(top_k) | scores[p*top_k + c] | zeros].
    Greedy: predecessor starts 0; for each i, take argmax over scores at
    offset top_k + predecessor*top_k; emit row[i][argmax_index] and set
    predecessor=argmax_index.  (Row 1 repeats its scores across p.)
    Probabilistic: softmax over the same top_k scores / temp at the argmax row,
    break if probability mass of argmax < p_min, otherwise sample candidate
    index (llama.cpp sorts indices by token id first for RNG determinism).
    Returns list of dicts per emitted token plus token ids.
    """
    packed32 = np.asarray(packed, dtype=np.float32)
    T = packed32.shape[0]
    predecessor = 0
    result = []
    if rng is None:
        rng = np.random.default_rng(0)
    for i in range(1, T):
        row = packed32[i]
        start = top_k + predecessor * top_k
        sc = row[start:start + top_k]
        best = int(np.argmax(sc))
        probs = np.exp((sc - sc[best]) / np.float32(temp))
        denom = float(np.sum(probs))
        probs = probs / denom
        if p_min > 0.0 and (1.0 / denom) < p_min:
            break
        chosen = best
        if probabilistic:
            order = np.lexsort((row[:top_k],))  # by token id ascending
            u = float(rng.random())
            for idx in order:
                u -= probs[idx]
                if u < 0.0:
                    chosen = int(idx)
                    break
        predecessor = chosen
        result.append({
            "position": i,
            "token": int(row[chosen]),
            "score": float(sc[chosen]),
            "prob": float(probs[chosen]),
            "candidate_scores": sc.copy(),
            "candidates": row[:top_k].astype(np.int64).copy(),
        })
    return result


@dataclass
class DFlashTinyConfig:
    hidden: int = 8
    heads: int = 2
    kv_heads: int = 1
    head_dim: int = 4
    block_size: int = 4
    conv_kernel: int = 2
    conv_group: int = 2
    selector_rank: int = 3
    selector_top_k: int = 2
    vocab: int = 16
    eps: float = 1e-5
    theta: float = 500000.0
    sliding_window: int = 10
    extra: dict = field(default_factory=dict)
