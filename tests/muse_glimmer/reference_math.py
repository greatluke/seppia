"""CPU reference math for Muse-Glimmer 1.5-30B.

All formulas mirror the Hugging Face reference implementation
(transformers/models/muse_glimmer/modeling_muse_glimmer.py, revision main
2026-12-18) in float32 numpy.  Shapes are deliberately small; this module is
for golden tests and kernel parity, not for loading the 30B checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TEXT_LAYERS = 52
SLIDING_WINDOW = 2048
RMS_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8
ROPE_THETA = 500000.0
QK_SCALE_FACTOR = 3.87
OUTPUT_MULTIPLIER = 0.19611613513818404  # 1 / sqrt(26)
FINAL_LOGIT_SOFTCAP = 20.0
HEAD_DIM = 128
HIDDEN = 6656
INTERMEDIATE = 19968
VOCAB = 202048
REASONING_EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}

VISION_LAYERS = 50
VISION_HIDDEN = 1536
VISION_INTERMEDIATE = 8960
VISION_HEADS = 16
VISION_HEAD_DIM = VISION_HIDDEN // VISION_HEADS  # 96
VISION_PATCH_PX = 14
VISION_PATCH_TEMPORAL = 2
VISION_MERGE_SIZE = 2
VISION_POS_GRID = 32
VISION_LAYER_NORM_EPS = 1e-5
VISION_ROPE_THETA = 10000.0


def text_layer_is_sliding(layer_idx: int) -> bool:
    """Config pattern [sliding, sliding, sliding, full] x 13 (full at 3,7,...,51)."""
    if not 0 <= layer_idx < TEXT_LAYERS:
        raise ValueError(f"text layer out of range: {layer_idx}")
    return layer_idx % 4 != 3


def vision_layer_is_full(layer_idx: int) -> bool:
    """Config list: full at 3,7,...,47 and the final layer 49 (37 window / 13 full)."""
    if not 0 <= layer_idx < VISION_LAYERS:
        raise ValueError(f"vision layer out of range: {layer_idx}")
    return (layer_idx + 1) % 4 == 0 or layer_idx == VISION_LAYERS - 1


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def rms_norm(x, weight=None, eps: float = RMS_NORM_EPS) -> np.ndarray:
    """Standard RMSNorm (MuseGlimmerRMSNorm). weight is optional real weight."""
    x32 = _f32(x)
    mean_sq = np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps)
    inv = np.power(mean_sq, np.float32(-0.5))
    out = x32 * inv
    if weight is not None:
        out = out * _f32(weight)
    return out.astype(np.float32)


def centered_rms_norm(x, weight: np.ndarray, eps: float = RMS_NORM_EPS) -> np.ndarray:
    """MuseGlimmerTextCenteredRMSNorm: scale by (1 + weight) (HF stores zero-centered weight)."""
    return rms_norm(x, weight=_f32(weight) + np.float32(1.0), eps=eps)


def layer_norm(x, weight: np.ndarray, bias: np.ndarray, eps: float = VISION_LAYER_NORM_EPS) -> np.ndarray:
    """Vision / nn.LayerNorm (biased, population variance)."""
    x32 = _f32(x)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    out = (x32 - mean) / np.sqrt(var + np.float32(eps))
    return (out * _f32(weight) + _f32(bias)).astype(np.float32)


def qk_norm(q, k, qk_scale: float = QK_SCALE_FACTOR, eps: float = RMS_NORM_EPS,
            q_norm_weight=None, k_norm_weight=None):
    """Weightless per-head RMSNorm; Q is multiplied by qk_scale_factor.

    q: [..., heads_q, head_dim], k: [..., heads_kv, head_dim].
    Passing GGUF's synthesized q_norm_weight (all 3.87) / k_norm_weight (all 1.0)
    produces the same result as the weightless reference.
    """
    qn = rms_norm(q, weight=q_norm_weight, eps=eps)
    kn = rms_norm(k, weight=k_norm_weight, eps=eps)
    if q_norm_weight is None:
        qn = qn * np.float32(qk_scale)
    return qn, kn


def _unpermute_indices(n_heads: int, head_dim: int) -> np.ndarray:
    return np.arange(n_heads * head_dim).reshape(n_heads, 2, head_dim // 2).transpose(0, 2, 1).reshape(-1)


def unpermute_for_rope(tensor, n_heads: int) -> np.ndarray:
    """Invert transformers' permute_for_rope on Q/K weights/vectors (copy of conversion/muse_glimmer.py)."""
    t = _f32(tensor)
    if t.ndim == 2:
        dim1, dim2 = t.shape
        return t.reshape(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(0, 2, 1, 3).reshape(dim1, dim2)
    if t.ndim == 1:
        return t.reshape(n_heads, 2, t.shape[0] // n_heads // 2).transpose(0, 2, 1).reshape(t.shape[0])
    raise ValueError(f"unexpected shape {t.shape}")


def _rope_cos_sin(positions, head_dim: int, theta: float):
    pos = _f32(positions).reshape(-1)
    inv_freq = 1.0 / np.power(np.float32(theta), np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim))
    freqs = pos[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope_hf(x, positions, theta: float = ROPE_THETA) -> np.ndarray:
    """HF rotate-half RoPE. x: [T, heads, D] (or [B,T,heads,D] with positions broadcast)."""
    x32 = _f32(x)
    cos, sin = _rope_cos_sin(positions, x32.shape[-1], theta)
    if x32.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    return (x32 * cos + _rotate_half(x32) * sin).astype(np.float32)


def apply_rope_interleaved(x, positions, theta: float = ROPE_THETA) -> np.ndarray:
    """GGML NORM-layout RoPE on adjacent pairs produced by unpermute_for_rope."""
    x32 = _f32(x)
    dim = x32.shape[-1]
    pos = _f32(positions).reshape(-1)
    inv_freq = 1.0 / np.power(np.float32(theta),
                              np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    freqs = pos[:, None] * inv_freq[None, :]
    c = np.cos(freqs).astype(np.float32)
    s = np.sin(freqs).astype(np.float32)
    if x32.ndim == 3:
        c = c[:, None, :]
        s = s[:, None, :]
    a = x32[..., 0::2]
    b = x32[..., 1::2]
    out = np.empty_like(x32)
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = b * c + a * s
    return out


def silu(x) -> np.ndarray:
    x32 = _f32(x)
    return (x32 / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


def gelu_exact(x) -> np.ndarray:
    """ACT2FN['gelu'] = exact erf GELU (not tanh approximation)."""
    x32 = _f32(x)
    return (np.float32(0.5) * x32 * (np.float32(1.0) + np.vectorize(math.erf, otypes=[np.float32])(x32 / np.sqrt(np.float32(2.0))))).astype(np.float32)


def dense(x, weight_rowmajor, bias=None) -> np.ndarray:
    """torch.nn.Linear convention: weight [out, in]."""
    y = _f32(x) @ _f32(weight_rowmajor).T
    if bias is not None:
        y = y + _f32(bias)
    return y.astype(np.float32)


def swiglu(x, gate_w, up_w, down_w) -> np.ndarray:
    """MuseGlimmerTextMLP: down(silu(gate(x)) * up(x))."""
    return dense(silu(dense(x, gate_w)) * dense(x, up_w), down_w)


def causal_mask(seq_len: int, window: int | None = None) -> np.ndarray:
    """True = attend. Causal; with window W, kv_idx > q_idx - W (W tokens incl. self)."""
    q = np.arange(seq_len)[:, None]
    k = np.arange(seq_len)[None, :]
    mask = k <= q
    if window is not None:
        mask &= k > q - window
    return mask


def gqa_attention(q, k, v, mask: np.ndarray) -> np.ndarray:
    """q: [T,Hq,D], k/v: [T,Hkv,D], bool mask [T,T]. Returns [T,Hq,D]."""
    q32, k32, v32 = _f32(q), _f32(k), _f32(v)
    n_q, n_kv = q32.shape[1], k32.shape[1]
    if n_q % n_kv != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    rep = n_q // n_kv
    k_rep = np.repeat(k32, rep, axis=1)
    v_rep = np.repeat(v32, rep, axis=1)
    scores = np.einsum("thd,shd->hts", q32, k_rep) / np.sqrt(np.float32(q32.shape[-1]))
    scores = np.where(mask[None, :, :], scores, np.float32(-np.inf))
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    out = np.einsum("hts,shd->thd", probs, v_rep)
    return out.astype(np.float32)


def attention_output(x_norm, weights, layer_idx: int, positions, *,
                     centered_norms: bool = True,
                     sliding_window: int = SLIDING_WINDOW,
                     rope_theta: float = ROPE_THETA,
                     qk_scale: float = QK_SCALE_FACTOR,
                     rms_eps: float = RMS_NORM_EPS,
                     use_hf_rope: bool = True) -> np.ndarray:
    """Self-attention block of one text layer (before post-attention norm/residual)."""
    x = _f32(x_norm)
    t = x.shape[0]
    head_dim = weights["head_dim"]
    n_q = weights["q_proj"].shape[0] // head_dim
    n_kv = weights["k_proj"].shape[0] // head_dim

    q = dense(x, weights["q_proj"]).reshape(t, n_q, head_dim)
    k = dense(x, weights["k_proj"]).reshape(t, n_kv, head_dim)
    v = dense(x, weights["v_proj"]).reshape(t, n_kv, head_dim)
    q, k = qk_norm(q, k, qk_scale=qk_scale, eps=rms_eps)
    if text_layer_is_sliding(layer_idx):
        rope = apply_rope_hf if use_hf_rope else apply_rope_interleaved
        q = rope(q, positions, rope_theta)
        k = rope(k, positions, rope_theta)
        mask = causal_mask(t, sliding_window)
    else:
        mask = causal_mask(t, None)
    attn = gqa_attention(q, k, v, mask).reshape(t, n_q * head_dim)
    if weights.get("gate_proj") is not None:
        gate = 1.0 / (1.0 + np.exp(-dense(x, weights["gate_proj"]).astype(np.float32)))
        attn = attn * gate
    return dense(attn, weights["o_proj"])


def decoder_layer(x, weights, layer_idx: int, positions, *,
                  centered_norms: bool = True,
                  sliding_window: int = SLIDING_WINDOW,
                  rope_theta: float = ROPE_THETA,
                  qk_scale: float = QK_SCALE_FACTOR,
                  rms_eps: float = RMS_NORM_EPS,
                  post_eps: float = POST_NORM_EPS,
                  use_hf_rope: bool = True) -> np.ndarray:
    """One MuseGlimmerTextDecoderLayer (residual -> pre-norm -> attn -> post-norm -> +residual -> ...)."""
    x32 = _f32(x)

    def norm(v, w, eps):
        return centered_rms_norm(v, w, eps) if centered_norms else rms_norm(v, w, eps)

    residual = x32
    h = norm(x32, weights["in_norm"], rms_eps)
    attn = attention_output(h, weights, layer_idx, positions,
                            centered_norms=centered_norms, sliding_window=sliding_window,
                            rope_theta=rope_theta, qk_scale=qk_scale, rms_eps=rms_eps,
                            use_hf_rope=use_hf_rope)
    attn = norm(attn, weights["post_attn_norm"], post_eps)
    x = residual + attn

    residual = x
    h = norm(x, weights["pre_ffn_norm"], rms_eps)
    mlp = swiglu(h, weights["mlp_gate"], weights["mlp_up"], weights["mlp_down"])
    mlp = norm(mlp, weights["post_ffn_norm"], post_eps)
    return (residual + mlp).astype(np.float32)


def normed_embedding(token_ids, embed_weight, eps: float = RMS_NORM_EPS) -> np.ndarray:
    """MuseGlimmerTextNormedEmbedding: weightless RMSNorm applied after embedding lookup."""
    rows = _f32(embed_weight)[np.asarray(token_ids, dtype=np.int64)]
    return rms_norm(rows, weight=None, eps=eps)


def final_logits(hidden, norm_weight, lm_head, *, output_multiplier: float = OUTPUT_MULTIPLIER,
                 softcap: float = FINAL_LOGIT_SOFTCAP, rms_eps: float = RMS_NORM_EPS) -> np.ndarray:
    """output_norm -> lm_head -> *output_multiplier -> tanh softcap (T*tanh(x/T))."""
    h = rms_norm(hidden, weight=norm_weight, eps=rms_eps)
    logits = dense(h, lm_head)
    if output_multiplier != 1.0:
        logits = logits * np.float32(output_multiplier)
    if softcap > 0.0:
        logits = np.tanh(logits / np.float32(softcap)) * np.float32(softcap)
    return logits.astype(np.float32)


def vision_projector(x, fc1, fc2, projection, *, eps: float = RMS_NORM_EPS) -> np.ndarray:
    """vision_adapter (fc1->GELU->fc2->GELU) -> vision_projection -> weightless RMSNorm."""
    h = gelu_exact(dense(x, fc1))
    h = gelu_exact(dense(h, fc2))
    h = dense(h, projection)
    return rms_norm(h, weight=None, eps=eps)


def vision_pixel_shuffle(x, merge_size: int = VISION_MERGE_SIZE) -> np.ndarray:
    """HF pixel_shuffle gather for one image: x [grid_h*grid_w, C] -> [grid_h/merge*grid_w/merge, C*merge^2]."""
    arr = _f32(x)
    gh = gw = int(round(math.sqrt(arr.shape[0])))
    if gh * gw != arr.shape[0] or gh % merge_size or gw % merge_size:
        raise ValueError("pixel shuffle requires a square grid divisible by merge_size")
    perm = np.arange(gh * gw).reshape(gh // merge_size, merge_size, gw // merge_size, merge_size)
    perm = perm.transpose(0, 2, 1, 3).reshape(-1)
    g = arr[perm]
    c = arr.shape[-1]
    return g.reshape(-1, merge_size * merge_size, c).transpose(0, 2, 1).reshape(-1, c * merge_size * merge_size)


@dataclass
class TinyLayerWeights(dict):
    pass


def make_tiny_layer(hidden: int = 16, inter: int = 24, q_heads: int = 4, kv_heads: int = 1,
                    head_dim: int = 4, seed: int = 0) -> dict:
    """Random HF-convention weights for tests; gate rows = q_heads * head_dim."""
    rng = np.random.default_rng(seed)

    def mat(out_dim, in_dim):
        return (rng.standard_normal((out_dim, in_dim)) * 0.05).astype(np.float32)

    def vec(dim):
        return (rng.standard_normal(dim) * 0.05).astype(np.float32)

    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim
    return {
        "head_dim": head_dim,
        "in_norm": vec(hidden),
        "post_attn_norm": vec(hidden),
        "pre_ffn_norm": vec(hidden),
        "post_ffn_norm": vec(hidden),
        "q_proj": mat(q_dim, hidden),
        "k_proj": mat(kv_dim, hidden),
        "v_proj": mat(kv_dim, hidden),
        "o_proj": mat(hidden, q_dim),
        "gate_proj": mat(q_dim, hidden),
        "mlp_gate": mat(inter, hidden),
        "mlp_up": mat(inter, hidden),
        "mlp_down": mat(hidden, inter),
    }
