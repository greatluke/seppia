#!/usr/bin/env python3
"""CPU reference for the Muse-Glimmer 1.5-30B vision encoder inputs/kernels.

Self-contained numpy reference matching:
- HF MuseGlimmerImageProcessor smart_resize / LANCZOS uint8 / normalize / patchify
- HF vision_utils interpolation (including the grid_thw[:, [0,2,1]] non-square quirk)
- HF window ordering / position ids / axial 2D RoPE (GGUF interleaved Q/K layout)
- HF non-causal per-segment attention, pixel shuffle, projector

No torch/transformers dependency (numpy only) so fixtures regenerate anywhere.
"""
from __future__ import annotations

import itertools
import math
import numpy as np

PATCH_SIZE = 14
MERGE_SIZE = 2
TEMPORAL_PATCH = 2
POS_GRID = 32
HEAD_DIM = 96
HEADS = 16
HIDDEN = 1536
ROPE_THETA = 10000.0
NORM_EPS = 1e-5


def smart_resize_hf(height: int, width: int, patch_size: int = PATCH_SIZE * MERGE_SIZE,
                    max_tokens: int = 4096) -> tuple[int, int]:
    """HF image_processing_muse_glimmer.smart_resize (returns pixels, multiples of 28)."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = list(set(itertools.product(
        [math.floor(ideal_h), math.ceil(ideal_h)],
        [math.floor(ideal_w), math.ceil(ideal_w)])))
    candidates = [(ph, pw) for ph, pw in candidates
                  if ph >= 1 and pw >= 1 and ph * pw <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def _lanczos_kernel(x: float) -> float:
    ax = abs(x)
    if not ax < 3.0:
        return 0.0
    def sinc(v: float) -> float:
        if v == 0.0:
            return 1.0
        pv = v * math.pi
        return math.sin(pv) / pv
    return sinc(ax) * sinc(ax / 3.0)


def _aa_1d_weights(in_size: int, out_size: int) -> list[tuple[int, list[float]]]:
    if in_size == out_size:
        return [(i, [1.0]) for i in range(out_size)]
    scale = float(in_size) / float(out_size)
    support = 3.0 * scale if scale >= 1.0 else 3.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    max_interp = int(math.ceil(support)) * 2 + 1
    result = []
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        xsize = max(0, min(xmax - xmin, max_interp))
        ws = [_lanczos_kernel((j + xmin - center + 0.5) * invscale) for j in range(xsize)]
        total = sum(ws)
        if total != 0.0:
            ws = [w / total for w in ws]
        result.append((xmin, ws))
    return result


def _rediscretize_u8_weights(weights, wt_max):
    precision = 0
    for wp in range(22):
        next_value = int(0.5 + wt_max * (1 << (wp + 1)))
        precision = wp
        if next_value >= (1 << 15):
            break
    scale = 1 << precision
    out = []
    for xmin, ws in weights:
        i16 = []
        for w in ws:
            v = w * scale
            i16.append(-int(-v + 0.5) if v < 0 else int(v + 0.5))
        out.append((xmin, i16))
    return out, precision


def _resize_axis_u8(img, axis, out_size, plans_i16, precision):
    a = np.moveaxis(img, axis, 0).astype(np.int64)
    out = np.zeros((out_size,) + a.shape[1:], dtype=np.int64)
    bias = 1 << (precision - 1) if precision > 0 else 0
    for i, (xmin, ws) in enumerate(plans_i16):
        acc = np.full(a.shape[1:], bias, dtype=np.int64)
        for j, w in enumerate(ws):
            acc += a[xmin + j] * w
        out[i] = np.clip(acc >> precision, 0, 255)
    return np.moveaxis(out, 0, axis).astype(np.uint8)


def resize_antialias_u8(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """HF torchvision>=0.27 CPU uint8 LANCZOS antialias=True path."""
    arr = np.asarray(rgb)
    if arr.shape[0] == out_h and arr.shape[1] == out_w:
        return arr.copy()
    w_plans = _aa_1d_weights(arr.shape[1], out_w)
    h_plans = _aa_1d_weights(arr.shape[0], out_h)
    # Matches PyTorch per-pass precision (identical to global max in practice; use
    # per-pass wt_max from UpSampleKernel.cpp).
    def per_axis_rediscretize(plans):
        wt_max = max(max((abs(w) for w in ws), default=0.0) for _, ws in plans)
        return _rediscretize_u8_weights(plans, wt_max)
    w_i16, wp = per_axis_rediscretize(w_plans)
    h_i16, hp = per_axis_rediscretize(h_plans)
    tmp = _resize_axis_u8(arr, 1, out_w, w_i16, wp)
    return _resize_axis_u8(tmp, 0, out_h, h_i16, hp)


def normalize_hf(rgb_u8: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_u8)
    return ((arr.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)).astype(np.float32)


def patchify_still(norm_hwc: np.ndarray) -> tuple[np.ndarray, int, int]:
    arr = np.asarray(norm_hwc)
    h, w, c = arr.shape
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE
    patches = []
    for y in range(gh):
        for x in range(gw):
            block = arr[y * PATCH_SIZE:(y + 1) * PATCH_SIZE,
                        x * PATCH_SIZE:(x + 1) * PATCH_SIZE, :]
            p = block.transpose(2, 0, 1).reshape(-1)  # (C, ph, pw)
            patches.append(np.concatenate([p, p]))  # (temporal=2, C, ph, pw)
    return np.stack(patches).astype(np.float32), gh, gw


def preprocess_reference(rgb_hwc: np.ndarray, max_tokens: int = 4096):
    h, w, _ = rgb_hwc.shape
    th, tw = smart_resize_hf(h, w, PATCH_SIZE * MERGE_SIZE, max_tokens)
    res = resize_antialias_u8(rgb_hwc, th, tw)
    norm = normalize_hf(res)
    patches, gh, gw = patchify_still(norm)
    return patches, th, tw, gh, gw


# ---------------------------------------------------------------------------
# Position embedding interpolation (exact HF helper call on [t, w, h])
# ---------------------------------------------------------------------------
def _interp_axis_taps_weights(index, size, side=POS_GRID):
    idx = np.asarray(index, dtype=np.float32)
    size = np.asarray(size, dtype=np.float32)
    src = (idx + np.float32(0.5)) * np.float32(side) / size - np.float32(0.5)
    fl = np.floor(src).astype(np.int64)
    offsets = np.array([0, 1], dtype=np.int64)
    raw_taps = fl[:, None] + offsets[None, :]
    taps = np.clip(raw_taps, 0, side - 1)
    distance = np.abs(src[:, None] - fl[:, None] - offsets[None, :])
    weights = np.clip(np.float32(1.0) - distance, np.float32(0.0), None).astype(np.float32)
    weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


def position_embedding_lookup_hf(table: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    """Patch embedder position interpolation for one still image.

    Literal HF call with grid_thw[:, [0,2,1]]: heights=grid_w, widths=grid_h;
    for flat patch u in raster y*grid_w+x the helper decodes row=u//grid_h,
    col=u%grid_h and interpolates row over grid_w and col over grid_h. Table
    index = tap_row*32 + tap_col. This reproduces the HF rectangular-grid quirk.
    """
    n = grid_h * grid_w
    u = np.arange(n)
    row = u // grid_h
    col = u % grid_h
    ht, hw = _interp_axis_taps_weights(row, np.full(n, grid_w, dtype=np.float32))
    wt, ww = _interp_axis_taps_weights(col, np.full(n, grid_h, dtype=np.float32))
    idx = (ht[:, :, None] * POS_GRID + wt[:, None, :]).reshape(n, 4)
    w = (hw[:, :, None] * ww[:, None, :]).reshape(n, 4).astype(np.float32)
    table = np.asarray(table, dtype=np.float32)
    out = np.zeros((n, table.shape[1]), dtype=np.float32)
    for k in range(4):
        out += table[idx[:, k]] * w[:, k, None]
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Window order / positions / RoPE / attention / projector
# ---------------------------------------------------------------------------
def window_index_cu_hf(grid_h: int, grid_w: int, window_patches: int = 32):
    win = window_patches
    pad_h = win - (grid_h % win)
    pad_w = win - (grid_w % win)
    nwh = (grid_h + pad_h) // win
    nww = (grid_w + pad_w) // win
    idx = np.arange(grid_h * grid_w, dtype=np.int64).reshape(1, grid_h, grid_w)
    pad = np.full((1, grid_h + pad_h, grid_w + pad_w), -100, dtype=np.int64)
    pad[:, :grid_h, :grid_w] = idx
    ip = pad.reshape(1, nwh, win, nww, win).transpose(0, 1, 3, 2, 4)
    ip = ip.reshape(1, nwh * nww, win, win)
    seqlens = (ip != -100).sum(axis=(2, 3)).reshape(-1)
    flat = ip.reshape(-1)
    perm = flat[flat != -100]
    cu = [0]
    for s in seqlens:
        if s > 0:
            cu.append(cu[-1] + int(s))
    return perm.astype(np.int64), np.array(cu, dtype=np.int32)


def position_ids_hf(grid_h: int, grid_w: int, window_perm: np.ndarray) -> np.ndarray:
    hh, ww = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    pos = np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1)
    flipped = pos[:, ::-1] + 1  # (w+1, h+1)
    return flipped[window_perm]


def inv_freq_rope() -> np.ndarray:
    spatial_dim = HEAD_DIM // 2
    return (1.0 / (ROPE_THETA ** (np.arange(0, spatial_dim, 2, dtype=np.float64) / spatial_dim))).astype(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16) << 16
    return r.view(np.float32)


def apply_rope_interleaved_gguf(q_raw_f32, bias, pos_w, pos_h, inv_freq):
    """GGUF interleaved Q/K layout: pairs (2i,2i+1) = HF rotate-half (i,i+48)."""
    n = q_raw_f32.shape[0]
    lin = bf16_round(np.asarray(q_raw_f32, dtype=np.float32) +
                     np.asarray(bias, dtype=np.float32).reshape(1, -1))
    lin = lin.reshape(n, HEADS, HEAD_DIM)
    pair = np.arange(HEAD_DIM // 2)
    fi = pair % (HEAD_DIM // 4)
    pos = np.where(pair < HEAD_DIM // 4, pos_w[:, None], pos_h[:, None]).astype(np.float32)
    theta = pos * inv_freq[fi][None, :]
    c = bf16_round(np.cos(theta).astype(np.float32))
    s = bf16_round(np.sin(theta).astype(np.float32))
    x0 = lin[:, :, 0::2]
    x1 = lin[:, :, 1::2]
    y0 = x0 * c[:, None, :] - x1 * s[:, None, :]
    y1 = x1 * c[:, None, :] + x0 * s[:, None, :]
    out = np.empty_like(lin)
    out[:, :, 0::2] = y0
    out[:, :, 1::2] = y1
    return bf16_round(out.reshape(n, HEADS * HEAD_DIM))


def attention_reference(q_bf, k_bf, v_bf, segments, scale=1.0 / math.sqrt(HEAD_DIM)):
    n = q_bf.shape[0]
    q = np.asarray(q_bf, dtype=np.float32).reshape(n, HEADS, HEAD_DIM)
    k = np.asarray(k_bf, dtype=np.float32).reshape(n, HEADS, HEAD_DIM)
    v = np.asarray(v_bf, dtype=np.float32).reshape(n, HEADS, HEAD_DIM)
    out = np.zeros_like(q)
    for a, b in zip(segments[:-1], segments[1:]):
        a, b = int(a), int(b)
        if b <= a:
            continue
        qs = q[a:b].transpose(1, 0, 2)
        ks = k[a:b].transpose(1, 0, 2)
        vs = v[a:b].transpose(1, 0, 2)
        scores = np.einsum("htd,hsd->hts", qs, ks) * np.float32(scale)
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores.astype(np.float32))
        p /= p.sum(axis=-1, keepdims=True)
        out[a:b] = np.einsum("hts,hsd->thd", p, vs).transpose(0, 1, 2)
    return bf16_round(out.reshape(n, HEADS * HEAD_DIM))


def pixel_shuffle_reference(x: np.ndarray, grid_h: int, grid_w: int, merge=2) -> np.ndarray:
    arr = np.asarray(x)
    dim = arr.shape[-1]
    perm = np.arange(grid_h * grid_w, dtype=np.int64)
    perm = perm.reshape(grid_h // merge, merge, grid_w // merge, merge)
    perm = perm.transpose(0, 2, 1, 3).reshape(-1)
    g = arr[perm].reshape(-1, merge * merge, dim).transpose(0, 2, 1)
    return g.reshape(-1, dim * merge * merge)


def gelu_exact(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float32)
    erf = np.vectorize(math.erf, otypes=[np.float32])(v / np.float32(math.sqrt(2.0)))
    return (np.float32(0.5) * v * (np.float32(1.0) + erf)).astype(np.float32)


def projector_reference(x: np.ndarray, fc1: np.ndarray, fc2: np.ndarray, proj: np.ndarray,
                        eps: float = NORM_EPS) -> np.ndarray:
    h = gelu_exact(np.asarray(x, dtype=np.float32) @ np.asarray(fc1, dtype=np.float32).T)
    h = gelu_exact(h @ np.asarray(fc2, dtype=np.float32).T)
    h = h @ np.asarray(proj, dtype=np.float32).T
    ms = np.mean(h.astype(np.float32) ** 2, axis=-1, keepdims=True)
    return (h / np.sqrt(ms + np.float32(eps))).astype(np.float32)
