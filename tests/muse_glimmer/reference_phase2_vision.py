"""Phase-2 CPU reference math for the Muse-Glimmer 1.5 vision tower.

Distilled from the actual sources (fetched 2026-12-19):

* HF Transformers main @ 71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405:
  - src/transformers/models/muse_glimmer/image_processing_muse_glimmer.py
  - src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
  - src/transformers/vision_utils.py
  - src/transformers/image_processing_backends.py
  - src/transformers/image_transforms.py
* llama.cpp master @ f35cbcac1201cf73000ad5ad808ee16d8b1e87ed:
  - tools/mtmd/models/muse-glimmer.cpp
  - tools/mtmd/mtmd-image.cpp, mtmd-graph.cpp, mtmd-subcontext.cpp
  - conversion/muse_glimmer.py
* PyTorch main aten/src/ATen/native/cpu/UpSampleKernel.cpp and
  torchvision main torchvision/transforms/v2/functional/_geometry.py.

Everything here is float32 numpy for tiny synthetic shapes; no model weights are
loaded.  Functions whose names end in ``_hf`` reproduce HF behavior exactly
(including the CPython set tie order in smart_resize and the swapped grid in the
position-embedding interpolation call), even where that differs from llama.cpp.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Model constants (HF config.json, revision 4bc2b405...)
# ---------------------------------------------------------------------------
PATCH_SIZE = 14
PATCH_TEMPORAL = 2
MERGE_SIZE = 2
POS_GRID = 32  # pos_emb_height == pos_emb_width == 32
VISION_HIDDEN = 1536
VISION_HEADS = 16
VISION_HEAD_DIM = 96
VISION_FFN = 8960
VISION_LAYERS = 50
VISION_LAYER_NORM_EPS = 1e-5
VISION_ROPE_THETA = 10000.0
MAX_IMAGE_TOKENS = 4096  # merged LLM tokens; arrives as max_tokens to smart_resize
WINDOW_SIZE_PX = POS_GRID * PATCH_SIZE  # 448
WINDOW_PATCHES = WINDOW_SIZE_PX // PATCH_SIZE  # 32 (spatial_merge_size=1 in ViT)
PROJECTOR_FC1_IN = VISION_HIDDEN * MERGE_SIZE * MERGE_SIZE  # 6144
PROJECTOR_HIDDEN = 4096
PROJECTOR_OUT = 6656
PROJECTOR_RMS_EPS = 1e-5

# Full-attention vision layers: 3,7,...,47 plus the extra final layer 49.
VISION_FULL_LAYERS = tuple(i for i in range(VISION_LAYERS)
                           if (i + 1) % 4 == 0 or i == VISION_LAYERS - 1)


def vision_layer_is_full(layer_idx: int) -> bool:
    if not 0 <= layer_idx < VISION_LAYERS:
        raise ValueError(f"vision layer out of range: {layer_idx}")
    return (layer_idx + 1) % 4 == 0 or layer_idx == VISION_LAYERS - 1


# ---------------------------------------------------------------------------
# smart_resize
# ---------------------------------------------------------------------------
def smart_resize_hf(height: int, width: int, patch_size: int = PATCH_SIZE * MERGE_SIZE,
                    max_tokens: int = MAX_IMAGE_TOKENS) -> tuple[int, int]:
    """Exact HF image_processing_muse_glimmer.py::smart_resize (CPython order).

    Returns ``(target_height, target_width)`` in pixels, multiples of patch_size
    (28 by default).  The candidate list is built from ``list(set(product(...)))``
    and ``min`` keeps the first tie in that iteration order.  That tie order is
    what the released processor uses on CPython 3.12 and is *not* the same as
    llama.cpp's explicit larger-grid tie-break.
    """
    ideal_patches_height = height / patch_size
    ideal_patches_width = width / patch_size
    ratio = ideal_patches_width / ideal_patches_height if ideal_patches_height > 0 else 1.0
    if ideal_patches_height * ideal_patches_width > max_tokens:
        ideal_patches_height = (max_tokens / ratio) ** 0.5
        ideal_patches_width = ideal_patches_height * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_patches_height), math.ceil(ideal_patches_height)],
                [math.floor(ideal_patches_width), math.ceil(ideal_patches_width)],
            )
        )
    )
    candidates = [
        (ph, pw) for ph, pw in candidates
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_patches_height)), max(1, round(ideal_patches_width)))]
    ph, pw = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return ph * patch_size, pw * patch_size


def smart_resize_llama(height: int, width: int, patch_size: int = PATCH_SIZE * MERGE_SIZE,
                       max_tokens: int = MAX_IMAGE_TOKENS) -> tuple[int, int]:
    """Exact tools/mtmd/mtmd-image.cpp::muse_glimmer_grid_size.

    Differs from HF on exact tie distance: llama.cpp prefers the larger token
    count (``d == best_d && n_tokens > best_n_tokens``), whereas HF keeps the
    first candidate in CPython set order.
    """
    iph = height / patch_size
    ipw = width / patch_size
    ratio = ipw / iph if iph > 0 else 1.0
    if iph * ipw > max_tokens:
        iph = math.sqrt(max_tokens / ratio)
        ipw = iph * ratio
    hs = [math.floor(iph), math.ceil(iph)]
    ws = [math.floor(ipw), math.ceil(ipw)]
    target_ar = height / width
    best_ph = best_pw = -1
    best_d = 0.0
    for a in range(2):
        for b in range(2):
            ph, pw = hs[a], ws[b]
            if ph < 1 or pw < 1 or ph * pw > max_tokens:
                continue
            d = abs(ph / pw - target_ar)
            if best_ph < 0 or d < best_d or (d == best_d and ph * pw > best_ph * best_pw):
                best_ph, best_pw, best_d = ph, pw, d
    if best_ph < 0:
        # C++ std::lround is half away from zero (values are positive here).
        best_ph = max(1, int(math.floor(iph + 0.5)))
        best_pw = max(1, int(math.floor(ipw + 0.5)))
    return best_ph * patch_size, best_pw * patch_size


# ---------------------------------------------------------------------------
# Preprocessing: RGB conversion, LANCZOS antialias resize, normalize, patchify
# ---------------------------------------------------------------------------
def composite_to_rgb_white_hf(image: np.ndarray) -> np.ndarray:
    """HF convert_to_rgb for numpy/PIL inputs: alpha is composited onto WHITE.

    PIL path (used by TorchvisionBackend for PIL inputs) uses
    ``PIL.Image.alpha_composite`` over a white RGBA background, then ``convert('RGB')``.
    Numpy path uses the float formula below then ``np.round`` to uint8.
    Seppia's checkerboard alpha compositing is NOT equivalent.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 1:
        return np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] == 3:
        return arr
    if arr.shape[-1] != 4:
        raise ValueError(f"unsupported channel count {arr.shape[-1]}")
    if np.issubdtype(arr.dtype, np.floating):
        alpha = arr[..., 3:4]
        white = 1.0
        comp = alpha * arr[..., :3] + (1.0 - alpha) * white
        return comp.astype(arr.dtype)
    alpha = arr[..., 3:4].astype(np.float64) / 255.0
    comp = alpha * arr[..., :3].astype(np.float64) + (1.0 - alpha) * 255.0
    return np.round(comp).astype(arr.dtype)


def _filter_lanczos(x: float) -> float:
    if x == 0.0:
        return 1.0
    px = x * math.pi
    return math.sin(px) / px


def _lanczos_kernel(x: float) -> float:
    ax = abs(x)
    if ax < 3.0:
        return _filter_lanczos(ax) * _filter_lanczos(ax / 3.0)
    return 0.0


def _cubic_kernel(x: float, a: float = -0.5) -> float:
    ax = abs(x)
    if ax < 1.0:
        return ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    if ax < 2.0:
        return (((ax - 5.0) * ax + 8.0) * ax - 4.0) * a
    return 0.0


def _aa_1d_weights(in_size: int, out_size: int, mode: str = "lanczos") -> list[tuple[int, list[float]]]:
    """PyTorch antialias 1D weights (align_corners=False, no explicit scales).

    Matches aten HelperInterpLanczos / HelperInterpCubic for antialias=True:
    scale = in_size/out_size; center = scale*(i+0.5); support = (interp/2)*scale
    when downsampling else interp/2; invscale = 1/scale when downsampling else 1;
    weight = filter((j+xmin-center+0.5)*invscale), normalized to sum 1.
    """
    scale = float(in_size) / float(out_size)
    if mode == "lanczos":
        interp = 6
        kernel = _lanczos_kernel
    elif mode == "bicubic":
        interp = 4
        kernel = _cubic_kernel
    else:
        raise ValueError(f"unsupported mode {mode!r}")
    if scale >= 1.0:
        support = (interp * 0.5) * scale
        invscale = 1.0 / scale
    else:
        support = interp * 0.5
        invscale = 1.0
    max_interp = int(math.ceil(support)) * 2 + 1
    result = []
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)  # C++ trunc toward zero
        xmax = min(int(center + support + 0.5), in_size)
        xsize = max(0, min(xmax - xmin, max_interp))
        ws = [kernel((j + xmin - center + 0.5) * invscale) for j in range(xsize)]
        total = sum(ws)
        if total != 0.0:
            ws = [w / total for w in ws]
        result.append((xmin, ws))
    return result


def rediscretize_u8_weights(weights: list[tuple[int, list[float]]],
                            wt_max: float) -> tuple[list[tuple[int, list[int]]], int]:
    """Replicate PyTorch's uint8 int16 weight quantization + precision selection."""
    # C++: for wp in 0..21, next = (int)(0.5 + wt_max*(1<<(wp+1))); stop if next >= 1<<15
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
            if v < 0:
                i16.append(-int(-v + 0.5))  # (int)(-0.5 + v) trunc toward zero
            else:
                i16.append(int(v + 0.5))
        out.append((xmin, i16))
    return out, precision


def _resize_axis_float(img: np.ndarray, axis: int, out_size: int, plans) -> np.ndarray:
    # img shape (H, W, C) or (W, C) after moving axis to 0; we use moved arrays.
    a = np.moveaxis(img, axis, 0).astype(np.float64)
    out = np.zeros((out_size,) + a.shape[1:], dtype=np.float64)
    for i, (xmin, ws) in enumerate(plans):
        acc = np.zeros(a.shape[1:], dtype=np.float64)
        for j, w in enumerate(ws):
            acc += w * a[xmin + j]
        out[i] = acc
    return np.moveaxis(out, 0, axis)


def _resize_axis_u8(img: np.ndarray, axis: int, out_size: int, plans_i16, precision: int) -> np.ndarray:
    a = np.moveaxis(img, axis, 0).astype(np.int64)
    out = np.zeros((out_size,) + a.shape[1:], dtype=np.int64)
    bias = 1 << (precision - 1)
    for i, (xmin, ws) in enumerate(plans_i16):
        acc = np.full(a.shape[1:], bias, dtype=np.int64)
        for j, w in enumerate(ws):
            acc += a[xmin + j] * w
        # C++ arithmetic shift >> precision, clamped to [0,255]
        out[i] = np.clip(acc >> precision, 0, 255)
    return np.moveaxis(out, 0, axis).astype(np.uint8)


def resize_antialias(image: np.ndarray, out_h: int, out_w: int, mode: str = "lanczos") -> np.ndarray:
    """Torchvision CPU resize with antialias=True, align_corners=False.

    ``image`` is HWC (uint8 or float).  For uint8 this reproduces PyTorch's
    separable uint8 int16-weight two-pass path (horizontal W first, then H),
    including intermediate uint8 rounding; for float it is float64 accumulation.
    (HF calls ``tvF.resize(uint8_CHW, ..., interpolation=LANCZOS, antialias=True)``.)
    Note torchvision>=0.27 is required for LANCZOS; older versions silently fall
    back to BICUBIC in HF's TorchvisionBackend.
    """
    arr = np.asarray(image)
    if arr.shape[0] == out_h and arr.shape[1] == out_w:
        return arr.copy()
    w_plans = _aa_1d_weights(arr.shape[1], out_w, mode)
    h_plans = _aa_1d_weights(arr.shape[0], out_h, mode)
    if arr.dtype == np.uint8:
        wt_max = max(max((abs(w) for w in ws), default=0.0) for _, ws in w_plans + h_plans)
        w_i16, wp = rediscretize_u8_weights(w_plans, wt_max)
        h_i16, wp2 = rediscretize_u8_weights(h_plans, wt_max)
        # PyTorch computes one precision per 1D pass from that pass's wt_max.
        tmp = _resize_axis_u8(arr, 1, out_w, w_i16, wp)
        return _resize_axis_u8(tmp, 0, out_h, h_i16, wp2)
    tmp = _resize_axis_float(arr, 1, out_w, w_plans)
    return _resize_axis_float(tmp, 0, out_h, h_plans).astype(np.float32)


def normalize_hf(rgb_u8_or_f32: np.ndarray) -> np.ndarray:
    """HF TorchvisionBackend fused rescale+normalize for mean/std=0.5/0.5.

    _fuse_mean_std_and_rescale_factor sets mean=std=0.5/rescale_factor=127.5
    and normalizes float32 as (x - 127.5) / 127.5 = (x * 2/255) - 1.
    """
    arr = np.asarray(rgb_u8_or_f32)
    return ((arr.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)).astype(np.float32)


def patchify_pixels_hf(images_hwc: np.ndarray, patch_size: int = PATCH_SIZE,
                       temporal_patch_size: int = PATCH_TEMPORAL) -> tuple[np.ndarray, int, int, int]:
    """HF MuseGlimmer patchify for images/videos.

    ``images_hwc`` is (T, H, W, 3) normalized (or uint8); video requires T to be
    padded to a multiple of temporal_patch_size by the caller (HF repeats the
    last frame).  Returns ``patches [grid_t*grid_h*grid_w, temporal*channel*patch_size**2]``
    with flat feature order (temporal, channel, patch_h, patch_w).  For a still
    image HF expands the single frame across both temporal slabs, i.e. use
    ``T == temporal_patch_size`` with duplicated frames (see patchify_hf_still).
    """
    arr = np.asarray(images_hwc)
    if arr.ndim == 3:
        arr = arr[None]
    t, h, w, c = arr.shape
    if t % temporal_patch_size != 0:
        raise ValueError(f"frame count {t} not divisible by temporal_patch_size {temporal_patch_size}")
    grid_t = t // temporal_patch_size
    gh, gw = h // patch_size, w // patch_size
    # HF: view(B, grid_t, temporal, C, gh, ph, gw, pw)
    #     .permute(0,1,4,6,2,3,5,7)
    #     .reshape(B, grid_t*gh*gw, temporal*C*ph*pw)
    p = arr.reshape(grid_t, temporal_patch_size, gh, patch_size, gw, patch_size, c)
    p = p.transpose(0, 2, 4, 1, 6, 3, 5)  # grid_t, gh, gw, temporal, C, ph, pw
    flat = p.reshape(grid_t * gh * gw, temporal_patch_size * c * patch_size * patch_size)
    return flat, grid_t, gh, gw


def patchify_hf_still(image_hwc: np.ndarray, patch_size: int = PATCH_SIZE,
                      temporal_patch_size: int = PATCH_TEMPORAL) -> tuple[np.ndarray, int, int]:
    """Still-image patchify: single frame duplicated into both temporal slabs.

    Flat feature index = ((t * C + c) * patch_h + y) * patch_w + x.
    """
    arr = np.asarray(image_hwc)
    if arr.ndim == 2:
        arr = arr[..., None]
    frames = np.repeat(arr[None], temporal_patch_size, axis=0)
    flat, _grid_t, gh, gw = patchify_pixels_hf(frames, patch_size, temporal_patch_size)
    return flat, gh, gw


# ---------------------------------------------------------------------------
# Position embedding interpolation
# ---------------------------------------------------------------------------
def _interp_axis_taps_weights(index: np.ndarray, size: np.ndarray, side: int,
                              mode: str = "bilinear", align_corners: bool = False,
                              padding: str = "border") -> tuple[np.ndarray, np.ndarray]:
    """Exact HF vision_utils._interpolation_axis_taps_weights."""
    idx = index.astype(np.float32)
    if align_corners:
        src = idx * (side - 1) / np.maximum(size - 1, 1)
    else:
        src = (idx + 0.5) * side / size - 0.5
    fl = np.floor(src).astype(np.int64)
    if mode != "bilinear":
        raise NotImplementedError("only bilinear is used by Muse-Glimmer")
    offsets = np.array([0, 1], dtype=np.int64)
    raw_taps = fl[:, None] + offsets[None, :]
    taps = np.clip(raw_taps, 0, side - 1)
    distance = np.abs(src[:, None] - fl[:, None] - offsets[None, :])
    weights = np.clip(1.0 - distance, 0.0, None).astype(np.float32)
    if padding == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


def vision_interp_indices_weights_hf(grid_thw: np.ndarray, num_grid_per_side: int = POS_GRID,
                                     *, swap_hw: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Exact HF get_vision_interpolation_indices_and_weights call as used by the patch embedder.

    grid_thw rows are (t, grid_h_patches, grid_w_patches).  HF passes
    ``grid_thw[:, [0, 2, 1]]`` into the generic helper, which interprets the
    columns as (t, heights, widths).  With spatial_merge_size=1 this means flat
    index u in a frame is decoded as row=u//grid_h, col=u%grid_h and the row axis
    is interpolated to length grid_w while the col axis is interpolated to
    length grid_h.  Table index = tap_row * num_grid_per_side + tap_col.
    This reproduces the HF code verbatim; call with swap_hw=False to get the
    generic helper's unswapped behavior.
    """
    g = np.asarray(grid_thw, dtype=np.int64)
    if swap_hw:
        g = g[:, [0, 2, 1]]
    counts = g[:, 0] * g[:, 1] * g[:, 2]
    heights = np.repeat(g[:, 1], counts)
    widths = np.repeat(g[:, 2], counts)
    total = int(counts.sum())
    starts = np.repeat(np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    within = (np.arange(total) - starts) % (heights * widths)
    blocks_w = widths // 1
    in_col = within % 1
    in_row = (within // 1) % 1
    block_col = (within // 1) % blocks_w
    block_row = within // blocks_w
    row = block_row + in_row
    col = block_col + in_col
    h_taps, h_w = _interp_axis_taps_weights(row, heights, num_grid_per_side,
                                            align_corners=False, padding="zeros")
    w_taps, w_w = _interp_axis_taps_weights(col, widths, num_grid_per_side,
                                            align_corners=False, padding="zeros")
    indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4).astype(np.float32)
    return indices, weights


def apply_vision_pos_embedding_hf(table: np.ndarray, grid_thw: np.ndarray) -> np.ndarray:
    """table [POS_GRID*POS_GRID, hidden] -> [total_patches, hidden] float32."""
    indices, weights = vision_interp_indices_weights_hf(grid_thw)
    gathered = np.asarray(table)[indices]  # [N, 4, hidden]
    return np.sum(gathered * weights[:, :, None], axis=1, dtype=np.float32)


# ---------------------------------------------------------------------------
# Vision token order (window permutation) and cu_seqlens
# ---------------------------------------------------------------------------
def vision_attention_cu_seqlens(grid_thw: np.ndarray) -> np.ndarray:
    """HF get_vision_cu_seqlens(grid_thw) with merge_temporal=False.

    One attention segment per temporal group/frame: repeat_interleave(h*w, t).
    """
    g = np.asarray(grid_thw, dtype=np.int64)
    seqlens = np.repeat(g[:, 1] * g[:, 2], g[:, 0])
    return np.concatenate([[0], np.cumsum(seqlens, dtype=np.int64)]).astype(np.int32)


def vision_window_index_and_cu_seqlens(grid_thw: np.ndarray, window_patches: int = WINDOW_PATCHES,
                                       spatial_merge_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """HF get_vision_window_index exact semantics.

    window_size_px=448, patch=14 => vit_merger_window_size=32 (spatial_merge_size=1).
    Order is (entry, temporal-group, window-row, window-col, local-row, local-col);
    padded cells are -100 and removed.  ``cu_window_seqlens`` is the cumulative
    count per surviving window (in the permuted order), unique_consecutive.
    Note pad_h/pad_w = win - (h % win), so an exact multiple adds a full empty
    padded band (removed by the -100 filter and unique_consecutive).
    """
    find = np.asarray(grid_thw, dtype=np.int64)
    win = window_patches // spatial_merge_size
    spatial_merge_unit = spatial_merge_size ** 2
    window_index_parts = []
    cu = [0]
    window_index_id = 0
    for t, h, w in find.tolist():
        llm_h, llm_w = h // spatial_merge_size, w // spatial_merge_size
        index = np.arange(t * llm_h * llm_w, dtype=np.int64).reshape(t, llm_h, llm_w)
        pad_h = win - (llm_h % win)
        pad_w = win - (llm_w % win)
        nwh = (llm_h + pad_h) // win
        nww = (llm_w + pad_w) // win
        idx_padded = np.pad(index, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=-100)
        idx_padded = idx_padded.reshape(t, nwh, win, nww, win).transpose(0, 1, 3, 2, 4)
        idx_padded = idx_padded.reshape(t, nwh * nww, win, win)
        seqlens = np.sum(idx_padded != -100, axis=(2, 3)).reshape(-1)
        idx_flat = idx_padded.reshape(-1)
        idx_new = idx_flat[idx_flat != -100]
        window_index_parts.append(idx_new + window_index_id)
        # preserve exact list/unique_consecutive behavior
        tmp = np.cumsum(seqlens, dtype=np.int64) * spatial_merge_unit + cu[-1]
        cu.extend(int(x) for x in tmp.tolist())
        window_index_id += t * llm_h * llm_w
    window_index = np.concatenate(window_index_parts).astype(np.int64)
    cu_arr = np.asarray(cu, dtype=np.int32)
    # torch.unique_consecutive keeps first occurrence of each run
    keep = np.ones(len(cu_arr), dtype=bool)
    keep[1:] = cu_arr[1:] != cu_arr[:-1]
    return window_index, cu_arr[keep]


def vision_position_ids_hf(grid_thw: np.ndarray, spatial_merge_size: int = 1) -> np.ndarray:
    """HF get_vision_position_ids(grid_thw, spatial_merge_size=1) in raster order.

    Returns [total_patches, 2] with columns (hpos, wpos); the model then does
    ``.flip(-1) + 1`` => (wpos+1, hpos+1).  Repeated per temporal frame.
    """
    out = []
    for t, h, w in np.asarray(grid_thw, dtype=np.int64).tolist():
        hp, wp = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        if spatial_merge_size != 1:
            raise NotImplementedError("vision model uses spatial_merge_size=1")
        pos = np.stack([hp.reshape(-1), wp.reshape(-1)], axis=-1).astype(np.int64)
        out.append(np.tile(pos, (int(t), 1)))
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# 2D axial RoPE
# ---------------------------------------------------------------------------
def axial_rope_cos_sin(position_ids: np.ndarray, head_dim: int = VISION_HEAD_DIM,
                       theta: float = VISION_ROPE_THETA) -> tuple[np.ndarray, np.ndarray]:
    """HF MuseGlimmerVisionRotaryEmbedding.

    position_ids: [N, 2] columns (coord0, coord1) after flip(-1)+1 = (w+1, h+1).
    spatial_dim = head_dim//2 = 48; inv_freq length 24 = 1/theta**(arange(0,48,2)/48).
    freqs [N,2,24]; recomposition flatten(1) -> [N,48] then cat([f,f]) -> [N,96].
    """
    sid = head_dim // 2
    inv_freq = 1.0 / (np.power(np.float32(theta), np.arange(0, sid, 2, dtype=np.float32) / np.float32(sid)))
    freqs = position_ids.astype(np.float32)[..., None] * inv_freq[None, None, :]
    flat = freqs.reshape(freqs.shape[0], -1)
    recon = np.concatenate([flat, flat], axis=-1)
    return np.cos(recon).astype(np.float32), np.sin(recon).astype(np.float32)


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_vision_rope_hf(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """HF apply_rotary_pos_emb_vision: x [N,heads,96], cos/sin [N,96]."""
    return (x.astype(np.float32) * cos[:, None, :] +
            rotate_half(x.astype(np.float32)) * sin[:, None, :]).astype(np.float32)


def unpermute_for_rope_weight(t: np.ndarray, n_heads: int) -> np.ndarray:
    """HF/llama.cpp _unpermute_for_rope: rotate-half layout -> NORM interleaved pairs."""
    t = np.asarray(t, dtype=np.float32)
    if t.ndim == 2:
        d1, d2 = t.shape
        return t.reshape(n_heads, 2, d1 // n_heads // 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2)
    if t.ndim == 1:
        (d1,) = t.shape
        return t.reshape(n_heads, 2, d1 // n_heads // 2).transpose(0, 2, 1).reshape(d1)
    raise ValueError(t.shape)


def apply_rope_2d_llama_interleaved(x: np.ndarray, pos_w: np.ndarray, pos_h: np.ndarray,
                                    head_dim: int = VISION_HEAD_DIM,
                                    theta: float = VISION_ROPE_THETA) -> np.ndarray:
    """llama.cpp build_rope_2d on the NORM-interleaved GGUF layout.

    x [N, heads, 96]: dims 0..47 use pos_w with 24 freqs, dims 48..95 use pos_h
    with the same 24 freqs, each rotating adjacent (2j, 2j+1) pairs.
    """
    x32 = x.astype(np.float32)
    half = head_dim // 2
    sid = half
    inv = 1.0 / (np.power(np.float32(theta), np.arange(0, sid, 2, dtype=np.float32) / np.float32(sid)))
    out = x32.copy()
    for offset, pos in ((0, pos_w), (half, pos_h)):
        ang = pos.astype(np.float32)[:, None] * inv[None, :]  # [N,24]
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        seg = x32[..., offset:offset + half].reshape(x32.shape[0], x32.shape[1], sid // 2, 2)
        a, b = seg[..., 0], seg[..., 1]
        out_seg = np.stack([a * c[:, None, :] - b * s[:, None, :],
                            b * c[:, None, :] + a * s[:, None, :]], axis=-1)
        out[..., offset:offset + half] = out_seg.reshape(x32.shape[0], x32.shape[1], half)
    return out


# ---------------------------------------------------------------------------
# Vision LayerNorms, GELU, attention, projector, pixel shuffle
# ---------------------------------------------------------------------------
def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    return ((x32 - mean) / np.sqrt(var + np.float32(eps)) * np.asarray(weight, np.float32) +
            np.asarray(bias, np.float32)).astype(np.float32)


def gelu_exact(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    erf = np.vectorize(math.erf, otypes=[np.float64])(x64 / math.sqrt(2.0))
    return (0.5 * x64 * (1.0 + erf)).astype(np.float32)


def rms_norm_weightless(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 * np.power(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps),
                           np.float32(-0.5))).astype(np.float32)


def dense(x: np.ndarray, weight_out_in: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32) @ np.asarray(weight_out_in, dtype=np.float32).T
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y.astype(np.float32)


def vision_projector(x_6144: np.ndarray, fc1: np.ndarray, fc2: np.ndarray,
                     projection: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """vision_adapter fc1 -> GELU -> fc2 -> GELU, then vision_projection -> weightless RMSNorm."""
    h = gelu_exact(dense(x_6144, fc1))
    h = gelu_exact(dense(h, fc2))
    h = dense(h, projection)
    return rms_norm_weightless(h, eps=eps)


def vision_pixel_shuffle(x: np.ndarray, grid_thw: np.ndarray, merge_size: int = MERGE_SIZE) -> np.ndarray:
    """Exact HF get_vision_pixel_shuffle_index + gather + channel-major 2x2 fold.

    Output token order: blocks in (block_row, block_col) raster, 2x2 patches in
    (in_row, in_col) = TL, TR, BL, BR; feature layout channel-major outer:
    out[o, c*4 + s] = x[ds_perm[o*4+s], c].
    """
    arr = np.asarray(x, dtype=np.float32)
    dim = arr.shape[-1]
    indices = []
    offset = 0
    for frames, height, width in np.asarray(grid_thw, dtype=np.int64).tolist():
        frames, height, width = int(frames), int(height), int(width)
        perm = np.arange(height * width, dtype=np.int64)
        perm = perm.reshape(height // merge_size, merge_size, width // merge_size, merge_size)
        perm = perm.transpose(0, 2, 1, 3).reshape(-1)
        if frames > 1:
            frame_offsets = (np.arange(frames, dtype=np.int64) * height * width).reshape(frames, 1)
            perm = (perm[None, :] + frame_offsets).reshape(-1)
        indices.append(perm + offset)
        offset += frames * height * width
    gather = np.concatenate(indices)
    g = arr[gather]
    # view(-1, f*f, dim).permute(0,2,1).reshape(-1, dim*f*f)
    return g.reshape(-1, merge_size * merge_size, dim).transpose(0, 2, 1).reshape(
        -1, dim * merge_size * merge_size).astype(np.float32)


def vision_attention_segments(x: np.ndarray, cu_seqlens: np.ndarray, q_w: np.ndarray, q_b: np.ndarray,
                              k_w: np.ndarray, k_b: np.ndarray, v_w: np.ndarray, v_b: np.ndarray,
                              o_w: np.ndarray, o_b: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                              n_heads: int = VISION_HEADS) -> np.ndarray:
    """One HF MuseGlimmerVisionAttention over packed segments (non-causal, no QK norm)."""
    seq, dim = x.shape
    head_dim = dim // n_heads
    q = dense(x, q_w, q_b).reshape(seq, n_heads, head_dim)
    k = dense(x, k_w, k_b).reshape(seq, n_heads, head_dim)
    v = dense(x, v_w, v_b).reshape(seq, n_heads, head_dim)
    q = apply_vision_rope_hf(q, cos, sin)
    k = apply_vision_rope_hf(k, cos, sin)
    out = np.zeros_like(q)
    scale = np.float32(1.0 / math.sqrt(head_dim))
    for s in range(len(cu_seqlens) - 1):
        a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        if b <= a:
            continue
        scores = np.einsum("thd,shd->hts", q[a:b], k[a:b]) * scale
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores.astype(np.float32))
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out[a:b] = np.einsum("hts,shd->thd", probs, v[a:b]).astype(np.float32)
    out = out.reshape(seq, dim)
    return dense(out, o_w, o_b)


def vision_mlp(x: np.ndarray, fc1_w: np.ndarray, fc1_b: np.ndarray,
               fc2_w: np.ndarray, fc2_b: np.ndarray) -> np.ndarray:
    return dense(gelu_exact(dense(x, fc1_w, fc1_b)), fc2_w, fc2_b)


def vision_encoder_layer_hf(x: np.ndarray, cu_seqlens: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                            norm1_w, norm1_b, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b,
                            norm2_w, norm2_b, fc1_w, fc1_b, fc2_w, fc2_b,
                            eps: float = VISION_LAYER_NORM_EPS,
                            n_heads: int = VISION_HEADS) -> np.ndarray:
    a = vision_attention_segments(layer_norm(x, norm1_w, norm1_b, eps), cu_seqlens,
                                  q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, cos, sin,
                                  n_heads=n_heads)
    x = x + a
    m = vision_mlp(layer_norm(x, norm2_w, norm2_b, eps), fc1_w, fc1_b, fc2_w, fc2_b)
    return (x + m).astype(np.float32)
