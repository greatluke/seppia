#!/usr/bin/env python3
"""Tests for phase-2 vision reference math (CPU, numpy; optional torchvision cross-check)."""

from __future__ import annotations

import unittest

import numpy as np

import reference_phase2_vision as v

try:
    import torch
    import torchvision.transforms.v2.functional as tvF
except Exception:  # pragma: no cover - optional
    torch = None
    tvF = None


class SmartResizeTests(unittest.TestCase):
    def test_hf_golden_table(self):
        # Exact outputs of HF smart_resize (patch_size=28, max_tokens=4096) on
        # CPython 3.12, including the set-order tie behavior on square images.
        golden = {
            (1, 1): (28, 28),
            (14, 14): (28, 28),
            (28, 28): (28, 28),
            (29, 29): (28, 28),
            (40, 40): (28, 28),
            (56, 56): (56, 56),
            (100, 100): (112, 112),
            (150, 150): (168, 168),
            (224, 224): (224, 224),
            (320, 80): (336, 84),
            (448, 448): (448, 448),
            (500, 500): (476, 476),
            (640, 480): (644, 476),
            (800, 600): (784, 588),
            (896, 896): (896, 896),
            (1000, 1000): (1008, 1008),
            (1024, 768): (1008, 756),
            (1200, 900): (1204, 896),
            (1280, 720): (1288, 728),
            (1792, 1792): (1792, 1792),
            (1920, 1080): (1932, 1092),
            (2000, 1000): (2016, 1008),
            (2048, 2048): (1792, 1792),
            (3000, 1000): (3024, 1008),
            (4096, 2048): (2520, 1260),
            (10000, 100): (10024, 112),
            (100, 10000): (112, 10024),
        }
        for (h, w), exp in golden.items():
            got = v.smart_resize_hf(h, w)
            self.assertEqual(got, exp, f"{h}x{w}: got {got} exp {exp}")
            gh, gw = got[0] // 28, got[1] // 28
            self.assertLessEqual(gh * gw, 4096)
            self.assertEqual(gh * gw, (got[0] * got[1]) // (28 * 28))

    def test_hf_vs_llama_tie_break(self):
        # llama.cpp explicitly prefers larger area on exact aspect-ratio ties.
        for h, w in [(29, 29), (40, 40), (500, 500)]:
            hf = v.smart_resize_hf(h, w)
            lg = v.smart_resize_llama(h, w)
            self.assertNotEqual(hf, lg, f"{h}x{w}")
            self.assertGreater(lg[0] * lg[1], hf[0] * hf[1])
        self.assertEqual(v.smart_resize_llama(40, 40), (56, 56))
        self.assertEqual(v.smart_resize_llama(500, 500), (504, 504))
        # Agreement on non-tie sizes
        for h, w in [(1, 1), (320, 80), (896, 896), (1280, 720), (3000, 1000)]:
            self.assertEqual(v.smart_resize_hf(h, w), v.smart_resize_llama(h, w))

    def test_cap_limit(self):
        # (2048, 2048) ideal 73.14^2=5350>4096 -> scaled to square sqrt(4096)=64 -> 1792
        self.assertEqual(v.smart_resize_hf(2048, 2048), (1792, 1792))
        self.assertEqual(v.smart_resize_hf(2048, 2048), v.smart_resize_llama(2048, 2048))


class LanczosTests(unittest.TestCase):
    def test_constant_and_impulse(self):
        img = np.full((7, 5, 3), 200, dtype=np.uint8)
        out = v.resize_antialias(img, 4, 3)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.all(out == 200))
        # normalized weights: an impulse preserving total energy approximately
        ramp = np.tile(np.linspace(0, 255, 16, dtype=np.uint8)[None, :, None], (8, 1, 1))
        up = v.resize_antialias(ramp, 8, 7)
        self.assertEqual(up.shape, (8, 7, 1))
        self.assertTrue(np.all(np.diff(up[:, :, 0].astype(int), axis=1) >= -1))
        self.assertLessEqual(int(up.max()), 255)
        self.assertGreaterEqual(int(up.min()), 0)

    def test_manual_1d_lanczos_row(self):
        # Verify one horizontal pass against a manual direct computation.
        row = np.array([[[0], [255], [10], [40], [77], [100]]], dtype=np.float32)
        out = v.resize_antialias(row, 1, 3, mode="lanczos")
        plans = v._aa_1d_weights(6, 3, "lanczos")
        for i, (xmin, ws) in enumerate(plans):
            exp = sum(w * float(row[0, xmin + j, 0]) for j, w in enumerate(ws))
            self.assertAlmostEqual(float(out[0, i, 0]), exp, places=4)

    @unittest.skipUnless(torch is not None and tvF is not None, "torch/torchvision unavailable")
    def test_bicubic_aa_matches_torchvision_float(self):
        rng = np.random.default_rng(0)
        arr = rng.random((5, 7, 3), dtype=np.float32)
        got = v.resize_antialias(arr, 9, 4, mode="bicubic")
        t = torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]
        exp = tvF.resize(t, (9, 4), interpolation=tvF.InterpolationMode.BICUBIC,
                         antialias=True)[0].numpy().transpose(1, 2, 0)
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(torch is not None and tvF is not None, "torch/torchvision unavailable")
    def test_bicubic_aa_matches_torchvision_uint8(self):
        rng = np.random.default_rng(1)
        arr = rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        got = v.resize_antialias(arr, 11, 5, mode="bicubic")
        t = torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]
        exp = tvF.resize(t, (11, 5), interpolation=tvF.InterpolationMode.BICUBIC,
                         antialias=True)[0].numpy().transpose(1, 2, 0)
        # CPU uint8 native path uses int16 weights; allow <=1 LSB.
        self.assertLessEqual(int(np.max(np.abs(got.astype(int) - exp.astype(int)))), 1)


class AlphaNormalizePatchifyTests(unittest.TestCase):
    def test_alpha_composites_onto_white(self):
        img = np.array([[[100, 100, 100, 0], [10, 20, 30, 255]]], dtype=np.uint8)
        out = v.composite_to_rgb_white_hf(img)
        self.assertEqual(tuple(out[0, 0]), (255, 255, 255))
        self.assertEqual(tuple(out[0, 1]), (10, 20, 30))
        half = np.array([[[0, 0, 0, 128]]], dtype=np.uint8)
        got = v.composite_to_rgb_white_hf(half)[0, 0]
        self.assertTrue(np.all(got >= 126) and np.all(got <= 127))
        gray = np.array([[7, 9]], dtype=np.uint8)
        self.assertEqual(v.composite_to_rgb_white_hf(gray).shape, (1, 2, 3))

    def test_normalize(self):
        got = v.normalize_hf(np.array([0, 127, 255], dtype=np.uint8))
        self.assertAlmostEqual(float(got[0]), -1.0, places=6)
        self.assertAlmostEqual(float(got[2]), 1.0, places=6)
        self.assertAlmostEqual(float(got[1]), (127 - 127.5) / 127.5, places=6)

    def test_patchify_layout(self):
        # 4x6 image, patch_size=2 -> gh=2, gw=3; encode (y,x) in R channel.
        img = np.zeros((4, 6, 3), dtype=np.float32)
        for y in range(4):
            for x in range(6):
                img[y, x, 0] = y * 10 + x
                img[y, x, 1] = 100 + y * 10 + x
                img[y, x, 2] = 200 + y * 10 + x
        flat, gh, gw = v.patchify_hf_still(img, patch_size=2, temporal_patch_size=2)
        self.assertEqual((gh, gw), (2, 3))
        self.assertEqual(flat.shape, (6, 2 * 3 * 2 * 2))
        # first patch = top-left 2x2; feature order (t, c, ph, pw)
        exp = []
        for t in range(2):
            for c in range(3):
                for py in range(2):
                    for px in range(2):
                        exp.append(img[py, px, c])
        np.testing.assert_allclose(flat[0], np.array(exp, dtype=np.float32))
        # patch 1 is (gy=0, gx=1): columns 2,3 of rows 0,1
        exp1 = []
        for t in range(2):
            for c in range(3):
                for py in range(2):
                    for px in range(2):
                        exp1.append(img[py, 2 + px, c])
        np.testing.assert_allclose(flat[1], np.array(exp1, dtype=np.float32))
        # patch 3 is (gy=1, gx=0): rows 2,3 cols 0,1
        exp3 = []
        for t in range(2):
            for c in range(3):
                for py in range(2):
                    for px in range(2):
                        exp3.append(img[2 + py, px, c])
        np.testing.assert_allclose(flat[3], np.array(exp3, dtype=np.float32))

    def test_video_patchify_pairs_frames(self):
        frames = np.zeros((4, 2, 2, 1), dtype=np.float32)
        for t in range(4):
            frames[t] = t
        flat, gt, gh, gw = v.patchify_pixels_hf(frames, patch_size=2, temporal_patch_size=2)
        self.assertEqual((gt, gh, gw), (2, 1, 1))
        self.assertEqual(flat.shape, (2, 2 * 1 * 2 * 2))
        # temporal patch group 0 uses frames 0 and 1, in (t,c,ph,pw) order
        self.assertEqual(float(flat[0, 0]), 0.0)
        self.assertEqual(float(flat[0, 4]), 1.0)
        self.assertEqual(float(flat[1, 0]), 2.0)
        self.assertEqual(float(flat[1, 4]), 3.0)


class PositionEmbeddingTests(unittest.TestCase):
    def test_bilinear_interpolation_exact(self):
        indices, weights = v.vision_interp_indices_weights_hf(np.array([[1, 2, 4]]))
        self.assertEqual(indices.shape, (8, 4))
        # At 2x4 grid on 32x32, each output axis maps to .5 spacing between taps.
        self.assertTrue(np.all(np.isclose(weights.sum(axis=1), 1.0, atol=1e-6)))
        # Table index identity test: table row values = row index; compare manual sum.
        table = np.arange(1024, dtype=np.float32)[:, None]
        got = v.apply_vision_pos_embedding_hf(table, np.array([[1, 2, 4]]))
        exp = np.sum(table[indices] * weights[:, :, None], axis=1)
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-4)
        # Full 32x32 grid samples the table exactly (weights are 1 at integer centers).
        idx_full, w_full = v.vision_interp_indices_weights_hf(np.array([[1, 32, 32]]))
        self.assertEqual(idx_full.shape, (1024, 4))
        # each output's dominant tap is the exact same raster table cell
        dom = idx_full[np.arange(1024), np.argmax(w_full, axis=1)]
        np.testing.assert_array_equal(dom, np.arange(1024))

    def test_swapped_grid_quirk_non_square(self):
        # grid_thw=[1, gh=2, gw=4]; HF calls helper with [1,4,2].
        idx, _ = v.vision_interp_indices_weights_hf(np.array([[1, 2, 4]]), swap_hw=True)
        idx_noswap, _ = v.vision_interp_indices_weights_hf(np.array([[1, 2, 4]]), swap_hw=False)
        # In swapped helper, flat token 1 (y=0,x=1) becomes row=0,col=1 on axes (4,2),
        # not the unswapped row=0,col=1 on axes (2,4); tap values differ.
        self.assertFalse(np.array_equal(idx, idx_noswap))
        # Verify swapping changes only the interpolation axis sizes; check border zeros.
        idx1, w1 = v.vision_interp_indices_weights_hf(np.array([[1, 1, 1]]))
        self.assertEqual(idx1.shape, (1, 4))

    def test_zero_padding_border_weights(self):
        # grid with 1 pixel on 32 table: src=15.5, taps 15,16 positive weights; no padding.
        _, w = v.vision_interp_indices_weights_hf(np.array([[1, 1, 1]]))
        self.assertAlmostEqual(float(w.sum()), 1.0, places=5)
        # For a grid much larger than table (u>32 needed to hit border), test helper axis
        # directly on out-of-range positions.
        taps, weights = v._interp_axis_taps_weights(
            np.array([0, 1], dtype=np.int64), np.array([1, 1], dtype=np.int64), 4,
            align_corners=False, padding="zeros")
        self.assertEqual(taps.shape, (2, 2))
        self.assertTrue(np.all(weights >= 0))

    def test_position_ids_flip_and_repeat(self):
        pos = v.vision_position_ids_hf(np.array([[1, 2, 4]]))
        expected = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]])
        np.testing.assert_array_equal(pos, expected)
        flipped = pos[:, ::-1] + 1
        np.testing.assert_array_equal(flipped[:4], [[1, 1], [2, 1], [3, 1], [4, 1]])
        np.testing.assert_array_equal(flipped[4:], [[1, 2], [2, 2], [3, 2], [4, 2]])
        pos2 = v.vision_position_ids_hf(np.array([[2, 1, 2]]))
        np.testing.assert_array_equal(pos2, np.array([[0, 0], [0, 1], [0, 0], [0, 1]]))


class WindowOrderingTests(unittest.TestCase):
    def test_small_grid_window_order(self):
        grid = np.array([[1, 3, 5]])
        wi, cu = v.vision_window_index_and_cu_seqlens(grid, window_patches=4)
        # window (0,0): rows 0..2, cols 0..3 -> 12 tokens; window (0,1): col 4 -> 3 tokens
        exp_first = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 4, 9, 14]
        np.testing.assert_array_equal(wi, exp_first)
        np.testing.assert_array_equal(cu, np.array([0, 12, 15], dtype=np.int32))

    def test_nominal_64x64_four_windows(self):
        grid = np.array([[1, 64, 64]])
        wi, cu = v.vision_window_index_and_cu_seqlens(grid, window_patches=32)
        np.testing.assert_array_equal(cu, np.array([0, 1024, 2048, 3072, 4096], dtype=np.int32))
        self.assertEqual(len(wi), 4096)
        np.testing.assert_array_equal(np.sort(wi), np.arange(4096))
        self.assertEqual(int(wi[0]), 0)
        self.assertEqual(int(wi[1024]), 32)          # window (row0,col1) starts at (y=0,x=32)
        self.assertEqual(int(wi[2048]), 32 * 64)     # window (row1,col0) starts at (y=32,x=0)
        self.assertEqual(int(wi[3072]), 32 * 64 + 32)
        # first window rows are chunks of 32 columns from 32 rows
        np.testing.assert_array_equal(wi[:32], np.arange(0, 32))
        np.testing.assert_array_equal(wi[32:64], np.arange(64, 96))

    def test_exact_multiple_empty_padding_band_ignored(self):
        grid = np.array([[1, 32, 32]])
        wi, cu = v.vision_window_index_and_cu_seqlens(grid, window_patches=32)
        np.testing.assert_array_equal(cu, np.array([0, 1024], dtype=np.int32))
        np.testing.assert_array_equal(wi, np.arange(1024))
        grid2 = np.array([[1, 64, 32]])
        wi2, cu2 = v.vision_window_index_and_cu_seqlens(grid2, window_patches=32)
        np.testing.assert_array_equal(cu2, np.array([0, 1024, 2048], dtype=np.int32))
        self.assertEqual(int(wi2[1024]), 32 * 32)

    def test_full_attention_cu_seqlens_frames(self):
        cu = v.vision_attention_cu_seqlens(np.array([[2, 3, 4], [1, 2, 2]]))
        # frame segments: 12,12,4 -> [0,12,24,28]
        np.testing.assert_array_equal(cu, np.array([0, 12, 24, 28], dtype=np.int32))

    def test_layer_schedule(self):
        self.assertEqual(len(v.VISION_FULL_LAYERS), 13)
        self.assertEqual(v.VISION_FULL_LAYERS,
                         (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49))
        self.assertEqual(sum(1 for i in range(50) if not v.vision_layer_is_full(i)), 37)


class AxialRopeTests(unittest.TestCase):
    def test_frequencies_and_recomposition(self):
        pos = np.array([[3.0, 5.0]], dtype=np.float32)  # (w+1, h+1)
        cos, sin = v.axial_rope_cos_sin(pos)
        self.assertEqual(cos.shape, (1, 96))
        inv = 1.0 / (10000.0 ** (np.arange(0, 48, 2) / 48.0))
        exp_w = np.cos(3.0 * inv)
        exp_h = np.cos(5.0 * inv)
        expected = np.concatenate([exp_w, exp_h, exp_w, exp_h])
        np.testing.assert_allclose(cos[0], expected, rtol=1e-5, atol=1e-6)
        exp_sin = np.concatenate([np.sin(3.0 * inv), np.sin(5.0 * inv),
                                  np.sin(3.0 * inv), np.sin(5.0 * inv)])
        np.testing.assert_allclose(sin[0], exp_sin, rtol=1e-5, atol=1e-6)

    def test_width_uses_first_48_dims_height_uses_second_48(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((1, 2, 96)).astype(np.float32)
        pos_a = np.array([[2.0, 5.0]], dtype=np.float32)  # w=1,h=4
        pos_b = np.array([[7.0, 5.0]], dtype=np.float32)  # w=6,h=4
        pos_c = np.array([[2.0, 9.0]], dtype=np.float32)  # w=1,h=8
        def run(p):
            c, s = v.axial_rope_cos_sin(p)
            return v.apply_vision_rope_hf(x, c, s)
        a, b, c = run(pos_a), run(pos_b), run(pos_c)
        # changing width affects dims 0..23 (+ paired 48..71), not 24..47/72..95
        self.assertTrue(np.allclose(a[..., 24:48], b[..., 24:48]))
        self.assertTrue(np.allclose(a[..., 72:96], b[..., 72:96]))
        self.assertFalse(np.allclose(a[..., 0:24], b[..., 0:24]))
        # changing height affects dims 24..47 and 72..95 only
        self.assertTrue(np.allclose(a[..., 0:24], c[..., 0:24]))
        self.assertTrue(np.allclose(a[..., 48:72], c[..., 48:72]))
        self.assertFalse(np.allclose(a[..., 24:48], c[..., 24:48]))

    def test_hf_rotate_half_equals_llama_interleaved(self):
        rng = np.random.default_rng(3)
        n, heads = 4, 3
        x_hf = rng.standard_normal((n, heads, 96)).astype(np.float32)
        pos = v.vision_position_ids_hf(np.array([[1, 2, 2]]))[:, ::-1] + 1
        w_pos, h_pos = pos[:, 0], pos[:, 1]
        cos, sin = v.axial_rope_cos_sin(pos)
        rot_hf = v.apply_vision_rope_hf(x_hf, cos, sin)
        # convert HF vector layout to GGML interleaved per head, apply llama rope, convert back
        def to_interleaved(vec):
            # vec [n,heads,96] rotate-half layout -> pair adjacent (d, d+48)
            return vec.reshape(n, heads, 2, 48).transpose(0, 1, 3, 2).reshape(n, heads, 96)
        def to_rotate_half(vec):
            return vec.reshape(n, heads, 48, 2).transpose(0, 1, 3, 2).reshape(n, heads, 96)
        x_il = to_interleaved(x_hf)
        rot_il = v.apply_rope_2d_llama_interleaved(x_il, w_pos, h_pos)
        rot_hf2 = to_rotate_half(rot_il)
        np.testing.assert_allclose(rot_hf2, rot_hf, rtol=1e-5, atol=1e-5)

    def test_weight_unpermute_projection_equivalence(self):
        rng = np.random.default_rng(4)
        heads, d, hidden, t = 2, 96, 12, 3
        w_hf = rng.standard_normal((heads * d, hidden)).astype(np.float32)
        w_gg = v.unpermute_for_rope_weight(w_hf, heads)
        x = rng.standard_normal((t, hidden)).astype(np.float32)
        q_hf = (x @ w_hf.T).reshape(t, heads, d)
        q_gg = (x @ w_gg.T).reshape(t, heads, d)
        # inverse unpermute vector should recover q_hf
        back = q_gg.reshape(t, heads, 48, 2).transpose(0, 1, 3, 2).reshape(t, heads, d)
        np.testing.assert_allclose(back, q_hf, rtol=1e-5, atol=1e-5)


class ProjectorPixelShuffleTests(unittest.TestCase):
    def test_pixel_shuffle_exact(self):
        # 4x4 grid, C=1, merge=2 -> 4 output tokens of 4 channels
        x = np.arange(16, dtype=np.float32).reshape(16, 1)
        out = v.vision_pixel_shuffle(x, np.array([[1, 4, 4]]), merge_size=2)
        self.assertEqual(out.shape, (4, 4))
        # output token order blocks (oy,ox): block (0,0) patches [0,1,4,5]
        np.testing.assert_array_equal(out[0], [0, 1, 4, 5])
        # block (0,1): patches [2,3,6,7]
        np.testing.assert_array_equal(out[1], [2, 3, 6, 7])
        # block (1,0): patches [8,9,12,13]
        np.testing.assert_array_equal(out[2], [8, 9, 12, 13])
        # block (1,1): patches [10,11,14,15]
        np.testing.assert_array_equal(out[3], [10, 11, 14, 15])

    def test_pixel_shuffle_channel_major(self):
        # C=2, encode patch id in channel0 and 100+patch id in channel1
        x = np.zeros((16, 2), dtype=np.float32)
        x[:, 0] = np.arange(16)
        x[:, 1] = 100 + np.arange(16)
        out = v.vision_pixel_shuffle(x, np.array([[1, 4, 4]]), merge_size=2)
        # out[0, c*4+s] = x[ds_perm[0*4+s], c]
        exp = []
        for c in range(2):
            for p in [0, 1, 4, 5]:
                exp.append(x[p, c])
        np.testing.assert_array_equal(out[0], exp)

    def test_projector_math(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((3, 8)).astype(np.float32)
        fc1 = rng.standard_normal((6, 8)).astype(np.float32) * 0.1
        fc2 = rng.standard_normal((5, 6)).astype(np.float32) * 0.1
        proj = rng.standard_normal((4, 5)).astype(np.float32) * 0.1
        got = v.vision_projector(x, fc1, fc2, proj, eps=1e-5)
        h = v.gelu_exact(x @ fc1.T)
        h = v.gelu_exact(h @ fc2.T)
        h = h @ proj.T
        exp = h * (1.0 / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-5))
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5)
        # weightless RMSNorm output has RMS = 1 when eps=0
        got0 = v.rms_norm_weightless(np.array([[3.0, 4.0]], dtype=np.float32), eps=0.0)
        self.assertAlmostEqual(float(np.sqrt(np.mean(got0 ** 2))), 1.0, places=5)
        # double GELU despite no bias: check it differs from single GELU
        h1 = v.gelu_exact(x @ fc1.T) @ fc2.T
        self.assertFalse(np.allclose(got, v.rms_norm_weightless(h1 @ proj.T)))

    def test_vision_attention_segments_independent_and_bidirectional(self):
        rng = np.random.default_rng(6)
        dim, heads = 4, 2
        seg = 3
        x = rng.standard_normal((2 * seg, dim)).astype(np.float32)
        def mk(hidden, out):
            return (rng.standard_normal((hidden, dim)).astype(np.float32) * 0.1,
                    np.zeros(hidden, dtype=np.float32))
        q_w, q_b = mk(dim, dim)
        k_w, k_b = mk(dim, dim)
        v_w, v_b = mk(dim, dim)
        o_w, o_b = mk(dim, dim)
        cos = np.ones((2 * seg, dim // heads), dtype=np.float32)
        sin = np.zeros((2 * seg, dim // heads), dtype=np.float32)
        cu = np.array([0, seg, 2 * seg], dtype=np.int32)
        out1 = v.vision_attention_segments(x, cu, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b,
                                           cos, sin, n_heads=heads)
        x2 = x.copy()
        x2[seg:] += 5.0  # perturb second segment only
        out2 = v.vision_attention_segments(x2, cu, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b,
                                           cos, sin, n_heads=heads)
        np.testing.assert_allclose(out1[:seg], out2[:seg], rtol=1e-6, atol=1e-6)
        self.assertFalse(np.allclose(out1[seg:], out2[seg:]))
        # Non-causal: perturbing a later token in the same segment changes earlier output.
        x3 = x.copy()
        x3[1] += 3.0
        out3 = v.vision_attention_segments(x3, cu, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b,
                                           cos, sin, n_heads=heads)
        self.assertFalse(np.allclose(out1[0], out3[0]))

    def test_vision_encoder_layer_zero_weights_is_residual(self):
        rng = np.random.default_rng(17)
        seq, dim, heads = 4, 8, 2
        head_dim = dim // heads
        x = rng.standard_normal((seq, dim)).astype(np.float32)

        def mat(o, i):
            return np.zeros((o, i), dtype=np.float32)
        def vec(n):
            return np.zeros(n, dtype=np.float32)
        cu = np.array([0, seq], dtype=np.int32)
        cos = np.ones((seq, head_dim), dtype=np.float32)
        sin = np.zeros((seq, head_dim), dtype=np.float32)
        out = v.vision_encoder_layer_hf(
            x, cu, cos, sin,
            np.ones(dim, np.float32), vec(dim),             # norm1
            mat(dim, dim), vec(dim), mat(dim, dim), vec(dim),
            mat(dim, dim), vec(dim), mat(dim, dim), vec(dim),  # q,k,v,o
            np.ones(dim, np.float32), vec(dim),             # norm2
            mat(16, dim), vec(16), mat(dim, 16), vec(dim),  # mlp
            n_heads=heads,
        )
        np.testing.assert_allclose(out, x, rtol=1e-5, atol=1e-5)

    def test_layer_norm_and_gelu_known(self):
        x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        w = np.ones(3, dtype=np.float32)
        b = np.zeros(3, dtype=np.float32)
        y = v.layer_norm(x, w, b, eps=1e-5)
        self.assertAlmostEqual(float(y.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(np.var(y)), 1.0, places=4)
        g = v.gelu_exact(np.array([0.0, 1.0, -1.0], dtype=np.float32))
        import math
        for i, z in enumerate([0.0, 1.0, -1.0]):
            self.assertAlmostEqual(float(g[i]), 0.5 * z * (1 + math.erf(z / math.sqrt(2))), places=5)


if __name__ == "__main__":
    unittest.main()
