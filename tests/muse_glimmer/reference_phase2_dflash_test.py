#!/usr/bin/env python3
"""Tests for phase-2 DFlash2 reference math (CPU, numpy only)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import reference_phase2_dflash as df


class ContextTapTests(unittest.TestCase):
    def test_tap_order_and_fc_norm(self):
        T = 2
        taps = [np.full((T, 3), float(i + 1), dtype=np.float32) for i in range(5)]
        cat = df.share_target_taps(taps)
        self.assertEqual(cat.shape, (T, 15))
        np.testing.assert_array_equal(cat[0], np.repeat(np.arange(1, 6), 3))
        fc = np.zeros((3, 15), dtype=np.float32)
        for j in range(3):
            fc[j, 3 * j:3 * j + 3] = 1.0
        norm_w = np.ones(3, dtype=np.float32)
        out = df.context_features(taps, fc, norm_w)
        # each output column = 3 * value; RMSNorm of [3,6,9] (scaled)
        raw = np.array([[3.0, 6.0, 9.0]], dtype=np.float32)
        exp = raw / np.sqrt(np.mean(raw * raw, axis=-1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(out[0], exp[0], rtol=1e-5, atol=1e-5)

    def test_gguf_target_layers_shift_and_aliases(self):
        self.assertEqual(df.DFLASH_TARGET_LAYER_IDS, (1, 13, 25, 37, 49))
        self.assertEqual(df.DFLASH_TARGET_LAYERS_GGUF,
                         tuple(i + 1 for i in df.DFLASH_TARGET_LAYER_IDS))
        self.assertEqual(df.GGUF_ALIASES["fc.weight"], "fc.weight")
        self.assertEqual(df.GGUF_ALIASES["hidden_norm.weight"], "enc.output_norm.weight")
        self.assertEqual(df.GGUF_ALIASES["norm.weight"], "output_norm.weight")
        self.assertEqual(df.GGUF_ALIASES["candidate_selector.hidden_projection.weight"],
                         "selector_hidden.weight")
        self.assertEqual(df.GGUF_ALIASES["candidate_selector.predecessor_codebook"],
                         "selector_predecessor.weight")
        self.assertEqual(df.GGUF_ALIASES["layers.{i}.attention_conv.base_kernel"].format(i=3),
                         "blk.3.attn_conv_base")
        self.assertEqual(
            df.GGUF_ALIASES["layers.{i}.mlp_conv.kernel_projection.weight"].format(i=4),
            "blk.4.ffn_conv_proj.weight")

    def test_rms_norm_weighted(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        w = np.array([2.0, 0.5], dtype=np.float32)
        got = df.rms_norm(x, w, eps=1e-5)
        exp = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w
        np.testing.assert_allclose(got, exp, rtol=1e-6)
        # not centered: weights are used directly, unlike target centered norms
        self.assertFalse(np.allclose(df.rms_norm(x, np.zeros(2, np.float32), 1e-5), got))


class ConvTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.H = 8
        self.k = 2
        self.group = 2
        self.groups = self.H // self.group
        self.T = 8
        self.block_size = 4
        self.x = rng.standard_normal((self.T, self.H)).astype(np.float32)
        self.base = rng.standard_normal((self.H, self.k, 2)).astype(np.float32) * 0.2
        self.proj_w = rng.standard_normal((2 * self.k * self.groups, self.H)).astype(np.float32) * 0.2

    def _manual_conv(self, x, delta, base, side):
        T, H = x.shape
        groups = H // self.group
        out = np.zeros_like(x)
        dyn = delta.reshape(T, groups, self.k, 2)
        for t in range(T):
            pos = t % self.block_size
            for h in range(H):
                g = h // self.group
                acc = 0.0
                for tap in range(self.k):
                    if pos < tap:
                        continue
                    w = base[h, tap, side] + dyn[t, g, tap, side]
                    acc += w * x[t - tap, h]
                out[t, h] = acc
        return out

    def test_conv_matches_manual_both_sides(self):
        for side in (0, 1):
            got = df.df2_conv_with_projection(
                self.x, self.proj_w, self.base, self.k, self.group, side, self.block_size)
            delta = self.x @ self.proj_w.T
            exp = self._manual_conv(self.x, delta, self.base, side)
            np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5)

    def test_conv_blocks_reset_and_do_not_cross(self):
        delta = np.zeros((self.T, 2 * self.k * self.groups), dtype=np.float32)
        out0 = df.df2_conv(self.x, delta, self.base, self.k, self.group, 0, self.block_size)
        x2 = self.x.copy()
        # perturb last token of block 0; block 1 must be unchanged
        x2[3] += 100.0
        out2 = df.df2_conv(x2, delta, self.base, self.k, self.group, 0, self.block_size)
        np.testing.assert_allclose(out0[4:], out2[4:], rtol=1e-6, atol=1e-6)
        # within block, token 1 uses token 0 (tap1) but token 0 ignores tap1 (pos0<1)
        x3 = self.x.copy()
        x3[3] -= 50.0
        out3 = df.df2_conv(x3, delta, self.base, self.k, self.group, 0, self.block_size)
        np.testing.assert_allclose(out0[4], out3[4], rtol=1e-6, atol=1e-6)
        self.assertFalse(np.allclose(out0[3], out3[3]))
        # token 0 output only depends on itself (tap 0)
        x4 = self.x.copy()
        x4[1] += 9.0
        out4 = df.df2_conv(x4, delta, self.base, self.k, self.group, 0, self.block_size)
        np.testing.assert_allclose(out0[0], out4[0], rtol=1e-6, atol=1e-6)

    def test_delta_layout_group_tap_side(self):
        # Isolate a single dynamic coefficient at (side=1, tap=1, group=3) for token 2.
        delta = np.zeros((self.T, 2 * self.k * self.groups), dtype=np.float32)
        groups = self.groups
        delta[2, 3 + groups * (1 + self.k * 1)] = 1.0
        base0 = np.zeros_like(self.base)
        x = np.zeros_like(self.x)
        x[1, :] = 2.0
        out = df.df2_conv(x, delta, base0, self.k, self.group, side=1, block_size=self.block_size)
        # group 3 covers hidden cols g*group_size .. +group_size-1 = 6,7; token2 taps token1
        np.testing.assert_allclose(out[2, :6], 0.0)
        np.testing.assert_allclose(out[2, 6:8], 2.0)
        np.testing.assert_allclose(out[1], 0.0)
        # same delta with side=0 should not see it
        out_s0 = df.df2_conv(x, delta, base0, self.k, self.group, side=0, block_size=self.block_size)
        np.testing.assert_allclose(out_s0, 0.0)

    def test_base_layout_hf_transpose(self):
        rng = np.random.default_rng(11)
        hf_base = rng.standard_normal((2, 2, self.H)).astype(np.float32)  # (side,tap,H)
        gguf_layout = np.transpose(hf_base, (2, 1, 0))  # (H,tap,side)
        delta = np.zeros((self.T, 2 * self.k * self.groups), dtype=np.float32)
        got = df.df2_conv(self.x, delta, gguf_layout, self.k, self.group, 1, self.block_size)
        exp = np.zeros_like(self.x)
        for t in range(self.T):
            pos = t % self.block_size
            if pos >= 1:
                exp[t] = hf_base[1, 1][None, :].reshape(-1) * self.x[t - 1]
            exp[t] += hf_base[1, 0] * self.x[t]
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5)

    def test_kernel_larger_than_block_size(self):
        x = np.ones((4, 4), dtype=np.float32)
        base = np.ones((4, 3, 2), dtype=np.float32)
        delta = np.zeros((4, 2 * 3 * 2), dtype=np.float32)
        out = df.df2_conv(x, delta, base, kernel_size=3, group_size=2, side=0, block_size=2)
        # n_taps = min(3, block_size=2): token pos0=1, pos1=2, resets per block
        np.testing.assert_allclose(out[0], 1.0)
        np.testing.assert_allclose(out[1], 2.0)
        np.testing.assert_allclose(out[2], 1.0)
        np.testing.assert_allclose(out[3], 2.0)


class AttentionTests(unittest.TestCase):
    def test_sliding_window_bidirectional_mask(self):
        q_pos = np.array([10, 11, 12])
        kv_pos = np.array([8, 9, 10, 11, 12])
        mask = df.df2_attention_mask(q_pos, kv_pos, sliding_window=2)
        # |q-kv| <= 2 inclusive, no causal directional restriction
        self.assertTrue(mask[0, 1])   # 10 vs 9 diff1
        self.assertTrue(mask[0, 2])   # diff0
        self.assertTrue(mask[0, 3])   # future key 11 diff1 (non-causal)
        self.assertTrue(mask[0, 0])   # 10-8=2 boundary inclusive
        mask1 = df.df2_attention_mask(q_pos, kv_pos, sliding_window=1)
        self.assertFalse(mask1[0, 0])  # 10 vs 8 diff2
        self.assertTrue(mask1[0, 3])   # 10 vs 11 diff1
        self.assertTrue(mask1[1, 3])   # 11 vs 11 diff0
        # no sliding window = full bidirectional
        full = df.df2_attention_mask(q_pos, kv_pos, sliding_window=None)
        self.assertTrue(np.all(full))
        # valid_kv mask respected
        v = np.array([True, False, True, True, True])
        m = df.df2_attention_mask(q_pos, kv_pos, sliding_window=None, valid_kv=v)
        self.assertFalse(m[0, 1])
        # default W=2048 permits 2049-token inclusive span: |diff| <= 2048
        m2 = df.df2_attention_mask(np.array([2048]), np.array([0, 4096, 4097]), sliding_window=2048)
        self.assertTrue(m2[0, 0])   # diff 2048 inclusive boundary
        self.assertTrue(m2[0, 1])   # diff 2048 other direction
        self.assertFalse(m2[0, 2])  # diff 2049 rejected

    def test_gqa_matches_naive_and_non_causal(self):
        rng = np.random.default_rng(12)
        tq, tk, hq, hkv, d = 3, 5, 4, 2, 3
        q = rng.standard_normal((tq, hq, d)).astype(np.float32)
        k = rng.standard_normal((tk, hkv, d)).astype(np.float32)
        v = rng.standard_normal((tk, hkv, d)).astype(np.float32)
        mask = np.ones((tq, tk), dtype=bool)
        got = df.gqa_attention(q, k, v, mask)
        rep = hq // hkv
        exp = np.zeros((tq, hq * d), dtype=np.float32)
        for qi in range(tq):
            for hi in range(hq):
                kh = hi // rep
                s = np.array([np.dot(q[qi, hi], k[ki, kh]) / math.sqrt(d) for ki in range(tk)],
                             dtype=np.float32)
                s -= s.max()
                p = np.exp(s)
                p /= p.sum()
                exp[qi, hi * d:(hi + 1) * d] = sum(p[ki] * v[ki, kh] for ki in range(tk))
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5)
        # Non-causal: q0 can see k1..; causal would ignore future keys
        mask_causal = np.tril(np.ones((tq, tk), dtype=bool))
        got_causal = df.gqa_attention(q, k, v, mask_causal)
        self.assertFalse(np.allclose(got[0], got_causal[0]))
        # Masking future keys for q0 must reproduce q0 row of causal result
        mask_q0 = np.ones((1, tk), dtype=bool)
        mask_q0[0, 1:] = False
        got_q0 = df.gqa_attention(q[:1], k, v, mask_q0)
        np.testing.assert_allclose(got_q0[0], got_causal[0], rtol=1e-5, atol=1e-5)

    def test_neox_rope_known_angles_and_layout(self):
        # rotate_half pairing: first half x1 and second half x2 -> [-x2, x1]
        x = np.ones((1, 1, 4), dtype=np.float32)
        x[0, 0, 1] = 2.0
        x[0, 0, 3] = 5.0
        pos = np.array([1], dtype=np.int64)
        got = df.neox_rope(x, pos, theta=10000.0, head_dim=4)
        inv0 = 1.0
        inv1 = 10000.0 ** (-2.0 / 4.0)  # 0.01
        # pair (dim0, dim2) angle inv0; pair (dim1, dim3) angle inv1
        c0, s0 = math.cos(inv0), math.sin(inv0)
        c1, s1 = math.cos(inv1), math.sin(inv1)
        exp = np.array([1 * c0 - 1 * s0, 2 * c1 - 5 * s1,
                        1 * s0 + 1 * c0, 5 * c1 + 2 * s1], dtype=np.float32)
        np.testing.assert_allclose(got[0, 0], exp, rtol=1e-5, atol=1e-6)
        # position 0 is identity
        got0 = df.neox_rope(x, np.array([0]), theta=10000.0, head_dim=4)
        np.testing.assert_allclose(got0, x, rtol=1e-6, atol=1e-6)

    def test_layer_synthetic_zero_weights_is_identity(self):
        rng = np.random.default_rng(13)
        H, block, hq, hkv, d = 8, 4, 2, 1, 4
        cfg = df.DFlashTinyConfig(hidden=H, heads=hq, kv_heads=hkv, head_dim=d, block_size=block)
        x = rng.standard_normal((block, H)).astype(np.float32)
        z = lambda *shape: np.zeros(shape, dtype=np.float32)
        weights = {
            "attn_norm": np.ones(H, np.float32), "ffn_norm": np.ones(H, np.float32),
            "conv_proj_attn": z(2 * 2 * (H // 2), H), "conv_base_attn": z(H, 2, 2),
            "conv_proj_ffn": z(2 * 2 * (H // 2), H), "conv_base_ffn": z(H, 2, 2),
            "q": z(hq * d, H), "k": z(hkv * d, H), "v": z(hkv * d, H), "o": z(H, hq * d),
            "q_norm": np.ones(d, np.float32), "k_norm": np.ones(d, np.float32),
            "gate": z(12, H), "up": z(12, H), "down": z(H, 12),
            "conv_kernel": 2, "conv_group": 2,
        }
        pos = np.arange(block, dtype=np.int64)
        out = df.df2_layer_synthetic(x, pos, weights, block_size=block, sliding_window=2048)
        np.testing.assert_allclose(out, x, rtol=1e-5, atol=1e-5)

    def test_layer_synthetic_context_kv_changes_output(self):
        rng = np.random.default_rng(14)
        H, block, hq, hkv, d = 8, 4, 2, 1, 4
        cfg = df.DFlashTinyConfig(hidden=H, heads=hq, kv_heads=hkv, head_dim=d, block_size=block)
        x = rng.standard_normal((block, H)).astype(np.float32)

        def mat(*shape):
            return (rng.standard_normal(shape) * 0.1).astype(np.float32)
        weights = {
            "attn_norm": np.ones(H, np.float32), "ffn_norm": np.ones(H, np.float32),
            "conv_proj_attn": mat(2 * 2 * (H // 2), H), "conv_base_attn": mat(H, 2, 2),
            "conv_proj_ffn": mat(2 * 2 * (H // 2), H), "conv_base_ffn": mat(H, 2, 2),
            "q": mat(hq * d, H), "k": mat(hkv * d, H), "v": mat(hkv * d, H), "o": mat(H, hq * d),
            "q_norm": np.ones(d, np.float32), "k_norm": np.ones(d, np.float32),
            "gate": mat(12, H), "up": mat(12, H), "down": mat(H, 12),
            "conv_kernel": 2, "conv_group": 2,
        }
        pos = np.arange(4, 8, dtype=np.int64)
        base_out = df.df2_layer_synthetic(x, pos, weights, block_size=block)
        ctx_k = rng.standard_normal((2, hkv * d)).astype(np.float32)
        ctx_v = rng.standard_normal((2, hkv * d)).astype(np.float32)
        w2 = dict(weights)
        w2.update({"k_ctx": ctx_k, "v_ctx": ctx_v, "ctx_positions": np.array([0, 1])})
        ctx_out = df.df2_layer_synthetic(x, pos, w2, block_size=block)
        self.assertFalse(np.allclose(base_out, ctx_out))
        # Context too far for the default SWA 2048 window is ignored (output equals base).
        w3 = dict(w2)
        w3.update({"k_ctx": ctx_k, "v_ctx": ctx_v * 1e3,
                   "ctx_positions": np.array([-5000, -5001])})
        out_far = df.df2_layer_synthetic(x, pos, w3, block_size=block,
                                         sliding_window=df.DFLASH_SLIDING_WINDOW)
        np.testing.assert_allclose(base_out, out_far, rtol=1e-5, atol=1e-5)


class SelectorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20)
        self.T = 4
        self.V = 12
        self.H = 8
        self.rank = 3
        self.top_k = 2
        self.logits = rng.standard_normal((self.T, self.V)).astype(np.float32)
        self.hidden = rng.standard_normal((self.T, self.H)).astype(np.float32)
        self.sel_h = rng.standard_normal((self.rank, self.H)).astype(np.float32) * 0.3
        self.pred_cb = rng.standard_normal((self.V, self.rank)).astype(np.float32) * 0.3
        self.succ_cb = rng.standard_normal((self.V, self.rank)).astype(np.float32) * 0.3
        self.anchor = 5

    def _manual_lattice(self, logits, hidden, sel_h, pred_cb, succ_cb, anchor, top_k):
        T, V = logits.shape
        rank = sel_h.shape[0]
        gate = hidden @ sel_h.T
        cands = np.zeros((T, top_k), dtype=np.int64)
        unary = np.zeros((T, top_k), dtype=np.float32)
        for t in range(T):
            order = np.lexsort((np.arange(V), -logits[t]))[:top_k]
            cands[t] = order
            unary[t] = logits[t, order]
        scores = np.zeros((T, top_k, top_k), dtype=np.float32)
        for i in range(1, T):
            for p in range(top_k):
                pid = anchor if i == 1 else cands[i - 1, p]
                for c in range(top_k):
                    cid = cands[i, c]
                    scores[i, p, c] = (unary[i, c] +
                                       np.dot(succ_cb[cid], gate[i] * pred_cb[pid]))
        return cands, unary, gate, scores

    def test_selector_lattice_matches_manual_and_layout(self):
        lat = df.selector_lattice(self.logits, self.hidden, self.sel_h,
                                  self.pred_cb, self.succ_cb, self.anchor,
                                  top_k=self.top_k)
        cands, unary, gate, scores = self._manual_lattice(
            self.logits, self.hidden, self.sel_h, self.pred_cb, self.succ_cb,
            self.anchor, self.top_k)
        np.testing.assert_array_equal(lat["candidates"], cands)
        np.testing.assert_allclose(lat["unary"], unary, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(lat["gate"], gate, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lat["scores"][1:], scores[1:], rtol=1e-5, atol=1e-5)
        # Row 1 is repeated across predecessor index p
        np.testing.assert_allclose(lat["scores"][1, 0], lat["scores"][1, 1])
        packed = lat["packed"]
        self.assertEqual(packed.shape, (self.T, self.H))
        np.testing.assert_allclose(packed[0], 0.0)
        row_used = self.top_k + self.top_k * self.top_k
        for i in range(1, self.T):
            np.testing.assert_array_equal(packed[i, :self.top_k], cands[i].astype(np.float32))
            np.testing.assert_allclose(packed[i, self.top_k:row_used],
                                       scores[i].reshape(-1), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(packed[i, row_used:], 0.0)
        self.assertEqual(row_used, 6)

    def test_selector_walk_greedy_uses_predecessor_index(self):
        # Build a fake lattice where transition at pos2 depends on predecessor index.
        T, top_k, H = 3, 2, 8
        packed = np.zeros((T, H), dtype=np.float32)
        packed[1, :2] = [10, 20]           # candidates at pos1
        packed[1, 2:6] = [1.0, 9.0, 1.0, 9.0]  # argmax idx 1 -> token 20
        packed[2, :2] = [30, 40]
        # pos2 scores: predecessor 0 -> [8, 1], predecessor 1 -> [0.5, 7]
        packed[2, 2:6] = [8.0, 1.0, 0.5, 7.0]
        res = df.selector_walk(packed, top_k=2)
        self.assertEqual([r["token"] for r in res], [20, 40])
        self.assertEqual(res[0]["position"], 1)
        # If pos1 chooses idx0, pos2 should choose idx0 token 30 instead.
        packed2 = packed.copy()
        packed2[1, 2:6] = [9.0, 1.0, 9.0, 1.0]  # idx 0 -> token 10
        res2 = df.selector_walk(packed2, top_k=2)
        self.assertEqual([r["token"] for r in res2], [10, 30])

    def test_selector_walk_probabilistic_and_pmin(self):
        T, top_k, H = 2, 2, 8
        packed = np.zeros((T, H), dtype=np.float32)
        packed[1, :2] = [10, 20]
        packed[1, 2:6] = [0.0, 100.0] * 2
        # deterministic highest is idx 1 -> token 20
        res = df.selector_walk(packed, top_k=2, probabilistic=True, temp=1.0,
                               rng=np.random.default_rng(0))
        self.assertEqual([r["token"] for r in res], [20])
        self.assertAlmostEqual(res[0]["prob"], 1.0, places=6)
        # equal scores -> prob 0.5; p_min 0.9 breaks before emitting
        packed_eq = packed.copy()
        packed_eq[1, 2:6] = [0.0, 0.0] * 2
        res_break = df.selector_walk(packed_eq, top_k=2, probabilistic=True, temp=1.0,
                                     p_min=0.9, rng=np.random.default_rng(0))
        self.assertEqual(res_break, [])
        res_keep = df.selector_walk(packed_eq, top_k=2, probabilistic=True, temp=1.0,
                                    p_min=0.4, rng=np.random.default_rng(0))
        self.assertEqual(len(res_keep), 1)
        self.assertAlmostEqual(res_keep[0]["prob"], 0.5, places=6)

    def test_defaults_are_raw_logits_and_target_scale_differs(self):
        lat = df.selector_lattice(self.logits, self.hidden, self.sel_h,
                                  self.pred_cb, self.succ_cb, self.anchor,
                                  top_k=self.top_k)
        # Explicitly passing the target model's output_multiplier/softcap changes
        # unary logits and therefore selector scores (unary is added linearly).
        lat_scaled = df.selector_lattice(self.logits, self.hidden, self.sel_h,
                                         self.pred_cb, self.succ_cb, self.anchor,
                                         top_k=self.top_k, output_multiplier=0.19611613513818404,
                                         softcap=20.0, post_softcap=False)
        self.assertFalse(np.allclose(lat["scores"], lat_scaled["scores"]))
        # Raw top1 ids from logits
        top1 = np.argmax(self.logits[1:], axis=-1)
        for i, tid in enumerate(top1, start=1):
            self.assertEqual(int(lat["candidates"][i, 0]), int(tid))
        # Pre-scale/softcap formula check on unary row 1:
        mult = 0.19611613513818404
        z = self.logits[1] * mult
        z = 20.0 * np.tanh(z / 20.0)
        order = np.lexsort((np.arange(self.V), -z))[: self.top_k]
        np.testing.assert_allclose(lat_scaled["unary"][1], z[order], rtol=1e-5, atol=1e-6)
        # Post softcap applies cap*tanh(total/cap) AFTER adding unary in llama.cpp
        lat_post = df.selector_lattice(self.logits, self.hidden, self.sel_h,
                                       self.pred_cb, self.succ_cb, self.anchor,
                                       top_k=self.top_k, softcap=5.0, post_softcap=True)
        raw = lat["scores"][1]
        np.testing.assert_allclose(lat_post["scores"][1],
                                   5.0 * np.tanh(raw / 5.0), rtol=1e-5, atol=1e-5)

    def test_no_softcap_when_cap_zero_even_post_flag(self):
        lat = df.selector_lattice(self.logits, self.hidden, self.sel_h,
                                  self.pred_cb, self.succ_cb, self.anchor,
                                  top_k=self.top_k)
        lat2 = df.selector_lattice(self.logits, self.hidden, self.sel_h,
                                   self.pred_cb, self.succ_cb, self.anchor,
                                   top_k=self.top_k, softcap=0.0, post_softcap=True)
        np.testing.assert_allclose(lat["packed"], lat2["packed"])


if __name__ == "__main__":
    unittest.main()
