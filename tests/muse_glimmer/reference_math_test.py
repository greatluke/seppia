#!/usr/bin/env python3
"""Unit tests for tests/muse_glimmer/reference_math.py (CPU, numpy only)."""

import unittest

import numpy as np

import reference_math as rm


class RMSNormTests(unittest.TestCase):
    def test_rms_norm_known(self):
        out = rm.rms_norm([[3.0, 4.0]], eps=0.0)
        np.testing.assert_allclose(out, [[0.6 / 0.70710677 * 1.0, 0.8 / 0.70710677 * 1.0]], rtol=1e-5)
        # simple exact case: vector [1, 1] has RMS 1
        np.testing.assert_allclose(rm.rms_norm([[2.0, 2.0]], eps=0.0), [[1.0, 1.0]], rtol=1e-6)
        out_eps = rm.rms_norm([[3.0, 4.0]], eps=1e-5)
        expected = np.array([3.0, 4.0]) / np.sqrt(12.5 + 1e-5)
        np.testing.assert_allclose(out_eps[0], expected, rtol=1e-6)

    def test_rms_norm_weight_and_dtype(self):
        x = np.array([[1.0, -2.0], [0.5, 4.0]], dtype=np.float32)
        w = np.array([2.0, 0.5], dtype=np.float32)
        out = rm.rms_norm(x, w, eps=1e-6)
        self.assertEqual(out.dtype, np.float32)
        for row, got in zip(x, out):
            exp = row / np.sqrt(np.mean(row.astype(np.float64) ** 2) + 1e-6) * w
            np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-6)

    def test_centered_rms_norm(self):
        x = np.array([[1.0, 3.0, -2.0]], dtype=np.float32)
        w0 = np.array([0.5, -0.25, 1.0], dtype=np.float32)
        got = rm.centered_rms_norm(x, w0, eps=1e-8)
        exp = rm.rms_norm(x, 1.0 + w0, eps=1e-8)
        np.testing.assert_allclose(got, exp, rtol=1e-6)
        tiny = np.array([[0.0, 0.0, 1e-6]], dtype=np.float32)
        self.assertFalse(np.allclose(rm.centered_rms_norm(tiny, w0, 1e-8),
                                     rm.centered_rms_norm(tiny, w0, 1e-5), atol=1e-8))

    def test_layer_norm(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        w = np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float32)
        b = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32)
        out = rm.layer_norm(x, w, b, eps=1e-5)
        mean = x.mean(-1, keepdims=True)
        var = ((x - mean) ** 2).mean(-1, keepdims=True)
        exp = (x - mean) / np.sqrt(var + 1e-5) * w + b
        np.testing.assert_allclose(out, exp, rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(float(np.mean(((out - b) / w))), 0.0, places=5)


class QKNormAndRopeTests(unittest.TestCase):
    def test_qk_norm_scale_and_gguf_weights(self):
        rng = np.random.default_rng(7)
        q = rng.standard_normal((5, 4, 8)).astype(np.float32)
        k = rng.standard_normal((5, 2, 8)).astype(np.float32)
        qn, kn = rm.qk_norm(q, k)
        np.testing.assert_allclose(np.sqrt(np.mean(qn ** 2, axis=-1)), 3.87, rtol=1e-4)
        np.testing.assert_allclose(np.sqrt(np.mean(kn ** 2, axis=-1)), 1.0, rtol=1e-4)
        qg, kg = rm.qk_norm(q, k, q_norm_weight=np.full(8, 3.87, np.float32),
                            k_norm_weight=np.ones(8, np.float32))
        np.testing.assert_allclose(qg, qn, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(kg, kn, rtol=1e-5, atol=1e-5)

    def test_rope_hf_vs_interleaved_unpermute(self):
        rng = np.random.default_rng(11)
        heads, head_dim, hidden, t = 4, 8, 6, 5
        x = rng.standard_normal((t, hidden)).astype(np.float32)
        w_hf = rng.standard_normal((heads * head_dim, hidden)).astype(np.float32) * 0.1
        w_gguf = rm.unpermute_for_rope(w_hf, heads)
        q_hf = rm.dense(x, w_hf).reshape(t, heads, head_dim)
        q_gg = rm.dense(x, w_gguf).reshape(t, heads, head_dim)
        # unpermute turns each head [first half, second half] into interleaved pairs
        def deinterleave(v):
            return np.concatenate([v[..., 0::2], v[..., 1::2]], axis=-1)

        np.testing.assert_allclose(deinterleave(q_gg), q_hf, rtol=1e-5)
        pos = np.array([0, 1, 2, 7, 13, 100, 999, 4095][:t], dtype=np.float32)
        r_hf = rm.apply_rope_hf(q_hf, pos)
        r_gg = rm.apply_rope_interleaved(q_gg, pos)
        np.testing.assert_allclose(deinterleave(r_gg), r_hf, rtol=1e-5, atol=1e-5)
        # position 0 leaves q unchanged
        q0_hf = rm.apply_rope_hf(q_hf[:1], [0])
        np.testing.assert_allclose(q0_hf, q_hf[:1], rtol=1e-6)
        # angle check against explicit cos/sin for one head/dim
        theta, d, p = 500000.0, head_dim, 123
        ang = p / (theta ** (2 * np.arange(d // 2) / d))
        a, b = q_hf[0, 0, 0], q_hf[0, 0, d // 2]
        r = rm.apply_rope_hf(q_hf[:1], [p])[0, 0]
        np.testing.assert_allclose(r[0], a * np.cos(ang[0]) - b * np.sin(ang[0]), rtol=1e-5)
        np.testing.assert_allclose(r[d // 2], b * np.cos(ang[0]) + a * np.sin(ang[0]), rtol=1e-5)

    def test_sliding_mask_semantics(self):
        m = rm.causal_mask(5, window=3)
        exp = np.array([
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 1, 1],
        ], dtype=bool)
        np.testing.assert_array_equal(m, exp)
        np.testing.assert_array_equal(rm.causal_mask(4, None), np.tril(np.ones((4, 4), dtype=bool)))

    def test_local_vs_nope_and_layer_indices(self):
        w = rm.make_tiny_layer(hidden=16, inter=24, q_heads=4, kv_heads=1, head_dim=4, seed=3)
        rng = np.random.default_rng(5)
        x = rng.standard_normal((6, 16)).astype(np.float32)
        pos_a = np.arange(6, dtype=np.float32)
        pos_b = np.array([0, 5, 2, 9, 4, 20], dtype=np.float32)
        local_a = rm.decoder_layer(x, w, 0, pos_a)
        local_b = rm.decoder_layer(x, w, 0, pos_b)
        full_a = rm.decoder_layer(x, w, 3, pos_a)
        full_b = rm.decoder_layer(x, w, 3, pos_b)
        self.assertTrue(np.allclose(full_a, full_b, rtol=1e-5, atol=1e-5))
        self.assertFalse(np.allclose(local_a, local_b, atol=1e-4))

    def test_layer_schedule(self):
        sliding = [i for i in range(52) if rm.text_layer_is_sliding(i)]
        full = [i for i in range(52) if not rm.text_layer_is_sliding(i)]
        self.assertEqual(len(sliding), 39)
        self.assertEqual(full, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51])
        vfull = [i for i in range(50) if rm.vision_layer_is_full(i)]
        self.assertEqual(vfull, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49])
        self.assertEqual(50 - len(vfull), 37)


class AttentionAndLayerTests(unittest.TestCase):
    def test_gqa_matches_naive_loop(self):
        rng = np.random.default_rng(31)
        t, n_q, n_kv, d = 6, 4, 2, 5
        q = rng.standard_normal((t, n_q, d)).astype(np.float32) * 0.3
        k = rng.standard_normal((t, n_kv, d)).astype(np.float32) * 0.3
        v = rng.standard_normal((t, n_kv, d)).astype(np.float32) * 0.3
        mask = rm.causal_mask(t, 3)
        got = rm.gqa_attention(q, k, v, mask)
        rep = n_q // n_kv
        exp = np.zeros_like(got)
        for h in range(n_q):
            kh = h // rep
            for i in range(t):
                idx = np.where(mask[i])[0]
                scores = np.array([np.dot(q[i, h], k[j, kh]) / np.sqrt(d) for j in idx], dtype=np.float32)
                scores -= scores.max()
                w = np.exp(scores)
                w /= w.sum()
                exp[i, h] = sum(w[a] * v[j, kh] for a, j in enumerate(idx))
        np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-4)

    def test_gqa_single_token(self):
        q = np.ones((1, 4, 4), dtype=np.float32)
        k = np.ones((1, 1, 4), dtype=np.float32)
        v = np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32)
        out = rm.gqa_attention(q, k, v, np.ones((1, 1), dtype=bool))
        for h in range(4):
            np.testing.assert_allclose(out[0, h], v[0, 0])
        # scale cancels for single token but check softmax row sums implicitly

    def test_gate_and_swiglu_known(self):
        x = np.array([[1.0]], dtype=np.float32)
        gate_w = np.array([[1.0]], dtype=np.float32)
        up_w = np.array([[2.0]], dtype=np.float32)
        down_w = np.array([[3.0]], dtype=np.float32)
        out = rm.swiglu(x, gate_w, up_w, down_w)
        silu1 = 1.0 / (1.0 + np.exp(-1.0))
        np.testing.assert_allclose(out, [[3.0 * 2.0 * silu1]], rtol=1e-6)
        self.assertAlmostEqual(float(rm.silu(np.array([0.0]))[0]), 0.0)
        self.assertAlmostEqual(float(rm.silu(np.array([1.0]))[0]), 0.7310586, places=6)

    def test_attention_gate_is_sigmoid_of_pre_attn_norm_input(self):
        w = rm.make_tiny_layer(hidden=16, inter=24, q_heads=4, kv_heads=1, head_dim=4, seed=9)
        t = 4
        rng = np.random.default_rng(4)
        x_norm = rng.standard_normal((t, 16)).astype(np.float32)
        pos = np.arange(t, dtype=np.float32)
        w_id = dict(w); w_id["o_proj"] = np.eye(16, dtype=np.float32)
        w_id_nogate = dict(w_id); w_id_nogate["gate_proj"] = None
        got = rm.attention_output(x_norm, w_id, 3, pos)
        ungated = rm.attention_output(x_norm, w_id_nogate, 3, pos)
        gate = 1.0 / (1.0 + np.exp(-rm.dense(x_norm, w["gate_proj"])))
        np.testing.assert_allclose(got, ungated * gate, rtol=1e-5, atol=1e-5)
        # zero gate weights => sigmoid(0)=0.5 scales attn
        w0 = dict(w_id); w0["gate_proj"] = np.zeros_like(w["gate_proj"])
        np.testing.assert_allclose(rm.attention_output(x_norm, w0, 3, pos), 0.5 * ungated,
                                   rtol=1e-5, atol=1e-5)

    def test_centered_hf_equals_gguf_converted_decoder_layer(self):
        w = rm.make_tiny_layer(hidden=16, inter=24, q_heads=4, kv_heads=1, head_dim=4, seed=21)
        g = dict(w)
        for key in ("in_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm"):
            g[key] = (w[key] + 1.0).astype(np.float32)
        g["q_proj"] = rm.unpermute_for_rope(w["q_proj"], 4)
        g["k_proj"] = rm.unpermute_for_rope(w["k_proj"], 1)
        rng = np.random.default_rng(8)
        x = rng.standard_normal((7, 16)).astype(np.float32)
        pos = np.array([0, 1, 2, 10, 11, 50, 5000], dtype=np.float32)
        hf = rm.decoder_layer(x, w, 1, pos, centered_norms=True, use_hf_rope=True)
        gguf = rm.decoder_layer(x, g, 1, pos, centered_norms=False, use_hf_rope=False)
        np.testing.assert_allclose(hf, gguf, rtol=2e-5, atol=2e-5)
        # full/NoPE layer 3 also matches under conversion
        hf_full = rm.decoder_layer(x, w, 3, pos, centered_norms=True, use_hf_rope=True)
        gguf_full = rm.decoder_layer(x, g, 3, pos, centered_norms=False, use_hf_rope=False)
        np.testing.assert_allclose(hf_full, gguf_full, rtol=2e-5, atol=2e-5)

    def test_normed_embedding_and_logits(self):
        embed = np.array([[1.0, 1.0, 1.0, 1.0], [3.0, 0.0, 4.0, 0.0]], dtype=np.float32)
        out = rm.normed_embedding([1], embed, eps=0.0)
        np.testing.assert_allclose(out[0], np.array([3.0, 0.0, 4.0, 0.0]) / np.sqrt(6.25), rtol=1e-5)
        hidden = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        norm_w = np.ones(4, dtype=np.float32)
        lm_head = np.eye(4, dtype=np.float32) * 2.0
        raw = rm.rms_norm(hidden, norm_w) @ lm_head.T
        got = rm.final_logits(hidden, norm_w, lm_head, output_multiplier=0.25, softcap=20.0)
        exp = 20.0 * np.tanh(raw * 0.25 / 20.0)
        np.testing.assert_allclose(got, exp, rtol=1e-5)
        huge = rm.final_logits(hidden, norm_w, np.eye(4, dtype=np.float32) * 1e4,
                               output_multiplier=1.0, softcap=20.0)
        np.testing.assert_allclose(huge, 20.0, rtol=1e-5)


class VisionMathTests(unittest.TestCase):
    def test_gelu_exact_and_projector(self):
        self.assertAlmostEqual(float(rm.gelu_exact(np.array([0.0]))[0]), 0.0, places=6)
        self.assertAlmostEqual(float(rm.gelu_exact(np.array([1.0]))[0]), 0.8413447, places=5)
        rng = np.random.default_rng(2)
        x = rng.standard_normal((3, 8)).astype(np.float32)
        fc1 = (rng.standard_normal((16, 8)) * 0.1).astype(np.float32)
        fc2 = (rng.standard_normal((16, 16)) * 0.1).astype(np.float32)
        proj = (rng.standard_normal((6, 16)) * 0.1).astype(np.float32)
        got = rm.vision_projector(x, fc1, fc2, proj)
        h = rm.dense(x, fc1)
        h = rm.gelu_exact(h)
        h = rm.dense(h, fc2)
        h = rm.gelu_exact(h)
        h = rm.dense(h, proj)
        exp = rm.rms_norm(h, None, 1e-5)
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5)

    def test_pixel_shuffle_order(self):
        grid = np.arange(16, dtype=np.float32).reshape(16, 1)
        out = rm.vision_pixel_shuffle(grid, 2)
        self.assertEqual(out.shape, (4, 4))
        np.testing.assert_array_equal(
            out, np.array([[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
