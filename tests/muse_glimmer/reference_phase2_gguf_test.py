#!/usr/bin/env python3
"""Phase-2 real-artifact metadata/tensor-layout checks for vision (mmproj) + DFlash2.

Synthetic tests always run.  Real-artifact tests are skipped unless the local
GGUF files exist at MUSE_GLIMMER_MODEL_DIR (default
/mnt/avd/seppia/models/muse-glimmer).  Only metadata/F32 small tensors are read;
no large tensors are loaded.
"""

from __future__ import annotations

import json
import math
import os
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import reference_gguf as rg

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "docs" / "muse_glimmer" / "reference_artifacts"
DEFAULT_MODEL_DIR = Path("/mnt/avd/seppia/models/muse-glimmer")
MMPROJ_NAME = "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
DFLASH_NAME = "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

# ggml block element count and block byte size (ggml-quants.h)
QUANT_BLOCKS = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36), "Q2_K": (256, 84), "Q3_K": (256, 110),
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "Q8_K": (256, 292), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
}


def model_dir() -> Path:
    return Path(os.environ.get("MUSE_GLIMMER_MODEL_DIR", str(DEFAULT_MODEL_DIR)))


def tensor_nbytes(t) -> int:
    numel = 1
    for d in t.shape:
        numel *= d
    blk, sz = QUANT_BLOCKS[t.type_name]
    assert numel % blk == 0, (t.name, t.shape, t.type_name)
    return numel // blk * sz


class SyntheticQuantLayoutTests(unittest.TestCase):
    def test_quant_block_size_table_known(self):
        self.assertEqual(QUANT_BLOCKS["Q4_1"], (32, 20))
        self.assertEqual(QUANT_BLOCKS["Q8_0"], (32, 34))
        self.assertEqual(QUANT_BLOCKS["Q4_K"], (256, 144))
        self.assertEqual(QUANT_BLOCKS["BF16"], (1, 2))
        self.assertEqual(QUANT_BLOCKS["F32"], (1, 4))


@unittest.skipUnless((model_dir() / MMPROJ_NAME).exists() and (model_dir() / DFLASH_NAME).exists(),
                     "local Muse-Glimmer mmproj/dflash GGUF artifacts not present")
class RealPhase2ArtifactsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = model_dir()
        cls.mm = rg.parse_gguf(cls.dir / MMPROJ_NAME)
        cls.df = rg.parse_gguf(cls.dir / DFLASH_NAME)
        cls.assistant = json.loads((ARTIFACTS / "assistant" / "config.json").read_text())

    # ---------------- vision mmproj ----------------
    def test_mmproj_metadata(self):
        f = self.mm.fields
        self.assertEqual(f["general.architecture"], "clip")
        self.assertEqual(f["general.type"], "mmproj")
        self.assertEqual(f["clip.vision.projector_type"], "muse-glimmer-1.5")
        self.assertEqual(f["clip.vision.projection_dim"], 6656)
        self.assertEqual(f["clip.vision.image_size"], 896)
        self.assertEqual(f["clip.vision.patch_size"], 14)
        self.assertEqual(f["clip.vision.embedding_length"], 1536)
        self.assertEqual(f["clip.vision.feed_forward_length"], 8960)
        self.assertEqual(f["clip.vision.block_count"], 50)
        self.assertEqual(f["clip.vision.attention.head_count"], 16)
        self.assertEqual(f["clip.vision.spatial_merge_size"], 2)
        self.assertEqual(f["clip.vision.image_mean"], [0.5, 0.5, 0.5])
        self.assertEqual(f["clip.vision.image_std"], [0.5, 0.5, 0.5])
        self.assertAlmostEqual(f["clip.vision.attention.layer_norm_epsilon"], 1e-5, places=7)
        self.assertNotIn("clip.vision.video_compression_ratio", f)

    def test_mmproj_exact_tensor_inventory(self):
        self.assertEqual(len(self.mm.tensors), 810)
        types = Counter(t.type_name for t in self.mm.tensors)
        self.assertEqual(types, Counter({"F32": 507, "Q4_1": 200, "Q8_0": 100, "BF16": 3}))
        non_layer = {
            "v.patch_embd.weight": ([14, 14, 3, 1536], "F32"),
            "v.patch_embd.weight.1": ([14, 14, 3, 1536], "F32"),
            "v.position_embd.weight": ([1536, 1024], "F32"),
            "v.pre_ln.weight": ([1536], "F32"),
            "v.pre_ln.bias": ([1536], "F32"),
            "v.post_ln.weight": ([1536], "F32"),
            "v.post_ln.bias": ([1536], "F32"),
            "mm.0.weight": ([6144, 4096], "BF16"),
            "mm.1.weight": ([4096, 4096], "BF16"),
            "mm.2.weight": ([4096, 6656], "BF16"),
        }
        names = [t.name for t in self.mm.tensors]
        self.assertEqual(len(names), len(set(names)))
        for t in self.mm.tensors:
            if t.name.startswith("v.blk."):
                continue
            self.assertIn(t.name, non_layer)
            self.assertEqual((t.shape, t.type_name), non_layer[t.name], t.name)
        # exactly 50 layers * 16 tensors
        blk_names = [n for n in names if n.startswith("v.blk.")]
        self.assertEqual(len(blk_names), 800)
        expected_layer = {
            "ln1.weight": ([1536], "F32"), "ln1.bias": ([1536], "F32"),
            "ln2.weight": ([1536], "F32"), "ln2.bias": ([1536], "F32"),
            "attn_q.weight": ([1536, 1536], "Q4_1"), "attn_q.bias": ([1536], "F32"),
            "attn_k.weight": ([1536, 1536], "Q4_1"), "attn_k.bias": ([1536], "F32"),
            "attn_v.weight": ([1536, 1536], "Q8_0"), "attn_v.bias": ([1536], "F32"),
            "attn_out.weight": ([1536, 1536], "Q4_1"), "attn_out.bias": ([1536], "F32"),
            "ffn_up.weight": ([1536, 8960], "Q4_1"), "ffn_up.bias": ([8960], "F32"),
            "ffn_down.weight": ([8960, 1536], "Q8_0"), "ffn_down.bias": ([1536], "F32"),
        }
        for i in range(50):
            for suf, (shape, typ) in expected_layer.items():
                t = self.mm.tensor(f"v.blk.{i}.{suf}")
                self.assertEqual(t.shape, shape, t.name)
                self.assertEqual(t.type_name, typ, t.name)

    def test_mmproj_nonlayer_f32_values_are_finite(self):
        for name in ("v.pre_ln.weight", "v.post_ln.weight", "v.position_embd.weight"):
            vals = np.asarray(self.mm.read_f32(name), dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(vals)), name)
            self.assertGreater(float(np.std(vals)), 0.0, name)

    def test_mmproj_offsets_and_file_size(self):
        self._assert_file_layout(self.dir / MMPROJ_NAME, self.mm, expect_size=1664293824)

    # ---------------- DFlash2 ----------------
    def test_dflash_metadata(self):
        f = self.df.fields
        self.assertEqual(f["general.architecture"], "dflash")
        self.assertEqual(f["dflash.block_count"], 5)
        self.assertEqual(f["dflash.context_length"], 1048576)
        self.assertEqual(f["dflash.embedding_length"], 6656)
        self.assertEqual(f["dflash.feed_forward_length"], 19968)
        self.assertEqual(f["dflash.attention.head_count"], 32)
        self.assertEqual(f["dflash.attention.head_count_kv"], 8)
        self.assertEqual(f["dflash.attention.key_length"], 128)
        self.assertEqual(f["dflash.attention.value_length"], 128)
        self.assertFalse(f["dflash.attention.causal"])
        self.assertAlmostEqual(f["dflash.rope.freq_base"], 500000.0, places=3)
        self.assertAlmostEqual(f["dflash.attention.layer_norm_rms_epsilon"], 1e-5, places=7)
        self.assertEqual(f["dflash.attention.sliding_window"], 2048)
        self.assertEqual(f["dflash.attention.sliding_window_pattern"], [True] * 5)
        self.assertEqual(f["dflash.block_size"], 16)
        self.assertEqual(f["dflash.conv_kernel_size"], 2)
        self.assertEqual(f["dflash.conv_group_size"], 16)
        self.assertEqual(f["dflash.selector_rank"], 256)
        self.assertEqual(f["dflash.selector_top_k"], 16)
        self.assertEqual(f["dflash.target_layers"], [2, 14, 26, 38, 50])
        self.assertEqual(f["tokenizer.ggml.mask_token_id"], 201818)
        # Resolved selector scaling question: none of these metadata keys exist.
        for absent in ("dflash.logit_scale", "dflash.final_logit_softcapping",
                       "dflash.selector_softcap_mode", "dflash.selector_softcap_after_correction",
                       "dflash.vocab_size", "dflash.qk_scale_factor"):
            self.assertNotIn(absent, f)

    def test_dflash_exact_tensor_inventory(self):
        self.assertEqual(len(self.df.tensors), 81)
        types = Counter(t.type_name for t in self.df.tensors)
        self.assertEqual(types, Counter({"Q4_K": 36, "F32": 32, "BF16": 13}))
        top = {
            "selector_hidden.weight": ([6656, 256], "BF16"),
            "selector_predecessor.weight": ([256, 202048], "BF16"),
            "selector_successor.weight": ([256, 202048], "BF16"),
            "fc.weight": ([33280, 6656], "Q4_K"),
            "enc.output_norm.weight": ([6656], "F32"),
            "output_norm.weight": ([6656], "F32"),
        }
        names = [t.name for t in self.df.tensors]
        self.assertEqual(len(names), len(set(names)))
        for name, (shape, typ) in top.items():
            t = self.df.tensor(name)
            self.assertEqual((t.shape, t.type_name), (shape, typ), name)
        expected_layer = {
            "attn_conv_base": ([6656, 2, 2], "F32"),
            "attn_conv_proj.weight": ([6656, 1664], "BF16"),
            "attn_norm.weight": ([6656], "F32"),
            "ffn_down.weight": ([19968, 6656], "Q4_K"),
            "ffn_gate.weight": ([6656, 19968], "Q4_K"),
            "ffn_up.weight": ([6656, 19968], "Q4_K"),
            "ffn_conv_base": ([6656, 2, 2], "F32"),
            "ffn_conv_proj.weight": ([6656, 1664], "BF16"),
            "ffn_norm.weight": ([6656], "F32"),
            "attn_k_norm.weight": ([128], "F32"),
            "attn_k.weight": ([6656, 1024], "Q4_K"),
            "attn_output.weight": ([4096, 6656], "Q4_K"),
            "attn_q_norm.weight": ([128], "F32"),
            "attn_q.weight": ([6656, 4096], "Q4_K"),
            "attn_v.weight": ([6656, 1024], "Q4_K"),
        }
        for i in range(5):
            for suf, (shape, typ) in expected_layer.items():
                t = self.df.tensor(f"blk.{i}.{suf}")
                self.assertEqual((t.shape, t.type_name), (shape, typ), t.name)
        # no drafter embed/lm_head inside GGUF
        for absent in ("token_embd.weight", "output.weight", "output_norm.weight.1"):
            if absent in names:
                self.fail(f"unexpected tensor {absent}")
        self.assertNotIn("token_embd.weight", names)
        self.assertNotIn("output.weight", names)

    def test_dflash_qk_norms_are_learned_not_constant(self):
        for i in range(5):
            for name in (f"blk.{i}.attn_q_norm.weight", f"blk.{i}.attn_k_norm.weight"):
                vals = np.asarray(self.df.read_f32(name), dtype=np.float32)
                self.assertEqual(vals.shape, (128,))
                self.assertGreater(float(np.std(vals)), 0.05, name)
                self.assertFalse(np.allclose(vals, vals[0]), name)

    def test_dflash_offsets_and_file_size(self):
        self._assert_file_layout(self.dir / DFLASH_NAME, self.df, expect_size=1883987232)

    def test_assistant_config_resolves_structure(self):
        a = self.assistant
        self.assertEqual(a["architectures"], ["DFlash2DraftModel"])
        self.assertEqual(a["model_type"], "qwen3")
        self.assertEqual(a["hidden_size"], 6656)
        self.assertEqual(a["intermediate_size"], 19968)
        self.assertEqual(a["num_hidden_layers"], 5)
        self.assertEqual(a["num_attention_heads"], 32)
        self.assertEqual(a["num_key_value_heads"], 8)
        self.assertEqual(a["head_dim"], 128)
        self.assertEqual(a["vocab_size"], 202048)
        self.assertFalse(a["is_causal"])
        self.assertEqual(a["num_target_layers"], 52)
        self.assertAlmostEqual(a["rms_norm_eps"], 1e-5, places=7)
        self.assertEqual(a["rope_parameters"], {"rope_theta": 500000.0, "rope_type": "default"})
        self.assertEqual(a["sliding_window"], 2048)
        self.assertTrue(a["use_sliding_window"])
        self.assertEqual(a["layer_types"], ["sliding_attention"] * 5)
        self.assertEqual(a["hidden_act"], "silu")
        self.assertFalse(a["attention_bias"])
        self.assertFalse(a["tie_word_embeddings"])
        self.assertFalse(a["use_cache"])
        d = a["dflash_config"]
        self.assertEqual(d["block_size"], 16)
        self.assertEqual(d["mask_token_id"], 201818)
        self.assertEqual(d["target_layer_ids"], [1, 13, 25, 37, 49])
        self.assertEqual(d["conv_kernel_size"], 2)
        self.assertEqual(d["conv_group_size"], 16)
        self.assertEqual(d["selector_rank"], 256)
        self.assertEqual(d["selector_top_k"], 16)
        for absent in ("output_multiplier", "final_logit_softcapping", "selector_softcap_mode"):
            self.assertNotIn(absent, a)
            self.assertNotIn(absent, d)
        # GGUF target_layers are +1 of HF output ids
        self.assertEqual([x + 1 for x in d["target_layer_ids"]],
                         self.df.fields["dflash.target_layers"])
        self.assertEqual(d["mask_token_id"], self.df.fields["tokenizer.ggml.mask_token_id"])

    def _assert_file_layout(self, path: Path, gguf: rg.GgufFile, expect_size: int | None = None):
        actual_size = path.stat().st_size
        if expect_size is not None:
            self.assertEqual(actual_size, expect_size)
        total = sum(tensor_nbytes(t) for t in gguf.tensors)
        self.assertEqual(gguf.data_start + total, actual_size)
        prev = 0
        for t in sorted(gguf.tensors, key=lambda x: x.offset):
            self.assertGreaterEqual(t.offset, prev, t.name)
            self.assertEqual(t.offset % 32, 0, f"{t.name} offset {t.offset} not 32-aligned")
            prev = t.offset + tensor_nbytes(t)
        self.assertEqual(prev, total)


if __name__ == "__main__":
    unittest.main()
