#!/usr/bin/env python3
"""GGUF metadata checks for the locally available Muse-Glimmer 1.5 GGUF artifacts.

Synthetic test always runs. Real-artifact tests are skipped if the files are
not present at MUSE_GLIMMER_MODEL_DIR (default /mnt/avd/seppia/models/muse-glimmer).
"""

import os
import struct
import tempfile
import unittest
from pathlib import Path

import reference_gguf as rg

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "docs" / "muse_glimmer" / "reference_artifacts"
DEFAULT_MODEL_DIR = Path("/mnt/avd/seppia/models/muse-glimmer")


def _write_synthetic(path: Path):
    def s(v: str) -> bytes:
        b = v.encode()
        return struct.pack("<Q", len(b)) + b

    kv = b""
    kv += s("general.architecture") + struct.pack("<I", 8) + s("demo")
    kv += s("demo.block_count") + struct.pack("<I", 4) + struct.pack("<I", 2)
    kv += s("demo.bool_array") + struct.pack("<I", 9) + struct.pack("<IQ?", 7, 3, True)[:4 + 8] + b"\x01\x00\x01"
    kv += s("demo.big_strings") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 20000) + b"".join(
        struct.pack("<Q", 1) + b"x" for _ in range(20000)
    )
    tensor = s("blk.0.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 2, 2) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 4) + kv + tensor
    pad = (-len(header)) % 32
    path.write_bytes(header + b"\x00" * pad + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))


class SyntheticGgufTests(unittest.TestCase):
    def test_parse_synthetic(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "demo.gguf"
            _write_synthetic(p)
            g = rg.parse_gguf(p)
            self.assertEqual(g.version, 3)
            self.assertEqual(g.arch, "demo")
            self.assertEqual(g.fields["demo.block_count"], 2)
            self.assertEqual(g.fields["demo.bool_array"], [True, False, True])
            self.assertIsInstance(g.fields["demo.big_strings"], rg.ArraySummary)
            self.assertEqual(g.fields["demo.big_strings"].count, 20000)
            self.assertEqual(g.tensors[0].name, "blk.0.weight")
            self.assertEqual(g.tensors[0].shape, [2, 2])
            self.assertEqual(g.tensors[0].type_name, "F32")
            self.assertEqual(g.read_f32("blk.0.weight"), [1.0, 2.0, 3.0, 4.0])


def model_dir() -> Path:
    return Path(os.environ.get("MUSE_GLIMMER_MODEL_DIR", str(DEFAULT_MODEL_DIR)))


@unittest.skipUnless((model_dir() / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf").exists(),
                     "local Muse-Glimmer GGUF artifacts not present")
class RealGgufTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = model_dir()
        cls.main = rg.parse_gguf(cls.dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
        cls.mmproj = rg.parse_gguf(cls.dir / "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        cls.drafter = rg.parse_gguf(cls.dir / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")

    def test_main_metadata(self):
        f = self.main.fields
        self.assertEqual(f["general.architecture"], "muse-glimmer")
        self.assertEqual(f["muse-glimmer.block_count"], 52)
        self.assertEqual(f["muse-glimmer.context_length"], 1048576)
        self.assertEqual(f["muse-glimmer.embedding_length"], 6656)
        self.assertEqual(f["muse-glimmer.feed_forward_length"], 19968)
        self.assertEqual(f["muse-glimmer.attention.head_count"], 32)
        self.assertEqual(f["muse-glimmer.attention.head_count_kv"], 2)
        self.assertEqual(f["muse-glimmer.attention.key_length"], 128)
        self.assertEqual(f["muse-glimmer.attention.value_length"], 128)
        self.assertEqual(f["muse-glimmer.attention.sliding_window"], 2048)
        self.assertAlmostEqual(f["muse-glimmer.rope.freq_base"], 500000.0, places=3)
        self.assertAlmostEqual(f["muse-glimmer.logit_scale"], 0.1961161345, places=7)
        self.assertEqual(f["muse-glimmer.final_logit_softcapping"], 20.0)
        pattern = f["muse-glimmer.attention.sliding_window_pattern"]
        self.assertEqual(len(pattern), 52)
        self.assertEqual(pattern, [i % 4 != 3 for i in range(52)])
        self.assertNotIn("muse-glimmer.qk_scale_factor", f)
        # GGUF chat template is byte-identical to the HF artifact
        hf_template = (ARTIFACTS / "chat_template.jinja").read_text()
        self.assertEqual(f["tokenizer.chat_template"], hf_template)
        self.assertEqual(f["tokenizer.ggml.pre"], "inkling2")
        self.assertEqual(f["tokenizer.ggml.bos_token_id"], 200000)
        self.assertEqual(f["tokenizer.ggml.eos_token_id"], 200001)
        self.assertEqual(f["tokenizer.ggml.padding_token_id"], 200018)
        self.assertEqual(f["tokenizer.ggml.eot_token_id"], 200008)

    def test_main_tensors_and_folded_norms(self):
        self.assertEqual(len(self.main.tensors), 731)
        self.assertEqual(self.main.tensor("token_embd.weight").shape, [6656, 202048])
        self.assertEqual(self.main.tensor("output.weight").shape, [6656, 202048])
        self.assertEqual(self.main.tensor("output.weight").type_name, "Q4_K")
        self.assertEqual(self.main.tensor("blk.0.attn_q.weight").shape, [6656, 4096])
        self.assertEqual(self.main.tensor("blk.0.attn_k.weight").shape, [6656, 256])
        self.assertEqual(self.main.tensor("blk.0.attn_v.weight").shape, [6656, 256])
        self.assertEqual(self.main.tensor("blk.0.attn_output.weight").shape, [4096, 6656])
        self.assertEqual(self.main.tensor("blk.0.attn_gate.weight").shape, [6656, 4096])
        self.assertEqual(self.main.tensor("blk.0.ffn_gate.weight").shape, [6656, 19968])
        self.assertEqual(self.main.tensor("blk.0.ffn_up.weight").shape, [6656, 19968])
        self.assertEqual(self.main.tensor("blk.0.ffn_down.weight").shape, [19968, 6656])
        for i in range(52):
            for nm in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                self.assertEqual(self.main.tensor(f"blk.{i}.{nm}.weight").shape, [6656])
        # qk_scale_factor is folded into synthetic 128-wide q_norm weights (k_norm = 1)
        for layer in (0, 1, 3, 51):
            qw = self.main.read_f32(f"blk.{layer}.attn_q_norm.weight")
            kw = self.main.read_f32(f"blk.{layer}.attn_k_norm.weight")
            self.assertEqual(len(qw), 128)
            self.assertTrue(all(abs(v - 3.87) < 1e-5 for v in qw))
            self.assertTrue(all(abs(v - 1.0) < 1e-6 for v in kw))
        self.assertEqual(set(t.type_name for t in self.main.tensors), {"Q4_K", "F32"})

    def test_mmproj_metadata_and_tensors(self):
        f = self.mmproj.fields
        self.assertEqual(f["general.architecture"], "clip")
        self.assertEqual(f["clip.vision.projection_dim"], 6656)
        self.assertEqual(f["clip.vision.image_size"], 896)
        self.assertEqual(f["clip.vision.patch_size"], 14)
        self.assertEqual(f["clip.vision.embedding_length"], 1536)
        self.assertEqual(f["clip.vision.feed_forward_length"], 8960)
        self.assertEqual(f["clip.vision.block_count"], 50)
        self.assertEqual(f["clip.vision.attention.head_count"], 16)
        self.assertEqual(f["clip.vision.spatial_merge_size"], 2)
        self.assertEqual(f["clip.vision.projector_type"], "muse-glimmer-1.5")
        self.assertEqual(len(self.mmproj.tensors), 810)
        self.assertEqual(self.mmproj.tensor("v.patch_embd.weight").shape, [14, 14, 3, 1536])
        self.assertEqual(self.mmproj.tensor("v.patch_embd.weight.1").shape, [14, 14, 3, 1536])
        self.assertEqual(self.mmproj.tensor("v.position_embd.weight").shape, [1536, 1024])
        self.assertEqual(self.mmproj.tensor("mm.0.weight").shape, [6144, 4096])
        self.assertEqual(self.mmproj.tensor("mm.1.weight").shape, [4096, 4096])
        self.assertEqual(self.mmproj.tensor("mm.2.weight").shape, [4096, 6656])
        self.assertEqual(self.mmproj.tensor("mm.0.weight").type_name, "BF16")
        names0 = {t.name.split("v.blk.0.")[1] for t in self.mmproj.tensors if t.name.startswith("v.blk.0.")}
        self.assertEqual(len(names0), 16)
        types = {}
        for t in self.mmproj.tensors:
            types[t.type_name] = types.get(t.type_name, 0) + 1
        self.assertEqual(types, {"F32": 507, "Q4_1": 200, "Q8_0": 100, "BF16": 3})

    def test_drafter_metadata_and_tensors(self):
        f = self.drafter.fields
        self.assertEqual(f["general.architecture"], "dflash")
        self.assertEqual(f["dflash.block_count"], 5)
        self.assertEqual(f["dflash.embedding_length"], 6656)
        self.assertEqual(f["dflash.feed_forward_length"], 19968)
        self.assertEqual(f["dflash.attention.head_count"], 32)
        self.assertEqual(f["dflash.attention.head_count_kv"], 8)
        self.assertEqual(f["dflash.attention.key_length"], 128)
        self.assertFalse(f["dflash.attention.causal"])
        self.assertAlmostEqual(f["dflash.rope.freq_base"], 500000.0, places=3)
        self.assertEqual(f["dflash.block_size"], 16)
        self.assertEqual(f["dflash.conv_kernel_size"], 2)
        self.assertEqual(f["dflash.conv_group_size"], 16)
        self.assertEqual(f["dflash.selector_rank"], 256)
        self.assertEqual(f["dflash.selector_top_k"], 16)
        self.assertEqual(f["dflash.target_layers"], [2, 14, 26, 38, 50])
        self.assertEqual(f["dflash.attention.sliding_window"], 2048)
        self.assertEqual(f["dflash.attention.sliding_window_pattern"], [True] * 5)
        self.assertEqual(f["tokenizer.ggml.mask_token_id"], 201818)
        self.assertEqual(len(self.drafter.tensors), 81)
        self.assertEqual(self.drafter.tensor("fc.weight").shape, [33280, 6656])
        self.assertEqual(self.drafter.tensor("selector_hidden.weight").shape, [6656, 256])
        self.assertEqual(self.drafter.tensor("selector_predecessor.weight").shape, [256, 202048])
        self.assertEqual(self.drafter.tensor("selector_successor.weight").shape, [256, 202048])
        self.assertEqual(self.drafter.tensor("enc.output_norm.weight").shape, [6656])
        self.assertEqual(self.drafter.tensor("output_norm.weight").shape, [6656])
        names0 = sorted(t.name.split("blk.0.")[1] for t in self.drafter.tensors if t.name.startswith("blk.0."))
        self.assertEqual(len(names0), 15)
        types = {}
        for t in self.drafter.tensors:
            types[t.type_name] = types.get(t.type_name, 0) + 1
        self.assertEqual(types, {"Q4_K": 36, "F32": 32, "BF16": 13})


if __name__ == "__main__":
    unittest.main()
