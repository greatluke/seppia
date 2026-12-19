#!/usr/bin/env python3
"""Fact checks for fetched Muse-Glimmer 1.5 HF artifacts + golden fixture."""

import hashlib
import json
import os
import unittest
from pathlib import Path

import reference_math as rm

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "docs" / "muse_glimmer" / "reference_artifacts"
GOLDEN_PATH = Path(__file__).resolve().with_name("reference_golden.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class ArtifactFactsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = load_json(GOLDEN_PATH)
        cls.config = load_json(ARTIFACTS / "config.json")
        cls.gen = load_json(ARTIFACTS / "generation_config.json")
        cls.tok_cfg = load_json(ARTIFACTS / "tokenizer_config.json")
        cls.proc = load_json(ARTIFACTS / "processor_config.json")
        cls.template = (ARTIFACTS / "chat_template.jinja").read_text(encoding="utf-8")
        cls.assistant = load_json(ARTIFACTS / "assistant" / "config.json")

    def test_artifact_sha256(self):
        for name, expected in self.golden["sha256"].items():
            if name == "tokenizer.json":
                continue
            self.assertEqual(sha256(ARTIFACTS / name), expected, name)

    def test_text_config(self):
        c = self.config
        self.assertEqual(c["architectures"], ["MuseGlimmerForConditionalGeneration"])
        self.assertEqual(c["model_type"], "muse_glimmer")
        self.assertEqual(c["image_token_id"], 200092)
        self.assertEqual(c["video_token_id"], 200091)
        self.assertEqual(c["out_hidden_size"], 6144)
        self.assertEqual(c["projector_hidden_size"], 4096)
        self.assertEqual(c["projector_hidden_act"], "gelu")
        t = c["text_config"]
        self.assertEqual(t["model_type"], "muse_glimmer_text")
        self.assertEqual(t["hidden_size"], 6656)
        self.assertEqual(t["intermediate_size"], 19968)
        self.assertEqual(t["num_hidden_layers"], 52)
        self.assertEqual(t["num_attention_heads"], 32)
        self.assertEqual(t["num_key_value_heads"], 2)
        self.assertEqual(t["head_dim"], 128)
        self.assertEqual(t["vocab_size"], 202048)
        self.assertEqual(t["max_position_embeddings"], 1048576)
        self.assertEqual(t["sliding_window"], 2048)
        self.assertEqual(t["layer_types"], ["sliding_attention"] * 3 + ["full_attention"] + (["sliding_attention"] * 3 + ["full_attention"]) * 12)
        self.assertEqual([i for i, s in enumerate(t["layer_types"]) if s == "full_attention"],
                         [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51])
        self.assertEqual([i for i, th in enumerate(t["layer_rope_theta"]) if th == 0],
                         [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51])
        self.assertTrue(all(th == 500000.0 for i, th in enumerate(t["layer_rope_theta"]) if i not in
                            (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51)))
        self.assertEqual(t["qk_scale_factor"], 3.87)
        self.assertEqual(t["output_multiplier"], 0.19611613513818404)
        self.assertAlmostEqual(t["output_multiplier"], 1.0 / (26.0 ** 0.5), places=15)
        self.assertEqual(t["post_norm_eps"], 1e-8)
        self.assertEqual(t["rms_norm_eps"], 1e-5)
        self.assertEqual(t["final_logit_softcapping"], 20.0)
        self.assertFalse(t["tie_word_embeddings"])
        self.assertFalse(t["attention_bias"])
        self.assertEqual(t["hidden_activation"], "silu")
        self.assertEqual(t["bos_token_id"], 200000)
        self.assertEqual(t["eos_token_id"], 200001)
        self.assertEqual(t["pad_token_id"], 200018)

    def test_generation_and_processor_config(self):
        self.assertEqual(self.gen["bos_token_id"], 200000)
        self.assertEqual(self.gen["eos_token_id"], [200001, 200008])
        self.assertEqual(self.gen["pad_token_id"], 200018)
        self.assertEqual((self.gen["temperature"], self.gen["top_p"], self.gen["top_k"]), (1.0, 0.95, 64))
        ip = self.proc["image_processor"]
        self.assertEqual(ip["image_processor_type"], "MuseGlimmerImageProcessor")
        self.assertEqual(ip["patch_size"], 14)
        self.assertEqual(ip["merge_size"], 2)
        self.assertEqual(ip["temporal_patch_size"], 2)
        self.assertEqual(ip["resample"], 1)
        self.assertEqual(ip["max_image_tokens"], 4096)
        self.assertEqual(ip["image_mean"], [0.5, 0.5, 0.5])
        self.assertEqual(ip["image_std"], [0.5, 0.5, 0.5])
        vp = self.proc["video_processor"]
        self.assertEqual(vp["fps"], 2.0)
        self.assertEqual(vp["num_frames"], 600)
        self.assertEqual(vp["max_video_frame_tokens"], 256)
        self.assertEqual(vp["video_compression_ratio"], 4)

    def test_vision_config(self):
        v = self.config["vision_config"]
        self.assertEqual(v["model_type"], "muse_glimmer_vision")
        self.assertEqual(v["hidden_size"], 1536)
        self.assertEqual(v["intermediate_size"], 8960)
        self.assertEqual(v["num_attention_heads"], 16)
        self.assertEqual(v["num_hidden_layers"], 50)
        self.assertEqual(v["patch_size"], 14)
        self.assertEqual(v["patch_temporal"], 2)
        self.assertEqual(v["merge_size"], 2)
        self.assertEqual(v["hidden_act"], "gelu")
        self.assertEqual(v["layer_norm_eps"], 1e-5)
        self.assertTrue(v["use_ij_pos_encoding"])
        self.assertEqual(v["video_compression_ratio"], 4)
        self.assertEqual(v["pos_emb_height"], 32)
        self.assertEqual(v["pos_emb_width"], 32)
        self.assertEqual(v["rope_parameters"], {"rope_theta": 10000.0, "rope_type": "default"})
        self.assertEqual(len(v["layer_types"]), 50)
        self.assertEqual(v["layer_types"].count("window_attention"), 37)
        self.assertEqual(v["layer_types"].count("full_attention"), 13)
        self.assertEqual([i for i, t in enumerate(v["layer_types"]) if t == "full_attention"],
                         [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49])
        self.assertTrue(all(rm.vision_layer_is_full(i) == (t == "full_attention")
                            for i, t in enumerate(v["layer_types"])))

    def test_assistant_config(self):
        a = self.assistant
        self.assertEqual(a["architectures"], ["DFlash2DraftModel"])
        self.assertEqual(a["hidden_size"], 6656)
        self.assertEqual(a["intermediate_size"], 19968)
        self.assertEqual(a["num_hidden_layers"], 5)
        self.assertEqual(a["num_attention_heads"], 32)
        self.assertEqual(a["num_key_value_heads"], 8)
        self.assertEqual(a["head_dim"], 128)
        self.assertEqual(a["vocab_size"], 202048)
        self.assertFalse(a["is_causal"])
        self.assertTrue(a["use_sliding_window"])
        self.assertEqual(a["sliding_window"], 2048)
        self.assertEqual(a["layer_types"], ["sliding_attention"] * 5)
        self.assertEqual(a["dflash_config"]["target_layer_ids"], [1, 13, 25, 37, 49])
        self.assertEqual(a["dflash_config"]["block_size"], 16)
        self.assertEqual(a["dflash_config"]["mask_token_id"], 201818)
        self.assertEqual(a["dflash_config"]["conv_kernel_size"], 2)
        self.assertEqual(a["dflash_config"]["conv_group_size"], 16)
        self.assertEqual(a["dflash_config"]["selector_rank"], 256)
        self.assertEqual(a["dflash_config"]["selector_top_k"], 16)
        self.assertEqual(a["rope_parameters"]["rope_theta"], 500000.0)

    def test_tokenizer_config(self):
        self.assertEqual(self.tok_cfg["bos_token"], "<|begin_of_text|>")
        self.assertEqual(self.tok_cfg["eos_token"], "<|end_of_text|>")
        self.assertEqual(self.tok_cfg["pad_token"], "<|finetune_right_pad|>")
        self.assertEqual(self.tok_cfg["model_max_length"], 1048576)
        self.assertEqual(self.tok_cfg["tokenizer_class"], "TokenizersBackend")
        self.assertEqual(len(self.tok_cfg["extra_special_tokens"]), 2048)
        rt = self.tok_cfg["response_template"]
        self.assertEqual(rt["fields"]["content"]["open_pattern"], "to=user<\\|message\\|>")
        self.assertEqual(rt["fields"]["reasoning_content"]["open_pattern"], "to=self<\\|message\\|>")
        self.assertEqual(rt["start_anchor"], "<|start|>assistant")

    def test_chat_template_facts(self):
        t = self.template
        self.assertEqual(hashlib.sha256(t.encode()).hexdigest(), self.golden["sha256"]["chat_template.jinja"])
        self.assertIn("reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}", t)
        self.assertIn("reasoning_effort = reasoning_effort | default('xhigh', true)", t)
        self.assertIn("cutoff_date | default('2026-02-28')", t)
        self.assertIn("{{- '<|start|>assistant' -}}", t)
        self.assertIn("{%- generation %}", t)
        self.assertIn("{%- endgeneration %}", t)
        self.assertIn("<atem:function_calls>", t)
        self.assertIn("Reasoning strength: ", t)

    def test_template_renders_match_golden(self):
        try:
            from transformers.utils.chat_template_utils import render_jinja_template
        except Exception as exc:
            self.skipTest(f"transformers chat_template_utils unavailable: {exc}")
        for case in self.golden["chat_renders"]:
            out = render_jinja_template(
                conversations=[case["messages"]], chat_template=self.template,
                add_generation_prompt=case["add_generation_prompt"],
                strftime_now=lambda fmt: case["kwargs"]["current_date"], **case["kwargs"])
            self.assertEqual(out[0], case["expected"], case["name"])
        with self.assertRaises(Exception):
            render_jinja_template(conversations=[[{"role": "user", "content": "Hi"}]],
                                  chat_template=self.template, reasoning_effort="none",
                                  cutoff_date="2026-02-28", current_date="2026-12-19")

    def test_tokenizer_samples_if_available(self):
        path = os.environ.get("MUSE_GLIMMER_TOKENIZER_JSON", "")
        if not path or not Path(path).is_file():
            self.skipTest("set MUSE_GLIMMER_TOKENIZER_JSON to tokenizer.json to run")
        try:
            from tokenizers import Tokenizer
        except Exception as exc:
            self.skipTest(f"tokenizers unavailable: {exc}")
        tok_json = Path(path)
        self.assertEqual(sha256(tok_json), self.golden["sha256"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(tok_json))
        self.assertEqual(tok.get_vocab_size(), self.golden["tokenizer"]["vocab_size"])
        self.assertEqual(len(tok.get_added_tokens_decoder()), self.golden["tokenizer"]["added_tokens"])
        for name, tid in self.golden["tokenizer"]["special_tokens"].items():
            if name.startswith("mask_token_"):
                tid = int(name.rsplit("_", 1)[1])
                self.assertEqual(tok.id_to_token(tid), f"<|reserved_special_token_1818|>")
            else:
                self.assertEqual(tok.token_to_id(name), tid, name)
        for sample in self.golden["tokenizer"]["samples"]:
            e0 = tok.encode(sample["text"], add_special_tokens=False)
            e1 = tok.encode(sample["text"], add_special_tokens=True)
            self.assertEqual(e0.ids, sample["ids_no_special"])
            self.assertEqual(e1.ids, sample["ids_with_special"])
            self.assertEqual(e0.tokens, sample["tokens_no_special"])
            self.assertEqual(tok.decode(e0.ids, skip_special_tokens=False), sample["decoded_no_special"])
            self.assertEqual(tok.decode(e0.ids, skip_special_tokens=True), sample["decoded_skip_special"])


if __name__ == "__main__":
    unittest.main()
