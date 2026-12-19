#!/usr/bin/env python3
"""Run the Muse-Glimmer CPU reference verification suite.

Examples:
  python tests/muse_glimmer/reference_verify.py
  python tests/muse_glimmer/reference_verify.py --tokenizer-json /tmp/mg_tokenizer.json
  MUSE_GLIMMER_MODEL_DIR=/path/to/ggufs python tests/muse_glimmer/reference_verify.py
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-json", default=os.environ.get("MUSE_GLIMMER_TOKENIZER_JSON", ""),
                    help="path to HF tokenizer.json (28 MB); enables tokenizer roundtrip checks")
    ap.add_argument("--model-dir", default=os.environ.get(
        "MUSE_GLIMMER_MODEL_DIR", "/mnt/avd/seppia/models/muse-glimmer"),
        help="directory containing main/mmproj/dflash GGUF files")
    ap.add_argument("--no-gguf", action="store_true", help="skip real-GGUF tests")
    args = ap.parse_args()

    if args.tokenizer_json:
        os.environ["MUSE_GLIMMER_TOKENIZER_JSON"] = args.tokenizer_json
    if args.no_gguf:
        os.environ["MUSE_GLIMMER_MODEL_DIR"] = "/nonexistent"
    else:
        os.environ.setdefault("MUSE_GLIMMER_MODEL_DIR", args.model_dir)

    sys.path.insert(0, str(HERE))
    modules = ["reference_math_test", "reference_gguf_test", "reference_artifacts_test"]
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromName(m) for m in modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
