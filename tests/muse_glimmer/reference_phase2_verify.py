#!/usr/bin/env python3
"""Run the phase-2 vision + DFlash2 CPU reference/artifact tests.

Examples:
  /home/tmmh/.virtualenvs/minenv/bin/python tests/muse_glimmer/reference_phase2_verify.py
  MUSE_GLIMMER_MODEL_DIR=/path/to/ggufs ... reference_phase2_verify.py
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
    ap.add_argument("--model-dir", default=os.environ.get(
        "MUSE_GLIMMER_MODEL_DIR", "/mnt/avd/seppia/models/muse-glimmer"))
    ap.add_argument("--no-gguf", action="store_true", help="skip real-GGUF artifact tests")
    ap.add_argument("--all", action="store_true", help="also run phase-1 reference tests")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.no_gguf:
        os.environ["MUSE_GLIMMER_MODEL_DIR"] = "/nonexistent"
    else:
        os.environ.setdefault("MUSE_GLIMMER_MODEL_DIR", args.model_dir)

    sys.path.insert(0, str(HERE))
    modules = [
        "reference_phase2_vision_test",
        "reference_phase2_dflash_test",
        "reference_phase2_gguf_test",
    ]
    if args.all:
        modules = ["reference_math_test", "reference_gguf_test",
                   "reference_artifacts_test"] + modules
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromName(m) for m in modules)
    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
