#!/usr/bin/env python3
"""Validate a Muse-Glimmer 1.5-30B text-decoder GGUF against the loader mapping.

Reads only the GGUF header/metadata/tensor index plus selected norm tensors.
Does not require CUDA or allocate model weights.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GGUF = Path(
    "/mnt/avd/seppia/models/muse-glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
)

LAYERS = 52
HIDDEN = 6656
INTER = 19968
VOCAB = 202048
Q_HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
Q_DIM = Q_HEADS * HEAD_DIM
KV_DIM = KV_HEADS * HEAD_DIM
SLIDING_WINDOW = 2048
MAX_POS = 1048576
ROPE_THETA = 500000.0
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
QK_SCALE = 3.87
OUTPUT_MULTIPLIER = 0.19611613513818404
SOFTCAP = 20.0
ARCH = "muse-glimmer"

GGUF_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4_GGML", 64, 36),
    42: ("Q2_0", 64, 18),
    43: ("FP8_E4M3", 1, 1),
    46: ("MXFP8_GGML", 128, 132),
}

DENSIVELY_SUPPORTED = {
    12, 14, 2, 3, 6, 7, 8, 10, 11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 42, 0,
}


@dataclass(frozen=True)
class RoleSpec:
    role: str
    gguf_global: str
    gguf_suffix: str
    is_vector: bool
    rows: int
    cols: int
    description: str

    def gguf_name(self, layer: int) -> str:
        if self.gguf_suffix:
            return f"blk.{layer}.{self.gguf_suffix}"
        return self.gguf_global

    def expected_ne(self) -> list[int]:
        if self.is_vector:
            return [self.rows]
        return [self.cols, self.rows]


ROLES: list[RoleSpec] = [
    RoleSpec("embed", "token_embd.weight", "", False, VOCAB, HIDDEN, "token embedding"),
    RoleSpec("final_norm", "output_norm.weight", "", True, HIDDEN, 0, "final RMSNorm"),
    RoleSpec("lm_head", "output.weight", "", False, VOCAB, HIDDEN, "untied output head"),
    RoleSpec("attn_norm", "", "attn_norm.weight", True, HIDDEN, 0, "pre-attn RMSNorm (+1 folded)"),
    RoleSpec("attn_q", "", "attn_q.weight", False, Q_DIM, HIDDEN, "Q projection (ggml NORM rope order)"),
    RoleSpec("attn_k", "", "attn_k.weight", False, KV_DIM, HIDDEN, "K projection (ggml NORM rope order)"),
    RoleSpec("attn_v", "", "attn_v.weight", False, KV_DIM, HIDDEN, "V projection"),
    RoleSpec("attn_output", "", "attn_output.weight", False, HIDDEN, Q_DIM, "attention output o_proj"),
    RoleSpec("attn_gate", "", "attn_gate.weight", False, Q_DIM, HIDDEN, "sigmoid attention output gate"),
    RoleSpec("attn_q_norm", "", "attn_q_norm.weight", True, HEAD_DIM, 0, "synthetic RMSNorm = 3.87"),
    RoleSpec("attn_k_norm", "", "attn_k_norm.weight", True, HEAD_DIM, 0, "synthetic RMSNorm = 1.0"),
    RoleSpec("post_attention_norm", "", "post_attention_norm.weight", True, HIDDEN, 0, "post-attn RMSNorm (+1 folded, eps=1e-8)"),
    RoleSpec("ffn_norm", "", "ffn_norm.weight", True, HIDDEN, 0, "pre-FFN RMSNorm (+1 folded)"),
    RoleSpec("ffn_gate", "", "ffn_gate.weight", False, INTER, HIDDEN, "SwiGLU gate projection"),
    RoleSpec("ffn_up", "", "ffn_up.weight", False, INTER, HIDDEN, "SwiGLU up projection"),
    RoleSpec("ffn_down", "", "ffn_down.weight", False, HIDDEN, INTER, "SwiGLU down projection"),
    RoleSpec("post_ffw_norm", "", "post_ffw_norm.weight", True, HIDDEN, 0, "post-FFN RMSNorm (+1 folded, eps=1e-8)"),
]


class ParseError(Exception):
    pass


class Cursor:
    def __init__(self, fh: Any, size: int):
        self.fh = fh
        self.size = size

    def read(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise ParseError(f"unexpected end of file at {self.fh.tell()} (need {n}, got {len(data)})")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > self.size:
            raise ParseError(f"string length {n} exceeds file size")
        return self.read(n).decode("utf-8", "replace")

    def value(self, vtype: int, *, keep_large_strings: bool = False) -> Any:
        scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}
        if vtype in scalar:
            fmt = scalar[vtype]
            v = struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
            return bool(v) if vtype == 7 else v
        if vtype == 7:
            v = self.read(1)[0]
            if v > 1:
                raise ParseError("invalid bool value")
            return bool(v)
        if vtype == 8:
            return self.string()
        if vtype == 9:
            elem_type = self.u32()
            count = self.u64()
            if elem_type == 8:
                if keep_large_strings:
                    return [self.string() for _ in range(count)]
                for _ in range(count):
                    n = self.u64()
                    self.fh.seek(n, os.SEEK_CUR)
                return f"<str[{count}]>"
            if elem_type == 7:
                return [self.read(1)[0] != 0 for _ in range(count)]
            if elem_type == 9:
                return [self.value(9) for _ in range(count)]
            if elem_type not in scalar:
                raise ParseError(f"unsupported nested GGUF array type {elem_type}")
            fmt = scalar[elem_type]
            sz = struct.calcsize(fmt)
            data = self.read(sz * count) if count else b""
            vals = list(struct.unpack(f"<{count}{fmt[1:]}", data)) if count else []
            if elem_type == 7:
                vals = [bool(v) for v in vals]
            return vals
        raise ParseError(f"unsupported GGUF value type {vtype}")


def tensor_nbytes(ne: list[int], ggml_type: int) -> int:
    if ggml_type not in GGUF_TYPES:
        raise ParseError(f"unknown ggml_type {ggml_type}")
    _, qk, block = GGUF_TYPES[ggml_type]
    if not ne or ne[0] % qk != 0:
        raise ParseError(f"tensor width {ne[0] if ne else None} not divisible by qk={qk}")
    rows = 1
    for d in ne[1:]:
        rows *= d
    return (ne[0] // qk) * block * rows


def parse_gguf(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    with path.open("rb") as fh:
        cur = Cursor(fh, size)
        magic = cur.read(4)
        if magic != b"GGUF":
            raise ParseError(f"invalid magic {magic!r}")
        version = cur.u32()
        if version != 3:
            raise ParseError(f"unsupported GGUF version {version}")
        tensor_count = cur.u64()
        kv_count = cur.u64()

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = cur.string()
            vtype = cur.u32()
            keep = key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")
            kv[key] = cur.value(vtype, keep_large_strings=keep)

        alignment = int(kv.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise ParseError(f"invalid general.alignment {alignment}")

        tensors: dict[str, dict[str, Any]] = {}
        ordered: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = cur.string()
            ndim = cur.u32()
            if not (1 <= ndim <= 4):
                raise ParseError(f"tensor {name}: unsupported ndim {ndim}")
            ne = [cur.u64() for _ in range(ndim)]
            ggml_type = cur.u32()
            rel_offset = cur.u64()
            if name in tensors:
                raise ParseError(f"duplicate tensor name {name}")
            t = {
                "name": name,
                "ne": ne,
                "ggml_type": ggml_type,
                "rel_offset": rel_offset,
                "bytes": tensor_nbytes(ne, ggml_type),
            }
            tensors[name] = t
            ordered.append(t)

        header_end = fh.tell()
        data_offset = (header_end + alignment - 1) // alignment * alignment
        if tensor_count and data_offset > size:
            raise ParseError("aligned data offset exceeds file size")
        if not tensor_count:
            data_offset = header_end

        for t in ordered:
            t["file_offset"] = data_offset + t["rel_offset"]
            t["end_offset"] = t["file_offset"] + t["bytes"]
            if t["end_offset"] > size:
                raise ParseError(
                    f"tensor {t['name']} byte range [{t['file_offset']}, {t['end_offset']}) exceeds file size {size}"
                )

    return {
        "path": path,
        "file_size": size,
        "version": version,
        "kv": kv,
        "tensors": tensors,
        "ordered": ordered,
        "header_end": header_end,
        "data_offset": data_offset,
        "alignment": alignment,
    }


def read_f32_tensor(path: Path, g: dict[str, Any], name: str, max_elems: int | None = None) -> list[float]:
    t = g["tensors"][name]
    if t["ggml_type"] != 0:
        raise ParseError(f"tensor {name} is not F32 (ggml_type={t['ggml_type']})")
    count = t["ne"][0]
    if max_elems is not None:
        count = min(count, max_elems)
    with path.open("rb") as fh:
        fh.seek(t["file_offset"])
        raw = fh.read(4 * count)
    return list(struct.unpack(f"<{count}f", raw))


def validate(path: Path, g: dict[str, Any], *, check_values: bool) -> dict[str, Any]:
    errors: list[str] = []
    kv = g["kv"]
    tensors = g["tensors"]

    arch = kv.get("general.architecture")
    if arch != ARCH:
        errors.append(f"general.architecture expected {ARCH!r}, got {arch!r}")

    expected_kv: dict[str, Any] = {
        f"{ARCH}.block_count": LAYERS,
        f"{ARCH}.context_length": MAX_POS,
        f"{ARCH}.embedding_length": HIDDEN,
        f"{ARCH}.feed_forward_length": INTER,
        f"{ARCH}.attention.head_count": Q_HEADS,
        f"{ARCH}.attention.head_count_kv": KV_HEADS,
        f"{ARCH}.attention.key_length": HEAD_DIM,
        f"{ARCH}.attention.value_length": HEAD_DIM,
        f"{ARCH}.attention.sliding_window": SLIDING_WINDOW,
    }
    for key, want in expected_kv.items():
        got = kv.get(key)
        if got != want:
            errors.append(f"{key} expected {want}, got {got!r}")

    float_kv: dict[str, tuple[float, float]] = {
        f"{ARCH}.attention.layer_norm_rms_epsilon": (RMS_EPS, 1e-6),
        f"{ARCH}.rope.freq_base": (ROPE_THETA, 1e-6),
        f"{ARCH}.final_logit_softcapping": (SOFTCAP, 1e-6),
        f"{ARCH}.logit_scale": (OUTPUT_MULTIPLIER, 1e-6),
    }
    for key, (want, rel_tol) in float_kv.items():
        got = kv.get(key)
        if not isinstance(got, (int, float)):
            errors.append(f"{key} missing or non-float: {got!r}")
        elif abs(float(got) - want) > rel_tol * max(1.0, abs(want)):
            errors.append(f"{key} expected {want}, got {got!r}")

    pattern = kv.get(f"{ARCH}.attention.sliding_window_pattern")
    want_pattern = [(i % 4) != 3 for i in range(LAYERS)]
    if pattern != want_pattern:
        errors.append(
            f"{ARCH}.attention.sliding_window_pattern mismatch: expected 39 sliding/13 full at i%4 != 3"
        )

    if f"{ARCH}.post_norm_eps" not in kv and f"{ARCH}.attention.post_norm_epsilon" not in kv:
        pass  # standard GGUF omits it; llama.cpp hardcodes 1e-8

    expected_names: dict[str, tuple[RoleSpec, int]] = {}
    for role in ROLES:
        if role.gguf_suffix:
            for layer in range(LAYERS):
                expected_names[role.gguf_name(layer)] = (role, layer)
        else:
            expected_names[role.gguf_global] = (role, -1)

    missing = sorted(n for n in expected_names if n not in tensors)
    unexpected = sorted(n for n in tensors if n not in expected_names)
    if missing:
        errors.append(f"missing {len(missing)} tensor(s), first: {missing[:5]}")
    if unexpected:
        errors.append(f"unexpected {len(unexpected)} tensor(s), first: {unexpected[:5]}")

    shape_errors: list[str] = []
    dtype_errors: list[str] = []
    role_observed: dict[str, Counter[str]] = {}
    observed_count: Counter[str] = Counter()

    for name, (role, layer) in expected_names.items():
        t = tensors.get(name)
        if t is None:
            continue
        tname = GGUF_TYPES.get(t["ggml_type"], (f"TYPE{t['ggml_type']}", 1, 1))[0]
        observed_count[tname] += 1
        role_key = f"blk.N.{role.gguf_suffix}" if role.gguf_suffix else role.gguf_global
        role_observed.setdefault(role_key, Counter())[tname] += 1
        if t["ne"] != role.expected_ne():
            msg = f"{name}: expected ne {role.expected_ne()}, got {t['ne']}"
            shape_errors.append(msg)
            errors.append("shape " + msg)
        if role.is_vector:
            if t["ggml_type"] not in (0, 1, 30):
                msg = f"{name}: norm type {tname} is not F32/F16/BF16"
                dtype_errors.append(msg)
                errors.append("dtype " + msg)
        else:
            if t["ggml_type"] not in DENSIVELY_SUPPORTED:
                msg = f"{name}: weight type {tname} has no weights::DenseFormat mapping"
                dtype_errors.append(msg)
                errors.append("dtype " + msg)

    # Check that data layout is contiguous / complete for a finished download.
    max_end = max((t["end_offset"] for t in g["ordered"]), default=g["data_offset"])
    file_size = g["file_size"]
    complete = max_end == file_size
    if not complete:
        errors.append(
            f"file size {file_size} does not match last tensor end {max_end} (partial download?)"
        )

    value_checks: dict[str, Any] = {}
    if check_values and complete and "blk.0.attn_q_norm.weight" in tensors and "blk.0.attn_k_norm.weight" in tensors:
        try:
            qn = read_f32_tensor(path, g, "blk.0.attn_q_norm.weight")
            kn = read_f32_tensor(path, g, "blk.0.attn_k_norm.weight")
            defaults = {
                "q_norm_min": min(qn),
                "q_norm_max": max(qn),
                "q_norm_first": qn[0],
                "k_norm_min": min(kn),
                "k_norm_max": max(kn),
                "k_norm_first": kn[0],
            }
            value_checks.update(defaults)
            if len(qn) != HEAD_DIM or any(abs(v - QK_SCALE) > 1e-4 for v in qn):
                errors.append("blk.0.attn_q_norm.weight is not constant qk_scale_factor 3.87")
            if len(kn) != HEAD_DIM or any(abs(v - 1.0) > 1e-6 for v in kn):
                errors.append("blk.0.attn_k_norm.weight is not constant 1.0")
            for norm_name in (
                "blk.0.attn_norm.weight",
                "blk.0.post_attention_norm.weight",
                "blk.0.ffn_norm.weight",
                "blk.0.post_ffw_norm.weight",
                "output_norm.weight",
            ):
                vals = read_f32_tensor(path, g, norm_name, max_elems=8)
                value_checks[norm_name + "_first4"] = vals[:4]
        except (OSError, ParseError) as exc:
            errors.append(f"value check failed: {exc}")

    return {
        "ok": not errors,
        "errors": errors,
        "missing": missing,
        "unexpected": unexpected,
        "shape_errors": shape_errors,
        "dtype_errors": dtype_errors,
        "observed_count": dict(observed_count),
        "role_observed": {k: dict(v) for k, v in role_observed.items()},
        "complete": complete,
        "data_offset": g["data_offset"],
        "header_end": g["header_end"],
        "max_tensor_end": max_end,
        "value_checks": value_checks,
    }


def print_report(g: dict[str, Any], result: dict[str, Any], *, show_all: bool) -> None:
    kv = g["kv"]
    print(f"GGUF: {g['path']}")
    print(f"  size={g['file_size']} bytes  version={g['version']}  alignment={g['alignment']}")
    print(f"  header_end={g['header_end']}  data_offset={g['data_offset']}  tensors={len(g['ordered'])}")
    print("Metadata:")
    for key in sorted(k for k in kv if k.startswith(ARCH + ".")):
        print(f"  {key} = {kv[key]!r}")
    print(
        f"  layout: {sum(bool(x) for x in kv.get(f'{ARCH}.attention.sliding_window_pattern', []))} sliding / "
        f"{sum(not bool(x) for x in kv.get(f'{ARCH}.attention.sliding_window_pattern', []))} full (NoPE on full)"
    )
    print("Tensor dtype counts:", ", ".join(f"{k}={v}" for k, v in sorted(result["observed_count"].items())))
    print()
    print("Tensor mapping (logical rows x cols; GGUF ne order is [cols, rows]):")
    print(f"  {'role':24} {'count':>5}  {'gguf name':38} {'logical':>12}  {'observed':>12}  note")
    for role in ROLES:
        name = role.gguf_name(0) if role.gguf_suffix else role.gguf_global
        key = f"blk.N.{role.gguf_suffix}" if role.gguf_suffix else role.gguf_global
        count = LAYERS if role.gguf_suffix else 1
        logical = f"{role.rows}" if role.is_vector else f"{role.rows}x{role.cols}"
        obs = result["role_observed"].get(key, {})
        obs_txt = ",".join(f"{k}:{v}" for k, v in sorted(obs.items()))
        print(f"  {role.role:24} {count:5d}  {name:38} {logical:>12}  {obs_txt:>12}  {role.description}")
    print()
    if show_all:
        print("All tensors:")
        for t in g["ordered"]:
            tname = GGUF_TYPES.get(t["ggml_type"], (f"TYPE{t['ggml_type']}", 1, 1))[0]
            print(
                f"  {t['name']:42} ne={t['ne']} type={tname:4} rel_off={t['rel_offset']:>12} bytes={t['bytes']}"
            )
        print()
    if result["value_checks"]:
        print("Value checks (layer 0 / final norm):")
        for k, v in result["value_checks"].items():
            print(f"  {k} = {v}")
        print()
    if result["ok"]:
        print("VALIDATION: PASS")
    else:
        print("VALIDATION: FAIL")
        for err in result["errors"]:
            print(f"  - {err}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", nargs="?", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--all", action="store_true", help="print every tensor entry")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    ap.add_argument("--no-value-checks", action="store_true", help="skip reading norm values")
    ap.add_argument("--header-only", action="store_true", help="allow partial file (skip completeness check)")
    args = ap.parse_args()

    path: Path = args.gguf
    if not path.is_file():
        print(f"error: GGUF not found: {path}", file=sys.stderr)
        return 2
    try:
        g = parse_gguf(path)
    except (OSError, ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = validate(path, g, check_values=not args.no_value_checks)
    if args.header_only:
        result["errors"] = [e for e in result["errors"] if "partial download" not in e]
        result["ok"] = not result["errors"]
    if args.json:
        print(
            json.dumps(
                {
                    "path": str(path),
                    "ok": result["ok"],
                    "errors": result["errors"],
                    "missing": result["missing"],
                    "unexpected": result["unexpected"],
                    "shape_errors": result["shape_errors"],
                    "dtype_errors": result["dtype_errors"],
                    "observed_count": result["observed_count"],
                    "role_observed": result["role_observed"],
                    "value_checks": result["value_checks"],
                    "metadata": {k: v for k, v in g["kv"].items() if k.startswith(ARCH + ".")},
                },
                indent=2,
            )
        )
    else:
        print_report(g, result, show_all=args.all)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
