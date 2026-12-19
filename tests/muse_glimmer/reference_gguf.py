"""Minimal read-only GGUF v3 header/metadata parser for Muse-Glimmer verification.

Only parses metadata and tensor descriptors; never maps/copies weight data.  Large
tokenizer string arrays are skipped unless requested so 15+ GiB files are cheap
to inspect.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4",
}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
_ELEM_SIZE = {"<B": 1, "<b": 1, "<H": 2, "<h": 2, "<I": 4, "<i": 4, "<f": 4, "<?": 1,
              "<Q": 8, "<q": 8, "<d": 8}


@dataclass
class ArraySummary:
    elem_type: int
    count: int


@dataclass
class Tensor:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int


@dataclass
class GgufFile:
    path: Path
    version: int
    fields: dict[str, Any] = field(default_factory=dict)
    tensors: list[Tensor] = field(default_factory=list)
    data_start: int = 0

    @property
    def arch(self) -> str | None:
        return self.fields.get("general.architecture")

    def tensor(self, name: str) -> Tensor:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(name)

    def tensor_names(self) -> list[str]:
        return [t.name for t in self.tensors]

    def read_f32(self, name: str) -> list[float]:
        import numpy as np

        t = self.tensor(name)
        if t.type_name != "F32":
            raise ValueError(f"{name}: expected F32, got {t.type_name}")
        numel = 1
        for d in t.shape:
            numel *= d
        with open(self.path, "rb") as f:
            f.seek(self.data_start + t.offset)
            raw = f.read(numel * 4)
        if len(raw) != numel * 4:
            raise EOFError(f"{name}: truncated F32 tensor")
        return np.frombuffer(raw, dtype="<f4").tolist()


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"GGUF truncated: wanted {n} bytes, got {len(b)}")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def value(self, t: int, decode_keys: set[str], key: str = "") -> Any:
        if t in _SCALAR:
            return struct.unpack(_SCALAR[t], self.read(struct.calcsize(_SCALAR[t])))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et, count = self.u32(), self.u64()
            if et == 8:
                if key not in decode_keys and count > 10000:
                    for _ in range(count):
                        n = self.u64()
                        self.f.seek(n, 1)
                    return ArraySummary(et, count)
                return [self.string() for _ in range(count)]
            if et == 9:
                if key not in decode_keys:
                    raise ValueError("nested arrays are not supported when skipping")
                return [self.value(et, decode_keys, key) for _ in range(count)]
            if et in _SCALAR:
                fmt = _SCALAR[et]
                size = _ELEM_SIZE[fmt]
                if key not in decode_keys and count > 10000:
                    self.f.seek(count * size, 1)
                    return ArraySummary(et, count)
                raw = self.read(count * size)
                return list(struct.unpack(f"<{count}{fmt[1]}", raw))
            raise ValueError(f"unknown array element type {et}")
        raise ValueError(f"unknown GGUF value type {t}")


def parse_gguf(path: str | Path, decode_keys: set[str] | None = None) -> GgufFile:
    """Parse GGUF header + tensor descriptors; decode arrays <= 10000 elems by default."""
    path = Path(path)
    decode_keys = set(decode_keys or ())
    with open(path, "rb") as f:
        r = _Reader(f)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        fields: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            fields[key] = r.value(t, decode_keys, key)
        tensors: list[Tensor] = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            shape = [r.u64() for _ in range(nd)]
            type_id = r.u32()
            offset = r.u64()
            tensors.append(Tensor(name, shape, type_id, GGML_TYPES.get(type_id, str(type_id)), offset))
        align = int(fields.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    return GgufFile(path=path, version=version, fields=fields, tensors=tensors, data_start=data_start)
