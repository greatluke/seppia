#!/usr/bin/env python3
"""CPU float32 reference forward for the Muse-Glimmer 1.5-30B vision encoder.

Reads the local mmproj GGUF (Q4_1/Q8_0/F32/BF16 tensors), dequantizes them to
float32 with the same GGML block formulas as Seppia's model::dequant_row_f32,
and runs the 50-layer vision tower + projector in float32 (no BF16 activation
rounding). Used to generate fixtures/full_ref_f32_28x28.f32 for the CUDA test.

Usage:
  python reference_mmproj_f32.py [--mmproj PATH] [--out fixtures/full_ref_f32_28x28.f32]
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import numpy as np

import reference_vision as rv

DEFAULT_MMPROJ = "/mnt/avd/seppia/models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"


class Gguf:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.blob = f.read()
        data = self.blob
        off = 0

        def u(fmt):
            nonlocal off
            vals = struct.unpack_from("<" + fmt, data, off)
            off += struct.calcsize("<" + fmt)
            return vals[0] if len(vals) == 1 else vals

        def rstr():
            nonlocal off
            n = u("Q")
            s = data[off:off + n].decode("utf-8")
            off += n
            return s

        def rval(t):
            nonlocal off
            if t == 0:
                return u("B")
            if t == 1:
                return u("b")
            if t == 2:
                return u("H")
            if t == 3:
                return u("h")
            if t == 4:
                return u("I")
            if t == 5:
                return u("i")
            if t == 6:
                return u("f")
            if t == 7:
                return bool(u("B"))
            if t == 8:
                return rstr()
            if t == 9:
                et = u("I")
                n = u("Q")
                if et == 8:
                    return [rstr() for _ in range(n)]
                if et in (0, 1, 7):
                    arr = list(data[off:off + n])
                    off += n
                    return arr
                if et in (2, 3):
                    arr = struct.unpack_from("<" + ("H" if et == 2 else "h") * n, data, off)
                    off += 2 * n
                    return list(arr)
                if et in (4, 5):
                    arr = struct.unpack_from("<" + ("I" if et == 4 else "i") * n, data, off)
                    off += 4 * n
                    return list(arr)
                if et == 6:
                    arr = struct.unpack_from("<" + "f" * n, data, off)
                    off += 4 * n
                    return list(arr)
                if et in (10, 11, 12):
                    fmt = {10: "Q", 11: "q", 12: "d"}[et]
                    arr = struct.unpack_from("<" + fmt * n, data, off)
                    off += 8 * n
                    return list(arr)
                raise ValueError(f"unsupported array type {et}")
            if t == 10:
                return u("Q")
            if t == 11:
                return u("q")
            if t == 12:
                return u("d")
            raise ValueError(f"unsupported value type {t}")

        assert data[:4] == b"GGUF"
        off = 4
        self.version = u("I")
        nt = u("Q")
        nkv = u("Q")
        self.kv = {}
        for _ in range(nkv):
            k = rstr()
            t = u("I")
            self.kv[k] = rval(t)
        self.tensors = {}
        for _ in range(nt):
            name = rstr()
            nd = u("I")
            dims = struct.unpack_from("<" + "Q" * nd, data, off)
            off += 8 * nd
            typ = u("I")
            rel = u("Q")
            self.tensors[name] = {"ne": list(dims), "type": typ, "off": rel}
        align = self.kv.get("general.alignment", 32)
        self.data_off = (off + align - 1) // align * align
        self.mv = memoryview(self.blob)

    def rows(self, name):
        t = self.tensors[name]
        ne = t["ne"]
        rows = ne[-1]
        row_elems = int(np.prod(ne[:-1])) if len(ne) > 1 else 1
        base = self.data_off + t["off"]
        typ = t["type"]
        if typ == 0:  # F32
            raw = self.mv[base:base + rows * row_elems * 4]
            return np.frombuffer(raw, dtype="<f4", count=rows * row_elems).reshape(rows, row_elems).copy()
        if typ == 30:  # BF16
            raw = self.mv[base:base + rows * row_elems * 2]
            u16 = np.frombuffer(raw, dtype="<u2", count=rows * row_elems).reshape(rows, row_elems)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy()
        if typ == 3:  # Q4_1
            assert row_elems % 32 == 0
            nb = row_elems // 32
            raw = self.mv[base:base + rows * nb * 20]
            b = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 20).reshape(rows, nb, 20)
            d = b[:, :, 0:2].copy().view("<f2").astype(np.float32)[:, :, 0]
            m = b[:, :, 2:4].copy().view("<f2").astype(np.float32)[:, :, 0]
            qs = b[:, :, 4:20]
            vals = np.concatenate([(qs & 0x0F).astype(np.float32),
                                   (qs >> 4).astype(np.float32)], axis=2)
            return (vals * d[:, :, None] + m[:, :, None]).reshape(rows, row_elems)
        if typ == 8:  # Q8_0
            assert row_elems % 32 == 0
            nb = row_elems // 32
            raw = self.mv[base:base + rows * nb * 34]
            b = np.frombuffer(raw, dtype=np.uint8, count=rows * nb * 34).reshape(rows, nb, 34)
            d = b[:, :, 0:2].copy().view("<f2").astype(np.float32)[:, :, 0]
            qs = b[:, :, 2:34].copy().view(np.int8).astype(np.float32)
            return (qs * d[:, :, None]).reshape(rows, row_elems)
        raise ValueError(f"unsupported ggml type {typ} for {name}")

    def mat(self, name):
        ne = self.tensors[name]["ne"]
        row_elems = int(np.prod(ne[:-1])) if len(ne) > 1 else 1
        return self.rows(name).reshape(ne[-1], row_elems)

    def vec(self, name):
        return self.rows(name).reshape(-1)


def linear(x, w):
    return x.astype(np.float32) @ w.astype(np.float32).T


def layer_norm(x, w, b, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


def gelu(x):
    return rv.gelu_exact(x)


def reference_forward32(rgb_hwc, max_tokens=4096, mmproj=DEFAULT_MMPROJ):
    g = Gguf(mmproj)
    patches, th, tw, gh, gw = rv.preprocess_reference(rgb_hwc, max_tokens)
    n = gh * gw
    jb = "\n"
    # Patch embed: still => (W0 + W1) * temporal slab 0 (pixel_values layout duplicated).
    xin = patches[:, :588].astype(np.float32)
    w0 = g.mat("v.patch_embd.weight")
    w1 = g.mat("v.patch_embd.weight.1")
    emb = linear(xin, w0) + linear(xin, w1)
    table = g.mat("v.position_embd.weight")  # [1024, 1536]
    pos = rv.position_embedding_lookup_hf(table, gh, gw)
    x = (emb + pos).astype(np.float32)
    x = layer_norm(x, g.vec("v.pre_ln.weight"), g.vec("v.pre_ln.bias"))
    win_idx, cu = rv.window_index_cu_hf(gh, gw)
    x = x[win_idx]
    pos_ids = rv.position_ids_hf(gh, gw, win_idx)
    pos_w = pos_ids[:, 0].astype(np.float32)
    pos_h = pos_ids[:, 1].astype(np.float32)
    inv = rv.inv_freq_rope()
    full_cu = np.array([0, n], dtype=np.int32)

    def rope_apply(hidden, w, b):
        lin = linear(hidden, w) + b.reshape(1, -1)
        lin = lin.reshape(n, rv.HEADS, rv.HEAD_DIM)
        pair = np.arange(rv.HEAD_DIM // 2)
        fi = pair % (rv.HEAD_DIM // 4)
        pos = np.where(pair < rv.HEAD_DIM // 4, pos_w[:, None], pos_h[:, None]).astype(np.float32)
        theta = pos * inv[fi][None, :]
        c = np.cos(theta).astype(np.float32)
        s = np.sin(theta).astype(np.float32)
        x0 = lin[:, :, 0::2]
        x1 = lin[:, :, 1::2]
        out = np.empty_like(lin)
        out[:, :, 0::2] = x0 * c[:, None, :] - x1 * s[:, None, :]
        out[:, :, 1::2] = x1 * c[:, None, :] + x0 * s[:, None, :]
        return out.reshape(n, rv.HEADS * rv.HEAD_DIM)

    for l in range(50):
        p = f"v.blk.{l}."
        h = layer_norm(x, g.vec(p + "ln1.weight"), g.vec(p + "ln1.bias"))
        q = rope_apply(h, g.mat(p + "attn_q.weight"), g.vec(p + "attn_q.bias"))
        k = rope_apply(h, g.mat(p + "attn_k.weight"), g.vec(p + "attn_k.bias"))
        v = linear(h, g.mat(p + "attn_v.weight")) + g.vec(p + "attn_v.bias").reshape(1, -1)
        is_full = rv.vision_layer_is_full(l) if hasattr(rv, "vision_layer_is_full") else (
            (l + 1) % 4 == 0 or l == 49)
        segs = full_cu if is_full else cu
        # F32 attention
        qh = q.reshape(n, rv.HEADS, rv.HEAD_DIM)
        kh = k.reshape(n, rv.HEADS, rv.HEAD_DIM)
        vh = v.reshape(n, rv.HEADS, rv.HEAD_DIM)
        aout = np.zeros_like(qh)
        scale = np.float32(1.0 / math.sqrt(rv.HEAD_DIM))
        for a, b in zip(segs[:-1], segs[1:]):
            a, b = int(a), int(b)
            qs = qh[a:b].transpose(1, 0, 2)
            ks = kh[a:b].transpose(1, 0, 2)
            vs = vh[a:b].transpose(1, 0, 2)
            scores = np.einsum("htd,hsd->hts", qs, ks) * scale
            scores -= scores.max(axis=-1, keepdims=True)
            pr = np.exp(scores.astype(np.float32))
            pr /= pr.sum(axis=-1, keepdims=True)
            aout[a:b] = np.einsum("hts,hsd->thd", pr, vs).transpose(0, 1, 2)
        proj = linear(aout.reshape(n, rv.HEADS * rv.HEAD_DIM), g.mat(p + "attn_out.weight")) + \
            g.vec(p + "attn_out.bias").reshape(1, -1)
        x = (x + proj).astype(np.float32)
        h2 = layer_norm(x, g.vec(p + "ln2.weight"), g.vec(p + "ln2.bias"))
        f1 = gelu(linear(h2, g.mat(p + "ffn_up.weight")) + g.vec(p + "ffn_up.bias").reshape(1, -1))
        f2 = linear(f1, g.mat(p + "ffn_down.weight")) + g.vec(p + "ffn_down.bias").reshape(1, -1)
        x = (x + f2).astype(np.float32)

    inv_perm = np.argsort(win_idx)
    x = x[inv_perm]
    x = layer_norm(x, g.vec("v.post_ln.weight"), g.vec("v.post_ln.bias"))
    merged = rv.pixel_shuffle_reference(x, gh, gw)
    h = gelu(linear(merged, g.mat("mm.0.weight")))
    h = gelu(linear(h, g.mat("mm.1.weight")))
    h = linear(h, g.mat("mm.2.weight"))
    ms = np.mean(h.astype(np.float32) ** 2, axis=-1, keepdims=True)
    return (h / np.sqrt(ms + np.float32(1e-5))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "fixtures", "full_ref_f32_28x28.f32"))
    args = ap.parse_args()
    H = W = 28
    rgb = np.empty((H, W, 3), dtype=np.uint8)
    for y in range(H):
        for x in range(W):
            for c in range(3):
                rgb[y, x, c] = (x * 7 + y * 13 + c * 41) & 255
    out = reference_forward32(rgb, mmproj=args.mmproj)
    out.astype(np.float32).tofile(args.out)
    print(f"wrote {args.out} shape={out.shape} rms={np.sqrt(np.mean(out*out)):.6f}")


if __name__ == "__main__":
    main()
