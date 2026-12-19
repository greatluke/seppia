#!/usr/bin/env python3
"""Regenerates the small binary golden fixtures for the vision C++/CUDA tests."""
from __future__ import annotations

import os
import numpy as np

import reference_vision as rv

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def write_u16(name, arr_f32):
    arr = np.asarray(arr_f32, dtype=np.float32)
    # round to bf16 bits
    u = arr.view(np.uint32)
    bits = (((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16) << 16).view(np.float32)
    u16 = (bits.view(np.uint32) >> 16).astype(np.uint16)
    u16.tofile(os.path.join(OUT, name))


def main():
    os.makedirs(OUT, exist_ok=True)
    # Preprocessing fixtures
    rng = np.random.default_rng(20261219)
    for name, h, w in [("a_40x40", 40, 40), ("c_31x29", 31, 29), ("b_56x84", 56, 84)]:
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        rgb.tofile(os.path.join(OUT, f"prep_{name}.rgb"))
        patches, th, tw, gh, gw = rv.preprocess_reference(rgb)
        patches.astype(np.float32).tofile(os.path.join(OUT, f"prep_{name}.patches.f32"))
        print(f"prep {name}: {h}x{w} -> {th}x{tw} grid {gh}x{gw}")

    # Patch embedding assemble fixture (non-square 4x6 grid, hidden=8)
    rng = np.random.default_rng(7)
    gh, gw, hidden = 4, 6, 8
    n = gh * gw
    g0 = rng.standard_normal((n, hidden)).astype(np.float32)
    g1 = rng.standard_normal((n, hidden)).astype(np.float32)
    table = rng.standard_normal((1024, hidden)).astype(np.float32)
    g0.tofile(os.path.join(OUT, "pos_g0.f32"))
    g1.tofile(os.path.join(OUT, "pos_g1.f32"))
    table.tofile(os.path.join(OUT, "pos_table.f32"))
    gb = rv.bf16_round(g0 + g1)
    pos = rv.bf16_round(rv.position_embedding_lookup_hf(table, gh, gw))
    out = rv.bf16_round(gb + pos)
    write_u16("pos_out.bf16", out)

    # RoPE + bias fixture (3 tokens, full 16 heads x 96)
    rng = np.random.default_rng(11)
    rows = 3
    qlin = rng.standard_normal((rows, 1536)).astype(np.float32)
    klin = rng.standard_normal((rows, 1536)).astype(np.float32)
    bq = (rng.standard_normal(1536) * 0.1).astype(np.float32)
    bk = (rng.standard_normal(1536) * 0.1).astype(np.float32)
    pos_w = np.array([1, 3, 2], dtype=np.int32)
    pos_h = np.array([2, 1, 5], dtype=np.int32)
    inv = rv.inv_freq_rope()
    qlin.tofile(os.path.join(OUT, "rope_qlin.f32"))
    klin.tofile(os.path.join(OUT, "rope_klin.f32"))
    bq.tofile(os.path.join(OUT, "rope_bq.f32"))
    bk.tofile(os.path.join(OUT, "rope_bk.f32"))
    pos_w.tofile(os.path.join(OUT, "rope_pos_w.i32"))
    pos_h.tofile(os.path.join(OUT, "rope_pos_h.i32"))
    inv.tofile(os.path.join(OUT, "rope_inv_freq.f32"))
    write_u16("rope_qout.bf16", rv.apply_rope_interleaved_gguf(qlin, bq, pos_w, pos_h, inv))
    write_u16("rope_kout.bf16", rv.apply_rope_interleaved_gguf(klin, bk, pos_w, pos_h, inv))

    # Online attention fixture (12 tokens, segments [0,5,12])
    rng = np.random.default_rng(23)
    rows = 12
    q = rng.standard_normal((rows, 1536)).astype(np.float32) * 0.5
    k = rng.standard_normal((rows, 1536)).astype(np.float32) * 0.5
    v = rng.standard_normal((rows, 1536)).astype(np.float32) * 0.5
    segs = np.array([0, 5, 12], dtype=np.int32)
    q.tofile(os.path.join(OUT, "attn_q.bf16.f32"))
    k.tofile(os.path.join(OUT, "attn_k.bf16.f32"))
    v.tofile(os.path.join(OUT, "attn_v.bf16.f32"))
    # inputs are rounded to bf16 before the kernel
    qb, kb, vb = rv.bf16_round(q), rv.bf16_round(k), rv.bf16_round(v)
    segs.tofile(os.path.join(OUT, "attn_segments.i32"))
    write_u16("attn_out.bf16", rv.attention_reference(qb, kb, vb, segs))

    # Pixel shuffle fixture (4x6 grid, hidden=16)
    rng = np.random.default_rng(31)
    x = rv.bf16_round(rng.standard_normal((24, 16)).astype(np.float32))
    x.tofile(os.path.join(OUT, "shuffle_src.bf16.f32"))
    write_u16("shuffle_out.bf16", rv.pixel_shuffle_reference(x, 4, 6))

    # Small ASCII fixture info
    with open(os.path.join(OUT, "README.txt"), "w") as f:
        f.write("Regenerate with: python tests/muse_glimmer/vision/generate_fixtures.py\n")
        f.write("Inputs are float32/raw uint8; *.bf16 are raw uint16 little-endian BF16.\n")
        f.write("pos fixture: grid_h=4 grid_w=6 hidden=8 patches=24\n")
        f.write("rope fixture: rows=3 hidden=1536 heads=16 head_dim=96\n")
        f.write("attn fixture: rows=12 segments=[0,5,12]\n")
        f.write("shuffle fixture: grid_h=4 grid_w=6 hidden=16\n")


if __name__ == "__main__":
    main()
