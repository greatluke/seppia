Regenerate with: python tests/muse_glimmer/vision/generate_fixtures.py
Inputs are float32/raw uint8; *.bf16 are raw uint16 little-endian BF16.
pos fixture: grid_h=4 grid_w=6 hidden=8 patches=24
rope fixture: rows=3 hidden=1536 heads=16 head_dim=96
attn fixture: rows=12 segments=[0,5,12]
shuffle fixture: grid_h=4 grid_w=6 hidden=16
