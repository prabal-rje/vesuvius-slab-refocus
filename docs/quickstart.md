# Quickstart

This guide shows how to install `vesuvius-slab-refocus`, run the offline demo, refocus a `(D, H, W)` CT slab, and shift a VC3D `.tifxyz` surface mesh.

## 1. Install

Use `uv` or `pip` with Python 3.11 or newer. Only `numpy` and `scipy` are required.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## 2. Run the reproducible offline demo

```bash
vesuvius-refocus demo --size 128 --seed 2026 --max-warp 3.0 --out-dir outputs/demo
```

The command synthesizes a 3-wrap defocused papyrus slab, solves the global Ishikawa min-cut and continuous KKT depth field on CPU in about 1 second, and writes `outputs/demo/synthetic_defocus_recovery.png` and `outputs/demo/demo_summary.json`.

## 3. Refocus an existing CT slab

Provide a uint8 `(D, H, W)` array saved as `.npy` or `.npz` (default array key `ct_dhw`):

```bash
vesuvius-refocus slab input_slab.npy outputs/focused_slab.npz \
  --tau 8.0 \
  --pitch 14.0 \
  --voxel-um 9.6 \
  --polarity pos \
  --out-depth 21 \
  --panel outputs/comparison.png
```

Outputs:

- `outputs/focused_slab.npz`: integrity-checked resliced CT volume, observed-voxel mask, and pure-CT tear, bubble, and outlier masks.
- `outputs/focused_slab.delta.npy`: solved sub-voxel depth correction field `delta_hw` in slab depth voxels.
- `outputs/comparison.png`: side-by-side center slice, depth cross-section trajectory, and shift heatmap.

## 4. Shift a VC3D `.tifxyz` mesh

Apply the solved shift field along the mesh's unit surface normals to write a new VC3D-compatible `.tifxyz` directory:

```bash
vesuvius-refocus tifxyz path/to/segment.tifxyz outputs/segment_refocused.tifxyz \
  --delta-npy outputs/focused_slab.delta.npy \
  --normal-sign 1.0 \
  --depth-step-vox 1.0
```

## 5. Python SDK example

See [docs/examples/refocus_sdk_example.py](examples/refocus_sdk_example.py) for a complete runnable script.
