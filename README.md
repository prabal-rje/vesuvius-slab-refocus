# vesuvius-slab-refocus

[![MIT licensed][licence-badge]][licence-url]
[![Discord chat][discord-badge]][discord-url]

From the [Vesuvius Challenge](https://scrollprize.org) community, a lightweight pure-CT Python library and CLI for correcting smooth residual focal-depth ripples in unrolled Herculaneum papyrus surface slabs:

- Solves global coarse depth trajectories via exact Ishikawa (2003) s-t min-cut (`scipy.sparse.csgraph.maximum_flow`) with zero multi-restart variance
- Polishes continuous sub-voxel depth fields on the native fine grid in strict IEEE `float64` (C^2 cubic B-spline unary and edge-weighted Charbonnier smoothness) to projected-gradient KKT stationarity below `1e-6`
- Operates strictly on raw CT intensities and pure geometry (zero ink model inputs, preventing stroke hallucination on blank papyrus)
- Reslices slabs with an exact 4-tap Catmull-Rom cubic kernel and strict observed-footprint propagation (bit-invariant to missing CT voxels and dead scan stripes)
- Reads and writes native VC3D `.tifxyz` directories and shifts mesh vertices along unit surface normals
- Runs locally on CPU with only `numpy` and `scipy` (zero GPU or cloud dependencies)

---

### Entrypoints

- `vesuvius-refocus demo` ([docs/quickstart.md](docs/quickstart.md)): runs a reproducible offline 3-wrap synthetic defocus recovery benchmark and saves a 2x2 diagnostic comparison PNG plus JSON metrics.
- `vesuvius-refocus slab` ([docs/quickstart.md](docs/quickstart.md)): refocuses a `(D, H, W)` uint8 `.npy` or `.npz` CT slab, writes an integrity-checked focused slab `.npz` plus `.delta.npy` shift field, and optionally renders a diagnostic PNG.
- `vesuvius-refocus tifxyz` ([docs/quickstart.md](docs/quickstart.md)): applies a solved depth shift field (or computes one from a slab) along unit surface normals of a VC3D `.tifxyz` folder and writes a new `.tifxyz` mesh.

---

## Installation

Install in an isolated environment using `uv` or `pip` (Python 3.11+):

```bash
git clone https://github.com/prabal-rje/vesuvius-slab-refocus.git
cd vesuvius-slab-refocus
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Verify the full test suite (doctests, unit tests, and Hypothesis property tests):

```bash
pytest
```

---

## Quickstart

### CLI

```bash
# 1. Offline reproducible demo (~1-2 seconds on CPU)
vesuvius-refocus demo --size 128 --seed 2026 --max-warp 3.0 --out-dir outputs/demo

# 2. Refocus a (D, H, W) CT slab and emit a diagnostic PNG
vesuvius-refocus slab path/to/slab.npy outputs/focused.npz \
  --tau 8.0 --pitch 14.0 --voxel-um 9.6 --polarity pos --panel outputs/panel.png

# 3. Shift a VC3D .tifxyz mesh along its unit normals
vesuvius-refocus tifxyz path/to/segment.tifxyz outputs/segment_refocused.tifxyz \
  --delta-npy outputs/focused.delta.npy
```

### Python SDK

```python
import numpy as np
from vesuvius_refocus import FacePolarity, RefocusConfig, SlabId, refocus_slab

slab_dhw = np.load("path/to/slab.npy")  # (D, H, W) uint8
result = refocus_slab(
    SlabId("my_segment"),
    slab_dhw,
    tau_vox_hw=8.0,
    pitch_vox_hw=14.0,
    voxel_um=9.6,
    polarity=FacePolarity.AIR_TO_INTERIOR_POS,
    cfg=RefocusConfig(out_slab_depth=21),
)
print("KKT certified:", result.kkt.is_certified, "stationarity:", result.kkt.stationarity_inf)
focused_ct = result.focused_slab.ct_dhw
delta_vox = result.delta_hw
```

See [docs/examples/refocus_sdk_example.py](docs/examples/refocus_sdk_example.py) for a full runnable example.

---

## Sample Results

### Offline synthetic defocus recovery (MIT)

![Synthetic defocus recovery](docs/images/synthetic_defocus_recovery.png)

*Top-left: raw center slice with smooth sinusoidal defocus up to 3.0 voxels. Top-right: center slice after pure-CT autofocus. Bottom-left: mid-row depth cross-section showing ground truth (yellow) and solved trajectory (cyan). Bottom-right: continuous depth shift field.*

### Real CT warp recovery on `PHerc1447` (CC-BY-NC 4.0)

![Real PHerc1447 refocus check](docs/images/real_pherc1447_refocus.png)

*Derived from public `PHerc1447` Vesuvius Challenge Open Data (`CC-BY-NC 4.0`, see [DATA_NOTICE.md](DATA_NOTICE.md)). Reproducible via `python3 scripts/generate_samples.py`.*

---

## Honest Limitations

- **Downstream ink readability is not yet proven on naturally defocused segments.** Controlled warp recovery is measured on synthetic and warped real CT slabs; modern multi-slice 2.5D ink models (`reader-v3`, `Hecate`) may already tolerate moderate depth ripples. Always verify before-and-after ink predictions on your scroll.
- **Same-wrap shifts only.** Per-column box bounds restrict shifts to `<= 0.45 * pitch` so the solver stays on the target sheet and cannot fix a mesh that already jumped across wraps.
- **Uncompressed float32 `.tifxyz`.** Built-in TIFF I/O uses stdlib-only uncompressed float32 TIFF to avoid extra dependencies.

---

## Documentation

- [docs/quickstart.md](docs/quickstart.md): CLI walkthrough and input/output formats
- [docs/architecture.md](docs/architecture.md): pure-CT unary, Ishikawa min-cut, and FP64 KKT math
- [docs/benchmarks.md](docs/benchmarks.md): measured recovery metrics and honest caveats
- [docs/examples/refocus_sdk_example.py](docs/examples/refocus_sdk_example.py): runnable Python SDK script
- [DATA_NOTICE.md](DATA_NOTICE.md): data licensing and Vesuvius Challenge attribution

## Related Standalone Tools

- [vesuvius-ct-synth](https://github.com/prabal-rje/vesuvius-ct-synth): multi-scale procedural synchrotron micro-CT simulator (whole scrolls, multi-size cubes, unrolled surfaces with focal-offset GT, synthetic 3D ink, and OME-Zarr/VC3D exports).
- [vesuvius-bilayer-unroll](https://github.com/prabal-rje/vesuvius-bilayer-unroll): pure-CT multi-scale coupled bilayer HMM unrolling with VC3D `.tifxyz` export.

---

## License

Code, tests, documentation, and procedural synthetic images are released under the [MIT License](LICENSE). Any real-scroll figures derived from Vesuvius Challenge CT scans are subject to the Vesuvius Challenge `CC-BY-NC 4.0` data license (see [DATA_NOTICE.md](DATA_NOTICE.md)).

[licence-badge]: https://img.shields.io/badge/license-MIT-blue
[licence-url]: LICENSE
[discord-badge]: https://img.shields.io/discord/1079907749569237093.svg?logo=discord&style=flat-square
[discord-url]: https://discord.com/invite/V4fJhvtaQn
