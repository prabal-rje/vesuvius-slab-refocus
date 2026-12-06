# Architecture and Mathematical Formulation

`vesuvius-slab-refocus` corrects smooth residual focal-depth ripples in already-unrolled Herculaneum papyrus surface slabs using raw CT geometry alone. It never reads ink probability maps, so it cannot hallucinate strokes or pull blank papyrus toward false contrast.

## 1. Pure-CT surface unary (`unary.py`)

Given an input slab `ct_dhw` of shape `(D, H, W)` and an optional observation mask `obs_mask_dhw`:

1. **Robust standardization:** Observed voxels are scaled by their median and interquartile range. Unobserved voxels are filled with the median (zero) rather than dark air.
2. **Normalized convolution:** 3D Gaussian smoothing divides by smoothed observation weights so missing scan stripes or cutouts produce neutral unaries instead of fake edges.
3. **Thickness-adaptive support:** Along each column `(y, x)`, the unary combines oriented surface gradient, interior sheet support sampled at `0.18*tau`, `0.36*tau`, and `0.54*tau` (robust to internal split bubbles), and a contact-safe outside term that rewards either open air or a pressed sheet-to-sheet seam trough.
4. **Structural discontinuity weights:** Smoothness weights relax automatically across large column profile jumps (real creases and tears).

## 2. Global initialization via exact Ishikawa min-cut (`ishikawa.py`)

On the coarse pyramid grid (`<= 64 x 64`), the solver minimizes the convex discrete Huber MRF globally via Ishikawa (2003) s-t graph construction and Dinic maximum flow (`scipy.sparse.csgraph.maximum_flow`).

- Per-column box bounds `[lb, ub]` are enforced structurally by infinite-capacity edges.
- Exact telescoping boundary-unary corrections ensure the s-t cut capacity matches the discrete MRF energy identically.
- Every solve emits an `IshikawaCutCertificate` checking exact integer `flow == cut` equality and an explicit capacity quantization bound.

## 3. Shifted-unary pyramid and FP64 KKT polish (`pyramid.py`)

Coarse pooling of tilted surfaces smears depth unaries across `slope * cell_width`. Intermediate pyramid levels shift fine depth columns by the prolonged coarse `delta` before pooling.

On the delivered fine grid, the discrete unary is interpolated with a C^2 uniform cubic B-spline and paired with an edge-weighted Charbonnier smoothness penalty. Active-set red-black Gauss-Seidel damped Newton, cancellation-free L-BFGS-B, and matrix-free Jacobi-PCG Newton polish the field in strict IEEE `float64` until the projected-gradient infinity norm drops below `1e-6` (`KktCertificate.is_certified == True`).

## 4. Exact finite-support reslicing (`refocus.py`)

The output slab is resliced with a 4-tap Catmull-Rom cubic kernel (zero IIR prefiltering). An output voxel is marked observed (`obs_dhw == True`) only when all four contributing input taps are in bounds and observed, guaranteeing bit-invariance to unobserved voxels.
