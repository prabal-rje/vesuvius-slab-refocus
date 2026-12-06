# Benchmarks and Honest Limitations

All commands below run locally on CPU with zero cloud compute.

## 1. Reproducible synthetic benchmark

Run:

```bash
vesuvius-refocus demo --size 128 --seed 2026 --max-warp 3.0 --out-dir outputs/demo
```

Measured on a 3-wrap `33 x 128 x 128` slab with smooth sinusoidal ripples up to `3.0` voxels (single CPU thread, `1.09 s`):

- Raw warp MAE: `1.250` voxels
- Recovered focal MAE: `0.063` voxels (`P95 = 0.098` voxels)
- Coarse Ishikawa min-cut: exact global optimum (`flow == cut`)
- Fine-grid continuous KKT stationarity: `5.62e-07` (`<= 1e-6`, certified)

![Synthetic defocus recovery panel](images/synthetic_defocus_recovery.png)

*Panel layout: top-left raw center slice before autofocus; top-right refocused center slice; bottom-left mid-row depth cross-section with ground-truth surface (yellow) and recovered trajectory (cyan); bottom-right continuous depth shift field.*

## 2. Real-CT evaluation (`PHerc1447`, CC-BY-NC 4.0)

Using a `33 x 192 x 192` crop of a public `PHerc1447` slab (`8.64 um/voxel`, physically matched `tau = 14.0` voxels and `pitch = 24.0` voxels, derived from Vesuvius Challenge Open Data under `CC-BY-NC 4.0`, see `DATA_NOTICE.md`), `scripts/generate_samples.py` applies a smooth synthetic warp (`applied_warp_mae = 0.855` voxels) and measures pure-CT recovery back to the unwarped surface:

- Applied warp MAE: `0.855` voxels
- Recovered relative MAE: `0.354` voxels (`P95 = 1.874` voxels, `kkt_certified = True`, `13.1 s` CPU)

![Real PHerc1447 refocus check](images/real_pherc1447_refocus.png)

## 3. Honest limitations

1. **Downstream ink readability on naturally defocused community segments is not yet established.** The measured focal MAE reductions come from controlled synthetic warps on synthetic and real CT slabs. Multi-slice 2.5D ink detectors (such as `reader-v3` and `Hecate`) already ingest thick slabs and may absorb moderate 1 to 4 voxel depth errors on their own. Always inspect before-and-after ink predictions on your target scroll before adopting autofocus in production.
2. **Same-wrap basin assumption.** Box bounds constrain shifts to `<= 0.45 * pitch` to prevent jumping onto neighboring wraps. If an input mesh already jumped onto the wrong sheet, re-trace the surface rather than relying on slab autofocus.
3. **Uncompressed float32 `.tifxyz` I/O.** The built-in TIFF codec reads and writes standard uncompressed float32 `.tifxyz` grids to keep dependencies minimal (`numpy` and `scipy` only). Convert compressed TIFF meshes to uncompressed float32 first or load them via `tifffile`.
