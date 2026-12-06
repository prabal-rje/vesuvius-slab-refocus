# Contributing to vesuvius-slab-refocus

Thank you for contributing. This package is an open-source, MIT-licensed tool for the Vesuvius Challenge community.

## What makes a strong pull request

- Targets real unrolled Herculaneum scroll data (`OME-Zarr` slabs or VC3D `.tifxyz` meshes) or fixes a concrete reproducibility or numerical issue.
- Includes before-and-after metrics and visual images (center slice plus depth cross-section) when modifying the unary, Ishikawa solver, or KKT polish.
- Keeps dependencies minimal (`numpy` and `scipy` only, MIT/BSD-compatible) and avoids adding non-permissive code or raw CT data arrays to the repository.

## Development checks

Run all checks locally before opening a pull request:

```bash
ruff check src tests scripts docs/examples
pyright
pytest
```

Please verify that no raw `CC-BY-NC 4.0` CT volume arrays or embargoed scroll data are committed to the repository.
