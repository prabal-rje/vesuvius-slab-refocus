"""Generate reproducible sample PNGs for vesuvius-slab-refocus documentation.

Produces:
- docs/images/synthetic_defocus_recovery.png (100% procedural, MIT licensed)
- docs/images/real_pherc1447_refocus.png (optional: uses a public PHerc1447 slab when
  --real-slab-npy is provided or streamed from Vesuvius Challenge Open Data, CC-BY-NC 4.0)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from vesuvius_refocus.cli import make_synthetic_defocused_slab
from vesuvius_refocus.png_io import render_refocus_comparison_panel, save_png_rgb
from vesuvius_refocus.refocus import RefocusConfig, refocus_slab, reslice_focused_slab_fp64
from vesuvius_refocus.types import SlabId


def generate_synthetic_sample(out_dir: Path) -> dict[str, object]:
    """Generate the MIT-clean synthetic defocus recovery panel and metrics."""
    t0 = time.perf_counter()
    slab, delta_true = make_synthetic_defocused_slab((33, 128, 128), seed=2026, max_warp_vox=3.0)
    res = refocus_slab(
        SlabId("synthetic_sample"),
        slab,
        tau_vox_hw=7.5,
        pitch_vox_hw=14.0,
        cfg=RefocusConfig(out_slab_depth=17),
    )
    wall = time.perf_counter() - t0
    err = np.abs(res.delta_hw - delta_true)
    panel = render_refocus_comparison_panel(
        slab, res.focused_slab.ct_dhw, res.delta_hw, delta_true_hw=delta_true
    )
    out_png = save_png_rgb(panel, out_dir / "synthetic_defocus_recovery.png")
    return {
        "png": str(out_png),
        "raw_warp_mae_vox": round(float(np.mean(np.abs(delta_true))), 4),
        "recovered_mae_vox": round(float(np.mean(err)), 4),
        "recovered_p95_vox": round(float(np.percentile(err, 95.0)), 4),
        "kkt_certified": res.kkt.is_certified,
        "kkt_stationarity_inf": res.kkt.stationarity_inf,
        "ishikawa_exact_global": res.coarse_ishikawa.is_exact_global,
        "wall_seconds": round(wall, 3),
    }


def generate_real_warped_sample(slab_path: Path, out_dir: Path) -> dict[str, object]:
    """Apply a known smooth warp to a public real CT slab and verify pure-CT recovery."""
    from vesuvius_refocus.types import FacePolarity

    raw = np.asarray(np.load(slab_path, allow_pickle=False), dtype=np.uint8)
    d_len, h, w = raw.shape
    h_c, w_c = min(h, 192), min(w, 192)
    y0, x0 = (h - h_c) // 2, (w - w_c) // 2
    crop = raw[:, y0 : y0 + h_c, x0 : x0 + w_c]

    # Pick physical polarity pointing from air into the brighter papyrus body near center.
    mid = d_len // 2
    mean_above = float(np.mean(crop[mid + 1 : min(d_len, mid + 6)]))
    mean_below = float(np.mean(crop[max(0, mid - 5) : mid]))
    polarity = (
        FacePolarity.AIR_TO_INTERIOR_POS
        if mean_above >= mean_below
        else FacePolarity.AIR_TO_INTERIOR_NEG
    )

    yy = np.linspace(-1.0, 1.0, h_c, dtype=np.float64)[:, None]
    xx = np.linspace(-1.0, 1.0, w_c, dtype=np.float64)[None, :]
    applied_warp = 1.4 * np.sin(2.0 * yy + 0.3) * np.cos(1.7 * xx) + 0.8 * np.cos(1.5 * yy - xx)
    out_d = min(d_len - 8, 25)
    if out_d % 2 == 0:
        out_d -= 1
    warped, _, _ = reslice_focused_slab_fp64(crop, -applied_warp, out_depth=out_d)

    t0 = time.perf_counter()
    # At 8.64 um/voxel, typical papyrus sheet thickness (~120-160 um) is ~14-18 voxels.
    res_base = refocus_slab(
        SlabId("real_unwarped"),
        crop,
        tau_vox_hw=14.0,
        pitch_vox_hw=24.0,
        voxel_um=8.64,
        polarity=polarity,
        cfg=RefocusConfig(out_slab_depth=17, max_delta_frac_pitch=0.35),
    )
    res_warp = refocus_slab(
        SlabId("real_warped"),
        warped,
        tau_vox_hw=14.0,
        pitch_vox_hw=24.0,
        voxel_um=8.64,
        polarity=polarity,
        cfg=RefocusConfig(out_slab_depth=17, max_delta_frac_pitch=0.35),
    )
    wall = time.perf_counter() - t0
    delta_rel = res_warp.delta_hw - res_base.delta_hw
    err = np.abs(delta_rel - applied_warp)
    panel = render_refocus_comparison_panel(
        warped,
        res_warp.focused_slab.ct_dhw,
        res_warp.delta_hw,
        delta_true_hw=res_base.delta_hw + applied_warp,
    )
    out_png = save_png_rgb(panel, out_dir / "real_pherc1447_refocus.png")
    return {
        "png": str(out_png),
        "polarity": polarity.name,
        "applied_warp_mae_vox": round(float(np.mean(np.abs(applied_warp))), 4),
        "recovered_mae_vox": round(float(np.mean(err)), 4),
        "recovered_p95_vox": round(float(np.percentile(err, 95.0)), 4),
        "kkt_certified": res_warp.kkt.is_certified,
        "wall_seconds": round(wall, 3),
    }


def main() -> int:
    """CLI entrypoint for regenerating documentation sample images."""
    p = argparse.ArgumentParser(description="Generate documentation sample images.")
    p.add_argument("--out-dir", type=str, default="docs/images")
    p.add_argument("--real-slab-npy", type=str, default="")
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    report: dict[str, object] = {"synthetic": generate_synthetic_sample(out_dir)}
    if args.real_slab_npy:
        report["real_pherc1447"] = generate_real_warped_sample(Path(args.real_slab_npy), out_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
