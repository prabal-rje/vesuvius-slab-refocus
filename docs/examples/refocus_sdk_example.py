"""Minimal Python SDK example for pure-CT slab autofocus and VC3D .tifxyz shifting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vesuvius_refocus import (
    FacePolarity,
    RefocusConfig,
    SlabId,
    TifxyzMesh,
    apply_depth_shift_to_tifxyz,
    refocus_slab,
    save_focused_slab,
    save_tifxyz_to_dir,
)
from vesuvius_refocus.cli import make_synthetic_defocused_slab
from vesuvius_refocus.png_io import render_refocus_comparison_panel, save_png_rgb


def main() -> None:
    """Run slab autofocus on a synthetic warped slab and emit a shifted .tifxyz mesh."""
    slab_dhw, delta_true = make_synthetic_defocused_slab((33, 96, 96), seed=42, max_warp_vox=2.8)
    result = refocus_slab(
        SlabId("sdk_demo"),
        slab_dhw,
        tau_vox_hw=7.5,
        pitch_vox_hw=14.0,
        voxel_um=9.6,
        polarity=FacePolarity.AIR_TO_INTERIOR_POS,
        cfg=RefocusConfig(out_slab_depth=17),
    )
    mae_before = float(np.mean(np.abs(delta_true)))
    mae_after = float(np.mean(np.abs(result.delta_hw - delta_true)))
    print(f"Raw warp MAE: {mae_before:.3f} vox -> Refocused MAE: {mae_after:.3f} vox")
    print(f"KKT certified: {result.kkt.is_certified} (inf-norm {result.kkt.stationarity_inf:.2e})")

    out_dir = Path("outputs/sdk_example")
    save_focused_slab(result.focused_slab, out_dir / "focused_slab.npz")
    panel = render_refocus_comparison_panel(
        slab_dhw, result.focused_slab.ct_dhw, result.delta_hw, delta_true_hw=delta_true
    )
    save_png_rgb(panel, out_dir / "comparison.png")

    uu, vv = np.mgrid[0:24, 0:24].astype(np.float32)
    mesh = TifxyzMesh(
        x=vv * 4.0 + 10.0,
        y=np.full((24, 24), 50.0, dtype=np.float32),
        z=uu * 4.0 + 10.0,
        scale_uv=(0.25, 0.25),
        bbox_min=(10.0, 50.0, 10.0),
        bbox_max=(102.0, 50.0, 102.0),
        mesh_uuid="sdk_plane",
        voxel_size_um=9.6,
    )
    shifted = apply_depth_shift_to_tifxyz(mesh, result.delta_hw)
    save_tifxyz_to_dir(shifted, out_dir / "sdk_plane_refocused.tifxyz")
    print(f"Saved outputs under {out_dir}")


if __name__ == "__main__":
    main()
