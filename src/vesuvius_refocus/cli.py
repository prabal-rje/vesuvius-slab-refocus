"""Command-line interface for pure-CT slab autofocus (``vesuvius-refocus``).

Subcommands:
- ``demo``: Run a reproducible offline synthetic defocus recovery benchmark and save a PNG panel.
- ``slab``: Refocus a ``(D, H, W)`` uint8 ``.npy`` or ``.npz`` CT slab and save the focused output.
- ``tifxyz``: Apply a solved ``delta_hw.npy`` shift (or slab-derived shift) to a VC3D ``.tifxyz``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from vesuvius_refocus.png_io import render_refocus_comparison_panel, save_png_rgb
from vesuvius_refocus.refocus import RefocusConfig, refocus_slab
from vesuvius_refocus.tifxyz_io import (
    apply_depth_shift_to_tifxyz,
    load_tifxyz_from_dir,
    save_tifxyz_to_dir,
)
from vesuvius_refocus.types import (
    FacePolarity,
    Float64Array,
    SlabId,
    UInt8Array,
    save_focused_slab,
)


def make_synthetic_defocused_slab(
    shape_dhw: tuple[int, int, int] = (33, 128, 128),
    *,
    seed: int = 2026,
    max_warp_vox: float = 3.0,
) -> tuple[UInt8Array, Float64Array]:
    """Generate a deterministic multi-layer papyrus slab with known smooth depth ripples."""
    d_len, h, w = shape_dhw
    rng = np.random.default_rng(seed)
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    delta_true = (
        0.55 * max_warp_vox * np.sin(2.4 * yy + 0.4) * np.cos(1.8 * xx - 0.3)
        + 0.45 * max_warp_vox * np.cos(1.3 * yy - 2.1 * xx)
    )
    d_center = 0.5 * float(d_len - 1)
    d_ax = np.arange(d_len, dtype=np.float64)[:, None, None]
    tau = 7.5
    pitch = 14.0

    # Fiber pattern strictly on the target writing surface (y-oriented papyrus fibers)
    fiber_y = 14.0 * np.sin(2.0 * np.pi * np.arange(w, dtype=np.float64) / 5.5)[None, :]
    fiber_x = 8.0 * np.cos(2.0 * np.pi * np.arange(h, dtype=np.float64) / 7.0)[:, None]
    ct = np.full(shape_dhw, 42.0, dtype=np.float64)
    for k_wrap in (-1, 0, 1):
        skin = d_center + delta_true + float(k_wrap) * pitch
        dist = d_ax - skin[None, :, :]
        in_sheet = 0.5 * (1.0 + np.tanh(dist / 0.85)) * 0.5 * (1.0 + np.tanh((tau - dist) / 0.85))
        body = 102.0 + (fiber_y + fiber_x)[None, :, :] * np.exp(-0.5 * ((dist - 1.2) / 1.4) ** 2)
        ct += in_sheet * body
    ct += rng.normal(0.0, 4.2, size=shape_dhw)
    return np.clip(np.rint(ct), 0, 255).astype(np.uint8), delta_true


def _load_slab_array(path: Path, key: str) -> UInt8Array:
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.uint8)
    with np.load(path, allow_pickle=False) as d:
        arr_key = key if key in d.files else d.files[0]
        return np.asarray(d[arr_key], dtype=np.uint8)


def _cmd_demo(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    slab, delta_true = make_synthetic_defocused_slab(
        shape_dhw=(33, int(args.size), int(args.size)),
        seed=int(args.seed),
        max_warp_vox=float(args.max_warp),
    )
    out = refocus_slab(
        SlabId("synthetic_demo"),
        slab,
        tau_vox_hw=7.5,
        pitch_vox_hw=14.0,
        cfg=RefocusConfig(out_slab_depth=17),
    )
    wall = time.perf_counter() - t0
    err = np.abs(out.delta_hw - delta_true)
    raw_mae = float(np.mean(np.abs(delta_true)))
    rec_mae = float(np.mean(err))
    rec_p95 = float(np.percentile(err, 95.0))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = render_refocus_comparison_panel(
        slab, out.focused_slab.ct_dhw, out.delta_hw, delta_true_hw=delta_true
    )
    png_path = save_png_rgb(panel, out_dir / "synthetic_defocus_recovery.png")
    summary = {
        "shape_dhw": list(slab.shape),
        "raw_warp_mae_vox": round(raw_mae, 4),
        "recovered_mae_vox": round(rec_mae, 4),
        "recovered_p95_vox": round(rec_p95, 4),
        "kkt_certified": out.kkt.is_certified,
        "kkt_stationarity_inf": out.kkt.stationarity_inf,
        "ishikawa_exact_global": out.coarse_ishikawa.is_exact_global,
        "wall_seconds": round(wall, 3),
        "panel_png": str(png_path),
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_slab(args: argparse.Namespace) -> int:
    slab = _load_slab_array(Path(args.input), str(args.key))
    pol = (
        FacePolarity.AIR_TO_INTERIOR_POS
        if str(args.polarity) == "pos"
        else FacePolarity.AIR_TO_INTERIOR_NEG
    )
    t0 = time.perf_counter()
    res = refocus_slab(
        SlabId(Path(args.input).stem),
        slab,
        tau_vox_hw=float(args.tau),
        pitch_vox_hw=float(args.pitch),
        voxel_um=float(args.voxel_um),
        polarity=pol,
        cfg=RefocusConfig(out_slab_depth=int(args.out_depth)),
    )
    wall = time.perf_counter() - t0
    out_path = Path(args.output)
    save_focused_slab(res.focused_slab, out_path)
    np.save(out_path.with_suffix(".delta.npy"), res.delta_hw)
    if args.panel:
        panel = render_refocus_comparison_panel(slab, res.focused_slab.ct_dhw, res.delta_hw)
        save_png_rgb(panel, Path(args.panel))
    print(
        json.dumps(
            {
                "output_npz": str(out_path),
                "delta_npy": str(out_path.with_suffix(".delta.npy")),
                "delta_abs_p50_vox": round(float(np.median(np.abs(res.delta_hw))), 4),
                "delta_abs_p95_vox": round(float(np.percentile(np.abs(res.delta_hw), 95.0)), 4),
                "kkt_certified": res.kkt.is_certified,
                "kkt_stationarity_inf": res.kkt.stationarity_inf,
                "ishikawa_exact_global": res.coarse_ishikawa.is_exact_global,
                "wall_seconds": round(wall, 3),
            },
            indent=2,
        )
    )
    return 0


def _cmd_tifxyz(args: argparse.Namespace) -> int:
    mesh = load_tifxyz_from_dir(Path(args.mesh_dir))
    if args.delta_npy:
        delta_hw = np.asarray(np.load(Path(args.delta_npy), allow_pickle=False), dtype=np.float64)
    elif args.slab:
        slab = _load_slab_array(Path(args.slab), "ct_dhw")
        pol = (
            FacePolarity.AIR_TO_INTERIOR_POS
            if str(args.polarity) == "pos"
            else FacePolarity.AIR_TO_INTERIOR_NEG
        )
        res = refocus_slab(
            SlabId(mesh.mesh_uuid),
            slab,
            tau_vox_hw=float(args.tau),
            pitch_vox_hw=float(args.pitch),
            voxel_um=mesh.voxel_size_um,
            polarity=pol,
        )
        delta_hw = res.delta_hw
    else:
        raise ValueError("Provide either --delta-npy or --slab to shift a .tifxyz mesh.")
    shifted = apply_depth_shift_to_tifxyz(
        mesh,
        delta_hw,
        normal_sign=float(args.normal_sign),
        depth_step_vox=float(args.depth_step_vox),
    )
    out_dir = save_tifxyz_to_dir(shifted, Path(args.out_dir))
    print(json.dumps({"output_tifxyz": str(out_dir), "uuid": shifted.mesh_uuid}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``vesuvius-refocus`` command-line argument parser."""
    p = argparse.ArgumentParser(
        prog="vesuvius-refocus",
        description="Pure-CT multiscale Ishikawa + cubic B-spline KKT slab autofocus.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run offline synthetic defocus recovery demo.")
    p_demo.add_argument("--size", type=int, default=128)
    p_demo.add_argument("--seed", type=int, default=2026)
    p_demo.add_argument("--max-warp", type=float, default=3.0)
    p_demo.add_argument("--out-dir", type=str, default="outputs/demo")

    p_slab = sub.add_parser("slab", help="Refocus a (D, H, W) uint8 CT slab (.npy or .npz).")
    p_slab.add_argument("input", type=str)
    p_slab.add_argument("output", type=str)
    p_slab.add_argument("--key", type=str, default="ct_dhw")
    p_slab.add_argument("--tau", type=float, default=8.0)
    p_slab.add_argument("--pitch", type=float, default=14.0)
    p_slab.add_argument("--voxel-um", type=float, default=9.6)
    p_slab.add_argument("--polarity", choices=("pos", "neg"), default="pos")
    p_slab.add_argument("--out-depth", type=int, default=21)
    p_slab.add_argument("--panel", type=str, default="")

    p_mesh = sub.add_parser("tifxyz", help="Apply depth shifts directly to a VC3D .tifxyz folder.")
    p_mesh.add_argument("mesh_dir", type=str)
    p_mesh.add_argument("out_dir", type=str)
    p_mesh.add_argument("--delta-npy", type=str, default="")
    p_mesh.add_argument("--slab", type=str, default="")
    p_mesh.add_argument("--tau", type=float, default=8.0)
    p_mesh.add_argument("--pitch", type=float, default=14.0)
    p_mesh.add_argument("--polarity", choices=("pos", "neg"), default="pos")
    p_mesh.add_argument("--normal-sign", type=float, default=1.0)
    p_mesh.add_argument("--depth-step-vox", type=float, default=1.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``vesuvius-refocus``."""
    args = build_parser().parse_args(argv)
    match str(args.cmd):
        case "demo":
            return _cmd_demo(args)
        case "slab":
            return _cmd_slab(args)
        case "tifxyz":
            return _cmd_tifxyz(args)
        case other:
            raise ValueError(f"Unknown command: {other!r}")


if __name__ == "__main__":
    raise SystemExit(main())
