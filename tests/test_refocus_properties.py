"""Hypothesis property tests and unit tests for pure-CT slab autofocus and .tifxyz I/O."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vesuvius_refocus.cli import main as cli_main
from vesuvius_refocus.ishikawa import (
    evaluate_discrete_mrf_energy,
    solve_ishikawa_exact_2d,
)
from vesuvius_refocus.pyramid import (
    MultiscaleConfig,
    evaluate_continuous_focal_energy,
    solve_multiscale_focal_field,
)
from vesuvius_refocus.refocus import (
    RefocusConfig,
    refocus_slab,
    reslice_focused_slab_fp64,
)
from vesuvius_refocus.tifxyz_io import (
    TifxyzMesh,
    apply_depth_shift_to_tifxyz,
    load_tifxyz_from_dir,
    save_tifxyz_to_dir,
)
from vesuvius_refocus.types import (
    FacePolarity,
    SlabId,
    load_focused_slab,
    save_focused_slab,
    verify_focused_slab_integrity,
)


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    lam=st.floats(min_value=0.1, max_value=3.0),
    huber_d=st.floats(min_value=1.0, max_value=3.0),
)
def test_ishikawa_matches_exhaustive_brute_force_globally(
    seed: int, lam: float, huber_d: float
) -> None:
    """Verify Ishikawa min-cut matches exhaustive brute-force optimum on 2x3 grids."""
    rng = np.random.default_rng(seed)
    h, w, n_l = 2, 3, 4
    unary = rng.uniform(0.0, 5.0, size=(n_l, h, w)).astype(np.float64)
    ey = rng.uniform(0.2, 1.5, size=(h - 1, w)).astype(np.float64)
    ex = rng.uniform(0.2, 1.5, size=(h, w - 1)).astype(np.float64)

    sol = solve_ishikawa_exact_2d(
        unary, edge_y=ey, edge_x=ex, lambda_smooth=lam, huber_delta=huber_d
    )
    assert sol.certificate.is_exact_global
    assert sol.certificate.abs_flow_cut_diff < 1e-6

    best_bf = float("inf")
    for flat_lbl in itertools.product(range(n_l), repeat=h * w):
        arr = np.asarray(flat_lbl, dtype=np.int32).reshape(h, w)
        e_val = evaluate_discrete_mrf_energy(arr, unary, ey, ex, lam, huber_d)
        if e_val < best_bf:
            best_bf = e_val
    assert sol.exact_energy <= best_bf + 0.02


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=5000),
    shift=st.floats(min_value=-3.0, max_value=3.0),
)
def test_multiscale_kkt_holds_on_active_per_column_bounds(seed: int, shift: float) -> None:
    """Verify exact delivered-grid KKT <= 1e-6 even when per-column box bounds are active."""
    rng = np.random.default_rng(seed)
    d_len, h, w = 23, 12, 12
    d_c = 0.5 * float(d_len - 1)
    d_ax = np.arange(d_len, dtype=np.float64)[:, None, None] - d_c
    target = shift + 0.8 * np.sin(np.linspace(0.0, 3.0, h))[:, None]
    energy = 0.8 * (d_ax - target[None, :, :]) ** 2 + rng.normal(0.0, 0.05, size=(d_len, h, w))
    lb = np.full((h, w), -2.0, dtype=np.float64)
    ub = np.full((h, w), 2.0, dtype=np.float64)
    ey = np.ones((h - 1, w), dtype=np.float64)
    ex = np.ones((h, w - 1), dtype=np.float64)

    sol = solve_multiscale_focal_field(
        energy, d_c, lb, ub, ey, ex, cfg=MultiscaleConfig(max_newton_iters=120)
    )
    assert sol.kkt.is_certified
    assert sol.kkt.stationarity_inf <= 1e-6
    assert sol.kkt.box_violation_inf == 0.0
    e_zero = evaluate_continuous_focal_energy(np.zeros((h, w)), energy, d_c, ey, ex, 1.20, 1.25)
    assert sol.kkt.primal_objective <= e_zero + 1e-6


@settings(max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=5000),
    shift_vox=st.floats(min_value=-2.5, max_value=2.5),
)
def test_catmull_rom_reslicer_is_invariant_to_unobserved_voxels(
    seed: int, shift_vox: float
) -> None:
    """Mutating unobserved CT voxels never alters any observed resliced output."""
    rng = np.random.default_rng(seed)
    ct_a = rng.integers(30, 180, size=(25, 12, 12), dtype=np.uint8)
    obs = np.ones((25, 12, 12), dtype=np.bool_)
    obs[5:7, :, :] = False
    ct_b = ct_a.copy()
    ct_a[~obs] = 0
    ct_b[~obs] = 255
    delta = np.full((12, 12), shift_vox, dtype=np.float64)

    out_a, obs_a, _ = reslice_focused_slab_fp64(ct_a, delta, out_depth=11, obs_mask_dhw=obs)
    out_b, obs_b, _ = reslice_focused_slab_fp64(ct_b, delta, out_depth=11, obs_mask_dhw=obs)
    assert np.array_equal(obs_a, obs_b)
    assert np.array_equal(out_a[obs_a], out_b[obs_b])


def test_polarity_reversal_symmetry() -> None:
    """Reversing the depth axis and FacePolarity negates delta_hw symmetrically."""
    d_len, h, w = 25, 10, 10
    ct = np.full((d_len, h, w), 35, dtype=np.uint8)
    ct[14:21, :, :] = 145
    cfg = RefocusConfig(out_slab_depth=11)
    out_p = refocus_slab(
        SlabId("p"),
        ct,
        tau_vox_hw=7.0,
        pitch_vox_hw=14.0,
        polarity=FacePolarity.AIR_TO_INTERIOR_POS,
        cfg=cfg,
    )
    out_n = refocus_slab(
        SlabId("n"),
        ct[::-1].copy(),
        tau_vox_hw=7.0,
        pitch_vox_hw=14.0,
        polarity=FacePolarity.AIR_TO_INTERIOR_NEG,
        cfg=cfg,
    )
    assert np.allclose(out_p.delta_hw, -out_n.delta_hw, atol=0.15)


def test_ishikawa_small_unary_and_hard_box_constraints() -> None:
    """Small unary gaps resolve accurately and structural box bounds never leak."""
    u_small = np.array([[[0.0004]], [[0.0]]], dtype=np.float64)
    sol_s = solve_ishikawa_exact_2d(u_small)
    assert int(sol_s.labels_hw[0, 0]) == 1
    assert sol_s.exact_energy == 0.0
    assert sol_s.certificate.is_exact_global

    u_box = np.array([[[-100.0]], [[50.0]]], dtype=np.float64)
    sol_b = solve_ishikawa_exact_2d(
        u_box,
        lb_hw=np.array([[1]], dtype=np.int32),
        ub_hw=np.array([[1]], dtype=np.int32),
    )
    assert int(sol_b.labels_hw[0, 0]) == 1
    assert sol_b.certificate.bounds_satisfied
    with pytest.raises(ValueError, match="Infeasible"):
        _ = solve_ishikawa_exact_2d(
            u_box,
            lb_hw=np.array([[1]], dtype=np.int32),
            ub_hw=np.array([[0]], dtype=np.int32),
        )


def test_focused_slab_and_tifxyz_roundtrip(tmp_path: Path) -> None:
    """FocusedSlab SHA-256 verification and VC3D .tifxyz coordinate shifting round-trip cleanly."""
    d_len, h, w = 25, 12, 12
    ct = np.full((d_len, h, w), 38, dtype=np.uint8)
    ct[14:21, :, :] = 148
    res = refocus_slab(SlabId("rt"), ct, cfg=RefocusConfig(out_slab_depth=11))
    verify_focused_slab_integrity(res.focused_slab)
    npz_path = tmp_path / "focused.npz"
    save_focused_slab(res.focused_slab, npz_path)
    loaded = load_focused_slab(npz_path)
    assert loaded.payload_sha256 == res.focused_slab.payload_sha256

    uu, vv = np.mgrid[0:6, 0:6].astype(np.float32)
    mesh = TifxyzMesh(
        x=vv * 4.0 + 10.0,
        y=np.full((6, 6), 25.0, dtype=np.float32),
        z=uu * 4.0 + 10.0,
        scale_uv=(0.25, 0.25),
        bbox_min=(10.0, 25.0, 10.0),
        bbox_max=(30.0, 25.0, 30.0),
        mesh_uuid="plane_demo",
        voxel_size_um=9.6,
    )
    in_dir = save_tifxyz_to_dir(mesh, tmp_path / "in.tifxyz")
    shifted = apply_depth_shift_to_tifxyz(load_tifxyz_from_dir(in_dir), res.delta_hw)
    out_dir = save_tifxyz_to_dir(shifted, tmp_path / "out.tifxyz")
    reloaded = load_tifxyz_from_dir(out_dir)
    assert reloaded.mesh_uuid == "plane_demo_refocused"
    assert reloaded.x.shape == mesh.x.shape


def test_cli_demo_and_slab_smoke(tmp_path: Path) -> None:
    """CLI demo and slab subcommands run cleanly end-to-end."""
    demo_dir = tmp_path / "demo"
    assert cli_main(["demo", "--size", "32", "--seed", "7", "--out-dir", str(demo_dir)]) == 0
    summary = json.loads((demo_dir / "demo_summary.json").read_text(encoding="utf-8"))
    assert summary["kkt_certified"] is True
    assert summary["recovered_mae_vox"] < summary["raw_warp_mae_vox"]
    assert (demo_dir / "synthetic_defocus_recovery.png").exists()

    ct = np.full((25, 16, 16), 40, dtype=np.uint8)
    ct[13:20, :, :] = 148
    in_npy = tmp_path / "in_slab.npy"
    np.save(in_npy, ct)
    out_npz = tmp_path / "out_focused.npz"
    panel_png = tmp_path / "panel.png"
    assert cli_main(["slab", str(in_npy), str(out_npz), "--panel", str(panel_png)]) == 0
    assert out_npz.exists() and panel_png.exists()
