"""Pure-CT slab autofocus public API and exact finite-support Catmull-Rom reslicing.

File map:
- Configuration and diagnostic output records: RefocusConfig, RefocusResult.
- Finite-support 4-tap Catmull-Rom reslicer with exact observed-footprint propagation.
- Public pure-CT refocus entry point: refocus_slab.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from vesuvius_refocus.pyramid import (
    MultiscaleConfig,
    evaluate_continuous_focal_energy,
    solve_multiscale_focal_field,
)
from vesuvius_refocus.types import (
    BoolArray,
    FacePolarity,
    Float64Array,
    FocusedSlab,
    IshikawaCutCertificate,
    KktCertificate,
    SlabId,
    UInt8Array,
    make_focused_slab,
)
from vesuvius_refocus.unary import UnaryConfig, compile_pure_ct_unary

# === Configuration and diagnostic output records ===

_MIN_DEPTH_MARGIN_VOX: Final[float] = 2.0


@dataclass(frozen=True, slots=True)
class RefocusConfig:
    """Immutable configuration for pure-CT slab autofocus."""

    max_delta_frac_pitch: float = 0.45
    out_slab_depth: int = 21
    unary_cfg: UnaryConfig = UnaryConfig()
    solver_cfg: MultiscaleConfig = MultiscaleConfig()


@dataclass(frozen=True, slots=True)
class RefocusResult:
    """Complete pure-CT refocusing result: focused slab, shift field, and optimality proofs."""

    focused_slab: FocusedSlab
    delta_hw: Float64Array
    kkt: KktCertificate
    coarse_ishikawa: IshikawaCutCertificate
    delivered_energy: float
    zero_shift_energy: float


# === Exact finite-support 4-tap Catmull-Rom depth reslicer ===


def _catmull_rom_4tap_fp64(
    ct_f: Float64Array,
    raw_d: Float64Array,
    obs_src: BoolArray | None,
) -> tuple[Float64Array, BoolArray]:
    d_len, h, w = ct_f.shape
    i0 = np.floor(raw_d).astype(np.int64)
    t = raw_d - i0.astype(np.float64)
    taps_raw = (i0 - 1, i0, i0 + 1, i0 + 2)
    in_bounds = (i0 - 1 >= 0) & (i0 + 2 <= d_len - 1)
    exact_int = (np.abs(t) <= 1e-12) & (i0 >= 0) & (i0 <= d_len - 1)

    yy = np.arange(h, dtype=np.int64)[None, :, None]
    xx = np.arange(w, dtype=np.int64)[None, None, :]
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3

    idx_c = tuple(np.clip(idx, 0, d_len - 1) for idx in taps_raw)
    v0 = ct_f[idx_c[0], yy, xx]
    v1 = ct_f[idx_c[1], yy, xx]
    v2 = ct_f[idx_c[2], yy, xx]
    v3 = ct_f[idx_c[3], yy, xx]
    sampled = np.where(exact_int, v1, w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3)

    if obs_src is None:
        obs_out = (in_bounds | exact_int).astype(np.bool_, copy=False)
    else:
        o0 = obs_src[idx_c[0], yy, xx]
        o1 = obs_src[idx_c[1], yy, xx]
        o2 = obs_src[idx_c[2], yy, xx]
        o3 = obs_src[idx_c[3], yy, xx]
        all4 = in_bounds & o0 & o1 & o2 & o3
        obs_out = (all4 | (exact_int & o1)).astype(np.bool_, copy=False)
    sampled = np.where(obs_out, sampled, 0.0)
    return sampled, obs_out


def reslice_focused_slab_fp64(
    ct_dhw: UInt8Array,
    delta_hw: Float64Array,
    out_depth: int,
    *,
    obs_mask_dhw: BoolArray | Float64Array | None = None,
) -> tuple[UInt8Array, BoolArray, BoolArray]:
    """Reslice ``ct_dhw`` around ``d_center + delta_hw`` with exact finite-support ``obs_dhw``.

    Every output voxel in ``obs_out_dhw`` is marked observed only when all four contributing
    Catmull-Rom cubic taps lie inside bounds and were observed.

    Examples:
        >>> ct = np.arange(15, dtype=np.uint8)[:, None, None] * np.ones((1, 4, 4), dtype=np.uint8)
        >>> sub, obs_o, ok = reslice_focused_slab_fp64(ct, np.full((4, 4), 1.0), out_depth=7)
        >>> int(sub[3, 0, 0]) == 8 and bool(np.all(obs_o)) and bool(np.all(ok))
        True
    """
    if out_depth < 3 or out_depth % 2 == 0:
        raise ValueError(f"out_depth must be odd and >= 3, got {out_depth}")
    d_len = int(ct_dhw.shape[0])
    d_center = 0.5 * float(d_len - 1)
    half = 0.5 * float(out_depth - 1)
    d_target = d_center + delta_hw.astype(np.float64, copy=False)
    support_ok = (d_target - half >= 1.0) & (d_target + half <= float(d_len - 2))

    offs = np.arange(out_depth, dtype=np.float64) - half
    raw_d = d_target[None, :, :] + offs[:, None, None]
    obs_bool = (
        None
        if obs_mask_dhw is None
        else (obs_mask_dhw.astype(np.float64, copy=False) > 0.5).astype(np.bool_, copy=False)
    )
    sampled, obs_out = _catmull_rom_4tap_fp64(
        ct_dhw.astype(np.float64, copy=False), raw_d, obs_bool
    )
    out_u8 = np.rint(np.clip(sampled, 0.0, 255.0)).astype(np.uint8)
    return out_u8, obs_out, support_ok.astype(np.bool_, copy=False)


# === Public pure-CT refocus entry point ===


def _compute_pure_ct_bounds(
    d_len: int,
    pitch_vox_hw: Float64Array,
    cfg: RefocusConfig,
) -> tuple[Float64Array, Float64Array]:
    d_center = 0.5 * float(d_len - 1)
    max_phys = np.maximum(1.5, cfg.max_delta_frac_pitch * pitch_vox_hw)
    max_slab = max(1.0, d_center - _MIN_DEPTH_MARGIN_VOX)
    cap = np.minimum(max_phys, max_slab)
    return (-cap).astype(np.float64, copy=False), cap.astype(np.float64, copy=False)


def refocus_slab(
    slab_id: SlabId,
    ct_dhw: UInt8Array,
    *,
    tau_vox_hw: Float64Array | float = 8.0,
    pitch_vox_hw: Float64Array | float = 14.0,
    voxel_um: float = 9.6,
    polarity: FacePolarity = FacePolarity.AIR_TO_INTERIOR_POS,
    obs_mask_dhw: BoolArray | Float64Array | None = None,
    phase_unary_dhw: Float64Array | None = None,
    cfg: RefocusConfig | None = None,
) -> RefocusResult:
    """Solve pure-CT focal depth shifts on ``ct_dhw`` and emit an integrity-checked ``FocusedSlab``.

    Uses strictly raw CT intensities and pure-geometry priors (zero ink inputs).

    Examples:
        >>> d_len, h, w = 25, 10, 10
        >>> ct = np.full((d_len, h, w), 35, dtype=np.uint8)
        >>> ct[14:21, :, :] = 150
        >>> out = refocus_slab(SlabId("demo"), ct, cfg=RefocusConfig(out_slab_depth=11))
        >>> out.kkt.is_certified and out.coarse_ishikawa.is_exact_global
        True
    """
    c = RefocusConfig() if cfg is None else cfg
    if ct_dhw.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) ct_dhw, got shape {ct_dhw.shape}")
    _, h, w = ct_dhw.shape
    tau_arr = (
        np.full((h, w), float(tau_vox_hw), dtype=np.float64)
        if isinstance(tau_vox_hw, (int, float))
        else tau_vox_hw.astype(np.float64, copy=False)
    )
    pitch_arr = (
        np.full((h, w), float(pitch_vox_hw), dtype=np.float64)
        if isinstance(pitch_vox_hw, (int, float))
        else pitch_vox_hw.astype(np.float64, copy=False)
    )

    compiled = compile_pure_ct_unary(
        ct_dhw,
        tau_arr,
        pitch_arr,
        polarity,
        obs_mask_dhw=obs_mask_dhw,
        phase_unary_dhw=phase_unary_dhw,
        cfg=c.unary_cfg,
    )
    lb_hw, ub_hw = _compute_pure_ct_bounds(int(ct_dhw.shape[0]), pitch_arr, c)
    sol = solve_multiscale_focal_field(
        compiled.energy_dhw,
        compiled.d_center,
        lb_hw,
        ub_hw,
        compiled.structural_edge_y,
        compiled.structural_edge_x,
        cfg=c.solver_cfg,
    )

    out_d = min(c.out_slab_depth, int(ct_dhw.shape[0]) - 2)
    if out_d % 2 == 0:
        out_d -= 1
    focused_ct, focused_obs, support_ok = reslice_focused_slab_fp64(
        ct_dhw, sol.delta_hw, out_d, obs_mask_dhw=obs_mask_dhw
    )
    frozen = make_focused_slab(
        slab_id=slab_id,
        ct_dhw=focused_ct,
        obs_dhw=focused_obs,
        valid_hw=compiled.valid_hw & support_ok,
        tau_vox_hw=tau_arr,
        pitch_vox_hw=pitch_arr,
        bubble_prob_hw=compiled.bubble_prob_hw,
        outlier_prob_hw=compiled.outlier_prob_hw,
        voxel_um=voxel_um,
        polarity=polarity,
    )
    e_zero = evaluate_continuous_focal_energy(
        np.zeros((h, w), dtype=np.float64),
        compiled.energy_dhw,
        compiled.d_center,
        compiled.structural_edge_y,
        compiled.structural_edge_x,
        c.solver_cfg.lambda_smooth,
        c.solver_cfg.charbonnier_eps_vox,
    )
    return RefocusResult(
        focused_slab=frozen,
        delta_hw=sol.delta_hw,
        kkt=sol.kkt,
        coarse_ishikawa=sol.coarse_ishikawa,
        delivered_energy=sol.kkt.primal_objective,
        zero_shift_energy=e_zero,
    )
