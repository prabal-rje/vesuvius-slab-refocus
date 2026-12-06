"""Thickness-adaptive oriented pure-CT surface unary and missing-data masks (FP64).

Builds pure-CT writing-surface energies without penalizing pressed zero-gap sheets:
- Normalized convolution respects ``obs_mask_dhw`` so missing CT holes or dropped depth slices
  produce neutral (zero-evidence) unaries rather than false air boundaries.
- Samples interior support at fractional offsets scaled to local sheet thickness ``tau_vox_hw``.
- Contact-safe outside term handles both open air gaps and pressed sheet-to-sheet contacts.

File map:
- Configuration and compiled unary record: UnaryConfig, CompiledUnary.
- Missing-aware normalized smoothing and thickness-adaptive CT surface energy.
- Optional coarse winding-phase projection and pure-CT tear/bubble/outlier masks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.ndimage import gaussian_filter

from vesuvius_refocus.types import (
    BoolArray,
    FacePolarity,
    Float64Array,
    UInt8Array,
)

# === Configuration and compiled unary record ===

_MIN_OBS_WEIGHT: Final[float] = 1e-3
_GRAD_CLIP: Final[float] = 4.0
_MIN_IQR_CT: Final[float] = 6.0


@dataclass(frozen=True, slots=True)
class UnaryConfig:
    """Physical weights for the oriented pure-CT surface localization unary."""

    sigma_d_vox: float = 0.70
    sigma_yx_px: float = 0.85
    w_oriented_grad: float = 2.20
    w_interior_body: float = 0.90
    w_outside_contrast: float = 0.55
    w_contact_dip: float = 0.45
    w_center_prior: float = 0.04
    w_phase_prior: float = 0.80
    tear_air_z_thresh: float = -0.35
    stone_bright_z_thresh: float = 2.80
    bubble_dip_z_thresh: float = 0.45


@dataclass(frozen=True, slots=True)
class CompiledUnary:
    """Compiled per-depth FP64 pure-CT unary energy and geometry masks on ``(D, H, W)``."""

    energy_dhw: Float64Array
    valid_hw: BoolArray
    obs_coverage_hw: Float64Array
    bubble_prob_hw: Float64Array
    outlier_prob_hw: Float64Array
    structural_edge_y: Float64Array
    structural_edge_x: Float64Array
    d_center: float


# === Missing-aware normalized smoothing and thickness-adaptive surface energy ===


def _normalized_smooth_3d(
    ct_dhw: Float64Array,
    obs_dhw: Float64Array,
    sig_d: float,
    sig_yx: float,
) -> tuple[Float64Array, Float64Array]:
    """Smooth ``ct_dhw`` via normalized convolution so missing ``obs=0`` voxels never bleed."""
    sig = (sig_d, sig_yx, sig_yx)
    num = gaussian_filter(ct_dhw * obs_dhw, sigma=sig, mode="nearest").astype(
        np.float64, copy=False
    )
    den = gaussian_filter(obs_dhw, sigma=sig, mode="nearest").astype(np.float64, copy=False)
    safe_den = np.maximum(den, _MIN_OBS_WEIGHT)
    return (num / safe_den).astype(np.float64, copy=False), den


def _standardize_ct_robust(ct_dhw: Float64Array, obs_dhw: Float64Array) -> Float64Array:
    """Standardize observed CT to zero-median unit-IQR, filling missing entries with the median."""
    obs_b = obs_dhw > 0.5
    valid = ct_dhw[obs_b]
    if valid.size < 32:
        return np.zeros_like(ct_dhw, dtype=np.float64)
    q25, q50, q75 = np.percentile(valid, (25.0, 50.0, 75.0))
    iqr = max(float(q75 - q25), _MIN_IQR_CT)
    filled = np.where(obs_b, ct_dhw, float(q50))
    return np.clip((filled - float(q50)) / iqr, -3.5, 4.5).astype(np.float64, copy=False)


def _sample_depth_linear(vol_dhw: Float64Array, d_coords_dhw: Float64Array) -> Float64Array:
    """Vectorized FP64 linear interpolation along depth axis 0 of ``vol_dhw``."""
    d_len, h, w = vol_dhw.shape
    dc = np.clip(d_coords_dhw, 0.0, float(d_len - 1) - 1e-9)
    i0 = np.floor(dc).astype(np.int64)
    i1 = np.minimum(i0 + 1, d_len - 1)
    frac = dc - i0.astype(np.float64)
    yy = np.arange(h, dtype=np.int64)[None, :, None]
    xx = np.arange(w, dtype=np.int64)[None, None, :]
    v0 = vol_dhw[i0, yy, xx]
    v1 = vol_dhw[i1, yy, xx]
    return ((1.0 - frac) * v0 + frac * v1).astype(np.float64, copy=False)


def _compute_tau_adaptive_terms(
    ct_sm: Float64Array,
    obs_sm: Float64Array,
    tau_hw: Float64Array,
    polarity: FacePolarity,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array]:
    """Compute oriented surface gradient, interior support, outside contrast, and seam trough."""
    d_len = int(ct_sm.shape[0])
    sign = float(polarity.value)
    d_idx = np.arange(d_len, dtype=np.float64)[:, None, None]
    tau3 = np.clip(tau_hw[None, :, :], 2.0, 28.0)

    c_plus = _sample_depth_linear(ct_sm, d_idx + sign * 1.0)
    c_minus = _sample_depth_linear(ct_sm, d_idx - sign * 1.0)
    grad_ori = np.clip(0.5 * (c_plus - c_minus), -_GRAD_CLIP, _GRAD_CLIP)

    in1 = _sample_depth_linear(ct_sm, d_idx + sign * np.clip(0.18 * tau3, 0.8, 4.5))
    in2 = _sample_depth_linear(ct_sm, d_idx + sign * np.clip(0.36 * tau3, 1.4, 8.5))
    in3 = _sample_depth_linear(ct_sm, d_idx + sign * np.clip(0.54 * tau3, 2.0, 12.0))
    interior_body = np.maximum(0.5 * (in1 + in2), 0.35 * in1 + 0.35 * in2 + 0.30 * in3)

    off_out = np.clip(0.22 * tau3, 1.0, 2.5)
    out_val = _sample_depth_linear(ct_sm, d_idx - sign * off_out)
    air_drop = np.clip(interior_body - out_val, -1.5, 3.0)
    seam_trough = np.clip(0.5 * (c_plus + c_minus) - ct_sm, 0.0, 2.0)

    obs_w = np.clip(obs_sm, 0.0, 1.0)
    return grad_ori * obs_w, interior_body * obs_w, air_drop * obs_w, seam_trough * obs_w


def _compute_geometry_masks_and_edges(
    ct_sm: Float64Array,
    obs_dhw: Float64Array,
    tau_hw: Float64Array,
    polarity: FacePolarity,
    cfg: UnaryConfig,
) -> tuple[BoolArray, Float64Array, Float64Array, Float64Array, Float64Array, Float64Array]:
    """Derive pure-CT tear validity, split-bubble posterior, outlier posterior, and edges."""
    d_len, h, w = ct_sm.shape
    obs_cov = np.mean(obs_dhw, axis=0).astype(np.float64, copy=False)
    obs_mask_b = obs_dhw > 0.5
    max_obs_ct = np.max(np.where(obs_mask_b, ct_sm, -10.0), axis=0)
    is_observed_tear = (obs_cov >= 0.35) & (max_obs_ct < cfg.tear_air_z_thresh)
    valid_hw = ~is_observed_tear

    p95_ct = np.percentile(np.where(obs_mask_b, ct_sm, 0.0), 95.0, axis=0)
    stone_logit = 2.5 * (p95_ct - cfg.stone_bright_z_thresh)
    tear_logit = np.where(is_observed_tear, 4.0, -4.0)
    out_logit = np.maximum(stone_logit, tear_logit)
    outlier_prob = (1.0 / (1.0 + np.exp(-np.clip(out_logit, -20.0, 20.0)))).astype(
        np.float64, copy=False
    )

    mid_d = d_len // 2
    sign = int(polarity.value)
    med_tau = float(np.median(tau_hw))
    d_leaf1 = int(np.clip(mid_d + sign * 2, 0, d_len - 1))
    d_core = int(np.clip(mid_d + sign * max(3, int(round(0.45 * med_tau))), 0, d_len - 1))
    d_leaf2 = int(np.clip(mid_d + sign * max(5, int(round(0.85 * med_tau))), 0, d_len - 1))
    bub_dip = np.minimum(ct_sm[d_leaf1], ct_sm[d_leaf2]) - ct_sm[d_core]
    bub_logit = 3.0 * (bub_dip - cfg.bubble_dip_z_thresh) - 1.5
    bubble_prob = (1.0 / (1.0 + np.exp(-np.clip(bub_logit, -20.0, 20.0)))).astype(
        np.float64, copy=False
    )

    col_profile = np.mean(ct_sm, axis=0)
    if h > 1:
        dy = np.abs(col_profile[1:, :] - col_profile[:-1, :])
        edge_y = np.clip(np.exp(-0.6 * np.maximum(dy - 0.5, 0.0)), 0.15, 1.0)
    else:
        edge_y = np.ones((0, w), dtype=np.float64)
    if w > 1:
        dx = np.abs(col_profile[:, 1:] - col_profile[:, :-1])
        edge_x = np.clip(np.exp(-0.6 * np.maximum(dx - 0.5, 0.0)), 0.15, 1.0)
    else:
        edge_x = np.ones((h, 0), dtype=np.float64)
    return valid_hw, obs_cov, bubble_prob, outlier_prob, edge_y, edge_x


# === Optional coarse phase projection and public unary compiler ===


def build_winding_phase_unary_dhw(
    cos_w_dhw: Float64Array,
    q_dot_n_dhw: Float64Array,
    tau_vox_hw: Float64Array,
    pitch_vox_hw: Float64Array,
    polarity: FacePolarity,
    *,
    outlier_dhw: Float64Array | None = None,
) -> Float64Array:
    """Project a local winding-phase phasor ``(cos_w, q_w . n_0)`` onto the target face phase.

    Examples:
        >>> d = np.linspace(-7.0, 7.0, 15, dtype=np.float64)[:, None, None]
        >>> w = d / 14.0
        >>> c = np.cos(2.0 * np.pi * w) * np.ones((1, 2, 2))
        >>> qn = np.sin(2.0 * np.pi * w) * np.ones((1, 2, 2))
        >>> u = build_winding_phase_unary_dhw(
        ...     c, qn, np.full((2, 2), 7.0), np.full((2, 2), 14.0),
        ...     FacePolarity.AIR_TO_INTERIOR_POS,
        ... )
        >>> int(np.argmin(u[:, 0, 0])) in (3, 4)
        True
    """
    amp = np.sqrt(np.maximum(cos_w_dhw * cos_w_dhw + q_dot_n_dhw * q_dot_n_dhw, 0.0))
    phi_f = -float(polarity.value) * math.pi * np.clip(
        tau_vox_hw / np.maximum(pitch_vox_hw, 2.0), 0.15, 0.85
    )
    cf = np.cos(phi_f)[None, :, :]
    sf = np.sin(phi_f)[None, :, :]
    proj = (cos_w_dhw * cf + q_dot_n_dhw * sf) / (amp + 1e-6)
    weight = amp * amp
    if outlier_dhw is not None:
        weight = weight * np.clip(1.0 - outlier_dhw, 0.0, 1.0)
    return (-weight * proj).astype(np.float64, copy=False)


def compile_pure_ct_unary(
    ct_dhw: UInt8Array | Float64Array,
    tau_vox_hw: Float64Array,
    pitch_vox_hw: Float64Array,
    polarity: FacePolarity,
    *,
    obs_mask_dhw: BoolArray | Float64Array | None = None,
    phase_unary_dhw: Float64Array | None = None,
    cfg: UnaryConfig | None = None,
) -> CompiledUnary:
    """Compile a strict-FP64 thickness-adaptive pure-CT surface energy on ``(D, H, W)``.

    Examples:
        >>> d_len, h, w = 25, 8, 8
        >>> ct = np.full((d_len, h, w), 35, dtype=np.uint8)
        >>> ct[13:21, :, :] = 145
        >>> res = compile_pure_ct_unary(
        ...     ct, np.full((h, w), 8.0), np.full((h, w), 14.0),
        ...     FacePolarity.AIR_TO_INTERIOR_POS,
        ... )
        >>> 11 <= int(np.argmin(res.energy_dhw[:, 4, 4])) <= 14
        True
    """
    c = UnaryConfig() if cfg is None else cfg
    ct_f = ct_dhw.astype(np.float64, copy=False)
    obs_f = (
        np.ones(ct_f.shape, dtype=np.float64)
        if obs_mask_dhw is None
        else obs_mask_dhw.astype(np.float64, copy=False)
    )
    ct_std = _standardize_ct_robust(ct_f, obs_f)
    ct_sm, obs_sm = _normalized_smooth_3d(ct_std, obs_f, c.sigma_d_vox, c.sigma_yx_px)
    grad_ori, interior, air_drop, seam_trough = _compute_tau_adaptive_terms(
        ct_sm, obs_sm, tau_vox_hw, polarity
    )

    d_len = int(ct_f.shape[0])
    d_center = 0.5 * float(d_len - 1)
    d_rel = (np.arange(d_len, dtype=np.float64) - d_center)[:, None, None]
    p_scale = np.maximum(0.45 * pitch_vox_hw[None, :, :], 2.0)

    outside_cue = np.maximum(c.w_outside_contrast * air_drop, c.w_contact_dip * seam_trough)
    score = (
        c.w_oriented_grad * grad_ori
        + c.w_interior_body * np.clip(interior, -1.5, 2.5)
        + outside_cue
        - c.w_center_prior * ((d_rel / p_scale) ** 2)
    )
    energy = (-score).astype(np.float64, copy=False)
    if phase_unary_dhw is not None:
        energy = energy + c.w_phase_prior * phase_unary_dhw.astype(np.float64, copy=False)

    energy = energy - np.min(energy, axis=0, keepdims=True)
    valid_hw, obs_cov, bub_p, out_p, edge_y, edge_x = _compute_geometry_masks_and_edges(
        ct_sm, obs_f, tau_vox_hw, polarity, c
    )
    return CompiledUnary(
        energy_dhw=np.ascontiguousarray(energy, dtype=np.float64),
        valid_hw=valid_hw,
        obs_coverage_hw=obs_cov,
        bubble_prob_hw=bub_p,
        outlier_prob_hw=out_p,
        structural_edge_y=edge_y,
        structural_edge_x=edge_x,
        d_center=d_center,
    )
