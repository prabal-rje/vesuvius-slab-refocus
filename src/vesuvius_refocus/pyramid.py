"""Shifted-unary multi-scale pyramid and fine-grid FP64 projected Newton KKT polish.

Solves large 2D focal-depth fields without coarse pooling bias:
1. Coarse level (``<= 64x64``): exact global Ishikawa Huber min-cut across the full box
   ``[lb, ub]`` with zero multi-restart variance.
2. Intermediate pyramid levels: prolong coarse ``delta``, shift fine depth columns by ``delta``
   before pooling to avoid slope smearing, and refine with banded Ishikawa min-cut or FMG polish.
3. Native fine-grid continuous polish: C^2 cubic B-spline unary plus edge-weighted Charbonnier
   smoothness polished via active-set damped Newton, L-BFGS-B, and SPD Newton-PCG, certified to
   ``<= 1e-6`` projected-gradient stationarity directly on the delivered grid.

File map:
- Exact C^2 cubic B-spline and edge-weighted Charbonnier field terms (FP64).
- Continuous objective, exact KKT certifier, and active-set Newton/L-BFGS-B/PCG polish.
- Shifted-unary multi-scale Ishikawa pyramid driver: solve_multiscale_focal_field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, zoom
from scipy.optimize import Bounds, minimize

from vesuvius_refocus.ishikawa import solve_ishikawa_exact_2d
from vesuvius_refocus.types import (
    DEFAULT_KKT_BOX_TOL,
    DEFAULT_KKT_STATIONARITY_TOL,
    BoolArray,
    Float64Array,
    IshikawaCutCertificate,
    KktCertificate,
)

# === Exact C^2 cubic B-spline and edge-weighted Charbonnier field terms ===

_SIXTH: Final[float] = 1.0 / 6.0
_CURV_FLOOR: Final[float] = 0.15
_ARMIJO_C: Final[float] = 1e-4
_ARMIJO_MAX_BACKTRACK: Final[int] = 14


@dataclass(frozen=True, slots=True)
class MultiscaleConfig:
    """Configuration for the shifted-unary Ishikawa pyramid and native fine-grid FP64 KKT polish."""

    lambda_smooth: float = 1.20
    charbonnier_eps_vox: float = 1.25
    coarse_max_side: int = 64
    max_knot_side: int | None = None
    coarse_step_vox: float = 0.50
    band_half_vox: float = 1.50
    band_step_vox: float = 0.25
    max_newton_iters: int = 80
    rbgs_sweeps: int = 8
    stationarity_tol: float = DEFAULT_KKT_STATIONARITY_TOL


@dataclass(frozen=True, slots=True)
class MultiscaleSolution:
    """Delivered fine-grid focal shift field with exact Ishikawa and KKT certificates."""

    delta_hw: Float64Array
    kkt: KktCertificate
    coarse_ishikawa: IshikawaCutCertificate
    energy_history: tuple[float, ...]
    pyramid_shapes: tuple[tuple[int, int], ...]


def eval_cubic_bspline_1d_fp64(
    grid_dhw: Float64Array,
    u_hw: Float64Array,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Evaluate exact C^2 uniform cubic B-spline ``(val, d1, d2)`` along axis 0 in FP64.

    Examples:
        >>> k = np.arange(10, dtype=np.float64)[:, None, None]
        >>> g = np.broadcast_to(3.0 * k - 2.0, (10, 2, 2)).copy()
        >>> v, d1, d2 = eval_cubic_bspline_1d_fp64(g, np.full((2, 2), 4.25))
        >>> bool(np.allclose(v, 10.75) and np.allclose(d1, 3.0) and np.allclose(d2, 0.0))
        True
    """
    d_len, h, w = grid_dhw.shape
    u_c = np.clip(u_hw.astype(np.float64, copy=False), 1.0, float(d_len - 3) - 1e-9)
    idx_f = np.floor(u_c).astype(np.int64)
    t = u_c - idx_f.astype(np.float64)
    t2 = t * t
    t3 = t2 * t
    om = 1.0 - t

    b0 = _SIXTH * (om * om * om)
    b1 = _SIXTH * (3.0 * t3 - 6.0 * t2 + 4.0)
    b2 = _SIXTH * (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0)
    b3 = _SIXTH * t3

    db0 = -0.5 * (om * om)
    db1 = 1.5 * t2 - 2.0 * t
    db2 = -1.5 * t2 + t + 0.5
    db3 = 0.5 * t2

    d2b0 = om
    d2b1 = 3.0 * t - 2.0
    d2b2 = -3.0 * t + 1.0
    d2b3 = t

    yy = np.arange(h, dtype=np.int64)[:, None]
    xx = np.arange(w, dtype=np.int64)[None, :]
    c0 = grid_dhw[idx_f - 1, yy, xx]
    c1 = grid_dhw[idx_f, yy, xx]
    c2 = grid_dhw[idx_f + 1, yy, xx]
    c3 = grid_dhw[idx_f + 2, yy, xx]

    val = b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3
    d1 = db0 * c0 + db1 * c1 + db2 * c2 + db3 * c3
    d2 = d2b0 * c0 + d2b1 * c1 + d2b2 * c2 + d2b3 * c3
    return val, d1, d2


def _charbonnier_4nbr(
    delta: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    eps_h: float,
) -> tuple[float, Float64Array, Float64Array, Float64Array, Float64Array]:
    h, w = delta.shape
    grad = np.zeros_like(delta)
    h_diag = np.zeros_like(delta)
    e2 = eps_h * eps_h
    energy = 0.0
    wy_curv = np.zeros_like(edge_y)
    wx_curv = np.zeros_like(edge_x)

    if h > 1:
        dy = delta[1:, :] - delta[:-1, :]
        s_y = np.sqrt(1.0 + (dy * dy) / e2)
        energy += float(np.sum(edge_y * e2 * (s_y - 1.0)))
        g_y = edge_y * (dy / s_y)
        grad[:-1, :] -= g_y
        grad[1:, :] += g_y
        wy_curv = edge_y / (s_y * s_y * s_y)
        h_diag[:-1, :] += wy_curv
        h_diag[1:, :] += wy_curv

    if w > 1:
        dx = delta[:, 1:] - delta[:, :-1]
        s_x = np.sqrt(1.0 + (dx * dx) / e2)
        energy += float(np.sum(edge_x * e2 * (s_x - 1.0)))
        g_x = edge_x * (dx / s_x)
        grad[:, :-1] -= g_x
        grad[:, 1:] += g_x
        wx_curv = edge_x / (s_x * s_x * s_x)
        h_diag[:, :-1] += wx_curv
        h_diag[:, 1:] += wx_curv

    return energy, grad, h_diag, wy_curv, wx_curv


# === Continuous objective, exact KKT certifier, and active-set polish ===


def evaluate_continuous_focal_energy(
    delta_hw: Float64Array,
    energy_dhw: Float64Array,
    d_center: float,
    edge_y: Float64Array,
    edge_x: Float64Array,
    lambda_smooth: float,
    eps_h: float,
) -> float:
    """Evaluate exact FP64 continuous C^2 B-spline and Charbonnier objective at ``delta_hw``."""
    val, _, _ = eval_cubic_bspline_1d_fp64(energy_dhw, d_center + delta_hw)
    smooth_e, _, _, _, _ = _charbonnier_4nbr(delta_hw, edge_y, edge_x, eps_h)
    return float(np.sum(val)) + lambda_smooth * smooth_e


def certify_delivered_kkt(
    delta_hw: Float64Array,
    energy_dhw: Float64Array,
    d_center: float,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    lambda_smooth: float,
    eps_h: float,
    *,
    stationarity_tol: float = DEFAULT_KKT_STATIONARITY_TOL,
) -> KktCertificate:
    """Certify exact projected-gradient KKT stationarity directly on ``delta_hw``."""
    val, d1, _ = eval_cubic_bspline_1d_fp64(energy_dhw, d_center + delta_hw)
    smooth_e, g_s, _, _, _ = _charbonnier_4nbr(delta_hw, edge_y, edge_x, eps_h)
    grad = d1 + lambda_smooth * g_s
    proj = np.clip(delta_hw - grad, lb_hw, ub_hw)
    stat_inf = float(np.max(np.abs(delta_hw - proj))) if delta_hw.size > 0 else 0.0
    box_viol = (
        float(
            max(
                float(np.max(np.maximum(0.0, lb_hw - delta_hw))),
                float(np.max(np.maximum(0.0, delta_hw - ub_hw))),
            )
        )
        if delta_hw.size > 0
        else 0.0
    )
    obj = float(np.sum(val)) + lambda_smooth * smooth_e
    return KktCertificate(
        primal_objective=obj,
        stationarity_inf=stat_inf,
        box_violation_inf=box_viol,
        is_certified=(stat_inf <= stationarity_tol and box_viol <= DEFAULT_KKT_BOX_TOL),
    )


def _rbgs_weighted_2d(
    rhs: Float64Array,
    diag: Float64Array,
    wy: Float64Array,
    wx: Float64Array,
    free_mask: BoolArray,
    n_sweeps: int,
) -> Float64Array:
    h, w = rhs.shape
    s = np.zeros_like(rhs)
    yy = np.arange(h, dtype=np.int64)[:, None]
    xx = np.arange(w, dtype=np.int64)[None, :]
    red = (((yy + xx) & 1) == 0) & free_mask
    blk = (((yy + xx) & 1) == 1) & free_mask
    for _ in range(n_sweeps):
        for mask in (red, blk, blk, red):
            nbr = np.zeros_like(s)
            if h > 1:
                nbr[1:, :] += wy * s[:-1, :]
                nbr[:-1, :] += wy * s[1:, :]
            if w > 1:
                nbr[:, 1:] += wx * s[:, :-1]
                nbr[:, :-1] += wx * s[:, 1:]
            s = np.where(mask, (rhs + nbr) / diag, s)
    return s


def _polish_newton_step(
    delta: Float64Array,
    energy_dhw: Float64Array,
    d_center: float,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    cfg: MultiscaleConfig,
) -> tuple[Float64Array, float, float]:
    val, d1, d2 = eval_cubic_bspline_1d_fp64(energy_dhw, d_center + delta)
    smooth_e, g_s, h_s, wy_c, wx_c = _charbonnier_4nbr(
        delta, edge_y, edge_x, cfg.charbonnier_eps_vox
    )
    f_cur = float(np.sum(val)) + cfg.lambda_smooth * smooth_e
    grad = d1 + cfg.lambda_smooth * g_s
    stat_inf = float(np.max(np.abs(delta - np.clip(delta - grad, lb_hw, ub_hw))))
    if stat_inf <= cfg.stationarity_tol:
        return delta, f_cur, stat_inf

    active = ((delta <= lb_hw + 1e-12) & (grad > 0.0)) | ((delta >= ub_hw - 1e-12) & (grad < 0.0))
    diag = np.maximum(d2, 0.0) + _CURV_FLOOR + cfg.lambda_smooth * h_s
    direction = _rbgs_weighted_2d(
        -grad,
        diag,
        cfg.lambda_smooth * wy_c,
        cfg.lambda_smooth * wx_c,
        ~active,
        cfg.rbgs_sweeps,
    )
    direction = np.clip(direction, -1.0, 1.0)
    step = 1.0
    for _ in range(_ARMIJO_MAX_BACKTRACK):
        d_try = np.clip(delta + step * direction, lb_hw, ub_hw)
        f_try = evaluate_continuous_focal_energy(
            d_try,
            energy_dhw,
            d_center,
            edge_y,
            edge_x,
            cfg.lambda_smooth,
            cfg.charbonnier_eps_vox,
        )
        desc = float(np.sum(grad * (d_try - delta)))
        if f_try <= f_cur + _ARMIJO_C * min(0.0, desc) + 1e-12:
            return d_try, f_try, stat_inf
        step *= 0.5
    return delta, f_cur, stat_inf


def _charbonnier_val_grad_only(
    delta: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    eps_h: float,
) -> tuple[float, Float64Array]:
    h, w = delta.shape
    grad = np.zeros_like(delta)
    e2 = eps_h * eps_h
    inv_e2 = 1.0 / e2
    energy = 0.0
    if h > 1:
        dy = delta[1:, :] - delta[:-1, :]
        s_y = np.sqrt(1.0 + (dy * dy) * inv_e2)
        energy += float(np.sum(edge_y * e2 * (s_y - 1.0)))
        g_y = edge_y * (dy / s_y)
        grad[:-1, :] -= g_y
        grad[1:, :] += g_y
    if w > 1:
        dx = delta[:, 1:] - delta[:, :-1]
        s_x = np.sqrt(1.0 + (dx * dx) * inv_e2)
        energy += float(np.sum(edge_x * e2 * (s_x - 1.0)))
        g_x = edge_x * (dx / s_x)
        grad[:, :-1] -= g_x
        grad[:, 1:] += g_x
    return energy, grad


def _eval_bspline_flat_val_grad(
    flat_g: Float64Array,
    row_off: np.ndarray[tuple[int, ...], np.dtype[np.int64]],
    d_max_u: float,
    u_flat: Float64Array,
) -> tuple[Float64Array, Float64Array]:
    u_c = np.clip(u_flat, 1.0, d_max_u)
    idx_f = np.floor(u_c).astype(np.int64)
    t = u_c - idx_f.astype(np.float64)
    t2 = t * t
    t3 = t2 * t
    om = 1.0 - t
    base = row_off + idx_f
    c0 = flat_g[base - 1]
    c1 = flat_g[base]
    c2 = flat_g[base + 1]
    c3 = flat_g[base + 2]
    val = _SIXTH * (
        (om * om * om) * c0
        + (3.0 * t3 - 6.0 * t2 + 4.0) * c1
        + (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * c2
        + t3 * c3
    )
    d1 = (
        (-0.5 * om * om) * c0
        + (1.5 * t2 - 2.0 * t) * c1
        + (-1.5 * t2 + t + 0.5) * c2
        + (0.5 * t2) * c3
    )
    return val, d1


def _pcg_step_spd(
    neg_grad: Float64Array,
    diag: Float64Array,
    wy_l: Float64Array,
    wx_l: Float64Array,
    free: BoolArray,
    max_cg: int = 50,
) -> Float64Array:
    pre = np.where(free, 1.0 / diag, 0.0)
    r = np.where(free, neg_grad, 0.0)
    z = pre * r
    p = z.copy()
    rz = float(np.sum(r * z))
    r0 = float(np.sqrt(max(float(np.sum(r * r)), 1e-30)))
    s = np.zeros_like(neg_grad)
    for _ in range(max_cg):
        if rz <= 1e-30:
            break
        ap = diag * p
        if ap.shape[0] > 1:
            ap[1:, :] -= wy_l * p[:-1, :]
            ap[:-1, :] -= wy_l * p[1:, :]
        if ap.shape[1] > 1:
            ap[:, 1:] -= wx_l * p[:, :-1]
            ap[:, :-1] -= wx_l * p[:, 1:]
        ap = np.where(free, ap, 0.0)
        pap = float(np.sum(p * ap))
        if pap <= 1e-12 * float(np.sum(p * p)):
            break
        alpha = rz / pap
        s = s + alpha * p
        r = r - alpha * ap
        if float(np.sqrt(float(np.sum(r * r)))) <= 1e-4 * r0:
            break
        z = pre * r
        rz_new = float(np.sum(r * z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return s


def _finish_newton_pcg_tail_fp64(
    delta_hw: Float64Array,
    energy_dhw: Float64Array,
    d_center: float,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    cfg: MultiscaleConfig,
    max_iters: int = 16,
    max_step_vox: float | None = None,
) -> Float64Array:
    delta = delta_hw.copy()
    d_len, h, w = energy_dhw.shape
    flat_g = np.ascontiguousarray(energy_dhw.reshape(d_len, -1).T, dtype=np.float64).ravel()
    row_off = np.arange(h * w, dtype=np.int64) * d_len
    d_max_u = float(d_len - 3) - 1e-9
    lam = cfg.lambda_smooth
    for _ in range(max_iters):
        val, d1, d2 = eval_cubic_bspline_1d_fp64(energy_dhw, d_center + delta)
        se, gs, hs, wy, wx = _charbonnier_4nbr(delta, edge_y, edge_x, cfg.charbonnier_eps_vox)
        g = d1 + lam * gs
        stat = float(np.max(np.abs(delta - np.clip(delta - g, lb_hw, ub_hw))))
        if stat <= cfg.stationarity_tol * 0.5:
            break
        active = ((delta <= lb_hw + 1e-12) & (g > 0.0)) | ((delta >= ub_hw - 1e-12) & (g < 0.0))
        diag = np.maximum(d2, 0.0) + lam * hs + 1e-6
        s = _pcg_step_spd(-g, diag, lam * wy, lam * wx, ~active, max_cg=40)
        if max_step_vox is not None:
            s = np.clip(s, -max_step_vox, max_step_vox)
        val_flat = val.ravel()
        step = 1.0
        accepted = False
        for _bt in range(12):
            d_try = np.clip(delta + step * s, lb_hw, ub_hw)
            vt, _ = _eval_bspline_flat_val_grad(flat_g, row_off, d_max_u, d_center + d_try.ravel())
            set_, _ = _charbonnier_val_grad_only(d_try, edge_y, edge_x, cfg.charbonnier_eps_vox)
            df = float(np.sum(vt - val_flat)) + lam * (set_ - se)
            if df <= 1e-12:
                delta = d_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    return delta


def _finish_lbfgsb_kkt_fp64(
    delta_hw: Float64Array,
    energy_dhw: Float64Array,
    d_center: float,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    cfg: MultiscaleConfig,
) -> tuple[Float64Array, float]:
    d_len, h, w = energy_dhw.shape
    flat_g = np.ascontiguousarray(energy_dhw.reshape(d_len, -1).T, dtype=np.float64).ravel()
    row_off = np.arange(h * w, dtype=np.int64) * d_len
    d_max_u = float(d_len - 3) - 1e-9
    lam = cfg.lambda_smooth
    d_warm = _finish_newton_pcg_tail_fp64(
        delta_hw,
        energy_dhw,
        d_center,
        lb_hw,
        ub_hw,
        edge_y,
        edge_x,
        cfg,
        max_iters=8,
        max_step_vox=2.0,
    )
    val0, _ = _eval_bspline_flat_val_grad(flat_g, row_off, d_max_u, d_center + d_warm.ravel())
    se0, _ = _charbonnier_val_grad_only(d_warm, edge_y, edge_x, cfg.charbonnier_eps_vox)

    def _fun_and_grad(x_flat: Float64Array) -> tuple[float, Float64Array]:
        val, d1 = _eval_bspline_flat_val_grad(flat_g, row_off, d_max_u, d_center + x_flat)
        se, g_s = _charbonnier_val_grad_only(
            x_flat.reshape((h, w)), edge_y, edge_x, cfg.charbonnier_eps_vox
        )
        obj = float(np.sum(val - val0)) + lam * (se - se0)
        grad = (d1 + lam * g_s.ravel()).astype(np.float64, copy=False)
        return obj, grad

    res = minimize(
        _fun_and_grad,
        d_warm.ravel().astype(np.float64, copy=True),
        method="L-BFGS-B",
        jac=True,
        bounds=Bounds(lb_hw.ravel(), ub_hw.ravel()),
        options={
            "ftol": 0.0,
            "gtol": cfg.stationarity_tol * 0.5,
            "maxiter": 1600,
            "maxfun": 2400,
            "maxcor": 20,
        },
    )
    out = np.clip(res.x.reshape((h, w)).astype(np.float64, copy=False), lb_hw, ub_hw)
    out = _finish_newton_pcg_tail_fp64(
        out, energy_dhw, d_center, lb_hw, ub_hw, edge_y, edge_x, cfg, max_iters=48
    )
    f_final = evaluate_continuous_focal_energy(
        out, energy_dhw, d_center, edge_y, edge_x, lam, cfg.charbonnier_eps_vox
    )
    return out, f_final


def polish_focal_field_newton_kkt(
    delta_init_hw: Float64Array,
    energy_dhw: Float64Array,
    d_center: float,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    cfg: MultiscaleConfig,
) -> tuple[Float64Array, KktCertificate, tuple[float, ...]]:
    """Polish ``delta_init_hw`` on the delivered fine grid to exact projected-gradient KKT."""
    delta = np.clip(delta_init_hw.astype(np.float64, copy=True), lb_hw, ub_hw)
    history: list[float] = []
    newton_budget = min(cfg.max_newton_iters, 6) if delta.size > 16_384 else cfg.max_newton_iters
    for _ in range(newton_budget):
        delta_next, f_next, stat_inf = _polish_newton_step(
            delta, energy_dhw, d_center, lb_hw, ub_hw, edge_y, edge_x, cfg
        )
        history.append(f_next)
        if stat_inf <= cfg.stationarity_tol:
            delta = delta_next
            break
        if float(np.max(np.abs(delta_next - delta))) <= 1e-11:
            delta = delta_next
            break
        delta = delta_next
    cert = certify_delivered_kkt(
        delta,
        energy_dhw,
        d_center,
        lb_hw,
        ub_hw,
        edge_y,
        edge_x,
        cfg.lambda_smooth,
        cfg.charbonnier_eps_vox,
        stationarity_tol=cfg.stationarity_tol,
    )
    if not cert.is_certified:
        delta_lb, f_lb = _finish_lbfgsb_kkt_fp64(
            delta, energy_dhw, d_center, lb_hw, ub_hw, edge_y, edge_x, cfg
        )
        if not history or f_lb <= history[-1] + 1e-9:
            delta = delta_lb
            history.append(f_lb)
            cert = certify_delivered_kkt(
                delta,
                energy_dhw,
                d_center,
                lb_hw,
                ub_hw,
                edge_y,
                edge_x,
                cfg.lambda_smooth,
                cfg.charbonnier_eps_vox,
                stationarity_tol=cfg.stationarity_tol,
            )
    return delta, cert, tuple(history)


# === Shifted-unary multi-scale Ishikawa pyramid driver ===


def _resize_2d(arr: Float64Array, out_hw: tuple[int, int]) -> Float64Array:
    if arr.shape == out_hw:
        return arr.copy()
    zy = float(out_hw[0]) / float(max(arr.shape[0], 1))
    zx = float(out_hw[1]) / float(max(arr.shape[1], 1))
    return np.asarray(zoom(arr, (zy, zx), order=1), dtype=np.float64)


def _pool_shifted_unary(
    energy_dhw: Float64Array,
    d_center: float,
    base_delta_hw: Float64Array,
    rel_offsets: Float64Array,
    out_hw: tuple[int, int],
) -> Float64Array:
    n_off = int(rel_offsets.size)
    out = np.empty((n_off, out_hw[0], out_hw[1]), dtype=np.float64)
    for k, off in enumerate(rel_offsets.tolist()):
        val, _, _ = eval_cubic_bspline_1d_fp64(energy_dhw, d_center + base_delta_hw + float(off))
        out[k] = _resize_2d(val, out_hw)
    return out


def _pyramid_schedule(full_hw: tuple[int, int], coarse_max: int) -> tuple[tuple[int, int], ...]:
    h, w = full_hw
    if max(h, w) <= coarse_max:
        return (full_hw,)
    shapes: list[tuple[int, int]] = [full_hw]
    ch, cw = h, w
    while max(ch, cw) > coarse_max:
        ch = max(4, (ch + 1) // 2)
        cw = max(4, (cw + 1) // 2)
        shapes.append((ch, cw))
    shapes.reverse()
    return tuple(shapes)


def _solve_ishikawa_level(
    energy_dhw: Float64Array,
    d_center: float,
    base_delta_full: Float64Array,
    lb_full: Float64Array,
    ub_full: Float64Array,
    edge_y_full: Float64Array,
    edge_x_full: Float64Array,
    level_hw: tuple[int, int],
    rel_offsets: Float64Array,
    cfg: MultiscaleConfig,
) -> tuple[Float64Array, IshikawaCutCertificate]:
    u_lvl = _pool_shifted_unary(energy_dhw, d_center, base_delta_full, rel_offsets, level_hw)
    base_lvl = _resize_2d(base_delta_full, level_hw)
    lb_lvl = _resize_2d(lb_full, level_hw)
    ub_lvl = _resize_2d(ub_full, level_hw)
    step = float(rel_offsets[1] - rel_offsets[0]) if rel_offsets.size > 1 else 1.0
    n_l = int(rel_offsets.size)
    lb_idx = np.clip(
        np.ceil((lb_lvl - base_lvl - float(rel_offsets[0])) / step), 0, n_l - 1
    ).astype(np.int32)
    ub_idx = np.clip(
        np.floor((ub_lvl - base_lvl - float(rel_offsets[0])) / step), 0, n_l - 1
    ).astype(np.int32)
    ub_idx = np.maximum(lb_idx, ub_idx).astype(np.int32, copy=False)

    ey_lvl = (
        _resize_2d(edge_y_full, (max(0, level_hw[0] - 1), level_hw[1]))
        if level_hw[0] > 1 and edge_y_full.size > 0
        else np.ones((max(0, level_hw[0] - 1), level_hw[1]), dtype=np.float64)
    )
    ex_lvl = (
        _resize_2d(edge_x_full, (level_hw[0], max(0, level_hw[1] - 1)))
        if level_hw[1] > 1 and edge_x_full.size > 0
        else np.ones((level_hw[0], max(0, level_hw[1] - 1)), dtype=np.float64)
    )
    lam_disc = cfg.lambda_smooth * (step * step)
    huber_d_steps = max(1.0, cfg.charbonnier_eps_vox / step)
    sol = solve_ishikawa_exact_2d(
        u_lvl,
        edge_y=ey_lvl,
        edge_x=ex_lvl,
        lambda_smooth=lam_disc,
        huber_delta=huber_d_steps,
        lb_hw=lb_idx,
        ub_hw=ub_idx,
    )
    delta_lvl = np.clip(base_lvl + rel_offsets[sol.labels_hw], lb_lvl, ub_lvl)
    return _resize_2d(delta_lvl, base_delta_full.shape), sol.certificate


def _pool_to_knot_grid(
    energy_dhw: Float64Array,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    max_knot_side: int | None,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array, tuple[int, int]]:
    _, h, w = energy_dhw.shape
    if lb_hw.shape != (h, w) or ub_hw.shape != (h, w):
        raise ValueError(
            f"Box shapes lb={lb_hw.shape}, ub={ub_hw.shape} do not match unary ({h}, {w})."
        )
    if bool(np.any(lb_hw > ub_hw + 1e-12)):
        raise ValueError("Infeasible box bounds: lb_hw > ub_hw.")
    if max_knot_side is None or max(h, w) <= max_knot_side:
        return energy_dhw, lb_hw, ub_hw, edge_y, edge_x, (h, w)
    scale = float(max_knot_side) / float(max(h, w))
    kh = max(2, int(round(h * scale)))
    kw = max(2, int(round(w * scale)))
    zy, zx = float(kh) / float(h), float(kw) / float(w)
    e_k = np.asarray(zoom(energy_dhw, (1.0, zy, zx), order=1), dtype=np.float64)[:, :kh, :kw]
    ey_k = _resize_2d(edge_y, (kh - 1, kw))
    ex_k = _resize_2d(edge_x, (kh, kw - 1))
    win = max(2, int(math.ceil(max(float(h) / float(kh), float(w) / float(kw)))) + 1)
    lb_safe = np.asarray(maximum_filter(lb_hw, size=win, mode="nearest"), dtype=np.float64)
    ub_safe = np.asarray(minimum_filter(ub_hw, size=win, mode="nearest"), dtype=np.float64)
    lb_k = _resize_2d(lb_safe, (kh, kw))
    ub_k = _resize_2d(ub_safe, (kh, kw))
    if bool(np.any(lb_k > ub_k + 1e-12)):
        raise ValueError(
            "Knot grid inner-box intersection is infeasible under spatially varying bounds; "
            "solve on the native grid (max_knot_side=None) instead."
        )
    ub_k = np.maximum(ub_k, lb_k)
    return e_k, lb_k, ub_k, ey_k, ex_k, (kh, kw)


def _warm_start_intermediate_level(
    delta_cur: Float64Array,
    e_k: Float64Array,
    d_center: float,
    lb_k: Float64Array,
    ub_k: Float64Array,
    ey_k: Float64Array,
    ex_k: Float64Array,
    lvl_hw: tuple[int, int],
    c: MultiscaleConfig,
) -> Float64Array:
    _, kh, kw = e_k.shape
    ch, cw = lvl_hw
    zy, zx = float(ch) / float(kh), float(cw) / float(kw)
    e_l = np.asarray(zoom(e_k, (1.0, zy, zx), order=1), dtype=np.float64)[:, :ch, :cw]
    ey_l = _resize_2d(ey_k, (ch - 1, cw))
    ex_l = _resize_2d(ex_k, (ch, cw - 1))
    lb_l = _resize_2d(lb_k, (ch, cw))
    ub_l = np.maximum(_resize_2d(ub_k, (ch, cw)), lb_l)
    d_in = np.clip(_resize_2d(delta_cur, (ch, cw)), lb_l, ub_l)
    d_pol, _ = _finish_lbfgsb_kkt_fp64(d_in, e_l, d_center, lb_l, ub_l, ey_l, ex_l, c)
    return np.clip(_resize_2d(d_pol, (kh, kw)), lb_k, ub_k)


def solve_multiscale_focal_field(
    energy_dhw: Float64Array,
    d_center: float,
    lb_hw: Float64Array,
    ub_hw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    *,
    cfg: MultiscaleConfig | None = None,
) -> MultiscaleSolution:
    """Solve globally via Full Multigrid Ishikawa + continuous polish and certify delivered KKT.

    Examples:
        >>> d_len, h, w = 21, 12, 12
        >>> d_ax = np.arange(d_len, dtype=np.float64)[:, None, None] - 10.0
        >>> e = (d_ax - 1.75) ** 2 * np.ones((1, h, w))
        >>> sol = solve_multiscale_focal_field(
        ...     e, 10.0, np.full((h, w), -5.0), np.full((h, w), 5.0),
        ...     np.ones((h - 1, w)), np.ones((h, w - 1)),
        ... )
        >>> sol.kkt.is_certified and abs(float(np.median(sol.delta_hw)) - 1.75) < 0.05
        True
    """
    c = MultiscaleConfig() if cfg is None else cfg
    _, h_orig, w_orig = energy_dhw.shape
    e_k, lb_k, ub_k, ey_k, ex_k, (kh, kw) = _pool_to_knot_grid(
        energy_dhw, lb_hw, ub_hw, edge_y, edge_x, c.max_knot_side
    )
    sched = _pyramid_schedule((kh, kw), c.coarse_max_side)

    g_lo = float(np.min(lb_k))
    g_hi = float(np.max(ub_k))
    n_c = max(3, int(round((g_hi - g_lo) / c.coarse_step_vox)) + 1)
    coarse_offsets = np.linspace(g_lo, g_hi, n_c, dtype=np.float64)
    delta_cur = np.zeros((kh, kw), dtype=np.float64)
    delta_cur, coarse_cert = _solve_ishikawa_level(
        e_k,
        d_center,
        delta_cur,
        lb_k,
        ub_k,
        ey_k,
        ex_k,
        sched[0],
        coarse_offsets,
        c,
    )

    n_b = max(5, int(round(2.0 * c.band_half_vox / c.band_step_vox)) + 1)
    band_offsets = np.linspace(-c.band_half_vox, c.band_half_vox, n_b, dtype=np.float64)
    for lvl_hw in sched[1:-1]:
        if max(lvl_hw) <= 128:
            delta_cur, _ = _solve_ishikawa_level(
                e_k,
                d_center,
                delta_cur,
                lb_k,
                ub_k,
                ey_k,
                ex_k,
                lvl_hw,
                band_offsets,
                c,
            )
        else:
            delta_cur = _warm_start_intermediate_level(
                delta_cur, e_k, d_center, lb_k, ub_k, ey_k, ex_k, lvl_hw, c
            )

    delta_k, _, hist = polish_focal_field_newton_kkt(
        delta_cur, e_k, d_center, lb_k, ub_k, ey_k, ex_k, c
    )
    delta_out = delta_k if (kh, kw) == (h_orig, w_orig) else _resize_2d(delta_k, (h_orig, w_orig))
    delivered_cert = certify_delivered_kkt(
        delta_out,
        energy_dhw,
        d_center,
        lb_hw,
        ub_hw,
        edge_y,
        edge_x,
        c.lambda_smooth,
        c.charbonnier_eps_vox,
        stationarity_tol=c.stationarity_tol,
    )
    return MultiscaleSolution(
        delta_hw=delta_out,
        kkt=delivered_cert,
        coarse_ishikawa=coarse_cert,
        energy_history=hist,
        pyramid_shapes=sched,
    )
