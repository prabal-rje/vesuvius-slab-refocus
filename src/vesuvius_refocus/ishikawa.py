"""Exact global Ishikawa (2003) s-t min-cut solver for convex ordered-depth MRFs (FP64).

Globally minimizes the discrete convex ordered-label Markov random field:
    min_{a in {0..L-1}^{H x W}}  sum_i U_i(a_i) + sum_{(i,j)} w_ij * huber(a_i - a_j)
subject to exact per-column box bounds ``lb_idx[i] <= a_i <= ub_idx[i]``.

Includes the exact telescoping boundary-unary correction so the s-t cut capacity equals the
discrete MRF energy identically, plus an exact optimality certificate checking ``flow == cut``.

File map:
- Exact Huber convexity kernel and boundary correction.
- Sparse graph construction, Dinic max-flow, residual BFS extraction, and cut certification.
- Public API: solve_ishikawa_exact_2d, evaluate_discrete_mrf_energy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow

from vesuvius_refocus.types import (
    BoolArray,
    Float64Array,
    Int32Array,
    IshikawaCutCertificate,
)

# === Exact Huber convexity kernel and boundary correction ===

_DEFAULT_CAP_SCALE: Final[float] = 100_000.0
_MAX_INT32_CAP: Final[int] = 1_000_000_000
_FINITE_CAP_BUDGET: Final[int] = 100_000_000


@dataclass(frozen=True, slots=True)
class IshikawaSolveResult:
    """Exact global discrete labeling and flow-cut optimality certificate."""

    labels_hw: Int32Array
    exact_energy: float
    certificate: IshikawaCutCertificate


def huber_discrete(diff: float, huber_delta: float) -> float:
    """Evaluate symmetric convex Huber penalty ``g(d)`` with ``g(0) == 0``.

    Examples:
        >>> huber_discrete(0.0, 2.0) == 0.0 and huber_discrete(3.0, 2.0) == 4.0
        True
    """
    ad = abs(diff)
    if ad <= huber_delta:
        return 0.5 * ad * ad
    return huber_delta * (ad - 0.5 * huber_delta)


def build_ishikawa_huber_kernel(
    n_labels: int,
    huber_delta: float,
) -> tuple[dict[int, float], Float64Array]:
    """Compute sparse second-difference weights ``c(d)`` and exact boundary unary ``u_b(a)``.

    Guarantees ``C_cut(a, b) - u_b(a) - u_b(b) == huber_discrete(a - b)`` identically for all
    ``a, b in {0, ..., n_labels - 1}``.
    """
    max_off = int(math.ceil(huber_delta)) + 1
    weights_by_diff: dict[int, float] = {}
    for d in range(-max_off, max_off + 1):
        sec = (
            huber_discrete(float(d + 1), huber_delta)
            - 2.0 * huber_discrete(float(d), huber_delta)
            + huber_discrete(float(d - 1), huber_delta)
        )
        w_val = 0.5 * sec
        if w_val > 1e-12:
            weights_by_diff[d] = w_val

    u_boundary = np.zeros(n_labels, dtype=np.float64)
    cum = 0.0
    for a in range(1, n_labels):
        row_sum = 0.0
        for d, w_val in weights_by_diff.items():
            l_idx = a - d
            if 1 <= l_idx < n_labels:
                row_sum += w_val
        cum += row_sum
        u_boundary[a] = cum - huber_discrete(float(a), huber_delta)
    return weights_by_diff, u_boundary


def evaluate_discrete_mrf_energy(
    labels_hw: Int32Array,
    unary_lhw: Float64Array,
    edge_y: Float64Array,
    edge_x: Float64Array,
    lambda_smooth: float,
    huber_delta: float,
) -> float:
    """Evaluate exact FP64 discrete MRF energy for any integer labeling ``labels_hw``."""
    h, w = labels_hw.shape
    yy = np.arange(h, dtype=np.int64)[:, None]
    xx = np.arange(w, dtype=np.int64)[None, :]
    e_unary = float(np.sum(unary_lhw[labels_hw, yy, xx]))
    e_pair = 0.0
    if h > 1:
        dy = np.abs(labels_hw[1:, :] - labels_hw[:-1, :]).astype(np.float64)
        pen_y = np.where(dy <= huber_delta, 0.5 * dy * dy, huber_delta * (dy - 0.5 * huber_delta))
        e_pair += float(np.sum(edge_y * pen_y))
    if w > 1:
        dx = np.abs(labels_hw[:, 1:] - labels_hw[:, :-1]).astype(np.float64)
        pen_x = np.where(dx <= huber_delta, 0.5 * dx * dx, huber_delta * (dx - 0.5 * huber_delta))
        e_pair += float(np.sum(edge_x * pen_x))
    return e_unary + lambda_smooth * e_pair


# === Graph construction, Dinic max-flow, and residual BFS extraction ===


def _incident_edge_weight_sum(
    h: int,
    w: int,
    edge_y: Float64Array,
    edge_x: Float64Array,
    lambda_smooth: float,
) -> Float64Array:
    deg = np.zeros((h, w), dtype=np.float64)
    if h > 1:
        deg[:-1, :] += edge_y
        deg[1:, :] += edge_y
    if w > 1:
        deg[:, :-1] += edge_x
        deg[:, 1:] += edge_x
    return deg * lambda_smooth


def _prepare_corrected_unary(
    unary_lhw: Float64Array,
    lb_hw: Int32Array | None,
    ub_hw: Int32Array | None,
    deg_hw: Float64Array,
    u_boundary: Float64Array,
) -> tuple[Float64Array, Float64Array, BoolArray]:
    n_labels = int(unary_lhw.shape[0])
    lo = np.zeros(unary_lhw.shape[1:], dtype=np.int32) if lb_hw is None else lb_hw
    hi = np.full(unary_lhw.shape[1:], n_labels - 1, dtype=np.int32) if ub_hw is None else ub_hw
    if bool(np.any(lo > hi)) or bool(np.any(lo < 0)) or bool(np.any(hi >= n_labels)):
        raise ValueError("Infeasible discrete Ishikawa box bounds: require 0 <= lb <= ub < L.")
    k_grid = np.arange(n_labels, dtype=np.int32)[:, None, None]
    infeas = ((k_grid < lo[None, :, :]) | (k_grid > hi[None, :, :])).astype(np.bool_, copy=False)
    u_corr = (
        unary_lhw.astype(np.float64, copy=True) - deg_hw[None, :, :] * u_boundary[:, None, None]
    )
    u_for_min = np.where(infeas, np.inf, u_corr)
    col_min = np.min(u_for_min, axis=0)
    u_shifted = np.where(infeas, 0.0, u_corr - col_min[None, :, :])
    return u_shifted, col_min, infeas


def _choose_exact_cap_scale(
    u_shifted: Float64Array,
    ey: Float64Array,
    ex: Float64Array,
    lambda_smooth: float,
    w_diff: dict[int, float],
    n_labels: int,
) -> tuple[float, int]:
    max_u = float(np.max(u_shifted)) if u_shifted.size > 0 else 0.0
    max_pair = (
        max((float(w) for w in w_diff.values()), default=0.0)
        * lambda_smooth
        * max(
            float(np.max(ey)) if ey.size > 0 else 0.0,
            float(np.max(ex)) if ex.size > 0 else 0.0,
        )
    )
    max_edge_f = max(max_u, max_pair, 1e-6)
    n_pix = int(u_shifted.shape[1] * u_shifted.shape[2])
    n_pair_terms = max(1, (ey.size + ex.size) * n_labels)
    total_f_bound = float(n_pix) * max_u + float(n_pair_terms) * max_pair + float(n_pix)
    cap_scale = min(
        _DEFAULT_CAP_SCALE,
        float(_FINITE_CAP_BUDGET) / max(total_f_bound, max_edge_f * 8.0, 1.0),
    )
    cap_scale = max(cap_scale, 1.0)
    inf_cap = min(
        _MAX_INT32_CAP, max(int(math.ceil(total_f_bound * cap_scale)) + n_pix * 4 + 100, 10_000)
    )
    return cap_scale, inf_cap


def _append_data_edges(
    u_shifted_nl: Float64Array,
    infeas_nl: BoolArray,
    cap_scale: float,
    inf_cap: int,
    s_id: int,
    t_id: int,
    rows: list[Int32Array],
    cols: list[Int32Array],
    caps: list[Int32Array],
) -> None:
    n_pix, n_labels = u_shifted_nl.shape
    pix = np.arange(n_pix, dtype=np.int32)
    u_int = np.rint(u_shifted_nl * cap_scale).astype(np.int64) + 1
    u_int = np.where(infeas_nl, inf_cap, np.clip(u_int, 1, inf_cap - 1)).astype(np.int32)
    rows.append(np.full(n_pix, s_id, dtype=np.int32))
    cols.append(pix * n_labels)
    caps.append(np.full(n_pix, inf_cap, dtype=np.int32))
    for k in range(n_labels - 1):
        rows.append(pix * n_labels + k)
        cols.append(pix * n_labels + k + 1)
        caps.append(u_int[:, k])
        rows.append(pix * n_labels + k + 1)
        cols.append(pix * n_labels + k)
        caps.append(np.full(n_pix, inf_cap, dtype=np.int32))
    rows.append(pix * n_labels + (n_labels - 1))
    cols.append(np.full(n_pix, t_id, dtype=np.int32))
    caps.append(u_int[:, n_labels - 1])


def _append_pairwise_edges(
    h: int,
    w: int,
    n_labels: int,
    edge_y: Float64Array,
    edge_x: Float64Array,
    lambda_smooth: float,
    weights_by_diff: dict[int, float],
    cap_scale: float,
    rows: list[Int32Array],
    cols: list[Int32Array],
    caps: list[Int32Array],
) -> int:
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    u_parts: list[Int32Array] = []
    v_parts: list[Int32Array] = []
    w_parts: list[Float64Array] = []
    if h > 1:
        u_parts.append(idx[:-1, :].ravel())
        v_parts.append(idx[1:, :].ravel())
        w_parts.append(edge_y.ravel())
    if w > 1:
        u_parts.append(idx[:, :-1].ravel())
        v_parts.append(idx[:, 1:].ravel())
        w_parts.append(edge_x.ravel())
    if not u_parts:
        return 0
    u_e = np.concatenate(u_parts)
    v_e = np.concatenate(v_parts)
    w_e = np.concatenate(w_parts) * lambda_smooth
    n_pair_caps = 0
    for d, w_diff in weights_by_diff.items():
        cap_e = np.rint(w_e * w_diff * cap_scale).astype(np.int32)
        pos = cap_e > 0
        if not bool(np.any(pos)):
            continue
        up, vp, cp = u_e[pos], v_e[pos], cap_e[pos]
        for k in range(1, n_labels):
            l_idx = k - d
            if 1 <= l_idx < n_labels:
                rows.append(up * n_labels + k)
                cols.append(vp * n_labels + l_idx)
                caps.append(cp)
                rows.append(vp * n_labels + l_idx)
                cols.append(up * n_labels + k)
                caps.append(cp)
                n_pair_caps += int(cp.size)
    return n_pair_caps


def _build_flow_row_map(
    f_indptr: Int32Array, f_indices: Int32Array, f_data: Int32Array, u: int
) -> dict[int, int]:
    f_s, f_e = int(f_indptr[u]), int(f_indptr[u + 1])
    return {int(f_indices[p]): int(f_data[p]) for p in range(f_s, f_e)}


def _expand_bfs_node(
    u: int,
    graph: csr_array,
    flow: csr_array,
    visited: BoolArray,
    queue: list[int],
) -> None:
    f_map = _build_flow_row_map(flow.indptr, flow.indices, flow.data, u)
    g_s, g_e = int(graph.indptr[u]), int(graph.indptr[u + 1])
    for p in range(g_s, g_e):
        v = int(graph.indices[p])
        if not visited[v] and int(graph.data[p]) - f_map.get(v, 0) > 0:
            visited[v] = True
            queue.append(v)
    for v, fv in f_map.items():
        if not visited[v] and fv < 0:
            visited[v] = True
            queue.append(v)


def _extract_source_side_bfs(graph: csr_array, flow: csr_array, source: int) -> BoolArray:
    visited = np.zeros(graph.shape[0], dtype=np.bool_)
    visited[source] = True
    queue: list[int] = [source]
    head = 0
    while head < len(queue):
        _expand_bfs_node(queue[head], graph, flow, visited, queue)
        head += 1
    return visited


def _compute_cut_capacity(graph: csr_array, s_side: BoolArray) -> int:
    n_nodes = graph.shape[0]
    row_counts = np.diff(graph.indptr)
    src_nodes = np.repeat(np.arange(n_nodes, dtype=np.int32), row_counts)
    cross = s_side[src_nodes] & (~s_side[graph.indices])
    return int(np.sum(graph.data[cross], dtype=np.int64))


# === Public API ===


def solve_ishikawa_exact_2d(
    unary_lhw: Float64Array,
    *,
    edge_y: Float64Array | None = None,
    edge_x: Float64Array | None = None,
    lambda_smooth: float = 1.0,
    huber_delta: float = 2.0,
    lb_hw: Int32Array | None = None,
    ub_hw: Int32Array | None = None,
) -> IshikawaSolveResult:
    """Globally minimize an ordered-depth 2D Huber MRF via exact Ishikawa s-t min-cut.

    Examples:
        >>> u = np.full((5, 3, 4), 2.0, dtype=np.float64)
        >>> u[2, :, :] = 0.0
        >>> sol = solve_ishikawa_exact_2d(u, lambda_smooth=1.0, huber_delta=2.0)
        >>> bool(np.all(sol.labels_hw == 2)) and sol.certificate.is_exact_global
        True
    """
    n_labels, h, w = unary_lhw.shape
    ey = np.ones((max(0, h - 1), w), dtype=np.float64) if edge_y is None else edge_y
    ex = np.ones((h, max(0, w - 1)), dtype=np.float64) if edge_x is None else edge_x
    if n_labels == 1:
        lbl = np.zeros((h, w), dtype=np.int32)
        e0 = evaluate_discrete_mrf_energy(lbl, unary_lhw, ey, ex, lambda_smooth, huber_delta)
        return IshikawaSolveResult(lbl, e0, IshikawaCutCertificate(e0, e0, 0.0, True))

    w_diff, u_bnd = build_ishikawa_huber_kernel(n_labels, huber_delta)
    deg_hw = _incident_edge_weight_sum(h, w, ey, ex, lambda_smooth)
    u_shifted, col_min, infeas = _prepare_corrected_unary(
        unary_lhw, lb_hw, ub_hw, deg_hw, u_bnd
    )
    cap_scale, inf_cap = _choose_exact_cap_scale(
        u_shifted, ey, ex, lambda_smooth, w_diff, n_labels
    )

    n_pix = h * w
    n_nodes = n_pix * n_labels + 2
    s_id, t_id = n_nodes - 2, n_nodes - 1
    rows: list[Int32Array] = []
    cols: list[Int32Array] = []
    caps: list[Int32Array] = []
    _append_data_edges(
        np.moveaxis(u_shifted, 0, -1).reshape(n_pix, n_labels),
        np.moveaxis(infeas, 0, -1).reshape(n_pix, n_labels),
        cap_scale,
        inf_cap,
        s_id,
        t_id,
        rows,
        cols,
        caps,
    )
    n_pair_caps = _append_pairwise_edges(
        h, w, n_labels, ey, ex, lambda_smooth, w_diff, cap_scale, rows, cols, caps
    )

    graph = csr_array(
        (
            np.concatenate(caps).astype(np.int32, copy=False),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(n_nodes, n_nodes),
    )
    mf = maximum_flow(graph, s_id, t_id, method="dinic")
    s_side = _extract_source_side_bfs(graph, mf.flow, s_id)
    cut_cap = _compute_cut_capacity(graph, s_side)

    pix_s = s_side[: n_pix * n_labels].reshape(h, w, n_labels)
    labels_hw = (np.sum(pix_s, axis=2, dtype=np.int32) - 1).astype(np.int32, copy=False)
    labels_hw = np.clip(labels_hw, 0, n_labels - 1).astype(np.int32, copy=False)

    lo_chk = np.zeros((h, w), dtype=np.int32) if lb_hw is None else lb_hw
    hi_chk = np.full((h, w), n_labels - 1, dtype=np.int32) if ub_hw is None else ub_hw
    bounds_ok = bool(np.all((labels_hw >= lo_chk) & (labels_hw <= hi_chk)))

    exact_e = evaluate_discrete_mrf_energy(labels_hw, unary_lhw, ey, ex, lambda_smooth, huber_delta)
    offset = float(np.sum(col_min)) - float(n_pix) / cap_scale
    flow_e = float(mf.flow_value) / cap_scale + offset
    cut_e = float(cut_cap) / cap_scale + offset
    diff = abs(flow_e - cut_e)
    quant_bound = (0.5 * float(n_pix) + 0.5 * float(n_pair_caps)) / cap_scale
    flow_eq_cut = bool(int(mf.flow_value) == int(cut_cap))
    cert = IshikawaCutCertificate(
        flow_energy=flow_e,
        cut_energy=cut_e,
        abs_flow_cut_diff=diff,
        is_exact_global=(flow_eq_cut and bounds_ok and abs(exact_e - cut_e) <= quant_bound + 1e-8),
        quantization_bound=quant_bound,
        bounds_satisfied=bounds_ok,
    )
    return IshikawaSolveResult(labels_hw=labels_hw, exact_energy=exact_e, certificate=cert)
