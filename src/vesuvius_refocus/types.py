"""Immutable data records, FP64 array contracts, and integrity-checked focused slab I/O.

File map:
- Typed identifiers, FP64/UInt8/Bool aliases, and FacePolarity enum.
- Optimization optimality certificates: KktCertificate and IshikawaCutCertificate.
- FocusedSlab container with read-only owned arrays and deterministic SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final, NewType

import numpy as np
from numpy.typing import NDArray

# === Typed identifiers and array aliases ===

SlabId = NewType("SlabId", str)

Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]
Int32Array = NDArray[np.int32]
Int64Array = NDArray[np.int64]
UInt8Array = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]

DEFAULT_KKT_STATIONARITY_TOL: Final[float] = 1e-6
DEFAULT_KKT_BOX_TOL: Final[float] = 1e-10
NUMERICAL_EPS: Final[float] = 1e-12


class FacePolarity(Enum):
    """Oriented normal sign pointing from air into the papyrus interior at the target surface."""

    AIR_TO_INTERIOR_POS = 1
    AIR_TO_INTERIOR_NEG = -1


# === Optimization optimality certificates ===


@dataclass(frozen=True, slots=True)
class KktCertificate:
    """Exact FP64 projected-gradient and box-feasibility certificate on the delivered field.

    Examples:
        >>> c = KktCertificate(1.0, 1e-8, 0.0, True)
        >>> c.is_certified
        True
    """

    primal_objective: float
    stationarity_inf: float
    box_violation_inf: float
    is_certified: bool


@dataclass(frozen=True, slots=True)
class IshikawaCutCertificate:
    """Exact global optimality certificate for the discrete Ishikawa min-cut solve.

    Separates exact integer ``flow == cut`` equality on the rounded graph from the explicit
    ``quantization_bound`` on integer capacity rounding error against the continuous MRF energy.

    Examples:
        >>> ic = IshikawaCutCertificate(100.0, 100.0, 0.0, True)
        >>> ic.is_exact_global
        True
    """

    flow_energy: float
    cut_energy: float
    abs_flow_cut_diff: float
    is_exact_global: bool
    quantization_bound: float = 0.0
    bounds_satisfied: bool = True


# === FocusedSlab container and integrity-checked I/O ===


def compute_slab_payload_digest(
    ct_dhw: UInt8Array,
    obs_dhw: BoolArray,
    valid_hw: BoolArray,
    tau_vox_hw: Float64Array,
    pitch_vox_hw: Float64Array,
    bubble_prob_hw: Float64Array,
    outlier_prob_hw: Float64Array,
    voxel_um: float,
    polarity: FacePolarity,
) -> str:
    """Compute a deterministic SHA-256 hex digest over all resliced CT arrays and metadata.

    Examples:
        >>> ct = np.zeros((5, 4, 4), dtype=np.uint8)
        >>> obs = np.ones((5, 4, 4), dtype=np.bool_)
        >>> v = np.ones((4, 4), dtype=np.bool_)
        >>> t = np.full((4, 4), 10.0, dtype=np.float64)
        >>> p = np.full((4, 4), 14.0, dtype=np.float64)
        >>> z = np.zeros((4, 4), dtype=np.float64)
        >>> pol = FacePolarity.AIR_TO_INTERIOR_POS
        >>> d1 = compute_slab_payload_digest(ct, obs, v, t, p, z, z, 9.6, pol)
        >>> d2 = compute_slab_payload_digest(ct, obs, v, t, p, z, z, 9.6, pol)
        >>> len(d1) == 64 and d1 == d2
        True
    """
    h = hashlib.sha256()
    arrays: tuple[tuple[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]], ...] = (
        ("ct_dhw", np.ascontiguousarray(ct_dhw, dtype=np.uint8)),
        ("obs_dhw", np.ascontiguousarray(obs_dhw, dtype=np.bool_)),
        ("valid_hw", np.ascontiguousarray(valid_hw, dtype=np.bool_)),
        ("tau_vox_hw", np.ascontiguousarray(tau_vox_hw, dtype=np.float64)),
        ("pitch_vox_hw", np.ascontiguousarray(pitch_vox_hw, dtype=np.float64)),
        ("bubble_prob_hw", np.ascontiguousarray(bubble_prob_hw, dtype=np.float64)),
        ("outlier_prob_hw", np.ascontiguousarray(outlier_prob_hw, dtype=np.float64)),
    )
    for name, arr in arrays:
        h.update(f"{name}:{arr.shape}:{arr.dtype.str}|".encode("ascii"))
        h.update(arr.tobytes())
    h.update(struct.pack("<dq", float(voxel_um), int(polarity.value)))
    return h.hexdigest()


def _freeze_owned_copy_u8(arr: UInt8Array) -> UInt8Array:
    out = np.array(arr, dtype=np.uint8, copy=True, order="C")
    out.setflags(write=False)
    return out


def _freeze_owned_copy_bool(arr: BoolArray) -> BoolArray:
    out = np.array(arr, dtype=np.bool_, copy=True, order="C")
    out.setflags(write=False)
    return out


def _freeze_owned_copy_f64(arr: Float64Array, *, clip_01: bool = False) -> Float64Array:
    out = np.array(arr, dtype=np.float64, copy=True, order="C")
    if clip_01:
        np.clip(out, 0.0, 1.0, out=out)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class FocusedSlab:
    """Immutable pure-CT resliced slab container with read-only arrays and content digest.

    Examples:
        >>> slab = make_focused_slab(
        ...     slab_id=SlabId("s0"),
        ...     ct_dhw=np.full((9, 6, 6), 100, dtype=np.uint8),
        ...     valid_hw=np.ones((6, 6), dtype=np.bool_),
        ...     tau_vox_hw=np.full((6, 6), 10.0, dtype=np.float64),
        ...     pitch_vox_hw=np.full((6, 6), 14.0, dtype=np.float64),
        ...     bubble_prob_hw=np.zeros((6, 6), dtype=np.float64),
        ...     outlier_prob_hw=np.zeros((6, 6), dtype=np.float64),
        ...     voxel_um=9.6,
        ...     polarity=FacePolarity.AIR_TO_INTERIOR_POS,
        ... )
        >>> slab.center_slice_idx == 4 and len(slab.payload_sha256) == 64
        True
    """

    slab_id: SlabId
    ct_dhw: UInt8Array
    obs_dhw: BoolArray
    valid_hw: BoolArray
    tau_vox_hw: Float64Array
    pitch_vox_hw: Float64Array
    bubble_prob_hw: Float64Array
    outlier_prob_hw: Float64Array
    voxel_um: float
    polarity: FacePolarity
    center_slice_idx: int
    payload_sha256: str


def verify_focused_slab_integrity(slab: FocusedSlab) -> None:
    """Recompute and verify ``slab.payload_sha256`` (fails closed on mismatch)."""
    expected = compute_slab_payload_digest(
        slab.ct_dhw,
        slab.obs_dhw,
        slab.valid_hw,
        slab.tau_vox_hw,
        slab.pitch_vox_hw,
        slab.bubble_prob_hw,
        slab.outlier_prob_hw,
        slab.voxel_um,
        slab.polarity,
    )
    if expected != slab.payload_sha256:
        raise ValueError(
            f"FocusedSlab integrity failure on '{slab.slab_id}': "
            f"stored={slab.payload_sha256}, computed={expected}"
        )


def make_focused_slab(
    *,
    slab_id: SlabId,
    ct_dhw: UInt8Array,
    valid_hw: BoolArray,
    tau_vox_hw: Float64Array,
    pitch_vox_hw: Float64Array,
    bubble_prob_hw: Float64Array,
    outlier_prob_hw: Float64Array,
    voxel_um: float,
    polarity: FacePolarity,
    obs_dhw: BoolArray | None = None,
) -> FocusedSlab:
    """Validate array shapes and dtypes, then return an immutable ``FocusedSlab``."""
    if ct_dhw.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) ct_dhw, got shape {ct_dhw.shape}")
    d_len, h, w = ct_dhw.shape
    if d_len < 3 or d_len % 2 == 0:
        raise ValueError(f"Focused slab depth D must be odd and >= 3, got {d_len}")
    obs_arr = (
        np.ones(ct_dhw.shape, dtype=np.bool_)
        if obs_dhw is None
        else np.ascontiguousarray(obs_dhw, dtype=np.bool_)
    )
    if obs_arr.shape != ct_dhw.shape:
        msg = f"Shape mismatch for obs_dhw: expected {ct_dhw.shape}, got {obs_arr.shape}"
        raise ValueError(msg)
    expected_hw = (h, w)
    for name, arr in (
        ("valid_hw", valid_hw),
        ("tau_vox_hw", tau_vox_hw),
        ("pitch_vox_hw", pitch_vox_hw),
        ("bubble_prob_hw", bubble_prob_hw),
        ("outlier_prob_hw", outlier_prob_hw),
    ):
        if arr.shape != expected_hw:
            raise ValueError(f"Shape mismatch for {name}: expected {expected_hw}, got {arr.shape}")
    ct_u8 = _freeze_owned_copy_u8(ct_dhw)
    obs_ro = _freeze_owned_copy_bool(obs_arr)
    val_b = _freeze_owned_copy_bool(valid_hw)
    tau_f = _freeze_owned_copy_f64(tau_vox_hw)
    pit_f = _freeze_owned_copy_f64(pitch_vox_hw)
    bub_f = _freeze_owned_copy_f64(bubble_prob_hw, clip_01=True)
    out_f = _freeze_owned_copy_f64(outlier_prob_hw, clip_01=True)
    digest = compute_slab_payload_digest(
        ct_u8, obs_ro, val_b, tau_f, pit_f, bub_f, out_f, float(voxel_um), polarity
    )
    return FocusedSlab(
        slab_id=slab_id,
        ct_dhw=ct_u8,
        obs_dhw=obs_ro,
        valid_hw=val_b,
        tau_vox_hw=tau_f,
        pitch_vox_hw=pit_f,
        bubble_prob_hw=bub_f,
        outlier_prob_hw=out_f,
        voxel_um=float(voxel_um),
        polarity=polarity,
        center_slice_idx=d_len // 2,
        payload_sha256=digest,
    )


def save_focused_slab(slab: FocusedSlab, path: Path) -> None:
    """Serialize a ``FocusedSlab`` to compressed ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        slab_id=np.asarray(str(slab.slab_id)),
        ct_dhw=slab.ct_dhw,
        obs_dhw=slab.obs_dhw,
        valid_hw=slab.valid_hw,
        tau_vox_hw=slab.tau_vox_hw,
        pitch_vox_hw=slab.pitch_vox_hw,
        bubble_prob_hw=slab.bubble_prob_hw,
        outlier_prob_hw=slab.outlier_prob_hw,
        voxel_um=np.asarray(slab.voxel_um, dtype=np.float64),
        polarity=np.asarray(slab.polarity.value, dtype=np.int64),
        payload_sha256=np.asarray(slab.payload_sha256),
    )


def load_focused_slab(path: Path) -> FocusedSlab:
    """Load a ``FocusedSlab`` from ``.npz`` and verify its stored SHA-256 digest."""
    with np.load(path, allow_pickle=False) as d:
        pol_val = int(d["polarity"].item())
        slab = make_focused_slab(
            slab_id=SlabId(str(d["slab_id"].item())),
            ct_dhw=np.asarray(d["ct_dhw"], dtype=np.uint8),
            obs_dhw=np.asarray(d["obs_dhw"], dtype=np.bool_),
            valid_hw=np.asarray(d["valid_hw"], dtype=np.bool_),
            tau_vox_hw=np.asarray(d["tau_vox_hw"], dtype=np.float64),
            pitch_vox_hw=np.asarray(d["pitch_vox_hw"], dtype=np.float64),
            bubble_prob_hw=np.asarray(d["bubble_prob_hw"], dtype=np.float64),
            outlier_prob_hw=np.asarray(d["outlier_prob_hw"], dtype=np.float64),
            voxel_um=float(d["voxel_um"].item()),
            polarity=FacePolarity(pol_val),
        )
        stored = str(d["payload_sha256"].item())
    if stored != slab.payload_sha256:
        raise ValueError(f"Stored SHA-256 mismatch for {path}: {stored} != {slab.payload_sha256}")
    return slab
