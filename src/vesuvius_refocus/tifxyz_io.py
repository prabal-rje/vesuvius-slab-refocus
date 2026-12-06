"""Zero-dependency VC3D ``.tifxyz`` surface mesh I/O and normal-direction depth shifting.

Supports reading and writing native uncompressed float32 ``.tifxyz`` folders
(``x.tif``, ``y.tif``, ``z.tif``, ``meta.json``) and applying solved focal depth shifts
directly along unit surface normals so refined meshes open directly in VC3D.

File map:
- TifxyzMesh record and classic float32 TIFF encoder/decoder.
- Folder persistence: load_tifxyz_from_dir, save_tifxyz_to_dir.
- Smooth unit surface normals and normal-direction coordinate shifting.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeGuard

import numpy as np
from scipy.ndimage import zoom

from vesuvius_refocus.types import Float32Array, Float64Array

_TIFF_MAGIC_CLASSIC: Final[int] = 42
_EPS: Final[float] = 1e-8


@dataclass(frozen=True, slots=True)
class TifxyzMesh:
    """3D unrolled papyrus surface mesh in VC3D ``.tifxyz`` representation."""

    x: Float32Array
    y: Float32Array
    z: Float32Array
    scale_uv: tuple[float, float]
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    mesh_uuid: str
    voxel_size_um: float


def _is_json_dict(obj: object) -> TypeGuard[dict[str, object]]:
    return isinstance(obj, dict)


def _is_num_list(obj: object) -> TypeGuard[list[float | int]]:
    return isinstance(obj, list) and all(isinstance(v, (int, float)) for v in obj)


def encode_tiff_f32(arr: Float32Array) -> bytes:
    """Encode a 2D float32 array as a classic little-endian uncompressed TIFF.

    Examples:
        >>> encode_tiff_f32(np.zeros((2, 3), dtype=np.float32))[:4]
        b'II*\\x00'
    """
    arr_c = np.ascontiguousarray(arr, dtype="<f4")
    h, w = int(arr_c.shape[0]), int(arr_c.shape[1])
    payload = arr_c.tobytes()
    n_tags = 10
    data_off = 8 + 2 + n_tags * 12 + 4
    entries = (
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, data_off),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, len(payload)),
        (339, 3, 1, 3),
    )
    parts = [struct.pack("<2sHIH", b"II", _TIFF_MAGIC_CLASSIC, 8, n_tags)]
    for tag, typ, cnt, val in entries:
        parts.append(struct.pack("<HHII", tag, typ, cnt, val))
    parts.append(struct.pack("<I", 0))
    parts.append(payload)
    return b"".join(parts)


def decode_tiff_f32(raw_bytes: bytes) -> Float32Array:
    """Decode a classic uncompressed float32 TIFF written by ``encode_tiff_f32``.

    Examples:
        >>> a = np.array([[1.25, 2.5], [3.75, 5.0]], dtype=np.float32)
        >>> np.allclose(decode_tiff_f32(encode_tiff_f32(a)), a)
        True
    """
    endian = "<" if raw_bytes[:2] == b"II" else ">"
    magic, ifd_off = struct.unpack_from(endian + "HI", raw_bytes, 2)
    if magic != _TIFF_MAGIC_CLASSIC:
        raise ValueError(f"Unsupported TIFF magic {magic}; expected uncompressed classic TIFF.")
    n_ent = int(struct.unpack_from(endian + "H", raw_bytes, ifd_off)[0])
    vals: dict[int, int] = {}
    for i in range(n_ent):
        off = ifd_off + 2 + i * 12
        tag, _, _, val = struct.unpack_from(endian + "HHII", raw_bytes, off)
        vals[int(tag)] = int(val)
    comp = vals.get(259, 1)
    if comp != 1:
        raise ValueError(
            f"Compressed TIFF (compression={comp}) requires external decoding to uncompressed f32."
        )
    w, h, data_off, nbytes = vals[256], vals[257], vals[273], vals[279]
    arr = np.frombuffer(raw_bytes[data_off : data_off + nbytes], dtype=endian + "f4")
    return np.ascontiguousarray(arr.reshape((h, w)), dtype=np.float32)


def compute_valid_bbox(
    x: Float32Array, y: Float32Array, z: Float32Array
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute tight positive-coordinate bounding box ignoring ``-1.0`` hole sentinels."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0.0) & (y > 0.0) & (z > 0.0)
    if not np.any(ok):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return (
        (float(np.min(x[ok])), float(np.min(y[ok])), float(np.min(z[ok]))),
        (float(np.max(x[ok])), float(np.max(y[ok])), float(np.max(z[ok]))),
    )


def save_tifxyz_to_dir(mesh: TifxyzMesh, out_dir: Path) -> Path:
    """Persist ``mesh`` in native VC3D ``.tifxyz`` folder format.

    Examples:
        >>> import tempfile
        >>> g = np.full((4, 4), 10.0, dtype=np.float32)
        >>> m = TifxyzMesh(g, g, g, (0.25, 0.25), (10., 10., 10.), (10., 10., 10.), "t", 9.6)
        >>> with tempfile.TemporaryDirectory() as td:
        ...     p = save_tifxyz_to_dir(m, Path(td) / "m.tifxyz")
        ...     load_tifxyz_from_dir(p, 9.6).mesh_uuid
        't'
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "x.tif").write_bytes(encode_tiff_f32(mesh.x))
    (out_dir / "y.tif").write_bytes(encode_tiff_f32(mesh.y))
    (out_dir / "z.tif").write_bytes(encode_tiff_f32(mesh.z))
    bmin, bmax = compute_valid_bbox(mesh.x, mesh.y, mesh.z)
    meta: dict[str, object] = {
        "uuid": mesh.mesh_uuid,
        "format": "tifxyz",
        "type": "seg",
        "scale": [float(mesh.scale_uv[0]), float(mesh.scale_uv[1])],
        "bbox": [list(bmin), list(bmax)],
        "voxel_size_um": float(mesh.voxel_size_um),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_tifxyz_from_dir(mesh_dir: Path, voxel_um: float | None = None) -> TifxyzMesh:
    """Load a local VC3D ``.tifxyz`` directory into a frozen ``TifxyzMesh``."""
    parsed: object = json.loads((mesh_dir / "meta.json").read_text(encoding="utf-8"))
    if not _is_json_dict(parsed):
        raise ValueError(f"Expected JSON object in {mesh_dir / 'meta.json'}")
    sc = parsed.get("scale", [0.25, 0.25])
    if not _is_num_list(sc) or len(sc) != 2:
        raise ValueError(f"Invalid scale entry in {mesh_dir / 'meta.json'}: {sc!r}")
    vox_meta = parsed.get("voxel_size_um", 9.6)
    vox = float(voxel_um) if voxel_um is not None else float(
        vox_meta if isinstance(vox_meta, (int, float)) else 9.6
    )
    x = decode_tiff_f32((mesh_dir / "x.tif").read_bytes())
    y = decode_tiff_f32((mesh_dir / "y.tif").read_bytes())
    z = decode_tiff_f32((mesh_dir / "z.tif").read_bytes())
    bmin, bmax = compute_valid_bbox(x, y, z)
    return TifxyzMesh(
        x=x,
        y=y,
        z=z,
        scale_uv=(float(sc[0]), float(sc[1])),
        bbox_min=bmin,
        bbox_max=bmax,
        mesh_uuid=str(parsed.get("uuid", mesh_dir.stem)),
        voxel_size_um=vox,
    )


def compute_mesh_unit_normals_zyx(
    mesh: TifxyzMesh,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Compute unit surface normals ``(nz, ny, nx)`` on the mesh UV grid."""
    x64 = mesh.x.astype(np.float64)
    y64 = mesh.y.astype(np.float64)
    z64 = mesh.z.astype(np.float64)
    dx_u, dx_v = np.gradient(x64)
    dy_u, dy_v = np.gradient(y64)
    dz_u, dz_v = np.gradient(z64)
    tu = np.stack((dz_u, dy_u, dx_u), axis=-1)
    tv = np.stack((dz_v, dy_v, dx_v), axis=-1)
    n = np.cross(tu, tv)
    mag = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), _EPS)
    n_u = n / mag
    return n_u[:, :, 0], n_u[:, :, 1], n_u[:, :, 2]


def apply_depth_shift_to_tifxyz(
    mesh: TifxyzMesh,
    delta_hw: Float64Array,
    *,
    normal_sign: float = 1.0,
    depth_step_vox: float = 1.0,
    suffix: str = "_refocused",
) -> TifxyzMesh:
    """Shift valid mesh vertices along unit surface normals by ``normal_sign * delta_hw``.

    Resamples ``delta_hw`` smoothly onto the mesh grid when the slab resolution differs from
    the ``.tifxyz`` UV grid resolution, preserving ``-1.0`` hole sentinels untouched.

    Examples:
        >>> uu, vv = np.mgrid[0:5, 0:5].astype(np.float32)
        >>> m = TifxyzMesh(vv * 4.0 + 10.0, np.full((5, 5), 20.0, dtype=np.float32),
        ...     uu * 4.0 + 10.0, (0.25, 0.25), (10., 20., 10.), (26., 20., 26.), "m", 9.6)
        >>> shifted = apply_depth_shift_to_tifxyz(m, np.full((5, 5), 2.0))
        >>> abs(float(np.median(shifted.y - m.y))) > 1.9
        True
    """
    gh, gw = mesh.x.shape
    if delta_hw.shape != (gh, gw):
        zy = float(gh) / float(max(delta_hw.shape[0], 1))
        zx = float(gw) / float(max(delta_hw.shape[1], 1))
        d_grid = np.asarray(zoom(delta_hw.astype(np.float64), (zy, zx), order=1), dtype=np.float64)
        d_grid = d_grid[:gh, :gw]
    else:
        d_grid = delta_hw.astype(np.float64, copy=False)

    nz, ny, nx = compute_mesh_unit_normals_zyx(mesh)
    valid = (
        np.isfinite(mesh.x)
        & np.isfinite(mesh.y)
        & np.isfinite(mesh.z)
        & (mesh.x > 0.0)
        & (mesh.y > 0.0)
        & (mesh.z > 0.0)
    )
    shift = np.where(valid, normal_sign * depth_step_vox * d_grid, 0.0)
    x_new = np.where(valid, mesh.x.astype(np.float64) + shift * nx, mesh.x).astype(np.float32)
    y_new = np.where(valid, mesh.y.astype(np.float64) + shift * ny, mesh.y).astype(np.float32)
    z_new = np.where(valid, mesh.z.astype(np.float64) + shift * nz, mesh.z).astype(np.float32)
    bmin, bmax = compute_valid_bbox(x_new, y_new, z_new)
    return TifxyzMesh(
        x=x_new,
        y=y_new,
        z=z_new,
        scale_uv=mesh.scale_uv,
        bbox_min=bmin,
        bbox_max=bmax,
        mesh_uuid=f"{mesh.mesh_uuid}{suffix}",
        voxel_size_um=mesh.voxel_size_um,
    )
