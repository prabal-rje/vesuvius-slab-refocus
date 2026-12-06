"""Zero-dependency PNG encoder and diagnostic visual panel renderer for slab autofocus.

File map:
- Minimal stdlib PNG writer for uint8 grayscale and RGB arrays.
- Side-by-side autofocus diagnostic panel generator (raw vs refocused slices + XZ trajectory).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from vesuvius_refocus.types import Float64Array, UInt8Array


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png_rgb(rgb: UInt8Array) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 array into valid PNG bytes using stdlib zlib.

    Examples:
        >>> encode_png_rgb(np.zeros((4, 6, 3), dtype=np.uint8))[:8]
        b'\\x89PNG\\r\\n\\x1a\\n'
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb.shape}")
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )


def save_png_rgb(rgb: UInt8Array, path: Path) -> Path:
    """Write an ``(H, W, 3)`` uint8 RGB image to disk as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_png_rgb(rgb))
    return path


def _gray_to_rgb(img_u8: UInt8Array) -> UInt8Array:
    g = np.ascontiguousarray(img_u8, dtype=np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def _diverging_cmap(vals: Float64Array, vmax: float) -> UInt8Array:
    v = np.clip(vals / max(vmax, 1e-6), -1.0, 1.0)
    r = np.where(v >= 0.0, 255.0, 255.0 * (1.0 + v))
    g = 255.0 * (1.0 - np.abs(v))
    b = np.where(v <= 0.0, 255.0, 255.0 * (1.0 - v))
    rgb = np.stack((r, g, b), axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _scale_nearest(rgb: UInt8Array, target_h: int, target_w: int) -> UInt8Array:
    h, w, _ = rgb.shape
    yy = np.clip(np.floor(np.linspace(0, h - 1, target_h)).astype(np.int64), 0, h - 1)
    xx = np.clip(np.floor(np.linspace(0, w - 1, target_w)).astype(np.int64), 0, w - 1)
    return rgb[yy[:, None], xx[None, :]]


def render_refocus_comparison_panel(
    raw_slab_dhw: UInt8Array,
    focused_slab_dhw: UInt8Array,
    delta_hw: Float64Array,
    *,
    delta_true_hw: Float64Array | None = None,
    row_idx: int | None = None,
) -> UInt8Array:
    """Render a crisp 2x2 diagnostic RGB panel comparing raw vs refocused slab slices.

    Panels:
    - Top-left: raw center slice (before autofocus).
    - Top-right: refocused center slice (after pure-CT autofocus).
    - Bottom-left: mid-row depth cross-section ``(D, W)`` with recovered trajectory in cyan
      (and optional ground-truth trajectory in yellow).
    - Bottom-right: solved continuous depth shift map ``delta_hw`` (blue negative, red positive).
    """
    d_raw, h, w = raw_slab_dhw.shape
    d_foc = int(focused_slab_dhw.shape[0])
    mid_r = h // 2 if row_idx is None else int(np.clip(row_idx, 0, h - 1))

    p_raw = _gray_to_rgb(raw_slab_dhw[d_raw // 2])
    p_foc = _gray_to_rgb(focused_slab_dhw[d_foc // 2])

    xsec_raw = _gray_to_rgb(raw_slab_dhw[:, mid_r, :])
    scale_d = max(1, h // max(d_raw, 1))
    xsec_big = _scale_nearest(xsec_raw, d_raw * scale_d, w)
    d_center = 0.5 * float(d_raw - 1)
    # Draw zero reference line (dim gray), recovered shift (cyan), optional truth (yellow).
    y_zero = int(round(d_center * scale_d))
    if 0 <= y_zero < xsec_big.shape[0]:
        xsec_big[y_zero, ::2] = np.array([150, 150, 150], dtype=np.uint8)
    for col in range(w):
        if delta_true_hw is not None:
            yt = int(round((d_center + float(delta_true_hw[mid_r, col])) * scale_d))
            for dy in (-1, 0, 1):
                if 0 <= yt + dy < xsec_big.shape[0]:
                    xsec_big[yt + dy, col] = np.array([255, 220, 40], dtype=np.uint8)
        yr = int(round((d_center + float(delta_hw[mid_r, col])) * scale_d))
        for dy in (-1, 0, 1):
            if 0 <= yr + dy < xsec_big.shape[0]:
                xsec_big[yr + dy, col] = np.array([40, 235, 255], dtype=np.uint8)
    p_xsec = _scale_nearest(xsec_big, h, w)

    vmax = max(1.5, float(np.max(np.abs(delta_hw))))
    p_delta = _diverging_cmap(delta_hw, vmax)

    gap = 6
    bg = np.full((2 * h + 3 * gap, 2 * w + 3 * gap, 3), 24, dtype=np.uint8)
    bg[gap : gap + h, gap : gap + w] = p_raw
    bg[gap : gap + h, 2 * gap + w : 2 * gap + 2 * w] = p_foc
    bg[2 * gap + h : 2 * gap + 2 * h, gap : gap + w] = p_xsec
    bg[2 * gap + h : 2 * gap + 2 * h, 2 * gap + w : 2 * gap + 2 * w] = p_delta
    return bg
