"""VC3D `.tifxyz` directory reader, writer, and schema validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def compute_surface_area_vx2(x: np.ndarray, y: np.ndarray, z: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Compute 3D surface area in squared Level-0 voxels via quad cross products."""
    if x.shape[0] < 2 or x.shape[1] < 2:
        return 0.0
    p00 = np.stack([x[:-1, :-1], y[:-1, :-1], z[:-1, :-1]], axis=-1)
    p10 = np.stack([x[1:, :-1], y[1:, :-1], z[1:, :-1]], axis=-1)
    p01 = np.stack([x[:-1, 1:], y[:-1, 1:], z[:-1, 1:]], axis=-1)
    p11 = np.stack([x[1:, 1:], y[1:, 1:], z[1:, 1:]], axis=-1)
    area = 0.5 * np.linalg.norm(np.cross(p11 - p00, p10 - p01), axis=-1)
    if valid is not None:
        vq = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        area = np.where(vq, area, 0.0)
    return float(area.sum())


def read_tifxyz(tifxyz_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load `x.tif`, `y.tif`, `z.tif` (Float32) and `meta.json` from a VC3D `.tifxyz` directory."""
    p = Path(tifxyz_dir)
    x = np.asarray(Image.open(p / "x.tif"), dtype=np.float32)
    y = np.asarray(Image.open(p / "y.tif"), dtype=np.float32)
    z = np.asarray(Image.open(p / "z.tif"), dtype=np.float32)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    return x, y, z, meta


def write_tifxyz(
    out_dir: str | Path,
    x_l0: np.ndarray,
    y_l0: np.ndarray,
    z_l0: np.ndarray,
    uuid: str,
    scale: Sequence[float] | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict:
    """Write a VC3D-compatible `.tifxyz` directory and return its `meta.json` dict."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    xf = np.asarray(x_l0, dtype=np.float32)
    yf = np.asarray(y_l0, dtype=np.float32)
    zf = np.asarray(z_l0, dtype=np.float32)
    if valid_mask is None:
        valid = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(zf) & (xf >= 0) & (yf >= 0) & (zf >= 0)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        xf = np.where(valid, xf, -1.0).astype(np.float32)
        yf = np.where(valid, yf, -1.0).astype(np.float32)
        zf = np.where(valid, zf, -1.0).astype(np.float32)

    Image.fromarray(xf, mode="F").save(out_path / "x.tif", compression="tiff_deflate")
    Image.fromarray(yf, mode="F").save(out_path / "y.tif", compression="tiff_deflate")
    Image.fromarray(zf, mode="F").save(out_path / "z.tif", compression="tiff_deflate")

    if valid.any():
        bbox = [
            [float(xf[valid].min()), float(yf[valid].min()), float(zf[valid].min())],
            [float(xf[valid].max()), float(yf[valid].max()), float(zf[valid].max())],
        ]
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    if scale is None:
        du = float(np.median(np.hypot(np.diff(xf, axis=1), np.diff(yf, axis=1)))) if xf.shape[1] > 1 else 1.0
        dv = float(np.median(np.sqrt(np.diff(xf, axis=0) ** 2 + np.diff(yf, axis=0) ** 2 + np.diff(zf, axis=0) ** 2))) if xf.shape[0] > 1 else 1.0
        scale_list = [1.0 / max(du, 1e-3), 1.0 / max(dv, 1e-3)]
    else:
        scale_list = [float(scale[0]), float(scale[1])]

    meta = {
        "area_vx2": compute_surface_area_vx2(xf, yf, zf, valid=valid),
        "bbox": bbox,
        "format": "tifxyz",
        "scale": scale_list,
        "type": "seg",
        "uuid": str(uuid),
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=4), encoding="utf-8")
    return meta
