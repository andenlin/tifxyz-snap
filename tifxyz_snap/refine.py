"""Core 3D elastic sub-voxel surface refinement & trilinear surface-volume extraction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def compute_mesh_normals_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth unit 3D surface normals (nx, ny, nz) for any arbitrary 2D-grid `.tifxyz` mesh."""
    dx_dv, dx_du = np.gradient(x)
    dy_dv, dy_du = np.gradient(y)
    dz_dv, dz_du = np.gradient(z)

    # Cross product t_u x t_v gives local 3D surface normal
    nx = dy_du * dz_dv - dz_du * dy_dv
    ny = dz_du * dx_dv - dx_du * dz_dv
    nz = dx_du * dy_dv - dy_du * dx_dv

    mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    good = mag > 1e-6
    if valid is not None:
        good &= valid
    nx = np.where(good, nx / np.where(good, mag, 1.0), 0.0).astype(np.float32)
    ny = np.where(good, ny / np.where(good, mag, 1.0), 0.0).astype(np.float32)
    nz = np.where(good, nz / np.where(good, mag, 1.0), 0.0).astype(np.float32)

    # Light smoothing to stabilize normals across grid kinks
    nx = gaussian_filter(nx, sigma=1.2)
    ny = gaussian_filter(ny, sigma=1.2)
    nz = gaussian_filter(nz, sigma=1.2)
    mag2 = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    return (nx / mag2).astype(np.float32), (ny / mag2).astype(np.float32), (nz / mag2).astype(np.float32)


def sample_volume_trilinear_in_memory(
    vol_zyx: np.ndarray,
    z_coords: np.ndarray,
    y_coords: np.ndarray,
    x_coords: np.ndarray,
    origin_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """True 3D trilinear sampling on an in-memory `(Z, Y, X)` volume."""
    z0, y0, x0 = origin_zyx
    nz, ny, nx = vol_zyx.shape
    zc = np.clip(z_coords - z0, 0.0, nz - 1.0)
    yc = np.clip(y_coords - y0, 0.0, ny - 1.0)
    xc = np.clip(x_coords - x0, 0.0, nx - 1.0)
    coords = np.stack([zc, yc, xc], axis=0)
    return map_coordinates(vol_zyx.astype(np.float32), coords, order=1, mode="nearest")


def sample_zarr_sparse_trilinear(
    zarr_arr,
    z_coords: np.ndarray,
    y_coords: np.ndarray,
    x_coords: np.ndarray,
    valid: np.ndarray,
    max_workers: int = 6,
) -> np.ndarray:
    """Sparsely fetch ONLY Zarr chunks touched by `(z, y, x)` and perform exact trilinear sampling.

    Operates in Z-chunk bands to keep peak RAM tiny even on multi-terabyte S3 OME-Zarr volumes!
    """
    nz_tot, ny_tot, nx_tot = zarr_arr.shape
    cz_s, cy_s, cx_s = zarr_arr.chunks[:3]
    out = np.zeros(z_coords.shape, dtype=np.float32)
    if not valid.any():
        return out

    zf = np.clip(z_coords, 0.0, nz_tot - 1.001)
    yf = np.clip(y_coords, 0.0, ny_tot - 1.001)
    xf = np.clip(x_coords, 0.0, nx_tot - 1.001)

    cz_lo = int(np.floor(zf[valid].min() / cz_s))
    cz_hi = int(np.floor((zf[valid].max() + 1.0) / cz_s))

    for cz in range(cz_lo, cz_hi + 1):
        z0 = cz * cz_s
        z1 = min(nz_tot, z0 + cz_s + 1)  # +1 slice overlap for exact Z trilinear boundary!
        band_mask = valid & (zf >= z0) & (zf < min(nz_tot, (cz + 1) * cz_s))
        if not band_mask.any():
            continue

        yb_v, xb_v = yf[band_mask], xf[band_mask]
        cy_lo = max(0, int(np.floor(yb_v.min() / cy_s)))
        cy_hi = min((ny_tot - 1) // cy_s, int(np.floor((yb_v.max() + 1.0) / cy_s)))
        cx_lo = max(0, int(np.floor(xb_v.min() / cx_s)))
        cx_hi = min((nx_tot - 1) // cx_s, int(np.floor((xb_v.max() + 1.0) / cx_s)))

        pairs = np.unique(
            np.stack(
                [
                    np.clip((yb_v // cy_s).astype(np.int32), cy_lo, cy_hi),
                    np.clip((xb_v // cx_s).astype(np.int32), cx_lo, cx_hi),
                ],
                axis=-1,
            ),
            axis=0,
        )
        # Include +1 neighbor chunks along Y/X for exact boundary trilinear interpolation
        touched = set()
        for cy_i, cx_i in pairs:
            for dy in (0, 1):
                for dx in (0, 1):
                    ny_i, nx_i = int(cy_i + dy), int(cx_i + dx)
                    if cy_lo <= ny_i <= cy_hi and cx_lo <= nx_i <= cx_hi:
                        touched.add((ny_i, nx_i))

        y_box0, y_box1 = cy_lo * cy_s, min(ny_tot, (cy_hi + 1) * cy_s)
        x_box0, x_box1 = cx_lo * cx_s, min(nx_tot, (cx_hi + 1) * cx_s)
        canvas = np.zeros((z1 - z0, y_box1 - y_box0, x_box1 - x_box0), dtype=np.uint8)

        def _fetch(cy_cx):
            cy_i, cx_i = cy_cx
            ys0, ys1 = cy_i * cy_s, min(ny_tot, (cy_i + 1) * cy_s)
            xs0, xs1 = cx_i * cx_s, min(nx_tot, (cx_i + 1) * cx_s)
            return ys0, ys1, xs0, xs1, np.asarray(zarr_arr[z0:z1, ys0:ys1, xs0:xs1], dtype=np.uint8)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for ys0, ys1, xs0, xs1, arr in ex.map(_fetch, sorted(touched)):
                canvas[:, ys0 - y_box0 : ys1 - y_box0, xs0 - x_box0 : xs1 - x_box0] = arr

        coords = np.stack([zf[band_mask] - z0, yb_v - y_box0, xb_v - x_box0], axis=0)
        out[band_mask] = map_coordinates(canvas.astype(np.float32), coords, order=1, mode="nearest")
    return out


def refine_tifxyz_mesh(
    x_l0: np.ndarray,
    y_l0: np.ndarray,
    z_l0: np.ndarray,
    sampler_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    volume_scale: float = 1.0,
    lasagna_sampler_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    max_shift_vx: float = 3.5,
    smooth_sigma: tuple[float, float] = (3.0, 5.0),
    n_passes: int = 2,
    n_samples: int = 15,
    dropout_thr: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Perform 2-pass elastic sub-voxel surface locking on any VC3D `.tifxyz` mesh.

    Args:
        x_l0, y_l0, z_l0: 2D float32 arrays of Level-0 coordinates (`-1` marks invalid pixels).
        sampler_fn: Callable `(z_vol, y_vol, x_vol, valid) -> float32[H, W]` sampling the CT volume
            in its native index space (`coord_vol = coord_l0 / volume_scale`).
        volume_scale: Downsample factor of the target CT volume relative to Level-0 (e.g., `1.0` for L0,
            `2.0` for L1, `8.0` for L3).
        lasagna_sampler_fn: Optional sampler returning Lasagna `cos(phi)` in `[-1, 1]`.
        max_shift_vx: Max normal search radius in target-volume voxels.
        smooth_sigma: Anisotropic `(sigma_v, sigma_u)` smoothness in mesh grid pixels.
        n_passes: Number of iterative refinement passes (default 2).
    """
    valid = np.isfinite(x_l0) & np.isfinite(y_l0) & np.isfinite(z_l0) & (x_l0 >= 0) & (y_l0 >= 0) & (z_l0 >= 0)
    xv = (x_l0 / volume_scale).astype(np.float32)
    yv = (y_l0 / volume_scale).astype(np.float32)
    zv = (z_l0 / volume_scale).astype(np.float32)
    xv_orig, yv_orig, zv_orig = xv.copy(), yv.copy(), zv.copy()

    ct_before = sampler_fn(zv, yv, xv, valid)
    b_vals = ct_before[valid]
    metrics_before = {
        "mean_ct": round(float(b_vals.mean()), 2) if b_vals.size else 0.0,
        "dropout_pct": round(float((b_vals < dropout_thr).mean() * 100.0), 2) if b_vals.size else 0.0,
    }

    offs = np.linspace(-max_shift_vx, max_shift_vx, n_samples, dtype=np.float32)
    step = float(offs[1] - offs[0])

    for p in range(n_passes):
        nx, ny, nz = compute_mesh_normals_3d(xv, yv, zv, valid=valid)
        ct_slab = np.empty((n_samples, *xv.shape), dtype=np.float32)
        for oi, d in enumerate(offs):
            ct_slab[oi] = sampler_fn(zv + d * nz, yv + d * ny, xv + d * nx, valid)

        v_mu = float(ct_slab[:, valid].mean()) if valid.any() else 0.0
        v_sd = float(ct_slab[:, valid].std()) + 1e-5 if valid.any() else 1.0
        energy = (ct_slab - v_mu) / v_sd

        if lasagna_sampler_fn is not None:
            cos_slab = np.empty((n_samples, *xv.shape), dtype=np.float32)
            for oi, d in enumerate(offs):
                cos_slab[oi] = lasagna_sampler_fn(zv + d * nz, yv + d * ny, xv + d * nx, valid)
            energy = 0.45 * energy + 0.55 * (cos_slab * 2.0)

        sig = smooth_sigma if p == 0 else (smooth_sigma[0] * 0.65, smooth_sigma[1] * 0.65)
        e_sm = np.stack([gaussian_filter(np.where(valid, energy[k], 0.0), sigma=sig) for k in range(n_samples)], axis=0)
        e_tot = e_sm - 0.06 * (offs[:, None, None] ** 2)

        bi = np.argmax(e_tot, axis=0)
        bi_c = np.clip(bi, 1, n_samples - 2)
        iv, iu = np.indices(xv.shape)
        em, e0, ep = e_tot[bi_c - 1, iv, iu], e_tot[bi_c, iv, iu], e_tot[bi_c + 1, iv, iu]
        denom = 2.0 * (em - 2.0 * e0 + ep)
        sub_d = np.where(
            (bi > 0) & (bi < n_samples - 1) & (np.abs(denom) > 1e-5),
            np.clip((em - ep) / np.where(np.abs(denom) > 1e-5, denom, 1.0), -0.5, 0.5) * step,
            0.0,
        )
        shift = gaussian_filter(np.where(valid, (offs[bi] + sub_d).astype(np.float32), 0.0), sigma=(1.5, 2.5))
        shift = np.clip(shift, -max_shift_vx * 0.7, max_shift_vx * 0.7)

        xv = np.where(valid, xv + shift * nx, -1.0).astype(np.float32)
        yv = np.where(valid, yv + shift * ny, -1.0).astype(np.float32)
        zv = np.where(valid, zv + shift * nz, -1.0).astype(np.float32)

    ct_after = sampler_fn(zv, yv, xv, valid)
    a_vals = ct_after[valid]
    rms_shift_vx = float(
        np.sqrt(((xv[valid] - xv_orig[valid]) ** 2 + (yv[valid] - yv_orig[valid]) ** 2 + (zv[valid] - zv_orig[valid]) ** 2).mean())
    ) if valid.any() else 0.0

    x_out = np.where(valid, xv * volume_scale, -1.0).astype(np.float32)
    y_out = np.where(valid, yv * volume_scale, -1.0).astype(np.float32)
    z_out = np.where(valid, zv * volume_scale, -1.0).astype(np.float32)

    report = {
        "valid_pixels": int(valid.sum()),
        "rms_shift_vol_voxels": round(rms_shift_vx, 3),
        "before": metrics_before,
        "after": {
            "mean_ct": round(float(a_vals.mean()), 2) if a_vals.size else 0.0,
            "dropout_pct": round(float((a_vals < dropout_thr).mean() * 100.0), 2) if a_vals.size else 0.0,
        },
    }
    return x_out, y_out, z_out, report
