"""Pure-CPU 3D cross-scan rigid/similarity registration, Sheet-Identity Lock, and `.tifxyz` transfer.

Enables transferring existing VC3D `.tifxyz` meshes from an older synchrotron scan (e.g. `116 keV @ 8.64 um`)
onto a brand-new re-scan (e.g. Dec 2026 `99 keV @ 8.139 um` `.vcd3d.zarr`) without re-segmenting from scratch:
  1. 360-deg x z-flip Binary Scroll Silhouette 3D FFT global search (handles 180-deg inverted re-scans cleanly).
  2. Bounded 7-DOF Powell refinement on High-Pass Filtered interior papyrus wraps (`scale` physically bounded).
  3. Sheet-Identity Lock: correlates source papyrus surface CT across a normal slab in the target scan so
     the transferred mesh locks onto the EXACT SAME physical sheet and never skips to a neighboring wrap.
  4. Multi-pass elastic `tifxyz-snap` refinement on the target scan.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, rotate
from scipy.optimize import minimize

from .refine import compute_mesh_normals_3d, refine_tifxyz_mesh


def build_similarity_matrix(
    params: np.ndarray | list[float],
    c_src_l0: np.ndarray | list[float],
    c_tgt_l0: np.ndarray | list[float],
    z_flip: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3x3 linear matrix `A` and translation `t` mapping `(z, y, x)_src -> (z, y, x)_tgt` in Level-0 voxels.

    `params = [yaw_deg, pitch_deg, roll_deg, tz_l0, ty_l0, tx_l0, scale]`.
    """
    yaw, pitch, roll, tz, ty, tx, scale = [float(v) for v in params]
    c_src = np.asarray(c_src_l0, dtype=np.float64)
    c_tgt = np.asarray(c_tgt_l0, dtype=np.float64)

    cy, sy = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    cp, sp = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
    cr, sr = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))

    Rz = np.array([[1.0, 0.0, 0.0], [0.0, cy, -sy], [0.0, sy, cy]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rx = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = Rz @ Ry @ Rx @ np.diag([float(z_flip), 1.0, 1.0])
    A = float(scale) * R
    t = c_tgt + np.array([tz, ty, tx], dtype=np.float64) - A @ c_src
    return A, t


def transform_zyx(
    A: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply affine/similarity transform `(A, t)` to `(z, y, x)` coordinate arrays."""
    zf = np.asarray(z, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    zn = A[0, 0] * zf + A[0, 1] * yf + A[0, 2] * xf + t[0]
    yn = A[1, 0] * zf + A[1, 1] * yf + A[1, 2] * xf + t[1]
    xn = A[2, 0] * zf + A[2, 1] * yf + A[2, 2] * xf + t[2]
    return zn, yn, xn


def _fft_cross_corr_3d(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """3D FFT cross-correlation returning `(max_overlap, shift_zyx)` to align `a` onto `b`."""
    fa = np.fft.rfftn(a)
    fb = np.fft.rfftn(b)
    cc = np.fft.irfftn(np.conj(fa) * fb, s=a.shape)
    peak_idx = np.unravel_index(int(np.argmax(cc)), cc.shape)
    peak_val = float(cc[peak_idx])
    shift = np.array(
        [p - s if p > s // 2 else p for p, s in zip(peak_idx, a.shape)],
        dtype=np.float64,
    )
    return peak_val, shift


def _pad_centered(arr: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=np.float32)
    off = [(s - a) // 2 for s, a in zip(shape, arr.shape)]
    out[
        off[0] : off[0] + arr.shape[0],
        off[1] : off[1] + arr.shape[1],
        off[2] : off[2] + arr.shape[2],
    ] = arr
    return out


def register_volumes_3d(
    vol_src_coarse: np.ndarray,
    vol_tgt_coarse: np.ndarray,
    src_shape_l0: tuple[int, int, int],
    tgt_shape_l0: tuple[int, int, int],
    phys_scale: float = 1.0,
    vol_src_fine: np.ndarray | None = None,
    vol_tgt_fine: np.ndarray | None = None,
    silhouette_thr: float = 35.0,
    yaw_step_deg: float = 10.0,
    scale_tol: float = 0.015,
    max_tilt_deg: float = 12.0,
    n_samples: int = 60000,
    highpass_sigma: float = 2.5,
    seed: int = 42,
) -> dict:
    """Two-stage pure-CPU 7-DOF 3D rigid/similarity registration between two scans of the same scroll.

    Stage 1: Clean zero-padded binary scroll silhouette (`vol > silhouette_thr`) 360-deg x z-flip 3D FFT.
    Stage 2: Bounded 7-DOF Powell refinement maximizing Pearson correlation on high-pass-filtered wraps.

    Returns a JSON-serializable transform dictionary consumable by `transfer_tifxyz_mesh` and `tifxyz-snap transfer`.
    """
    src_c = np.asarray(vol_src_coarse, dtype=np.float32)
    tgt_c = np.asarray(vol_tgt_coarse, dtype=np.float32)
    c_src_l0 = np.array(src_shape_l0, dtype=np.float64) * 0.5
    c_tgt_l0 = np.array(tgt_shape_l0, dtype=np.float64) * 0.5

    s_src_c = np.array(src_shape_l0, dtype=np.float64) / np.array(src_c.shape, dtype=np.float64)
    s_tgt_c = np.array(tgt_shape_l0, dtype=np.float64) / np.array(tgt_c.shape, dtype=np.float64)

    # --- Stage 1: Binary Scroll Silhouette 360-deg x z-flip 3D FFT ---
    # Downsample coarse volumes to <= 96 max dim for fast pure-CPU FFT search
    max_dim = max(*src_c.shape, *tgt_c.shape)
    ds = max(1, int(np.ceil(max_dim / 96.0)))
    m_src = (src_c[::ds, ::ds, ::ds] > silhouette_thr).astype(np.float32)
    m_tgt = (tgt_c[::ds, ::ds, ::ds] > silhouette_thr).astype(np.float32)
    box = tuple(max(a, b) for a, b in zip(m_src.shape, m_tgt.shape))
    tgt_pad = _pad_centered(m_tgt, box)
    tgt_sum = float(tgt_pad.sum()) + 1e-6

    best_dice = -1.0
    best_yaw = 0.0
    best_zflip = 1
    best_shift_fft = np.zeros(3, dtype=np.float64)

    for z_flip in (1, -1):
        base = m_src[::-1].copy() if z_flip == -1 else m_src
        for yaw in np.arange(0.0, 360.0, yaw_step_deg):
            # scipy.ndimage.rotate(axes=(1, 2), angle=-yaw) matches Rz(yaw) convention on (Y, X)
            rot = rotate(base, angle=-float(yaw), axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
            rot_bin = (rot > 0.5).astype(np.float32)
            src_pad = _pad_centered(rot_bin, box)
            ov, sh = _fft_cross_corr_3d(src_pad, tgt_pad)
            dice = 2.0 * ov / (float(src_pad.sum()) + tgt_sum)
            if dice > best_dice:
                best_dice = dice
                best_yaw = float(yaw)
                best_zflip = int(z_flip)
                best_shift_fft = sh

    # Convert FFT shift in downsampled coarse voxels to Level-0 translation offset
    t_init_l0 = best_shift_fft * (s_tgt_c * ds)
    p_cur = np.array([best_yaw, 0.0, 0.0, t_init_l0[0], t_init_l0[1], t_init_l0[2], float(phys_scale)], dtype=np.float64)

    # --- Stage 2: Bounded 7-DOF Powell Refinement on High-Pass Filtered Wraps ---
    rng = np.random.default_rng(seed)

    def _refine_level(v_src: np.ndarray, v_tgt: np.ndarray, p_start: np.ndarray, ang_win: float, t_win_l0: float, sc_win: float, maxiter: int) -> tuple[np.ndarray, float]:
        s_src = np.array(src_shape_l0, dtype=np.float64) / np.array(v_src.shape, dtype=np.float64)
        s_tgt = np.array(tgt_shape_l0, dtype=np.float64) / np.array(v_tgt.shape, dtype=np.float64)
        hp_s = v_src - gaussian_filter(v_src, sigma=highpass_sigma)
        hp_t = v_tgt - gaussian_filter(v_tgt, sigma=highpass_sigma)
        fg = np.argwhere((v_src > silhouette_thr) & (np.abs(hp_s) > 4.0))
        if len(fg) < 64:
            fg = np.argwhere(v_src > silhouette_thr)
        if len(fg) == 0:
            return p_start, 0.0
        sel = fg[rng.choice(len(fg), min(n_samples, len(fg)), replace=False)]
        src_pts_l0 = (sel.astype(np.float64) + 0.5) * s_src[None, :]
        sv = hp_s[sel[:, 0], sel[:, 1], sel[:, 2]].astype(np.float64)
        sv_n = (sv - sv.mean()) / (sv.std() + 1e-5)

        def _loss(p):
            A, t = build_similarity_matrix(p, c_src_l0, c_tgt_l0, best_zflip)
            zt, yt, xt = transform_zyx(A, t, src_pts_l0[:, 0], src_pts_l0[:, 1], src_pts_l0[:, 2])
            coords = np.vstack([zt / s_tgt[0] - 0.5, yt / s_tgt[1] - 0.5, xt / s_tgt[2] - 0.5])
            tv = map_coordinates(hp_t, coords, order=1, mode="constant", cval=0.0)
            sd = tv.std()
            if sd < 1e-4:
                return 0.0
            return -float(((tv - tv.mean()) / sd * sv_n).mean())

        bnds = [
            (p_start[0] - ang_win, p_start[0] + ang_win),
            (max(-max_tilt_deg, p_start[1] - ang_win), min(max_tilt_deg, p_start[1] + ang_win)),
            (max(-max_tilt_deg, p_start[2] - ang_win), min(max_tilt_deg, p_start[2] + ang_win)),
            (p_start[3] - t_win_l0, p_start[3] + t_win_l0),
            (p_start[4] - t_win_l0, p_start[4] + t_win_l0),
            (p_start[5] - t_win_l0, p_start[5] + t_win_l0),
            (max(0.1, phys_scale - sc_win), phys_scale + sc_win),
        ]
        res = minimize(_loss, p_start, method="Powell", bounds=bnds, options={"xtol": 1e-3, "ftol": 1e-4, "maxiter": maxiter})
        return res.x, float(-res.fun)

    t_win_coarse = float(max(s_tgt_c) * ds * 3.0)
    p_cur, r_coarse = _refine_level(src_c, tgt_c, p_cur, ang_win=max(12.0, yaw_step_deg * 1.5), t_win_l0=t_win_coarse, sc_win=scale_tol, maxiter=180)
    r_final = r_coarse

    if vol_src_fine is not None and vol_tgt_fine is not None:
        src_f = np.asarray(vol_src_fine, dtype=np.float32)
        tgt_f = np.asarray(vol_tgt_fine, dtype=np.float32)
        t_win_fine = float(max(s_tgt_c) * 2.5)
        p_cur, r_final = _refine_level(src_f, tgt_f, p_cur, ang_win=3.0, t_win_l0=t_win_fine, sc_win=min(scale_tol, 0.005), maxiter=220)

    A_opt, t_opt = build_similarity_matrix(p_cur, c_src_l0, c_tgt_l0, best_zflip)
    return {
        "format": "tifxyz-snap-transform-v1",
        "src_shape_l0": [int(v) for v in src_shape_l0],
        "tgt_shape_l0": [int(v) for v in tgt_shape_l0],
        "z_flip": int(best_zflip),
        "params": [round(float(v), 6) for v in p_cur],
        "param_names": ["yaw_deg", "pitch_deg", "roll_deg", "tz_l0", "ty_l0", "tx_l0", "scale"],
        "A": [[float(x) for x in row] for row in A_opt],
        "t": [float(x) for x in t_opt],
        "silhouette_dice": round(float(best_dice), 4),
        "highpass_pearson_r": round(float(r_final), 4),
    }


def save_transform_json(transform: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(transform, indent=2), encoding="utf-8")


def load_transform_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sheet_identity_lock(
    ref_ct_2d: np.ndarray,
    tgt_slab_3d: np.ndarray,
    offsets_vol: np.ndarray,
    valid: np.ndarray | None = None,
    smooth_sigma: float = 1.2,
) -> tuple[float, float]:
    """Find the exact normal offset in `tgt_slab_3d` whose papyrus texture correlates highest with `ref_ct_2d`.

    Prevents cross-scan transfers from jumping onto an adjacent papyrus wrap!
    Returns `(best_offset_vol, best_pearson_r)`.
    """
    vm = np.ones(ref_ct_2d.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    ref_sm = gaussian_filter(np.where(vm, ref_ct_2d.astype(np.float32), 0.0), sigma=smooth_sigma)
    rv = ref_sm[vm]
    if rv.size < 16 or rv.std() < 1e-5:
        return 0.0, 0.0
    rv_n = (rv - rv.mean()) / (rv.std() + 1e-5)

    best_r = -2.0
    best_off = 0.0
    for k, off in enumerate(offsets_vol):
        sl = gaussian_filter(np.where(vm, tgt_slab_3d[k].astype(np.float32), 0.0), sigma=smooth_sigma)
        sv = sl[vm]
        sd = sv.std()
        if sd < 1e-5:
            continue
        r = float(((sv - sv.mean()) / sd * rv_n).mean())
        if r > best_r:
            best_r = r
            best_off = float(off)
    return best_off, best_r


def transfer_tifxyz_mesh(
    x_src_l0: np.ndarray,
    y_src_l0: np.ndarray,
    z_src_l0: np.ndarray,
    transform: dict,
    tgt_sampler_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    tgt_slab_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray] | None = None,
    src_sampler_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    tgt_volume_scale: float = 1.0,
    src_volume_scale: float = 1.0,
    sheet_lock_radius_vx: float = 16.0,
    sheet_lock_step_vx: float = 1.0,
    max_shift_vx: float = 4.0,
    smooth_sigma: tuple[float, float] = (2.5, 4.0),
    n_passes: int = 2,
    dropout_thr: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Transfer a `.tifxyz` mesh into a new target scan using `(A, t)` + Sheet-Identity Lock + elastic `tifxyz-snap`."""
    valid = (
        np.isfinite(x_src_l0)
        & np.isfinite(y_src_l0)
        & np.isfinite(z_src_l0)
        & (x_src_l0 >= 0)
        & (y_src_l0 >= 0)
        & (z_src_l0 >= 0)
    )
    if "A" in transform and "t" in transform:
        A = np.asarray(transform["A"], dtype=np.float64)
        t = np.asarray(transform["t"], dtype=np.float64)
    else:
        A, t = build_similarity_matrix(
            transform["params"],
            np.array(transform["src_shape_l0"], dtype=np.float64) * 0.5,
            np.array(transform["tgt_shape_l0"], dtype=np.float64) * 0.5,
            int(transform.get("z_flip", 1)),
        )

    zt, yt, xt = transform_zyx(A, t, z_src_l0, y_src_l0, x_src_l0)
    x_tgt = np.where(valid, xt, -1.0).astype(np.float32)
    y_tgt = np.where(valid, yt, -1.0).astype(np.float32)
    z_tgt = np.where(valid, zt, -1.0).astype(np.float32)

    lock_info = {"enabled": False, "offset_vol_vx": 0.0, "ct_corr_r": 0.0}
    if src_sampler_fn is not None and (tgt_slab_fn is not None or tgt_sampler_fn is not None):
        ref_ct = src_sampler_fn(
            z_src_l0 / src_volume_scale,
            y_src_l0 / src_volume_scale,
            x_src_l0 / src_volume_scale,
            valid,
        )
        xv = np.where(valid, x_tgt / tgt_volume_scale, -1.0).astype(np.float32)
        yv = np.where(valid, y_tgt / tgt_volume_scale, -1.0).astype(np.float32)
        zv = np.where(valid, z_tgt / tgt_volume_scale, -1.0).astype(np.float32)
        nx, ny, nz = compute_mesh_normals_3d(xv, yv, zv, valid=valid)
        n_steps = max(3, int(round(2.0 * sheet_lock_radius_vx / max(sheet_lock_step_vx, 0.25))) + 1)
        offs_lock = np.linspace(-sheet_lock_radius_vx, sheet_lock_radius_vx, n_steps, dtype=np.float32)

        if tgt_slab_fn is not None:
            slab = tgt_slab_fn(xv, yv, zv, offs_lock, valid, (nx, ny, nz))
        else:
            slab = np.empty((len(offs_lock), *xv.shape), dtype=np.float32)
            for oi, d in enumerate(offs_lock):
                slab[oi] = tgt_sampler_fn(zv + d * nz, yv + d * ny, xv + d * nx, valid)

        best_off, best_r = sheet_identity_lock(ref_ct, slab, offs_lock, valid=valid)
        x_tgt = np.where(valid, x_tgt + best_off * tgt_volume_scale * nx, -1.0).astype(np.float32)
        y_tgt = np.where(valid, y_tgt + best_off * tgt_volume_scale * ny, -1.0).astype(np.float32)
        z_tgt = np.where(valid, z_tgt + best_off * tgt_volume_scale * nz, -1.0).astype(np.float32)
        lock_info = {"enabled": True, "offset_vol_vx": round(float(best_off), 3), "ct_corr_r": round(float(best_r), 4)}

    xr, yr, zr, rep = refine_tifxyz_mesh(
        x_tgt,
        y_tgt,
        z_tgt,
        sampler_fn=tgt_sampler_fn,
        slab_fn=tgt_slab_fn,
        volume_scale=tgt_volume_scale,
        max_shift_vx=max_shift_vx,
        smooth_sigma=smooth_sigma,
        n_passes=n_passes,
        dropout_thr=dropout_thr,
    )
    rep["sheet_identity_lock"] = lock_info
    rep["scale_factor"] = round(float(transform["params"][6]) if "params" in transform else float(np.linalg.det(A) ** (1.0 / 3.0)), 6)
    return xr, yr, zr, rep
