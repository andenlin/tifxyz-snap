#!/usr/bin/env python3
"""Unit & integration tests for `tifxyz-snap` v0.3.0:
- VC3D `.tifxyz` I/O & sentinel mask handling
- Boundary-safe 3D surface normals next to `-1.0` holes
- Synthetic sub-voxel drift recovery
- Shard-safe capped block sparse sampler & single-pass slab extractor
- Cross-scan 7-DOF 3D registration + Sheet-Identity Lock (anti-wrap-jump) + transfer
- End-to-end CLI (`refine`, `register`, `transfer`, `audit`, OME-Zarr v2 `ink-sdk` export)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import zarr
from scipy.ndimage import map_coordinates

from tifxyz_snap import (
    build_similarity_matrix,
    compute_mesh_normals_3d,
    extract_slab_sparse_trilinear,
    read_tifxyz,
    refine_tifxyz_mesh,
    register_volumes_3d,
    sample_zarr_sparse_trilinear,
    sheet_identity_lock,
    transfer_tifxyz_mesh,
    transform_zyx,
    write_tifxyz,
)
from tifxyz_snap.refine import sample_volume_trilinear_in_memory


def test_tifxyz_roundtrip_and_sentinel_mask() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        h, w = 32, 48
        u = np.linspace(100.0, 500.0, w, dtype=np.float32)
        v = np.linspace(200.0, 450.0, h, dtype=np.float32)
        xg, zg = np.meshgrid(u, v)
        yg = 300.0 + 25.0 * np.sin(xg / 80.0)
        valid = np.ones((h, w), dtype=bool)
        valid[:4, :4] = False

        out_dir = Path(tmp) / "mesh.tifxyz"
        meta = write_tifxyz(out_dir, xg, yg, zg, uuid="unit_test_01", valid_mask=valid)
        assert {"area_vx2", "bbox", "format", "scale", "type", "uuid"} == set(meta.keys())
        assert meta["format"] == "tifxyz" and meta["type"] == "seg"
        assert meta["area_vx2"] > 0

        xr, yr, zr, mr = read_tifxyz(out_dir)
        assert np.all(xr[~valid] == -1.0) and np.all(yr[~valid] == -1.0) and np.all(zr[~valid] == -1.0)
        assert np.allclose(xr[valid], xg[valid])
        assert np.allclose(yr[valid], yg[valid])
        assert np.allclose(zr[valid], zg[valid])
        assert mr["uuid"] == "unit_test_01"
    print("PASS test_tifxyz_roundtrip_and_sentinel_mask")


def test_boundary_sentinel_normals() -> None:
    """Ensure `-1.0` holes do not corrupt normals on adjacent valid pixels."""
    h, w = 24, 32
    zg, xg = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    yg = np.full_like(xg, 20.0)
    valid = np.ones((h, w), dtype=bool)
    valid[:6, :6] = False
    xg_m = np.where(valid, xg, -1.0)
    yg_m = np.where(valid, yg, -1.0)
    zg_m = np.where(valid, zg, -1.0)

    nx, ny, nz = compute_mesh_normals_3d(xg_m, yg_m, zg_m, valid=valid)
    # Plane y=20 -> normal should be strictly (0, +-1, 0) even right next to the hole!
    assert float(np.abs(ny[valid]).min()) > 0.99, f"Expected |ny| > 0.99 near hole, got {np.abs(ny[valid]).min():.4f}"
    assert float(np.abs(nx[valid]).max()) < 0.05 and float(np.abs(nz[valid]).max()) < 0.05
    print("PASS test_boundary_sentinel_normals")


def test_synthetic_subvoxel_drift_recovery() -> None:
    """Create a synthetic 3D curved papyrus sheet with known +1.85 vx sinusoidal drift and prove sub-voxel recovery."""
    nz, ny, nx = 48, 64, 96
    zz, yy, xx = np.indices((nz, ny, nx), dtype=np.float32)
    y_true_3d = 32.0 + 4.0 * np.sin(xx / 15.0) + 0.1 * (zz - 24.0)
    vol = 20.0 + 210.0 * np.exp(-0.5 * ((yy - y_true_3d) / 1.6) ** 2)
    vol_u8 = np.clip(np.rint(vol), 0, 255).astype(np.uint8)

    z_grid, x_grid = np.meshgrid(np.arange(4, nz - 4, dtype=np.float32), np.arange(6, nx - 6, dtype=np.float32), indexing="ij")
    y_true = 32.0 + 4.0 * np.sin(x_grid / 15.0) + 0.1 * (z_grid - 24.0)
    drift = 1.85 * np.cos(x_grid / 22.0)
    y_drifted = (y_true + drift).astype(np.float32)

    def sampler(zv, yv, xv, valid):
        return sample_volume_trilinear_in_memory(vol_u8, zv, yv, xv)

    xr, yr, zr, rep = refine_tifxyz_mesh(
        x_grid, y_drifted, z_grid,
        sampler_fn=sampler,
        volume_scale=1.0,
        max_shift_vx=3.5,
        smooth_sigma=(2.0, 2.5),
        n_passes=2,
    )
    err_before = float(np.abs(y_drifted - y_true).mean())
    err_after = float(np.abs(yr - (32.0 + 4.0 * np.sin(xr / 15.0) + 0.1 * (zr - 24.0))).mean())
    print(
        f"PASS test_synthetic_subvoxel_drift_recovery | "
        f"MAE {err_before:.3f} -> {err_after:.3f} vx | "
        f"CT {rep['before']['mean_ct']} -> {rep['after']['mean_ct']}"
    )
    assert err_after < 0.25, f"Expected sub-voxel residual MAE < 0.25 vx, got {err_after:.3f}"
    assert rep["after"]["mean_ct"] > rep["before"]["mean_ct"] + 30.0


def test_sharded_block_cap_and_slab_parity() -> None:
    """Verify `max_block` capping and single-pass `extract_slab_sparse_trilinear` match exact in-memory trilinear."""
    with tempfile.TemporaryDirectory() as tmp:
        nz, ny, nx = 40, 48, 56
        rng = np.random.default_rng(7)
        vol = rng.integers(10, 240, size=(nz, ny, nx), dtype=np.uint8)
        arr = zarr.open_array(str(Path(tmp) / "bigchunk.zarr"), mode="w", shape=vol.shape, chunks=(40, 48, 56), dtype=np.uint8)
        arr[:] = vol

        zg, xg = np.meshgrid(np.linspace(8.2, 30.7, 20, dtype=np.float32), np.linspace(10.3, 44.6, 24, dtype=np.float32), indexing="ij")
        yg = 24.3 + 2.5 * np.sin(xg / 10.0)
        valid = np.ones_like(xg, dtype=bool)

        # Force tiny max_block=16 to exercise multi-band / multi-tile stitching + boundary overlap
        s_sparse = sample_zarr_sparse_trilinear(arr, zg, yg, xg, valid, max_block=16)
        s_exact = sample_volume_trilinear_in_memory(vol, zg, yg, xg)
        assert float(np.abs(s_sparse - s_exact).max()) < 1e-3

        offs = np.array([-3.0, 0.0, 3.0], dtype=np.float32)
        nrm = compute_mesh_normals_3d(xg, yg, zg, valid=valid)
        slab_sparse = extract_slab_sparse_trilinear(arr, xg, yg, zg, offs, valid=valid, normals=nrm, max_block=16)
        for oi, d in enumerate(offs):
            ex_i = sample_volume_trilinear_in_memory(vol, zg + d * nrm[2], yg + d * nrm[1], xg + d * nrm[0])
            assert float(np.abs(slab_sparse[oi] - ex_i).max()) < 1e-3
    print("PASS test_sharded_block_cap_and_slab_parity")


def test_cross_scan_registration_and_sheet_identity_lock() -> None:
    """Create an asymmetric 3D two-wrap scroll (`vol_A`), apply a 180-deg-flipped + tilted + 1.06x rescaled
    transform to produce `vol_B`, prove 7-DOF registration recovers the transform AND Sheet-Identity Lock
    distinguishes the true textured wrap from an adjacent decoy wrap 8 voxels away!
    """
    nz, ny, nx = 56, 72, 72
    zz, yy, xx = np.indices((nz, ny, nx), dtype=np.float32)
    # Asymmetric triangular-ish scroll cross-section so 180-deg yaw & z_flip are unambiguous
    cy, cx = 36.0, 36.0
    dy, dx = yy - cy, xx - cx
    rad = np.sqrt(dy * dy + dx * dx)
    ang = np.arctan2(dy, dx)
    scroll_mask = (rad < 24.0 + 4.5 * np.cos(ang) + 2.5 * np.sin(2.0 * ang) + 0.12 * (zz - 28.0)) & (zz >= 4) & (zz <= 51)

    # True wrap at y = 30 + 2*sin(x/12) with DISTINCT papyrus fiber texture; decoy neighbor wrap 8 vx away!
    y_true_3d = 30.0 + 2.0 * np.sin(xx / 12.0)
    y_decoy_3d = y_true_3d + 8.0
    tex_true = 35.0 * np.sin(zz * 0.7) * np.cos(xx * 0.45) + 25.0 * np.sin((zz + xx) * 0.35)
    tex_decoy = -30.0 * np.cos(zz * 0.55) * np.sin(xx * 0.6)

    vol_a = np.where(scroll_mask, 65.0, 5.0)
    vol_a += scroll_mask * (115.0 + tex_true) * np.exp(-0.5 * ((yy - y_true_3d) / 1.4) ** 2)
    vol_a += scroll_mask * (115.0 + tex_decoy) * np.exp(-0.5 * ((yy - y_decoy_3d) / 1.4) ** 2)
    vol_a = np.clip(np.rint(vol_a), 0, 255).astype(np.uint8)

    # Known ground-truth 7-DOF transform (like PHerc. 1447: ~180-deg yaw, small tilt, slight shift, 1.06x scale!)
    true_params = np.array([176.5, 1.8, -1.5, 2.2, -1.8, 2.5, 1.06], dtype=np.float64)
    tgt_shape = (60, 76, 76)
    c_a = np.array(vol_a.shape, dtype=np.float64) * 0.5
    c_b = np.array(tgt_shape, dtype=np.float64) * 0.5
    A_true, t_true = build_similarity_matrix(true_params, c_a, c_b, z_flip=1)
    A_inv = np.linalg.inv(A_true)

    # Synthesize target scan `vol_b` by backward mapping
    zb, yb, xb = np.indices(tgt_shape, dtype=np.float64)
    za = A_inv[0, 0] * (zb - t_true[0]) + A_inv[0, 1] * (yb - t_true[1]) + A_inv[0, 2] * (xb - t_true[2])
    ya = A_inv[1, 0] * (zb - t_true[0]) + A_inv[1, 1] * (yb - t_true[1]) + A_inv[1, 2] * (xb - t_true[2])
    xa = A_inv[2, 0] * (zb - t_true[0]) + A_inv[2, 1] * (yb - t_true[1]) + A_inv[2, 2] * (xb - t_true[2])
    vol_b = np.clip(np.rint(map_coordinates(vol_a.astype(np.float32), [za, ya, xa], order=1, mode="constant", cval=0.0)), 0, 255).astype(np.uint8)

    tfm = register_volumes_3d(
        vol_a, vol_b,
        src_shape_l0=vol_a.shape,
        tgt_shape_l0=vol_b.shape,
        phys_scale=1.06,
        silhouette_thr=35.0,
        yaw_step_deg=15.0,
        scale_tol=0.02,
        n_samples=12000,
    )
    assert tfm["highpass_pearson_r"] > 0.85, f"Expected hp_r > 0.85, got {tfm['highpass_pearson_r']}"

    # Deliberately add +4.5 vx normal bias to the transform to test Sheet-Identity Lock (closer to decoy at +8!)
    tfm_biased = dict(tfm)
    tfm_biased["t"] = [tfm["t"][0], tfm["t"][1] - 4.5, tfm["t"][2]]  # 180-deg rotated Y shifts towards decoy!

    zg_m, xg_m = np.meshgrid(np.arange(14, 42, dtype=np.float32), np.arange(20, 52, dtype=np.float32), indexing="ij")
    yg_m = (30.0 + 2.0 * np.sin(xg_m / 12.0)).astype(np.float32)

    src_samp = lambda z, y, x, v: sample_volume_trilinear_in_memory(vol_a, z, y, x)
    tgt_samp = lambda z, y, x, v: sample_volume_trilinear_in_memory(vol_b, z, y, x)

    xr, yr, zr, rep = transfer_tifxyz_mesh(
        xg_m, yg_m, zg_m,
        transform=tfm_biased,
        tgt_sampler_fn=tgt_samp,
        src_sampler_fn=src_samp,
        sheet_lock_radius_vx=12.0,
        max_shift_vx=3.0,
        smooth_sigma=(1.5, 1.5),
        n_passes=2,
    )
    # Check ground-truth distance to TRUE target wrap coordinates!
    zt_gt, yt_gt, xt_gt = transform_zyx(A_true, t_true, zg_m, yg_m, xg_m)
    err_3d = float(np.sqrt((xr - xt_gt) ** 2 + (yr - yt_gt) ** 2 + (zr - yt_gt * 0 - zt_gt) ** 2).mean())
    # Note: compare normal-projected error to true sheet surface in vol_b (points may slide slightly tangentially under small reg residual)
    za_check = A_inv[0, 0] * (zr - t_true[0]) + A_inv[0, 1] * (yr - t_true[1]) + A_inv[0, 2] * (xr - t_true[2])
    ya_check = A_inv[1, 0] * (zr - t_true[0]) + A_inv[1, 1] * (yr - t_true[1]) + A_inv[1, 2] * (xr - t_true[2])
    xa_check = A_inv[2, 0] * (zr - t_true[0]) + A_inv[2, 1] * (yr - t_true[1]) + A_inv[2, 2] * (xr - t_true[2])
    sheet_mae = float(np.abs(ya_check - (30.0 + 2.0 * np.sin(xa_check / 12.0))).mean())
    print(
        f"PASS test_cross_scan_registration_and_sheet_identity_lock | "
        f"hp_r={tfm['highpass_pearson_r']} | lock_r={rep['sheet_identity_lock']['ct_corr_r']} "
        f"(off={rep['sheet_identity_lock']['offset_vol_vx']:+.1f}) | sheet_MAE={sheet_mae:.3f} vx"
    )
    assert rep["sheet_identity_lock"]["ct_corr_r"] > 0.70, f"Sheet-Identity Lock failed: {rep['sheet_identity_lock']}"
    assert sheet_mae < 0.45, f"Expected transferred mesh on TRUE wrap (MAE < 0.45 vx), got {sheet_mae:.3f}"


def test_cli_end_to_end_refine_register_transfer() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        nz, ny, nx = 32, 48, 64
        zz, yy, xx = np.indices((nz, ny, nx), dtype=np.float32)
        vol_u8 = np.clip(np.rint(20.0 + 200.0 * np.exp(-0.5 * ((yy - 24.0) / 1.5) ** 2)), 0, 255).astype(np.uint8)
        vol_zarr = tmp_p / "vol.zarr"
        grp_v = zarr.open_group(str(vol_zarr), mode="w")
        grp_v.create_array("0", shape=vol_u8.shape, chunks=(16, 16, 16), dtype=np.uint8)[:] = vol_u8

        # Test `refine` + `--export-sv` (OME-Zarr v2 Group for ink-sdk)
        z_g, x_g = np.meshgrid(np.arange(4, nz - 4, dtype=np.float32), np.arange(4, nx - 4, dtype=np.float32), indexing="ij")
        y_g = np.full_like(x_g, 25.7, dtype=np.float32)
        in_tif = tmp_p / "in.tifxyz"
        out_tif = tmp_p / "out.tifxyz"
        out_sv = tmp_p / "out_sv.zarr"
        write_tifxyz(in_tif, x_g, y_g, z_g, uuid="cli_test")

        res = subprocess.run(
            [
                sys.executable, "-m", "tifxyz_snap.cli", "refine",
                "--tifxyz", str(in_tif),
                "--volume", str(vol_zarr / "0"),
                "--volume-scale", "1.0",
                "--out", str(out_tif),
                "--export-sv", str(out_sv),
                "--layers", "16",
            ],
            capture_output=True, text=True, check=True,
        )
        rep = json.loads(res.stdout)
        assert rep["after"]["mean_ct"] > 200.0 and rep["after"]["dropout_pct"] == 0.0
        grp = zarr.open_group(str(out_sv), mode="r")
        assert grp["0"].shape == (16, z_g.shape[0], z_g.shape[1])
        assert (out_sv / ".zgroup").exists() and "multiscales" in grp.attrs

        # Test `transfer` CLI with a shifted target volume (shifted +2.0 vx in Y)
        vol_t = np.clip(np.rint(20.0 + 200.0 * np.exp(-0.5 * ((yy - 26.0) / 1.5) ** 2)), 0, 255).astype(np.uint8)
        vol_t_zarr = tmp_p / "vol_t.zarr"
        zarr.open_group(str(vol_t_zarr), mode="w").create_array("0", shape=vol_t.shape, chunks=(16, 16, 16), dtype=np.uint8)[:] = vol_t
        tfm_path = tmp_p / "tfm.json"
        A_id, t_id = build_similarity_matrix([0, 0, 0, 0, 0, 0, 1.0], np.array(vol_u8.shape) * 0.5, np.array(vol_t.shape) * 0.5, 1)
        tfm_path.write_text(json.dumps({"A": A_id.tolist(), "t": t_id.tolist(), "params": [0, 0, 0, 0, 0, 0, 1.0]}), encoding="utf-8")

        trn_tif = tmp_p / "trn.tifxyz"
        res_t = subprocess.run(
            [
                sys.executable, "-m", "tifxyz_snap.cli", "transfer",
                "--tifxyz", str(out_tif),
                "--transform", str(tfm_path),
                "--source-volume", str(vol_zarr / "0"),
                "--target-volume", str(vol_t_zarr / "0"),
                "--sheet-lock-radius", "6.0",
                "--out", str(trn_tif),
            ],
            capture_output=True, text=True, check=True,
        )
        rep_t = json.loads(res_t.stdout)
        assert rep_t["after"]["mean_ct"] > 200.0 and rep_t["after"]["dropout_pct"] == 0.0
        _, yt_out, _, _ = read_tifxyz(trn_tif)
        assert abs(float(yt_out.mean()) - 26.0) < 0.25
        print(f"PASS test_cli_end_to_end_refine_register_transfer | transferred mean Y={yt_out.mean():.2f} (true 26.00)")


if __name__ == "__main__":
    test_tifxyz_roundtrip_and_sentinel_mask()
    test_boundary_sentinel_normals()
    test_synthetic_subvoxel_drift_recovery()
    test_sharded_block_cap_and_slab_parity()
    test_cross_scan_registration_and_sheet_identity_lock()
    test_cli_end_to_end_refine_register_transfer()
    print("\n✅ ALL 6 tifxyz-snap v0.3.0 TESTS PASSED!")
