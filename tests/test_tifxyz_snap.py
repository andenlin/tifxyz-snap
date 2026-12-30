#!/usr/bin/env python3
"""Unit & accuracy tests for `tifxyz-snap` (VC3D `.tifxyz` I/O, 3D normals, sub-voxel drift recovery)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import zarr

from tifxyz_snap import compute_mesh_normals_3d, read_tifxyz, refine_tifxyz_mesh, write_tifxyz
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


def test_synthetic_subvoxel_drift_recovery() -> None:
    """Create a synthetic 3D curved papyrus sheet with known +1.85 vx sinusoidal drift and prove sub-voxel recovery!"""
    nz, ny, nx = 48, 64, 96
    # True sheet surface at y_true(z, x) = 32 + 4*sin(x/15) + 0.1*(z - 24)
    zz, yy, xx = np.indices((nz, ny, nx), dtype=np.float32)
    y_true_3d = 32.0 + 4.0 * np.sin(xx / 15.0) + 0.1 * (zz - 24.0)
    # Papyrus sheet intensity Gaussian centered at y_true (sigma = 1.6 voxels) + subtle air gaps on both sides
    vol = 20.0 + 210.0 * np.exp(-0.5 * ((yy - y_true_3d) / 1.6) ** 2)
    vol_u8 = np.clip(np.rint(vol), 0, 255).astype(np.uint8)

    # Build a drifted initial `.tifxyz` mesh with +1.85 vx normal drift!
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
    # Check residual error vs true sheet surface along Y!
    err_before = float(np.abs(y_drifted - y_true).mean())
    err_after = float(np.abs(yr - (32.0 + 4.0 * np.sin(xr / 15.0) + 0.1 * (zr - 24.0))).mean())
    print(
        f"PASS test_synthetic_subvoxel_drift_recovery | "
        f"MAE {err_before:.3f} -> {err_after:.3f} vx | "
        f"CT {rep['before']['mean_ct']} -> {rep['after']['mean_ct']}"
    )
    assert err_after < 0.25, f"Expected sub-voxel residual MAE < 0.25 vx, got {err_after:.3f}"
    assert rep["after"]["mean_ct"] > rep["before"]["mean_ct"] + 30.0


def test_cli_end_to_end_zarr_export() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        nz, ny, nx = 32, 48, 64
        zz, yy, xx = np.indices((nz, ny, nx), dtype=np.float32)
        vol_u8 = np.clip(np.rint(20.0 + 200.0 * np.exp(-0.5 * ((yy - 24.0) / 1.5) ** 2)), 0, 255).astype(np.uint8)
        vol_zarr = tmp_p / "vol.zarr"
        zarr.open_array(str(vol_zarr), mode="w", shape=vol_u8.shape, chunks=(16, 16, 16), dtype=np.uint8)[:] = vol_u8

        z_g, x_g = np.meshgrid(np.arange(4, nz - 4, dtype=np.float32), np.arange(4, nx - 4, dtype=np.float32), indexing="ij")
        y_g = np.full_like(x_g, 25.7, dtype=np.float32)  # 1.7 vx off-center!
        in_tif = tmp_p / "in.tifxyz"
        out_tif = tmp_p / "out.tifxyz"
        out_sv = tmp_p / "out_sv.zarr"
        write_tifxyz(in_tif, x_g, y_g, z_g, uuid="cli_test")

        cmd = [
            sys.executable, "-m", "tifxyz_snap.cli", "refine",
            "--tifxyz", str(in_tif),
            "--volume", str(vol_zarr),
            "--volume-scale", "1.0",
            "--out", str(out_tif),
            "--export-sv", str(out_sv),
            "--layers", "16",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rep = json.loads(res.stdout)
        assert rep["after"]["mean_ct"] > 200.0 and rep["after"]["dropout_pct"] == 0.0
        grp = zarr.open_group(str(out_sv), mode="r")
        sv = grp["0"]
        assert sv.shape == (16, z_g.shape[0], z_g.shape[1])
        assert (out_sv / ".zgroup").exists() and (out_sv / "0" / ".zarray").exists()
        assert "multiscales" in grp.attrs
        print(f"PASS test_cli_end_to_end_zarr_export (OME-Zarr v2 ink-sdk ready!) | CT {rep['before']['mean_ct']} -> {rep['after']['mean_ct']} | sv={sv.shape}")


if __name__ == "__main__":
    test_tifxyz_roundtrip_and_sentinel_mask()
    test_synthetic_subvoxel_drift_recovery()
    test_cli_end_to_end_zarr_export()
    print("\n✅ ALL tifxyz-snap TESTS PASSED!")
