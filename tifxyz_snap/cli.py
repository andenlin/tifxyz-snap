"""Command-line interface for `tifxyz-snap` (VC3D `.tifxyz` sub-voxel surface refiner)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import FsspecStore

from .io import read_tifxyz, write_tifxyz
from .refine import (
    compute_mesh_normals_3d,
    refine_tifxyz_mesh,
    sample_volume_trilinear_in_memory,
    sample_zarr_sparse_trilinear,
)


def _open_zarr(uri: str):
    if uri.startswith("s3://"):
        store = FsspecStore.from_url(uri, storage_options={"anon": True})
        return zarr.open_array(store=store, mode="r")
    return zarr.open_array(uri, mode="r")


def _make_sampler(uri: str, npz_key: str | None = None, origin_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0), signed_u8: bool = False):
    if uri.endswith(".npz"):
        data = np.load(uri)
        vol = data[npz_key or "ct3"]
        if signed_u8:
            vol = (vol.astype(np.float32) - 127.5) / 127.5

        def _s(z, y, x, valid):
            return sample_volume_trilinear_in_memory(vol, z, y, x, origin_zyx=origin_zyx)

        return _s

    arr = _open_zarr(uri)

    def _sz(z, y, x, valid):
        out = sample_zarr_sparse_trilinear(arr, z, y, x, valid)
        return (out - 127.5) / 127.5 if signed_u8 else out

    return _sz


def cmd_refine(args: argparse.Namespace) -> None:
    t0 = time.time()
    x_l0, y_l0, z_l0, meta_in = read_tifxyz(args.tifxyz)
    origin = tuple(float(v) for v in args.origin_zyx.split(",")) if args.origin_zyx else (0.0, 0.0, 0.0)
    sampler = _make_sampler(args.volume, npz_key=args.npz_key, origin_zyx=origin)
    las_sampler = (
        _make_sampler(args.lasagna_cos, npz_key=args.lasagna_npz_key, origin_zyx=origin, signed_u8=True)
        if args.lasagna_cos
        else None
    )

    xr, yr, zr, rep = refine_tifxyz_mesh(
        x_l0,
        y_l0,
        z_l0,
        sampler_fn=sampler,
        volume_scale=args.volume_scale,
        lasagna_sampler_fn=las_sampler,
        max_shift_vx=args.max_shift,
        smooth_sigma=(args.sigma_v, args.sigma_u),
        n_passes=args.passes,
    )
    uuid = args.uuid or f"{meta_in.get('uuid', 'mesh')}_snapped"
    meta_out = write_tifxyz(args.out, xr, yr, zr, uuid=uuid, scale=meta_in.get("scale"))
    rep["runtime_sec"] = round(time.time() - t0, 2)
    rep["output_tifxyz"] = str(Path(args.out).resolve())
    rep["area_vx2"] = meta_out["area_vx2"]

    if args.export_sv:
        # Export OME-Zarr v2 GROUP (`out_sv/0` + `.zattrs` multiscales) verified with `LimeGS/ink-sdk inspect`!
        valid = np.isfinite(xr) & (xr >= 0)
        xv, yv, zv = xr / args.volume_scale, yr / args.volume_scale, zr / args.volume_scale
        nx, ny, nz = compute_mesh_normals_3d(xv, yv, zv, valid=valid)
        n_layers = args.layers
        half = n_layers // 2
        offs = np.arange(-half, -half + n_layers, dtype=np.float32)
        sv = np.zeros((n_layers, *xr.shape), dtype=np.uint8)
        for li, d in enumerate(offs):
            sl = sampler(zv + d * nz, yv + d * ny, xv + d * nx, valid)
            sv[li] = np.clip(np.rint(sl), 0, 255).astype(np.uint8)
        out_sv = Path(args.export_sv)
        if out_sv.exists():
            import shutil
            shutil.rmtree(out_sv)
        grp = zarr.open_group(str(out_sv), mode="w", zarr_format=2)
        z_arr = grp.create_array(
            "0",
            shape=sv.shape,
            chunks=(min(n_layers, 32), min(256, sv.shape[1]), min(256, sv.shape[2])),
            dtype=np.uint8,
        )
        z_arr[:] = sv
        px_um = float(args.pixel_um)
        grp.attrs["multiscales"] = [
            {
                "version": "0.4",
                "name": out_sv.stem,
                "axes": [
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [px_um, px_um, px_um]}
                        ],
                    }
                ],
            }
        ]
        rep["exported_surface_volume"] = str(out_sv.resolve())
        rep["surface_volume_format"] = "ome-zarr-v2"
        rep["surface_volume_shape"] = list(sv.shape)

    print(json.dumps(rep, indent=2))


def cmd_audit(args: argparse.Namespace) -> None:
    x_l0, y_l0, z_l0, meta = read_tifxyz(args.tifxyz)
    valid = np.isfinite(x_l0) & (x_l0 >= 0)
    origin = tuple(float(v) for v in args.origin_zyx.split(",")) if args.origin_zyx else (0.0, 0.0, 0.0)
    sampler = _make_sampler(args.volume, npz_key=args.npz_key, origin_zyx=origin)
    ct = sampler(z_l0 / args.volume_scale, y_l0 / args.volume_scale, x_l0 / args.volume_scale, valid)
    vals = ct[valid]
    out = {
        "tifxyz": str(Path(args.tifxyz).resolve()),
        "grid_shape": list(x_l0.shape),
        "valid_pixels": int(valid.sum()),
        "schema_ok": {"bbox", "format", "scale", "type", "uuid"}.issubset(set(meta.keys())),
        "mean_ct": round(float(vals.mean()), 2) if vals.size else 0.0,
        "dropout_pct_lt45": round(float((vals < 45.0).mean() * 100.0), 2) if vals.size else 0.0,
    }
    print(json.dumps(out, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tifxyz-snap", description="Pure-CPU sub-voxel surface refiner for VC3D .tifxyz meshes.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("refine", help="Snap a VC3D .tifxyz mesh onto the true CT/Lasagna papyrus core")
    p_ref.add_argument("--tifxyz", required=True, help="Input .tifxyz directory")
    p_ref.add_argument("--volume", required=True, help="CT volume path (local .zarr, s3://...zarr/lvl, or local .npz)")
    p_ref.add_argument("--volume-scale", type=float, default=1.0, help="Downsample factor of volume vs Level-0 (e.g. 1, 2, 8)")
    p_ref.add_argument("--npz-key", default="ct3", help="Array key when --volume is a local .npz")
    p_ref.add_argument("--origin-zyx", default=None, help="Optional z,y,x offset of cropped local volume")
    p_ref.add_argument("--lasagna-cos", default=None, help="Optional Lasagna cos(phi) volume (.zarr or .npz)")
    p_ref.add_argument("--lasagna-npz-key", default="cos3", help="Array key when --lasagna-cos is a local .npz")
    p_ref.add_argument("--max-shift", type=float, default=3.0, help="Max normal shift radius in volume voxels")
    p_ref.add_argument("--sigma-v", type=float, default=3.0, help="Elastic smoothing sigma along V (rows)")
    p_ref.add_argument("--sigma-u", type=float, default=5.0, help="Elastic smoothing sigma along U (cols)")
    p_ref.add_argument("--passes", type=int, default=2, help="Number of elastic locking passes")
    p_ref.add_argument("--uuid", default=None, help="Output UUID in meta.json")
    p_ref.add_argument("--out", required=True, help="Output refined .tifxyz directory")
    p_ref.add_argument("--export-sv", default=None, help="Optional output OME-Zarr v2 surface-volume (.zarr) for `ink-sdk infer`")
    p_ref.add_argument("--pixel-um", type=float, default=9.362, help="Physical voxel size in micrometers written to OME-Zarr multiscales")
    p_ref.add_argument("--layers", type=int, default=16, help="Number of normal layers when --export-sv is set")
    p_ref.set_defaults(func=cmd_refine)

    p_aud = sub.add_parser("audit", help="Audit a VC3D .tifxyz mesh against a CT volume")
    p_aud.add_argument("--tifxyz", required=True)
    p_aud.add_argument("--volume", required=True)
    p_aud.add_argument("--volume-scale", type=float, default=1.0)
    p_aud.add_argument("--npz-key", default="ct3")
    p_aud.add_argument("--origin-zyx", default=None)
    p_aud.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
