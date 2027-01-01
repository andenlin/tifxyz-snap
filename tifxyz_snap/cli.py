"""Command-line interface for `tifxyz-snap` (VC3D `.tifxyz` sub-voxel refiner & cross-scan transfer)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import FsspecStore

from .io import read_tifxyz, write_tifxyz
from .refine import (
    compute_mesh_normals_3d,
    extract_slab_sparse_trilinear,
    refine_tifxyz_mesh,
    sample_volume_trilinear_in_memory,
    sample_zarr_sparse_trilinear,
)
from .transfer import (
    load_transform_json,
    register_volumes_3d,
    save_transform_json,
    transfer_tifxyz_mesh,
)


def _ensure_delta3d_codec(uri: str) -> None:
    if ".vcd3d.zarr" in uri:
        try:
            import vc_delta3d  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Opening `.vcd3d.zarr` volumes requires the optional `vc-delta3d` codec. "
                'Install it via: pip install "vc-delta3d[zarr]"'
            ) from exc


def _open_zarr(uri: str):
    _ensure_delta3d_codec(uri)
    if uri.startswith("s3://"):
        store = FsspecStore.from_url(uri, storage_options={"anon": True})
        return zarr.open(store=store, mode="r")
    return zarr.open(uri, mode="r")


def _make_samplers(
    uri: str,
    npz_key: str | None = None,
    origin_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0),
    signed_u8: bool = False,
    max_block: int = 128,
):
    """Return `(sampler_fn, slab_fn_or_None)` for `.npz`, local Zarr, or S3 OME-Zarr / `.vcd3d.zarr`."""
    if uri.endswith(".npz"):
        data = np.load(uri)
        vol = data[npz_key or "ct3"]
        if signed_u8:
            vol = (vol.astype(np.float32) - 127.5) / 127.5

        def _s(z, y, x, valid):
            return sample_volume_trilinear_in_memory(vol, z, y, x, origin_zyx=origin_zyx)

        return _s, None

    arr = _open_zarr(uri)

    def _sz(z, y, x, valid):
        out = sample_zarr_sparse_trilinear(arr, z, y, x, valid, max_block=max_block)
        return (out - 127.5) / 127.5 if signed_u8 else out

    def _slab(xv, yv, zv, offs, valid, normals):
        out = extract_slab_sparse_trilinear(arr, xv, yv, zv, offs, valid=valid, normals=normals, max_block=max_block)
        return (out - 127.5) / 127.5 if signed_u8 else out

    return _sz, _slab


def _export_ome_zarr_sv(
    out_sv: Path,
    xr: np.ndarray,
    yr: np.ndarray,
    zr: np.ndarray,
    volume_scale: float,
    sampler,
    slab_fn,
    n_layers: int,
    pixel_um: float,
) -> dict:
    valid = np.isfinite(xr) & (xr >= 0)
    xv, yv, zv = xr / volume_scale, yr / volume_scale, zr / volume_scale
    nx, ny, nz = compute_mesh_normals_3d(xv, yv, zv, valid=valid)
    half = n_layers // 2
    offs = np.arange(-half, -half + n_layers, dtype=np.float32)
    if slab_fn is not None:
        sv_f = slab_fn(xv, yv, zv, offs, valid, (nx, ny, nz))
        sv = np.clip(np.rint(sv_f), 0, 255).astype(np.uint8)
    else:
        sv = np.zeros((n_layers, *xr.shape), dtype=np.uint8)
        for li, d in enumerate(offs):
            sl = sampler(zv + d * nz, yv + d * ny, xv + d * nx, valid)
            sv[li] = np.clip(np.rint(sl), 0, 255).astype(np.uint8)

    if out_sv.exists():
        shutil.rmtree(out_sv)
    grp = zarr.open_group(str(out_sv), mode="w", zarr_format=2)
    z_arr = grp.create_array(
        "0",
        shape=sv.shape,
        chunks=(min(n_layers, 32), min(256, sv.shape[1]), min(256, sv.shape[2])),
        dtype=np.uint8,
    )
    z_arr[:] = sv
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
                        {"type": "scale", "scale": [float(pixel_um), float(pixel_um), float(pixel_um)]}
                    ],
                }
            ],
        }
    ]
    return {
        "exported_surface_volume": str(out_sv.resolve()),
        "surface_volume_format": "ome-zarr-v2",
        "surface_volume_shape": list(sv.shape),
    }


def cmd_refine(args: argparse.Namespace) -> None:
    t0 = time.time()
    x_l0, y_l0, z_l0, meta_in = read_tifxyz(args.tifxyz)
    origin = tuple(float(v) for v in args.origin_zyx.split(",")) if args.origin_zyx else (0.0, 0.0, 0.0)
    sampler, slab_fn = _make_samplers(args.volume, npz_key=args.npz_key, origin_zyx=origin, max_block=args.max_block)
    las_sampler = (
        _make_samplers(args.lasagna_cos, npz_key=args.lasagna_npz_key, origin_zyx=origin, signed_u8=True, max_block=args.max_block)[0]
        if args.lasagna_cos
        else None
    )

    xr, yr, zr, rep = refine_tifxyz_mesh(
        x_l0,
        y_l0,
        z_l0,
        sampler_fn=sampler,
        slab_fn=slab_fn,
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
        rep.update(_export_ome_zarr_sv(Path(args.export_sv), xr, yr, zr, args.volume_scale, sampler, slab_fn, args.layers, args.pixel_um))

    print(json.dumps(rep, indent=2))


def cmd_register(args: argparse.Namespace) -> None:
    t0 = time.time()
    src_root = args.source_volume.rstrip("/")
    tgt_root = args.target_volume.rstrip("/")

    src_l0 = _open_zarr(f"{src_root}/0")
    tgt_l0 = _open_zarr(f"{tgt_root}/0")
    src_c = np.asarray(_open_zarr(f"{src_root}/{args.coarse_level}")[:], dtype=np.float32)
    tgt_c = np.asarray(_open_zarr(f"{tgt_root}/{args.coarse_level}")[:], dtype=np.float32)

    src_f = np.asarray(_open_zarr(f"{src_root}/{args.fine_level}")[:], dtype=np.float32) if args.fine_level is not None else None
    tgt_f = np.asarray(_open_zarr(f"{tgt_root}/{args.fine_level}")[:], dtype=np.float32) if args.fine_level is not None else None

    phys_scale = float(args.source_um) / float(args.target_um)
    tfm = register_volumes_3d(
        src_c,
        tgt_c,
        src_shape_l0=tuple(int(v) for v in src_l0.shape[:3]),
        tgt_shape_l0=tuple(int(v) for v in tgt_l0.shape[:3]),
        phys_scale=phys_scale,
        vol_src_fine=src_f,
        vol_tgt_fine=tgt_f,
        silhouette_thr=args.silhouette_thr,
        yaw_step_deg=args.yaw_step,
        scale_tol=args.scale_tol,
    )
    tfm["runtime_sec"] = round(time.time() - t0, 2)
    tfm["source_volume"] = args.source_volume
    tfm["target_volume"] = args.target_volume
    save_transform_json(tfm, args.out)
    print(json.dumps(tfm, indent=2))


def cmd_transfer(args: argparse.Namespace) -> None:
    t0 = time.time()
    x_l0, y_l0, z_l0, meta_in = read_tifxyz(args.tifxyz)
    tfm = load_transform_json(args.transform)
    tgt_sampler, tgt_slab = _make_samplers(args.target_volume, max_block=args.max_block)
    src_sampler = _make_samplers(args.source_volume, max_block=args.max_block)[0] if args.source_volume else None

    xr, yr, zr, rep = transfer_tifxyz_mesh(
        x_l0,
        y_l0,
        z_l0,
        transform=tfm,
        tgt_sampler_fn=tgt_sampler,
        tgt_slab_fn=tgt_slab,
        src_sampler_fn=src_sampler,
        tgt_volume_scale=args.target_scale,
        src_volume_scale=args.source_scale,
        sheet_lock_radius_vx=args.sheet_lock_radius,
        max_shift_vx=args.max_shift,
        smooth_sigma=(args.sigma_v, args.sigma_u),
        n_passes=args.passes,
    )
    old_sc = meta_in.get("scale")
    scale_factor = float(rep["scale_factor"])
    new_sc = [round(old_sc[0] / scale_factor, 6), round(old_sc[1] / scale_factor, 6)] if old_sc else None
    uuid = args.uuid or f"{meta_in.get('uuid', 'mesh')}_transferred_snapped"
    meta_out = write_tifxyz(args.out, xr, yr, zr, uuid=uuid, scale=new_sc)
    rep["runtime_sec"] = round(time.time() - t0, 2)
    rep["output_tifxyz"] = str(Path(args.out).resolve())
    rep["area_vx2"] = meta_out["area_vx2"]

    if args.export_sv:
        rep.update(_export_ome_zarr_sv(Path(args.export_sv), xr, yr, zr, args.target_scale, tgt_sampler, tgt_slab, args.layers, args.pixel_um))

    print(json.dumps(rep, indent=2))


def cmd_audit(args: argparse.Namespace) -> None:
    x_l0, y_l0, z_l0, meta = read_tifxyz(args.tifxyz)
    valid = np.isfinite(x_l0) & (x_l0 >= 0)
    origin = tuple(float(v) for v in args.origin_zyx.split(",")) if args.origin_zyx else (0.0, 0.0, 0.0)
    sampler, _ = _make_samplers(args.volume, npz_key=args.npz_key, origin_zyx=origin, max_block=args.max_block)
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
    parser = argparse.ArgumentParser(
        prog="tifxyz-snap",
        description="Pure-CPU sub-voxel surface refiner & cross-scan transfer CLI for VC3D .tifxyz meshes (Zarr v2/v3 + vc-delta3d).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("refine", help="Snap a VC3D .tifxyz mesh onto the true CT/Lasagna papyrus core")
    p_ref.add_argument("--tifxyz", required=True, help="Input .tifxyz directory")
    p_ref.add_argument("--volume", required=True, help="CT volume path (local .zarr, s3://...zarr/lvl, .vcd3d.zarr/lvl, or .npz)")
    p_ref.add_argument("--volume-scale", type=float, default=1.0, help="Downsample factor of volume vs Level-0 (e.g. 1, 2, 8)")
    p_ref.add_argument("--max-block", type=int, default=128, help="Max sparse read block size (caps 1024^3 vcd3d shards)")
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

    p_reg = sub.add_parser("register", help="Compute 7-DOF 3D rigid/similarity transform between two scans of the same scroll")
    p_reg.add_argument("--source-volume", required=True, help="Root Zarr URI/path of source scan (containing /0, /4, /5...)")
    p_reg.add_argument("--target-volume", required=True, help="Root Zarr URI/path of target scan (supports .vcd3d.zarr)")
    p_reg.add_argument("--source-um", type=float, required=True, help="Source scan voxel size in um (e.g. 8.640)")
    p_reg.add_argument("--target-um", type=float, required=True, help="Target scan voxel size in um (e.g. 8.139)")
    p_reg.add_argument("--coarse-level", type=int, default=5, help="Pyramid level for 3D silhouette FFT global search")
    p_reg.add_argument("--fine-level", type=int, default=4, help="Optional finer pyramid level for high-pass wrap refinement")
    p_reg.add_argument("--silhouette-thr", type=float, default=35.0, help="CT threshold for binary scroll silhouette")
    p_reg.add_argument("--yaw-step", type=float, default=10.0, help="Yaw search step in degrees for 360-deg FFT")
    p_reg.add_argument("--scale-tol", type=float, default=0.015, help="Allowed fractional scale tolerance around source_um/target_um")
    p_reg.add_argument("--out", required=True, help="Output JSON transform file")
    p_reg.set_defaults(func=cmd_register)

    p_trn = sub.add_parser("transfer", help="Transfer & snap a .tifxyz mesh onto a different scan with Sheet-Identity Lock")
    p_trn.add_argument("--tifxyz", required=True, help="Input .tifxyz directory in source scan coordinates")
    p_trn.add_argument("--transform", required=True, help="Transform JSON produced by `tifxyz-snap register`")
    p_trn.add_argument("--target-volume", required=True, help="Target scan Zarr array URI/path (e.g. s3://...vcd3d.zarr/0)")
    p_trn.add_argument("--target-scale", type=float, default=1.0, help="Downsample factor of --target-volume vs target Level-0")
    p_trn.add_argument("--source-volume", default=None, help="Optional source scan Zarr array for Sheet-Identity Lock (prevents wrap jumps!)")
    p_trn.add_argument("--source-scale", type=float, default=1.0, help="Downsample factor of --source-volume vs source Level-0")
    p_trn.add_argument("--sheet-lock-radius", type=float, default=16.0, help="Normal search radius (in target-volume voxels) for Sheet-Identity Lock")
    p_trn.add_argument("--max-shift", type=float, default=4.0, help="Elastic snap radius after Sheet-Identity Lock")
    p_trn.add_argument("--sigma-v", type=float, default=2.5)
    p_trn.add_argument("--sigma-u", type=float, default=4.0)
    p_trn.add_argument("--passes", type=int, default=2)
    p_trn.add_argument("--max-block", type=int, default=128)
    p_trn.add_argument("--uuid", default=None)
    p_trn.add_argument("--out", required=True, help="Output transferred & snapped .tifxyz directory")
    p_trn.add_argument("--export-sv", default=None, help="Optional output OME-Zarr v2 surface-volume (.zarr) on target scan")
    p_trn.add_argument("--pixel-um", type=float, default=8.139)
    p_trn.add_argument("--layers", type=int, default=24)
    p_trn.set_defaults(func=cmd_transfer)

    p_aud = sub.add_parser("audit", help="Audit a VC3D .tifxyz mesh against a CT volume")
    p_aud.add_argument("--tifxyz", required=True)
    p_aud.add_argument("--volume", required=True)
    p_aud.add_argument("--volume-scale", type=float, default=1.0)
    p_aud.add_argument("--max-block", type=int, default=128)
    p_aud.add_argument("--npz-key", default="ct3")
    p_aud.add_argument("--origin-zyx", default=None)
    p_aud.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
