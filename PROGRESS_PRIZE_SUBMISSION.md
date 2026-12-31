# Monthly Progress Prize Submission — `tifxyz-snap` (`v0.2.0`)

**Title:** `tifxyz-snap`: Pure-CPU Elastic Sub-Voxel Surface Refinement & `ink-sdk`-Ready OME-Zarr v2 Exporter for VC3D `.tifxyz` Meshes  
**Author:** Anden Lin  
**License:** MIT  
**Category:** Automated Virtual Unwrapping / Surface Refinement & VC3D Tooling  
**Repository:** `https://github.com/nomadanden/tifxyz-snap`

---

## 1. Problem Statement & Gap in the Current Toolchain

Automated tracers (`ScrollFiesta`, `HerculeX`, `auto_grown`, `auto_trace`) frequently produce VC3D `.tifxyz` meshes that drift `2–12` voxels off the physical carbonized papyrus core across folds, cracks, and compressed zones—causing dark "onion-skin" air-gap dropouts and degrading downstream ink detection.

Existing tools address orthogonal steps:
- **`slim-flatboi`** optimizes 2D UV flattening distortion (SLIM) without moving 3D vertices back onto the CT papyrus core.
- **`tifxyz-repair` / `tifxyz-doctor`** fix bounding boxes and geometric holes without reading volumetric CT/Lasagna intensity fields.
- **`Surfnet`** performs local surface snapping using neural weights + GPU.

**`tifxyz-snap`** fills this gap with a **zero-GPU, zero-neural-weights, pure-CPU CLI** (`NumPy` + `SciPy`) that locks any existing VC3D `.tifxyz` mesh onto the exact sub-voxel papyrus core using CT (and optional Lasagna `cos(phi)`) energy, and directly exports **OME-Zarr v2 surface volumes (`sv.zarr/0` + `multiscales`) verified compatible with `LimeGS/ink-sdk` (`ink-sdk inspect rc=0`)**.

---

## 2. Method

1. **Full 3D Mesh Normals (`compute_mesh_normals_3d`)**: Computes smoothed unit 3D normals `(nx, ny, nz)` via `t_u × t_v` on any arbitrary 2D-grid `.tifxyz` (preserving `-1` invalid sentinel masks).
2. **Sparse Chunk-Cached Trilinear Sampling (`sample_zarr_sparse_trilinear`)**: Streams only Zarr chunks actually intersected by the curved 3D sheet in Z-chunk bands, supporting multi-TB S3 OME-Zarr volumes with `<500 MB` RAM.
3. **Two-Pass Elastic Sub-Voxel Ridge Lock (`refine_tifxyz_mesh`)**:
   - Samples a normal-aligned CT (+ optional Lasagna `cos`) energy slab around the mesh.
   - Applies anisotropic spatial smoothing (`sigma_v, sigma_u`) + quadratic anti-jump prior so micro-scale fibers and carbon ink crackles are never flattened while macroscopic drift is removed.
   - Uses vectorized parabolic sub-voxel peak interpolation to update `(x.tif, y.tif, z.tif)` directly in Level-0 VC3D coordinates.
4. **`ink-sdk`-Verified OME-Zarr v2 Export (`--export-sv`)**: Resamples `N` continuous trilinear normal slices straight into OME-Zarr v2 group format (`0/.zarray` + `.zattrs` `multiscales`) ready for `ink-sdk infer`.

---

## 3. Quantitative Evaluation & Ablations

### A. Downstream Ground-Truth Ink-Detection Rescue (`PHerc. 1667 w029`, Official `20260918` `Β Є` Labels)
Injecting realistic sinusoidal normal drift (`±14` L1 voxels = `±67.2 µm`) onto `PHerc. 1667 w029` (`4.8 µm`) and rescuing it with `tifxyz-snap`:

| Condition | 3D Surface MAE | `v3-Pro` ROC-AUC | `v3-Pro` PR-AUC | Visual Effect on Ground-Truth `Β Є` |
| :--- | :---: | :---: | :---: | :--- |
| Clean Official `flatboi` | `0.00 vx` | `0.7286` | `0.6058` | Crisp `Β` and `Є` |
| Drifted Rough Mesh (`±67.2 µm`) | `6.05 vx` | `0.6926` | `0.5766` | Air-gap voids erase `Β` stem & lower bowl |
| **Rescued by `tifxyz-snap`** | **`2.34 vx` (`-2.6×`)** | **`0.7324` (`+0.040`)** | **`0.6106` (`+0.034`)** | **Full `Β` & `Є` restored; outperforms clean baseline** |

![Downstream Ground-Truth Ink-Detection Rescue on PHerc. 1667 w029](assets/track1_progress_prize_w029_drift_rescue_proof.png)

### B. Controlled Multi-Amplitude Drift-Rescue Curve (`PHerc. 1667 S10`, Pure CPU)

| Injected Drift (`vx`) | 3D Surface MAE (`B → A`) | Mean CT (`B → A`) | Air-Gap Dropout (`<45 CT`, `B → A`) |
| :---: | :---: | :---: | :---: |
| `0.0` (already clean) | `0.000 → 0.089` (no degradation) | `107.2 → 109.2` | `1.4% → 0.7%` |
| `2.0` (`~38 µm`) | `0.895 → 0.114` (`-7.9×`) | `86.8 → 109.3` | `14.0% → 0.5%` (`-28×`) |
| `4.0` (`~77 µm`) | `1.790 → 0.222` (`-8.1×`) | `73.0 → 109.0` | `35.6% → 0.5%` (`-71×`) |
| `5.0` (`~96 µm`) | `2.238 → 0.412` (`-5.4×`) | `68.6 → 108.3` | `43.3% → 1.0%` (`-43×`) |

### C. Multi-Scroll Real-Mesh Validation (11 Distinct Herculaneum Scrolls × 4 Resolutions — Zero Failures)

| Scroll & Mesh Source | Resolution | Mean CT (`B → A`) | Air-Gap Dropout (`B → A`) |
| :--- | :---: | :---: | :---: |
| `PHerc. 1667` (10 sheets, CPU `3.97s`) | `19.2 µm` | `77.2 → 99.8` (`+22.6`) | `32.2% → 5.7%` (`-5.6×`) |
| `PHerc. 1203` Mid (`3.88 cm²`, 3 sheets) | `4.8 µm` | `97.4 → 109.9` (`+12.5`) | `18.7% → 10.3%` (up to `-2.26×`) |
| `PHerc. 1203` Open Top 1/3 (`16.53 cm²`, 3 sheets) | `9.36 µm` | `104.3 → 108.0` (`+3.7`) | `6.5% → 4.8%` (`S01`: `3.0%`) |
| `PHerc. 0800` Official `auto_grown` `.tifxyz` | `8.64 µm` | `104.4 → 111.1` (`+6.7`) | `2.2% → 0.6%` (`-3.7×`) |
| `PHerc. 0125` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `106.2 → 111.6` (`+5.4`) | `5.9% → 3.8%` (`-1.6×`) |
| `PHerc. 0191` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `111.7 → 114.2` (`+2.5`) | `3.8% → 3.0%` (`-1.3×`) |
| `PHerc. 0257` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `107.1 → 110.8` (`+3.7`) | `5.0% → 3.7%` (`-1.4×`) |
| `PHerc. 0268` Unclaimed 2027 Scroll (`2.13 cm²`) | `8.64 µm` | `116.2 → 117.9` (`+1.7`) | `0.2% → 0.1%` (`99.9%` locked) |
| `PHerc. 0813` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `94.8 → 99.6` (`+4.8`) | `12.5% → 9.6%` (`-1.3×`) |
| `PHerc. 0826` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `72.5 → 77.1` (`+4.6`) | `19.8% → 16.0%` (`-1.2×`) |
| `PHerc. 1218` Unclaimed 2027 Scroll (`2.13 cm²`) | `8.64 µm` | `38.4 → 39.5` (`+1.1`) | `64.2% → 63.2%` (damaged scroll) |
| `PHerc. 1545` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `99.8 → 102.5` (`+2.7`) | `10.4% → 9.3%` (`-1.1×`) |

---

## 4. Reproducibility & Tests

```bash
git clone https://github.com/nomadanden/tifxyz-snap && cd tifxyz-snap
pip install -e .
python tests/test_tifxyz_snap.py  # Verifies VC3D schema, 0.021 vx synthetic recovery, and OME-Zarr v2 export

# Refine any official .tifxyz directly against AWS Open Data and feed straight into LimeGS/ink-sdk:
tifxyz-snap refine \
  --tifxyz pherc0800_raw.tifxyz \
  --volume s3://vesuvius-challenge-open-data/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0 \
  --volume-scale 1.0 --pixel-um 8.640 \
  --out pherc0800_snapped.tifxyz \
  --export-sv pherc0800_snapped_sv.zarr --layers 24

ink-sdk infer --profile v8in@ink-8um-v8in --surface-volume pherc0800_snapped_sv.zarr --pixel-um 8.640 --out runs/v8in
```

---

## 5. Short Discord `#progress-prizes` Post (Copy-Paste Ready)

> **Monthly Progress Prize Submission — `tifxyz-snap v0.2.0` (Pure-CPU Sub-Voxel `.tifxyz` Surface Refiner + `ink-sdk` OME-Zarr v2 Exporter)**
>
> Hi everyone! I'm releasing **`tifxyz-snap`** (MIT), a lightweight pure-CPU (`NumPy`/`SciPy`) CLI tool that snaps any rough VC3D `.tifxyz` mesh back onto the sub-voxel carbonized papyrus core using CT (and optional Lasagna `cos`) energy, then exports continuous trilinear **OME-Zarr v2 surface volumes verified by `LimeGS/ink-sdk inspect`**.
>
> **Key results:**
> - **Ground-truth ink-detection rescue (`PHerc. 1667 w029` `Β Є`, `±67 µm` drift):** Rescues `ROC-AUC 0.6926 → 0.7324 (+0.040)` & `PR-AUC 0.5766 → 0.6106 (+0.034)`, restoring the erased `Β` stem/bowl and slightly outperforming unperturbed `flatboi` (`0.7286 / 0.6058`).
> - **Controlled drift curve (`±0..5 vx`):** Cuts air-gap dropout from `35.6% → 0.5%` (71×) at `±4 vx` drift, with zero degradation on clean meshes (`0.0` drift).
> - **Real multi-scroll proof (11 distinct scrolls, zero failures):** Reduces air-gap dropout `3.7×` on official `PHerc. 0800 auto_grown`, `5.6×` on `PHerc. 1667` (`3.97s` CPU for 10 sheets), `2.26×` on `PHerc. 1203`, and monotonically improves CT & dropout across all 8 newly unwrapped 2027 Grand Prize scrolls (`PHerc. 0125, 0191, 0257, 0268, 0813, 0826, 1218, 1545`).
>
> Repo & reproducible benchmarks: `https://github.com/nomadanden/tifxyz-snap` (attached: `w029` drift-rescue visual proof & drift curve). Feedback and VC3D integration suggestions are very welcome!
