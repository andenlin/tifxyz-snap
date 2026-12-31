# tifxyz-snap (`v0.2.0`)

**Pure-CPU elastic sub-voxel surface refinement and `LimeGS/ink-sdk`-ready OME-Zarr v2 surface-volume extraction for Vesuvius Challenge VC3D `.tifxyz` meshes.**

## Where `tifxyz-snap` Fits in the 2026 Vesuvius Toolchain

| Tool | Primary Role | How `tifxyz-snap` Complements It |
| :--- | :--- | :--- |
| `ScrollFiesta` / `HerculeX` | Initial 3D surface tracing from CT | `tifxyz-snap` refines their output `.tifxyz` onto the exact sub-voxel papyrus core |
| `slim-flatboi` | 2D isometric flattening (SLIM) | `flatboi` minimizes 2D UV stretch; `tifxyz-snap` fixes 3D normal drift against raw CT/Lasagna |
| `tifxyz-repair` / `tifxyz-doctor` | Geometric bbox & hole repair | Pure geometry repair; `tifxyz-snap` uses volumetric CT + Lasagna phase energy |
| `Surfnet` | Neural local surface snapping | `tifxyz-snap` requires **zero GPU and zero neural weights** (pure NumPy/SciPy CPU) |
| `LimeGS/ink-sdk` | Official 2026 multi-model ink inference | `--export-sv` writes **OME-Zarr v2 Groups (`sv.zarr/0` + `multiscales`) verified by `ink-sdk inspect` (`rc=0`)** |

---

## Verified Quantitative Benchmarks

### 1. Downstream Ground-Truth Ink-Detection Rescue (`PHerc. 1667 w029`, Official `20260918` `Β Є` Labels)
Injecting realistic rough-mesh sinusoidal drift (`±14` L1 voxels = `±67.2 µm`) onto `PHerc. 1667 w029` (`4.8 µm`) and rescuing it with `tifxyz-snap`:

| Condition | 3D Surface MAE | `v3-Pro` ROC-AUC | `v3-Pro` PR-AUC | Visual Result |
| :--- | :---: | :---: | :---: | :--- |
| Clean Official `flatboi` | `0.00 vx` | `0.7286` | `0.6058` | Crisp `Β` and `Є` |
| Drifted Rough Mesh (`±67.2 µm`) | `6.05 vx` | `0.6926` (`-0.036`) | `0.5766` (`-0.029`) | Air-gap voids erase `Β` stem & lower bowl |
| **Rescued by `tifxyz-snap`** | **`2.34 vx` (`-2.6×`)** | **`0.7324` (`+0.040`)** | **`0.6106` (`+0.034`)** | **Full `Β` & `Є` restored; beats clean baseline!** |

![Downstream Ground-Truth Ink-Detection Rescue on PHerc. 1667 w029](assets/track1_progress_prize_w029_drift_rescue_proof.png)

![Controlled Drift-Rescue Curve](assets/04_tifxyz_snap_drift_rescue_curve.png)

![Before vs After Sub-Voxel Refinement on PHerc. 1667 S05](assets/03_subvoxel_refinement_ablation.png)

### 2. Controlled Multi-Amplitude 3D Drift-Rescue Curve (`PHerc. 1667 S10`, Pure CPU)

| Injected Drift (`vx`) | 3D Surface MAE (`B → A`) | Mean CT (`B → A`) | Air-Gap Dropout (`<45 CT`, `B → A`) |
| :---: | :---: | :---: | :---: |
| `0.0` (already clean) | `0.000 → 0.089` (no degradation) | `107.2 → 109.2` | `1.4% → 0.7%` |
| `2.0` (`~38 µm`) | `0.895 → 0.114` (`-7.9×`) | `86.8 → 109.3` | `14.0% → 0.5%` (`-28×`) |
| `4.0` (`~77 µm`) | `1.790 → 0.222` (`-8.1×`) | `73.0 → 109.0` | `35.6% → 0.5%` (`-71×`) |
| `5.0` (`~96 µm`) | `2.238 → 0.412` (`-5.4×`) | `68.6 → 108.3` | `43.3% → 1.0%` (`-43×`) |

### 3. Multi-Scroll Real-Mesh Validation (11 Distinct Herculaneum Scrolls × 4 Resolutions — Zero Failures)

| Scroll & Mesh Source | Resolution | Mean CT (`B → A`) | Air-Gap Dropout (`B → A`) |
| :--- | :---: | :---: | :---: |
| `PHerc. 1667` (10 sheets, CPU `3.97s`) | `19.2 µm` | `77.2 → 99.8` (`+22.6`) | `32.2% → 5.7%` (**`-5.6×`**) |
| `PHerc. 1203` Mid (`3.88 cm²`, 3 sheets) | `4.8 µm` | `97.4 → 109.9` (`+12.5`) | `18.7% → 10.3%` (up to **`-2.26×`**) |
| `PHerc. 1203` Open Top 1/3 (`16.53 cm²`, 3 sheets) | `9.36 µm` | `104.3 → 108.0` (`+3.7`) | `6.5% → 4.8%` (`S01`: `3.0%`) |
| `PHerc. 0800` Official `auto_grown` `.tifxyz` | `8.64 µm` | `104.4 → 111.1` (`+6.7`) | `2.2% → 0.6%` (**`-3.7×`**) |
| `PHerc. 0125` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `106.2 → 111.6` (`+5.4`) | `5.9% → 3.8%` (`-1.6×`) |
| `PHerc. 0191` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `111.7 → 114.2` (`+2.5`) | `3.8% → 3.0%` (`-1.3×`) |
| `PHerc. 0257` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `107.1 → 110.8` (`+3.7`) | `5.0% → 3.7%` (`-1.4×`) |
| `PHerc. 0268` Unclaimed 2027 Scroll (`2.13 cm²`) | `8.64 µm` | `116.2 → 117.9` (`+1.7`) | `0.2% → 0.1%` (**`99.9%` locked**) |
| `PHerc. 0813` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `94.8 → 99.6` (`+4.8`) | `12.5% → 9.6%` (`-1.3×`) |
| `PHerc. 0826` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `72.5 → 77.1` (`+4.6`) | `19.8% → 16.0%` (`-1.2×`) |
| `PHerc. 1218` Unclaimed 2027 Scroll (`2.13 cm²`) | `8.64 µm` | `38.4 → 39.5` (`+1.1`) | `64.2% → 63.2%` (damaged scroll) |
| `PHerc. 1545` Unclaimed 2027 Scroll (`2.30 cm²`) | `9.36 µm` | `99.8 → 102.5` (`+2.7`) | `10.4% → 9.3%` (`-1.1×`) |

---

## Installation & CLI Usage

```bash
pip install -e .

# 1. Refine any VC3D .tifxyz against a local or S3 OME-Zarr CT volume and export ink-sdk-ready OME-Zarr v2
tifxyz-snap refine \
  --tifxyz path/to/rough_mesh.tifxyz \
  --volume s3://vesuvius-challenge-open-data/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0 \
  --volume-scale 1.0 \
  --pixel-um 8.640 \
  --out path/to/snapped_mesh.tifxyz \
  --export-sv path/to/snapped_sv.zarr \
  --layers 24

# 2. Run official LimeGS/ink-sdk directly on the exported surface volume
ink-sdk infer --profile v8in@ink-8um-v8in --surface-volume path/to/snapped_sv.zarr --pixel-um 8.640 --out runs/v8in

# 3. Audit any .tifxyz mesh quality & VC3D schema
tifxyz-snap audit --tifxyz path/to/snapped_mesh.tifxyz --volume path/to/vol.zarr --volume-scale 1.0
```

## Run Tests

```bash
python tests/test_tifxyz_snap.py
```

## License
MIT License. Scroll data courtesy of [Vesuvius Challenge Open Data](https://scrollprize.org/).
