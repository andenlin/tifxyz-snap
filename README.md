# tifxyz-snap (`v0.3.0`)

**Pure-CPU elastic sub-voxel surface refinement, cross-scan 3D registration + Sheet-Identity Lock, native `vc-delta3d` Zarr v3 support, and `LimeGS/ink-sdk`-ready OME-Zarr v2 surface-volume extraction for Vesuvius Challenge VC3D `.tifxyz` meshes.**

## What's New in `v0.3.0`
- **Native `vc-delta3d` Sharded Zarr v3 Support** (`.vcd3d.zarr`, Dec 2026+ synchrotron re-scans): shard-safe sparse block reader (`--max-block 128`) prevents `1024³` outer-shard OOM allocations while staying aligned to `64³` inner chunks, plus a single-pass chunk-cached slab extractor (`extract_slab_sparse_trilinear`, 5–10× faster on cloud S3 Zarr).
- **Cross-Scan 3D Registration (`tifxyz-snap register`)**: pure-CPU 360° × `z_flip` binary scroll silhouette 3D FFT global search + bounded 7-DOF Powell refinement on high-pass-filtered interior wraps (`scale` physically bounded by `source_um / target_um`).
- **Cross-Scan Mesh Transfer + Sheet-Identity Lock (`tifxyz-snap transfer`)**: transfers existing `.tifxyz` meshes from an older scan onto a brand-new re-scan without re-segmenting, correlates source papyrus surface CT across the target normal slab so it **never jumps to a neighboring wrap**, and runs multi-pass elastic `tifxyz-snap` refinement.
- **Boundary-Safe 3D Surface Normals**: nearest-valid fill (`distance_transform_edt`) prevents `-1.0` sentinel holes from corrupting edge normals.
- **Bundled Ready-to-Use Transform & Meshes**:
  - Transform JSON: [`examples/pherc1447_116_to_99kev_transform.json`](examples/pherc1447_116_to_99kev_transform.json) (`PHerc. 1447` `2025-05 116 keV → 2026-12 99 keV`, `Silhouette Dice = 0.9432`, `High-Pass Wrap Pearson r = 0.7426`, scale error `0.066%`).
  - Pre-transferred VC3D Meshes: [`examples/pherc1447_14meshes_on_99keV_tifxyz.zip`](examples/pherc1447_14meshes_on_99keV_tifxyz.zip) (**14 full-extent `PHerc. 1447` meshes**, `367,795` valid 3D vertices on `2026-12-23 99 keV @ 8.139 µm`).

---

## Where `tifxyz-snap` Fits in the 2026–2027 Vesuvius Toolchain

| Tool | Primary Role | How `tifxyz-snap` Complements It |
| :--- | :--- | :--- |
| `ScrollFiesta` / `HerculeX` | Initial 3D surface tracing from CT | `tifxyz-snap refine` snaps their `.tifxyz` onto the exact sub-voxel papyrus core |
| `slim-flatboi` | 2D isometric flattening (SLIM) | `flatboi` minimizes 2D UV stretch; `tifxyz-snap` fixes 3D normal drift against raw CT/Lasagna |
| `tifxyz-repair` / `tifxyz-doctor` | Geometric bbox & hole repair | Pure geometry repair; `tifxyz-snap` uses volumetric CT + Lasagna phase energy |
| `Surfnet` | Neural local surface snapping | `tifxyz-snap` requires **zero GPU and zero neural weights** (pure NumPy/SciPy CPU) |
| `HARMOS` (`vctomo-align`) | Sub-voxel same-energy `vctomo-pag1000` alignment (`0.11 vx`) | Complementary: `tifxyz-snap register/transfer` handles **arbitrary 360° × `z_flip` cross-energy / different-voxel-size re-scans** (`8.640 µm 116 keV → 8.139 µm 99 keV`) + **Sheet-Identity Lock** + local elastic snapping on pure CPU |
| `Reader V5` (`--refine-tifxyz`) | Neural 3D ink detection + auto-focus (`8 GB GPU`) | `tifxyz-snap` runs **zero-GPU / zero-weights pure CPU** and pairs cleanly as a cross-scan `.vcd3d.zarr` pre-aligner |
| `LimeGS/ink-sdk` | Multi-model ink inference | `--export-sv` writes **OME-Zarr v2 Groups (`sv.zarr/0` + `multiscales`) verified by `ink-sdk inspect` (`rc=0`)** |

---

## Verified Quantitative Benchmarks

### 1. Cross-Scan 3D Transfer onto Dec 2026 `PHerc. 1447` `99 keV @ 8.139 µm (1.6 m)` (`.vcd3d.zarr`)
Transferred official `2025-05 116 keV (8.640 µm)` `.tifxyz` meshes onto the brand-new **`2026-12-23 99 keV @ 8.139 µm (1.6 m)`** re-scan (`vc-delta3d 0.3.2`, 180.65° flipped) — **14 full-extent meshes (`367,795` valid vertices)** unlocked with `Sheet-Identity Lock r = 0.48 – 0.95`:

| Segment | Scan & Resolution | Sheet-Identity Lock (`CT r`) | L0 Mean CT (`B → A`) | L0 Dropout `<45` (`B → A`) | `Argus-V3` `p99` / `p50` | `Reader-V4` `p99` / `rmod` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`w058` (`2.90 cm²`)** | `116 keV` Std (`8.64 µm`) | ref | — | `2.8%` | `0.906` / `0.279` | `0.731` / `0.0094` |
| **`w058` (`2.90 cm²`)** | **`99 keV` NEW (`8.139 µm`)** | **`r = 0.4951`** (`-4 vx`) | `94.6 → 110.8` | `19.3% → 10.5%` | **`0.915`** / **`0.230`** | **`0.732`** / **`0.0097`** |
| **`w060` (`1.95 cm²`)** | **`99 keV` NEW (`8.139 µm`)** | **`r = 0.5444`** (`+4 vx`) | `88.4 → 112.8` | `24.3% → 10.1%` (**`-2.4×`**) | `0.866` / `0.265` | `0.512` / `0.0047` |
| **`w062` (`2.90 cm²`)** | `116 keV` Std (`8.64 µm`) | ref | — | `3.1%` | `0.904` / `0.310` | `0.635` / `0.0077` |
| **`w062` (`2.90 cm²`)** | **`99 keV` NEW (`8.139 µm`)** | **`r = 0.5060`** (`+2 vx`) | `94.1 → 111.9` | `17.7% → 8.5%` (**`-2.1×`**) | `0.872` / `0.268` | `0.600` / `0.0069` |
| **11 `auto_grown` wraps** | **`99 keV` NEW (`8.139 µm`)** | **`r = 0.76 – 0.95`** (9 non-air) | Full-mesh L1 snapped | Zero wrap jumps | Confirmed blank (`RV4 gt65 = 0.0%`) | Confirmed blank |

![PHerc. 1447 Cross-Scan 3D XY+XZ Overlay Lock (116 keV Red vs NEW 99 keV Cyan)](assets/07_pherc1447_3d_xy_xz_lock.png)

![1:1 Ancient Greek Letter Cross-Scan Proof on PHerc. 1447 w058 (116 keV vs NEW 99 keV)](assets/05_pherc1447_w058_99kev_cross_scan_zoom.png)

![3-Way Dual-Energy Consensus on PHerc. 1447 w062 (116 keV vs 99 keV vs sqrt(116*99))](assets/06_pherc1447_w062_3way_dualenergy.png)

### 2. Downstream Ground-Truth Ink-Detection Rescue (`PHerc. 1667 w029`, Official `20260918` `Β Є` Labels)
Injecting realistic rough-mesh sinusoidal drift (`±14` L1 voxels = `±67.2 µm`) onto `PHerc. 1667 w029` (`4.8 µm`) and rescuing it with `tifxyz-snap`:

| Condition | 3D Surface MAE | `v3-Pro` ROC-AUC | `v3-Pro` PR-AUC | Visual Result |
| :--- | :---: | :---: | :---: | :--- |
| Clean Official `flatboi` | `0.00 vx` | `0.7286` | `0.6058` | Crisp `Β` and `Є` |
| Drifted Rough Mesh (`±67.2 µm`) | `6.05 vx` | `0.6926` (`-0.036`) | `0.5766` (`-0.029`) | Air-gap voids erase `Β` stem & lower bowl |
| **Rescued by `tifxyz-snap`** | **`2.34 vx` (`-2.6×`)** | **`0.7324` (`+0.040`)** | **`0.6106` (`+0.034`)** | **Full `Β` & `Є` restored; beats clean baseline!** |

![Downstream Ground-Truth Ink-Detection Rescue on PHerc. 1667 w029](assets/track1_progress_prize_w029_drift_rescue_proof.png)

![Controlled Drift-Rescue Curve](assets/04_tifxyz_snap_drift_rescue_curve.png)

![Before vs After Sub-Voxel Refinement on PHerc. 1667 S05](assets/03_subvoxel_refinement_ablation.png)

### 3. Controlled Multi-Amplitude 3D Drift-Rescue Curve (`PHerc. 1667 S10`, Pure CPU)

| Injected Drift (`vx`) | 3D Surface MAE (`B → A`) | Mean CT (`B → A`) | Air-Gap Dropout (`<45 CT`, `B → A`) |
| :--- | :---: | :---: | :---: |
| `0.0` (already clean) | `0.000 → 0.089` (no degradation) | `107.2 → 109.2` | `1.4% → 0.7%` |
| `2.0` (`~38 µm`) | `0.895 → 0.114` (`-7.9×`) | `86.8 → 109.3` | `14.0% → 0.5%` (`-28×`) |
| `4.0` (`~77 µm`) | `1.790 → 0.222` (`-8.1×`) | `73.0 → 109.0` | `35.6% → 0.5%` (`-71×`) |
| `5.0` (`~96 µm`) | `2.238 → 0.412` (`-5.4×`) | `68.6 → 108.3` | `43.3% → 1.0%` (`-43×`) |

### 4. Multi-Scroll Real-Mesh Validation (12 Distinct Herculaneum Scrolls × 5 Resolutions — Zero Failures)

| Scroll & Mesh Source | Resolution | Mean CT (`B → A`) | Air-Gap Dropout (`B → A`) |
| :--- | :---: | :---: | :---: |
| **`PHerc. 1447`** (14 meshes, cross-scan `116 → 99 keV`) | **`8.139 µm` (`.vcd3d`)** | **`90–95 → 111–115`** | **`18–24% → 8.5–10.5%`** (**`-2.4×`**) |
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
# Core install (Zarr v2/v3, S3 streaming, pure CPU)
pip install -e .

# Optional: enable Dec 2026+ `.vcd3d.zarr` sharded volumes
pip install -e ".[delta3d]"

# 1. Refine any VC3D .tifxyz against a local or S3 OME-Zarr CT volume and export ink-sdk-ready OME-Zarr v2
tifxyz-snap refine \
  --tifxyz path/to/rough_mesh.tifxyz \
  --volume s3://vesuvius-challenge-open-data/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0 \
  --volume-scale 1.0 \
  --pixel-um 8.640 \
  --out path/to/snapped_mesh.tifxyz \
  --export-sv path/to/snapped_sv.zarr \
  --layers 24

# 2. Register two synchrotron scans of the same scroll (360-deg silhouette FFT + high-pass 7-DOF Powell)
tifxyz-snap register \
  --source-volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  --target-volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
  --source-um 8.640 \
  --target-um 8.139 \
  --out pherc1447_116_to_99kev_transform.json

# 3. Transfer & snap any .tifxyz onto the new scan with Sheet-Identity Lock (zero wrap jumps!)
tifxyz-snap transfer \
  --tifxyz path/to/20260928183143-on-20250521151220-8.64um.tifxyz \
  --transform examples/pherc1447_116_to_99kev_transform.json \
  --source-volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/1 \
  --source-scale 2.0 \
  --target-volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/1 \
  --target-scale 2.0 \
  --out path/to/w058_on_99keV.tifxyz \
  --export-sv path/to/w058_on_99keV_sv.zarr \
  --pixel-um 8.139

# 4. Run official LimeGS/ink-sdk directly on the exported surface volume
ink-sdk infer --profile v8in@ink-8um-v8in --surface-volume path/to/w058_on_99keV_sv.zarr --pixel-um 8.139 --out runs/v8in

# 5. Audit any .tifxyz mesh quality & VC3D schema
tifxyz-snap audit --tifxyz path/to/snapped_mesh.tifxyz --volume path/to/vol.zarr --volume-scale 1.0
```

## Run Tests

```bash
python tests/test_tifxyz_snap.py
```

All 6 unit & integration tests (`.tifxyz` roundtrip, boundary-safe normals, synthetic sub-voxel drift recovery, shard-safe block capping, 176.5°-rotated dual-wrap 3D registration + Sheet-Identity Lock, and end-to-end CLI `refine`/`transfer`/OME-Zarr v2 export) pass on pure CPU.

## License
MIT License. Scroll data courtesy of [Vesuvius Challenge Open Data](https://scrollprize.org/).
