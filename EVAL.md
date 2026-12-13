# Scientific Evaluation Protocol (`EVAL.md`)

## 1. Mandatory Evaluation Gates (For All Future Experiments)

1. **No Validation-as-Test Reporting:** Validation metrics must never be reported as independent test performance. Every benchmark claim requires a disjoint held-out test split.
2. **Exact Native-CRS Spatial Audit:** Check duplicate chip IDs, strict bounding-box/polygon intersection, and minimum centroid distance in the dataset's **native projected CRS** (not only reprojected WGS84 bboxes) using `agri_terramind.eval.audit_split_leakage`.
3. **Spatial & Temporal Blocking:** Use spatially blocked splits (by region/tile with buffer) and temporal holdouts (held-out growing season/year) where data allows.
4. **Preprocessing Parity:** Standalone inference and visualization loops MUST apply the exact normalization (`datamodule.aug`) used during training/validation, while retaining raw reflectance copies for RGB plotting.
5. **Class Imbalance & Error Analysis:** Always report macro mIoU, overall pixel accuracy, per-class IoU, and full confusion matrices alongside class pixel prevalence.
6. **Baselines & Uncertainty:** Compare foundation models against conventional non-AI baselines and report ablations and calibration/uncertainty where applicable.
7. **Data Provenance Separation:** Clearly label all outputs as **Observed**, **AI-Estimated**, or **Simulated**.

---

## 2. Verified Baseline Results

### Experiment `exp001` — `terramind_v1_tiny_generate` Any-to-Any Inference
- **Upstream commit:** `IBM/terramind` @ `53d61da09213c2c3629931b6322f94cce617886a`
- **Sample:** Official TerraMesh validation tile `examples/S2L2A/282D_485L_3_3.tif` (`[1, 12, 224, 224]`, `timesteps=10`, `standardize=True`)
- **Hardware:** Colab free-tier T4 (`15,360 MiB` VRAM, `12.7 GiB` RAM)
- **Measured footprint:** Core `TerraMind-1.0-tiny` = `18,861,696` params (`71.95 MiB` FP32); 3 modality tokenizers = `756,527,663` params; total HF download = `3,088.71 MiB`; peak GPU VRAM = `3,155.86 MiB` allocated (`3,513 MiB` `nvidia-smi`); inference time = `3.106 s`.
- **Measured outputs vs. official reference tiles:**
  - `LULC`: **`88.95%`** pixel agreement (Water `49.54%` vs `51.80%`, Trees `35.45%` vs `37.25%`)
  - `DEM`: Pearson **`r = 0.9205`** (`MAE = 3.24 m`, `RMSE = 4.25 m`)
  - `NDVI`: Pearson **`r = 0.9275`** (`MAE = 0.363`, compressed to `[0.017, 0.634]`)
- **Limitation:** Single validation tile; qualitative/sanity baseline only.

### Experiment `exp002` — `terramind_v1_small` 3-Epoch Multitemporal Crop Baseline
- **Upstream commit:** `IBM/terramind` @ `53d61da09213c2c3629931b6322f94cce617886a` (`seed=0`)
- **Dataset:** Official `multi-temporal-crop-classification-subset` (`462` train chips, `250` val chips, `EPSG:5070`, `30 m`, 3 timesteps × 6 HLS bands, 13 classes).
- **Critical Audit Findings:**
  - **`val` and `test` are identical (`250 / 250` files)** in `MultiTemporalCropClassificationDataModule` (`split="val"`). All reported metrics below are **validation-set performance**, NOT independent test performance.
  - **Spatial proximity:** `0` duplicate train/val filenames, but `31` WGS84 axis-aligned bbox overlaps and `~5.997 km` minimum centroid distance. *Unverified caveat:* exact strict overlap in native `EPSG:5070` was not computed during `exp002` (WGS84 reprojection of tilted Albers squares can create false-positive bbox overlaps for adjacent grid chips); native-CRS verification is implemented in `src/agri_terramind/eval/leakage.py` for future runs.
- **Measured Validation Performance (3 epochs, frozen backbone, `16-mixed`, `92.59 s` total fit, `858.13 MiB` peak GPU allocated):**
  - Epoch progression (`val/loss`): `2.13889` → `1.98378` → `1.88131`
  - Best checkpoint (`best-loss.ckpt`, normalized via `datamodule.aug`): **Macro mIoU = `0.2011`**, **Overall Pixel Accuracy = `41.32%`**
  - Top classes: Open Water (`0.4672`), Natural Vegetation (`0.3614`), Forest (`0.3319`), Corn (`0.2862`), Winter Wheat (`0.2714`)
  - Underfitted minority classes: Cotton (`0.0024`), Alfalfa (`0.0074`), Sorghum (`0.0242`), Fallow (`0.0750`)
- **Controlled Normalization Regression Proof (same `best-loss.ckpt`):**
  - **Without `datamodule.aug`** (matching upstream notebook cell `e303087bc658b83f`): Macro mIoU = **`0.0295`**, Pixel Accuracy = **`14.42%`** (`9/13` classes at `0.0000` IoU).
  - **With `datamodule.aug`**: Macro mIoU = **`0.2011`**, Pixel Accuracy = **`41.32%`**.

---

### Experiment `exp003` — PASTIS European Agricultural Data Foundation (M1)
- **Type:** Data engineering & quality audit only (zero AI model training; all metrics are observed satellite/annotation measurements).
- **Source:** PASTIS (`DOI: 10.5281/zenodo.5012942`, `CC-BY-4.0`, 4 French Sentinel-2 regions, `2,433` catalog patches, `20`-patch stratified M1 subset = `301.73 MiB`).
- **Georeferencing & Formats Verified:**
  - Silver GeoParquet: `2,433` rows in `EPSG:2154`, `0` invalid geometries.
  - Gold COGs: `80/80` passed `rio_cogeo.cog_validate()` in native Sentinel-2 UTM CRS (`EPSG:32630/32631/32632`) at exact **`[10.0, 10.0] m`** north-up pixel resolution.
  - Gold STAC: `20` STAC Items validated (`pystac.Catalog.validate_all()`), updated with official STAC Projection (`proj:epsg`, `proj:shape`, `proj:transform`) and Scientific (`sci:doi`) extensions.
- **Spatial Audit & Scientific Limitation:**
  - Across all `2,433` patches in `EPSG:2154`: **`0`** duplicate IDs, **`0`** bbox overlaps, **`0`** polygon overlaps, **`0`** touching polygons, minimum inter-split centroid distance **`2,557.23 m`**.
  - **Important distinction:** Zero geometric overlap does **not** guarantee full statistical spatial independence because folds 1–5 share the same 4 French regions; M2 should evaluate both official 5-fold splits and Leave-One-Region-Out (LORO) splits.
- **Temporal, Cloud-Quality & Band Compatibility Limitations:**
  - Single agricultural year (`2018-09-17` to `2019-10-27`): cross-year temporal holdout is not supported; 3-timestep selection is retrospective unless `max_date` is passed.
  - **Pending cloud & cloud-shadow quality checks:** `select_phenological_timesteps()` currently selects acquisitions by chronological quantile (15%/50%/85%) without Sentinel-2 cloud or cloud-shadow screening. Cloudy or shadowed frames can still be selected into Gold COGs; cloud/shadow filtering must be added and tested in M2 before training.
  - 10-band PASTIS `S2L2A` (`B02..B12`, reflectance × 10,000, pre-PB04.00) is directly compatible with TerraMind encoder backbones (`backbone_bands`), not drop-in compatible with 12-band generative `S2L2A` without `B01`/`B09` adaptation.

---

## 3. Automated Test Suite & Coverage Status (`v0.2.0-m1-data-foundation`)
- **Test count:** `15` passing tests (`tests/test_metrics.py`, `tests/test_leakage.py`, `tests/test_manifests.py`, `tests/test_pastis_pipeline.py`) at **92% coverage** of `src/agri_terramind/`.
- **Live remote release verification (Colab free CPU):** Confirmed end-to-end cold ingestion (`42` files, `301.74 MiB`), live 2-file corrupt + truncated Bronze recovery with identical SHA-256 restoration, offline idempotent repeat (`10.98 s`, `0` downloads, `42/42` reused), `80/80` COGs with verified north-up `10.0 m` UTM affine & S2↔mask alignment, and `20` STAC Items with Projection (`proj:epsg`, `proj:shape`, `proj:transform`) and Scientific (`sci:doi`) extensions.
- **Unresolved coverage gap:** `scripts/run_pastis_pipeline.py` runs end-to-end on remote Colab CPU rather than inside the lightweight local CI container (which omits GDAL/rasterio).
