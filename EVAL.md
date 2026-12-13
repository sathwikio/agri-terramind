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
