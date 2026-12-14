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

### Experiment `exp004` — PASTIS Cloud Screening & Conventional ML Baseline (M2 Attempt 1)
- **Type:** 10-band observation quality screening + conventional pixel-wise ML baseline (zero TerraMind fine-tuning; zero GCP credit usage).
- **Dataset:** PASTIS (`DOI: 10.5281/zenodo.5012942`, `CC-BY-4.0`), **100 unbiased stratified random patches** (`per_fold_tile=5`, `seed=42`, `60` train [Folds 1–3] / `20` val [Fold 4] / `20` test [Fold 5], `25` patches per French region; `1,638,400` pixels = `5×` M1 subset; `1,480.51 MiB` Bronze, `dataset_fp = ddd61c983805`).
- **Native-CRS Spatial Leakage Audit (`EPSG:2154`):**
  - Official splits: `0` duplicate IDs, `0` strict bbox overlaps (`min_centroid_distance_m`: Train/Val `2,561.69 m`, Train/Test `2,560.60 m`, Val/Test `2,861.59 m`).
  - LORO regions: `0` overlaps; minimum inter-region distance `124.8 km` (`t31tfm`↔`t32ulu`) to `441.3 km` (`t30uxv`).
- **Observation Quality Screening (`src/agri_terramind/data/cloud_screening.py`, read-only on raw S2 arrays):**
  - Across `600` selected acquisitions (`100` patches × `6` phenological timesteps):
    - **Before (Chronological Quantile):** mean invalid = **`19.74%`** (cloud `14.65%`, shadow `4.52%`, snow `0.40%`, nodata `0.16%`), **`163 / 600` (`27.17%`)** frames `>20%` invalid, `103 / 600` (`17.17%`) `>50%` invalid.
    - **After (Quality-Aware Selection):** mean invalid = **`0.36%`** (cloud `0.17%`, shadow `0.18%`, snow `0.01%`, nodata `0.00%`), **`0 / 600` (`0.00%`)** frames `>20%` invalid (`282 / 600` frames replaced, mean shift `16.33` days).
  - **Controlled Downstream Ablation (Validation Fold 4, identical `lightgbm_balanced`):**
    - Chronological Quantile `T=6`: Macro mIoU = **`0.2679`**, Macro F1 = `0.3632`, Pixel Acc = `68.38%`.
    - Quality-Aware `T=6`: Macro mIoU = **`0.3478`** (**`+0.0799 mIoU` / `+29.8%` relative**), Macro F1 = **`0.4562`**, Pixel Acc = **`71.79%`**.
  - **Normalization Audit:** Official `NORM_S2_patch.json` (train folds 1–3) is inflated by unscreened clouds (`B02 mean = 1187 ± 1979 DN`) vs. train-only quality-screened reflectance stats (`0.0482 ± 0.0299`, i.e., `482 ± 299 DN`).
- **Model Selection on Official Validation (`Fold 4`, `297,019` non-void pixels; `Void=19` excluded; `180,000 × 124` train pixels):**
  - `lightgbm_balanced` (**Selected Winner**): Val mIoU = **`0.3478`**, Macro F1 = **`0.4562`**, Pixel Acc = `71.79%`, `train = 361.32 s`, `infer = 86.71 s`, model size = `4.41 MB`.
  - `random_forest_balanced`: Val mIoU = `0.3411`, Macro F1 = `0.4432`, Pixel Acc = `71.86%`, `train = 418.51 s`, `infer = 5.37 s`, model size = `56.42 MB`.
  - `lightgbm_standard`: Val mIoU = `0.3030`, Macro F1 = `0.3994`, Pixel Acc = `71.25%`, `train = 347.43 s`, `infer = 86.65 s`, model size = `4.41 MB`.
- **Official Held-Out Test (`Fold 5`, evaluated ONCE after selection, `lightgbm_balanced`, `Void=19` excluded):**
  - **Macro mIoU = `0.3712`** (over 18 present classes; `Potatoes` absent in Test Fold 5 sample), **Macro F1 = `0.4902`**, **Overall Pixel Accuracy = `73.33%`**.
  - Strongest classes: Winter rapeseed (`0.8111`), Corn (`0.7955`), Sunflower (`0.6738`), Background (`0.6477`), Beet (`0.5824`), Meadow (`0.5716`), Soft winter wheat (`0.5565`).
  - Weakest/absent rare classes: Potatoes (`None` — 0 pixels in Test Fold 5), Mixed cereal (`0.0000`), Sorghum (`0.0000`), Leguminous fodder (`0.1173`).
- **4-Fold Leave-One-Region-Out (LORO, Unseen Regions >124 km away, `lightgbm_balanced`, train-region-only normalization):**
  - `t30uxv`: mIoU = `0.2040`, F1 = `0.2575`, Acc = `69.06%`.
  - `t31tfj`: mIoU = `0.1066`, F1 = `0.1651`, Acc = `58.55%` (strong regional shift: vineyards/orchards).
  - `t31tfm`: mIoU = `0.2524`, F1 = `0.3230`, Acc = `73.09%`.
  - `t32ulu`: mIoU = `0.1902`, F1 = `0.2574`, Acc = `65.53%`.
  - **LORO Aggregate:** **Macro mIoU = `0.2167`** (region mean `0.1883 ± 0.0525`), **Macro F1 = `0.2935`**, **Pixel Accuracy = `66.52%`** — confirming a **`-0.1545 mIoU`** unseen-region generalization gap.
- **Checkpointing & Resource Consumption (Colab Free Tier CPU, 2 vCPUs, 12.7 GiB RAM, `$0` cost):**
  - Cold run: `3,825.77 s`, peak RSS `1,026.71 MiB`; verified live resume (10/10 stages skipped via SHA-256 checkpoints): **`33.21 s`**.
  - **Checkpoint durability caveat (verified vs. unverified):** `/content/m2_checkpoints/` survived local server and kernel restarts while the Colab VM remained active, **but does NOT persist beyond complete Colab runtime termination (`colab stop`)**. Only the downloaded JSON results, `stage_manifest.json`, and 6 PNG figures in `experiments/exp004-m2-cloud-screening-ml-baseline/` persist durably in Git; serialized `.joblib` models and `.npz` intermediates were destroyed on VM teardown. Off-VM checkpoint sync (local download, Kaggle version outputs, or persistent storage) is required for cross-VM durability in M2 Attempt 2.
- **Documented Scientific Limitations (`exp004`):**
  - **Temporal displacement risk:** Although mean absolute date shift across replaced frames is `16.33` days, wide phenological windows can displace an acquisition by up to **`60` days** (observed in `cloud_screening_before_after.png`: `t31tfj` Patch `20246` replaced `2018-12-01` with `2018-10-02`), risking phenological misalignment; M2 Attempt 2 should evaluate a bounded max day-offset guard or continuous day-of-year encoding.
  - **Cloud detector limitations:** PASTIS lacks Sen2Cor `SCL`, `B01`, `B09`, `B10` (1375 nm cirrus), solar/viewing geometry, and ground-truth cloud masks; thin cirrus can evade 10-band screening and rapid agricultural events (plowing/harvesting) can mimic shadows.
  - **Rare-class failures:** `Potatoes` (`0.11%`) had `0` pixels in Test Fold 5 (`IoU = None`); `Mixed cereal` (`0.33%`) and `Sorghum` (`0.39%`) scored `0.0000` IoU on Test Fold 5.
  - **Regional generalization gap:** `-0.1545 mIoU` drop from Official Test Fold 5 (`0.3712`) to 4-fold LORO Aggregate (`0.2167`), dropping to `0.1066` on `t31tfj`.

---

### Experiment `exp005` — Controlled TerraMind Fine-Tuning & Comparative Evaluation (M2 Attempt 2)
- **Type:** Controlled TerraMind (`terramind_v1_tiny`, `terramind_v1_small`, 10-band `S2L2A`) fine-tuning vs. `lightgbm_balanced` (`exp004`) on the **identical 100-patch PASTIS dataset** (`per_fold_tile=5`, `seed=42`, `T=6` quality-screened frames, `Void=19` excluded, train-only normalization & class weights per split/LORO fold; `$0` GCP credits).
- **Hardware & Environment:** Google Colab Free Tier **Tesla T4** (`14,912.7 MiB` VRAM, `0.00` compute units; Kaggle T4×2 remained `QUEUED >45 min`), `python 3.13.18`, `torch 2.14.1+cu130`, `terratorch 1.2.16`, `diffusers 0.43.0`; peak GPU VRAM `905.1 MiB`, total runtime `1,491.61 s` across all 10 training/LORO runs.
- **Critical Smoke-Test, DOY Leakage Audit & Temporal Displacement Findings:**
  - `backbone_img_size=128` skips TerraMind's pretrained `pos_emb` (`[1, 196, D]` vs `[1, 64, D]`) and randomly initializes it; resizing inputs `128×128 → 224×224` loads 100% of pretrained weights with zero warnings while computing all losses/metrics at native `10 m` (`128×128`).
  - `terratorch.models.utils.TemporalWrapper.forward(x)` does **not** natively accept acquisition dates. Auditing all `600` quality-selected frames confirmed temporal displacement up to **`75` days** (`p95 = 50.0 d`, mean replaced shift `16.33 d`, `40/600` frames shifted `>30 d`, `31/600` `>45 d`), risking phenological phase misalignment across parcels when clear windows are sparse.
  - **DOY Temporal Attention Audit:** Verified across `100/100` patches that the 6 selected dates are strictly monotonic (`2018-09-27 .. 2019-08-30`), match `encode_acquisition_dates_doy()` with `0.00e+00` error, and introduce **no** future-year or target-label leakage (retrospective end-of-season mapping over the 6 observed dates; `max_date` remains supported for causal in-season forecasting). Adding `DOYTemporalAttentionFusion` (`151K` params) boosted Validation Fold 4 mIoU by **`+0.0648`** (`0.2190 → 0.2838`) over `TemporalWrapper(pooling="mean")`.
- **LightGBM Reproducibility Investigation (`0.3712` vs. `0.3503` vs. `0.3406`):**
  - Original `exp004` (`lightgbm_balanced` on Colab 2-vCPU, `seed = SEED + i_local`) achieved Test Fold 5 **`mIoU = 0.3712`** over **18 present classes** (`Potatoes` had `0` GT pixels and `0` predicted pixels → `None`, excluded from macro mean; `Acc = 73.33%`).
  - Re-running with the exact `exp004` seed (`SEED + i_local`) on Colab (`lightgbm 4.6.0`) achieved **`mIoU = 0.3503`** (`Acc = 73.21%`) over **19 classes** because multithreaded LightGBM (`n_jobs=-1`) predicted sparse false-positive `Potatoes` pixels, changing `Potatoes` from `None` to `0.0000` (18-class equivalent: `0.3503 × 19/18 = 0.3698`, within `0.0014` of `0.3712`).
  - The earlier Kaggle 4-vCPU parity refit (`0.3406`, `Acc = 73.13%`) additionally used `seed = SEED + patch_id` instead of `SEED + i_local`, combining the `18→19` denominator shift (`~-0.019 mIoU`) with different 180k-pixel subsampling (`~-0.010 mIoU`). All reports and charts explicitly distinguish original `exp004` results from refit results.
- **Progressive Validation Fold 4 Selection (`Void=19` excluded; `exp004` LightGBM ref = `0.3478`):**
  - `tm_tiny_frozen_ce`: Val `mIoU = 0.1364`, `F1 = 0.1792`, `Acc = 65.19%`, `BF1@10m = 0.4300` (`49.54 MB`, `309.1 MiB` VRAM).
  - `tm_tiny_frozen_wce` (`sqrt_inv` train-only weights): Val `mIoU = 0.1761` (`+0.0397`), `F1 = 0.2351`, `Acc = 64.18%`, `BF1@10m = 0.4526`.
  - `tm_small_frozen_wce`: Val `mIoU = 0.2190` (`+0.0429`), `F1 = 0.2897`, `Acc = 66.73%`, `BF1@10m = 0.4600` (`129.84 MB`, `599.6 MiB` VRAM).
  - `tm_small_frozen_doy_wce` (DOY-attn): Val `mIoU = 0.2838` (`+0.0648`), `F1 = 0.3672`, `Acc = 70.10%`, `BF1@10m = 0.5182`.
  - **`tm_small_ft4_doy_attn_wce` (Selected Winner — last 4 blocks unfrozen, `backbone_lr=1e-4`, `head_lr=1e-3`)**: Val **`mIoU = 0.3283`** (`+0.0445`), `F1 = 0.4239`, `Acc = 69.77%`, `BF1@10m = 0.5323` (`26.30M` total / `11.13M` trainable params, `185.74 MB` full state / `100.76 MiB` weights-only, `905.1 MiB` VRAM).
  - `tm_small_ft4_doy_attn_wce_dice`: Val `mIoU = 0.3109` (`-0.0174` vs WCE alone).
- **Official Held-Out Test (`Fold 5`, evaluated ONCE after selection, `Void=19` excluded):**
  - **TerraMind (`tm_small_ft4_doy_attn_wce`, `exp005` run)**: **Macro mIoU = `0.3249`** (18 present classes; `Potatoes` absent in GT and predictions → `None`), **Macro F1 = `0.4364`**, **Pixel Acc = `71.89%`**. (Independent preservation run on Colab T4: Val `0.3310`, Test `0.3013`, reflecting small-sample `N=60` stochastic variance.)
  - **Comparison vs. `exp004` LightGBM (`0.3712` mIoU / `0.4902` F1 / `73.33%` Acc):** TerraMind trails LightGBM globally on 60 training patches (`-0.0463 mIoU`), but outperforms LightGBM on spatially textured/medium-rare crops: **Grapevine (`0.4133` vs `0.2664`, `+0.1469`)**, **Soybeans (`0.5431` vs `0.4155`, `+0.1276`)**, **Leguminous fodder (`0.2060` vs `0.1173`, `+0.0887`)**, **Fruits/veg/flowers (`0.2481` vs `0.1999`, `+0.0482`)**, **Winter triticale (`0.2343` vs `0.1944`, `+0.0399`)**, and **Meadow (`0.5845` vs `0.5716`)**. Both models score `0.0000` on `Mixed cereal` and `Sorghum`.
  - **Visual Coherence vs. Crop Boundary Accuracy (`10 m` / `20 m`, Void edges masked):**
    - TerraMind produces visually cleaner, less fragmented parcel maps (`boundary_density_ratio = 0.71×` GT edges) and higher **Boundary Precision@10m (`0.5936`**, `0.7259` @20m), **but misses some actual agricultural parcel boundaries** (`Boundary Recall@10m = 0.4382`, `BF1@10m = 0.5042`, `BIoU@10m = 0.3357`, `BF1@20m = 0.6333`) due to `16×16` ViT patch-stride smoothing without native `10 m` skip connections.
    - LightGBM refits (`0.3503` exact-seed Colab / `0.3406` Kaggle) achieve higher `BF1@10m` (`0.6351` / `0.6410`) and `Boundary Recall@10m` (`0.7929` / `0.7897`), but exhibit lower `Boundary Precision@10m` (`0.5297` / `0.5395`) and heavy salt-and-pepper fragmentation (`boundary_density_ratio = 1.71×` / `1.67×`).
  - **Inference Latency (Hardware-Dependent — NOT an Algorithmic Speedup Claim):** TerraMind ran at **`28.79 ms/patch` on Tesla T4 GPU**, whereas LightGBM ran at **`4,335 ms/patch` on 2-vCPU Colab CPU** (`1,300 ms/patch` on 4-vCPU Kaggle CPU). This reflects GPU vs. CPU hardware differences rather than hardware-independent algorithmic acceleration.
  - **Per-Patch Uncertainty (n=20 Test Fold 5 patches, 95% bootstrap CI):** TerraMind patch mIoU = `0.2598` (`[0.2056, 0.3142]`), paired diff vs Kaggle LightGBM refit = `+0.0264` (`[+0.0045, +0.0485]`); TerraMind patch `BF1@10m` = `0.4629` (`[0.3834, 0.5356]`).
- **4-Fold Leave-One-Region-Out (LORO, Unseen Regions >124 km, train-only norm & weights per fold):**
  - `t30uxv`: `mIoU = 0.2056` (`LGBM 0.2040`), `F1 = 0.2635`, `Acc = 70.05%`, `BF1@10m = 0.5417`.
  - `t31tfj`: `mIoU = 0.1008` (`LGBM 0.1066`), `F1 = 0.1527`, `Acc = 57.97%`, `BF1@10m = 0.3730`.
  - `t31tfm`: `mIoU = 0.2149` (`LGBM 0.2524`), `F1 = 0.2854`, `Acc = 70.33%`, `BF1@10m = 0.5155`.
  - `t32ulu`: `mIoU = 0.2196` (`LGBM 0.1902`), `F1 = 0.2962`, `Acc = 70.09%`, `BF1@10m = 0.5213`.
  - **LORO Aggregate:** **TerraMind `mIoU = 0.2171` (`F1 = 0.2956`, `Acc = 67.11%`)** vs. LightGBM `0.2167` (`F1 = 0.2935`, `Acc = 66.52%`) — **virtual parity within noise (`+0.0004 mIoU`)**; no claim of superior regional generalization is made.
- **Durable Off-VM Model Preservation & Verified Restoration:**
  - Live mid-training interruption recovery verified at epoch 5 of `tm_tiny_frozen_ce` (`1.666 s`, exact Val mIoU parity `0.0719 == 0.0719`).
  - Durable local weights, configs, normalization stats, class taxonomy, prediction arrays, and SHA-256 `bundle_manifest.json` files are preserved outside Git in `checkpoints/v0.4.0-m2/` (gitignored):
    - `checkpoints/v0.4.0-m2/lightgbm/lightgbm_balanced.joblib` (`4.41 MiB`, SHA-256 `c54ffe3fe388454b...`) — restored and verified bit-exact on Test Fold 5 (`np.array_equal == True`).
    - `checkpoints/v0.4.0-m2/terramind/tm_small_ft4_doy_attn_wce_weights.pt` (`100.76 MiB`, SHA-256 `a1cc983f8524d493...`) — restored and verified bit-exact on Test Fold 5 (`np.array_equal == True`).
    - `checkpoints/v0.4.0-m2/dataset/pastis_100_t6_screened.npz` (`139 MiB`, SHA-256 `f6dfd4c3e8f8705c...`).
  - Integrity check command: `verify_and_restore_checkpoint_bundle(Path("checkpoints/v0.4.0-m2/<model>"), Path("/tmp/verify"))`.

---

### Experiment `exp006` — M3 Integrated System 1 Routing, DuckDB Memory & System 2 Reasoning (`feat/m3-integrated-eval`)
- **Type:** Frozen end-to-end integration evaluation (zero model retraining, zero Test Fold 5 tuning, zero LLM API calls, zero physical simulation, `$0.00` GCP spend).
- **Hardware & Environment:** Google Colab Free Tier **Tesla T4** (`0.00` compute units) for one-shot read-only Test Fold 5 probability inference (`LightGBM 60.328s`, `TerraMind 0.504s`, peak VRAM `713.4 MiB`, `torch 2.14.1+cu130`, `lightgbm 4.6.0`), followed by local macOS CPU DuckDB (`2.0.1`) + System 2 evaluation (`0` remote sessions left active).
- **Official Spatial Footprints Recovered:** All `20/20` official PASTIS `EPSG:2154` Test Fold 5 patch footprints recovered from Zenodo `PASTIS/metadata.geojson` (`boundary_source="official_reference_footprint"`).
- **Test Fold 5 Exposure & LORO Caveats:** Test Fold 5 was previously evaluated in M2 (`exp004`/`exp005`) for individual models; M3 performed **zero** tuning on Test Fold 5 (all routing weights, abstention thresholds, and reasoning rules frozen from Val Fold 4). **M3 LORO regional evaluation is UNAVAILABLE** because preserved `v0.4.0-m2` checkpoints trained on all 4 French regions and zero fold-specific LORO checkpoints exist.
- **Held-Out Test Fold 5 Comparison (`Void=19` excluded, `20` patches, `303,052` valid pixels):**
  - `lightgbm_balanced` (`v0.4.0` preserved; 19-class mean; original `exp004` 18-class mean was `0.3712`): Pooled **`mIoU = 0.3503`**, `F1 = 0.4626`, `Acc = 73.21%`, `BF1@10m = 0.6351`, `ECE = 0.0735`.
  - `tm_small_ft4_doy_attn_wce` (`v0.4.0` preserved; original `exp005` run was `0.3249`): Pooled **`mIoU = 0.3013`**, `F1 = 0.4144`, `Acc = 70.84%`, `BF1@10m = 0.5049`, `ECE = 0.1155`.
  - **Frozen Router (`uncertainty_gated_fusion`, Full Diagnostic):** Pooled **`mIoU = 0.3531`**, **`F1 = 0.4655`**, **`Acc = 75.15%`**, **`BF1@10m = 0.6415`**, **`ECE = 0.0616`**.
  - **Frozen Router (`uncertainty_gated_fusion`, Selective Accepted-Only, `ABSTAINED_CLASS_ID = 255`):** **`78.4%`** coverage → Pooled **`mIoU = 0.4358`**, **`Acc = 82.96%`**.
  - **Inter-Model Agreement Signal:** Models agree on **`73.7%`** of valid pixels (`Acc = 84.48%`) vs. **`26.3%`** disagreement (`Acc = 49.00%`).
- **End-to-End DuckDB Memory & System 2 Verification (`20/20` Test Fold 5 units, GT masks strictly isolated):**
  - DuckDB rows: `20` `spatial_units` (`official_reference_footprint`), `120` `observed_measurements`, `120` `derived_spectral_features`, `20` `ai_estimated_predictions`, `0` `simulated_outputs`.
  - System 2 decisions: `19` `accepted_with_caveats`, `1` `abstained`; **`1.0000`** citation completeness; **`1.0000`** claim traceability; **`100 / 100`** unsupported diagnostic hypotheses rejected (`disease`, `nutrient_deficiency`, `drought_stress`, `crop_yield`, `field_boundary_inference`); **`20 / 20`** exact SHA-256 deterministic reproducibility; DuckDB snapshot + external artifact SHA-256 restoration verified.

---

### Experiment `exp007` — M4 Physical Simulation Coupling & System 2 Integration (`feat/m4-system2-sim-integration-eval`)
- **Type:** Offline-cached WOFOST 7.2 / PCSE (`pcse==6.1.1`) historical 2019 Alsace grain-maize reconstruction (`patch_40393`, `t32ulu`) coupled to DuckDB `simulated_outputs` and System 2 deterministic reasoning (`$0.00` compute, zero retraining, zero LLM calls).
- **Weather Forcing Provenance:** 365 daily 2019 NASA POWER records cached with SHA-256 manifest (`08c5275b7cd0bcba...`), explicitly documenting variable-specific grid resolutions (`MERRA-2 0.5° × 0.625°` meteorology/precipitation; `CERES SYN1deg 1.0° × 1.0°` solar irradiance; PCSE Penman `E0`/`ES0`/`ET0`).
- **Four Historical 2019 Scenarios (`Grain_maize_201` assumed cultivar, local CPU ~`42–46 ms`/run, exact deterministic replay):**
  - `potential_baseline` (`Wofost72_PP`, `2019-04-20`): `TWSO = 11,504.5 kg/ha`, `TAGP = 21,973.6 kg/ha`, `max_LAI = 4.99` (DOY `202`), `DVS = 2.00`, soil moisture intentionally omitted (water balance disabled).
  - `water_limited_reference` (`Wofost72_WLP_CWB`, `EC3` medium loam, `2019-04-20`): `TWSO = 11,285.9 kg/ha` (`-1.9%` vs. potential), `TAGP = 21,755.0 kg/ha`, `mean/min SM = 0.319/0.222`, `|WB residual| < 1e-6 cm`.
  - `sowing_date_sensitivity_late` (`Wofost72_WLP_CWB`, `EC3`, `2019-05-05` `+15d`): `TWSO = 10,977.4 kg/ha` (`-2.7%` vs. WLP ref), `TAGP = 22,702.3 kg/ha`, `max_LAI = 5.89` (DOY `203`), maturity DOY `252`, `|WB residual| < 1e-6 cm`.
  - `soil_sensitivity_sandy_loam` (`Wofost72_WLP_CWB`, combined `EC2` sandy loam + `RDMSOL=80 cm` + `WAV=40 cm`, `2019-04-20`): `TWSO = 8,571.4 kg/ha` (`-24.1%` vs. WLP ref), `TAGP = 18,699.7 kg/ha`, `mean/min SM = 0.210/0.109`, `|WB residual| < 1e-6 cm` (audit confirmed both `WAV=40 cm` and `WAV=60 cm` saturate `EC2` on `2019-04-01`).
- **System 2 Verification (`dos_7ed37a25a8ef24c6`, `4.35 ms`):** `is_valid=True`, `citation_completeness=1.0`, `claim_traceability=1.0`, `4` `simulated_output` claims + `3` comparison/sensitivity/assumptions claims, `5/5` unsupported hypotheses rejected (including measured-yield certification), `0` simulated rows leaked at `as_of_date="2019-06-30"`, exact deterministic replay, and full snapshot + external trajectory JSON SHA-256 restoration verified.
- **Preserved Limitations:** Uncalibrated historical reconstruction (zero field yield/soil/management GT in PASTIS); gridded weather (not field gauge); 4-scenario span (`8,571.4–11,504.5 kg/ha`) is a deterministic sensitivity range (not a probabilistic CI); Sentinel-2 NDVI vs. LAI is a qualitative phenology check only.

---

### Milestone M5 — Interactive 3D Agricultural Digital Twin Design & Browser Evaluation (`feat/m5-interactive-3d-digital-twin`)
- **Architecture:** Deterministic static bundle exporter (`src/agri_terramind/twin/exporter.py`, `scripts/export_m5_twin_bundle.py`) generating `385` SHA-256-verified static assets (`9.62 MiB`, `20` Test Fold 5 units, `ground_truth_excluded=True`) consumed by a lightweight `Vite + React 19 + TypeScript + MapLibre GL JS 5` scientific workstation (`web/`). Zero new backend servers, databases, AI models, simulators, or paid resources.
- **Design Baseline & References:** [DESIGN.md](DESIGN.md) informed by [NASA Worldview](docs/design/references/ref01_nasa_worldview.png), [Copernicus Browser](docs/design/references/ref02_copernicus_docs.png), and CesiumJS 3D terrain principles (URL/notes preserved without restricted screenshot redistribution in [docs/design/references/README.md](docs/design/references/README.md)).
- **Three Focused Browser Review Cycles (`1440×900` desktop viewport on local MacBook):**
  1. **Cycle 1 — Geographic & Scientific Correctness ([cycle1_geo_scientific.png](docs/design/reviews/cycle1_geo_scientific.png)):**
     - *Findings:* WebGL canvas needed `preserveDrawingBuffer: true` + `StrictMode` cleanup reset; `.map-attribution-bar` overlapped the bottom of the left `LayerPanel`; WOFOST SVG charts lacked explicit axis tick labels and `SMFCF`/`SMW` reference lines.
     - *Corrections:* Enabled `preserveDrawingBuffer`, reset `mapReady` on cleanup, centered `.map-attribution-bar`, and added explicit axis ticks (`6.0`/`3.0`, `24k`/`12k`, `Apr`/`Jun`/`Sep`) and `EC3 SMFCF 0.36` / `SMW 0.15` lines.
  2. **Cycle 2 — Visual Quality vs. Design References ([cycle2_visual_quality.png](docs/design/reviews/cycle2_visual_quality.png)):**
     - *Findings:* Carto `@2x.png` returned `"API KEY REQUIRED"` watermarked tiles; MapLibre GL JS v5 `image`/`canvas` sources rendered black under active 3D `setTerrain` drapery (`maplibre-gl-js#3865`).
     - *Corrections:* Switched basemap to clean watermark-free **Esri World Topographic** (`World_Topo_Map`), and implemented a custom `patch-tile://` `type: "raster"` Web Mercator tile protocol with exact affine 4-corner `EPSG:2154 → WGS84` inverse mapping. Verified full-color 3D terrain draping and sub-pixel alignment of the **A35 motorway** and **Sainte-Croix-en-Plaine** across both Routed Crop Map (`ABSTAINED [255]` diagonal hatch) and Sentinel-2 RGB.
  3. **Cycle 3 — Interaction Quality & Measured MacBook Performance ([cycle3_interaction_rgb_citation.png](docs/design/reviews/cycle3_interaction_rgb_citation.png)):**
     - *Verified Interactions:* Instant switching across Observed RGB, Derived NDVI, Routed/LightGBM/TerraMind Crop Maps, Entropy, and JSD; clickable System 2 citation pills (`obs_*`, `drv_*`, `pred_*`, `sim_*`) inspecting DuckDB source records; **`As-Of 2019-06-30`** causal cutoff hiding future S2 dates (`6 → 4`) and all `2019-12-31` WOFOST simulations; explicit non-simulation notice when selecting any of the other 19 patches (tested on Brittany `patch_10018`).
     - *Measured MacBook Performance:* DOMContentLoaded **`36 ms`**, full page load **`36 ms`**, WebGL 3D terrain frame time **`15.93 ms` (`63 FPS`)**, Vite production build **`1.11 s`** (`368.36 kB` gzipped JS, `12.55 kB` gzipped CSS).
  4. **Unslop Refinement & Dual-Mode (`Explorer` + `Research`) Verification ([after_explorer_mode.png](docs/design/reviews/after_explorer_mode.png), [after_research_mode.png](docs/design/reviews/after_research_mode.png)):**
     - *Design Changes (adapting `heydamir/unslop`, `CC-BY-4.0`):* Replaced uppercase tracked micro-labels and rainbow chrome badges with a calm warm-natural paper ramp (`#fdfbf7`/`#f4f0e8`), single moss accent (`#2d6a4f`), sentence-case typography, progressive disclosure, and two presentation modes (`Explorer` default for general users; `Research` preserving all technical controls) sharing identical components, state, and data.
     - *Chart Scale Fix:* Added explicit dual Y-axes on Chart 1 (left: simulated `LAI 0–6 m²/m²`; right: observed `S2 NDVI 0–0.9` in teal) labeled *"Dual scale (qual.)"*.
     - *State-Preservation Verification:* Verified in live Chromium that switching `Explorer` → `Research` preserved exact unit (`patch_40393`), layer (`derived_ndvi`), date (`2019-06-19`), WOFOST scenario (`soil_sensitivity_sandy_loam`), and MapLibre 3D camera without reset.
  5. **Consolidated AGY UX Presentation Refinement (`1280×800` & `1440×900` — [refined_explorer_1280x800.png](docs/design/reviews/refined_explorer_1280x800.png), [refined_explorer_1440x900.png](docs/design/reviews/refined_explorer_1440x900.png), [refined_research_1440x900.png](docs/design/reviews/refined_research_1440x900.png)):**
     - *Map-First Framing:* Added dynamic `fitBounds` viewport padding accounting for open panels (`256px` left, `332px` right) and bottom bar height (`46px` collapsed default / `316px` expanded), flatter `24°` default 3D terrain pitch, unobstructed navigation/scale controls, and automatic collapse of empty simulation space on non-simulation patches (verified `0` charts / `46px` bar on `patch_10018`).
     - *Visual & Scientific Clarity:* Separated neutral ink UI selection from chromatic data layers, removed nested cards inside panels, stabilized header slots across modes, defaulted Research mode to `Overview` (`Accepted with caveats`), separated Model Agreement (`91.0%`) and Unclassified/Abstained (`8.0%`) stats with explicit accuracy caveat, and expanded WOFOST charts to `316px` with `0.72` unselected trajectory visibility.
  6. **Continuous Satellite Basemap & Landscape Focus Refinement ([satellite_explorer_crops.png](docs/design/reviews/satellite_explorer_crops.png), [satellite_explorer_rgb.png](docs/design/reviews/satellite_explorer_rgb.png), [satellite_research_mode.png](docs/design/reviews/satellite_research_mode.png)):**
     - *Basemap & Focus:* Replaced street/topo basemap with continuous **Esri World Imagery** (attributed in `NOTICE`, clearly distinguished as undated contextual imagery from dated 2018–2019 Sentinel-2 scientific layers), added `24%` exterior focus dimming outside `selectedUnit.wgs84_quad`, and replaced the purple outline with a thin `1.15px` warm-white hairline with dark casing.
     - *Verified Alignment & Performance:* Sub-pixel continuity of the A35 motorway, Alsace field boundaries, and Sainte-Croix-en-Plaine rooftops across the study boundary; **`15.67 ms` avg frame time (`64 FPS`)** on local MacBook.
  7. **Independent UX Acceptance Review (AGY) & Release-Blocker Resolution ([final_cutoff_research_1280x800.png](docs/design/reviews/final_cutoff_research_1280x800.png), [final_research_polished_1440x900.png](docs/design/reviews/final_research_polished_1440x900.png)):**
     - *Independent Scores:* Overall design improved `68/100 → 87/100`; map presentation **`95/100`**; employer-demonstration suitability **`94/100`**.
     - *Release Blocker Root Cause & Fix:* Under `As-Of 2019-06-30`, `EvidenceInspector` previously fell back to `"Loading System 1 & System 2 synthesis..."` when `ai_estimate` was intentionally excluded by the backend and read full-season `unit.ai_layers` metadata (`2019-08-28`) instead of cutoff-scoped `dossier.uncertainty`. Extracted pure `summarizeSettledEvidence(...)` in `web/src/guards.ts` with explicit `dossierLoading` + fetch cancellation in `App.tsx`, added unit regression test in `web/src/guards.test.ts`, and verified in live browser at `1280×800` & `1440×900` that `As-Of 2019-06-30` renders one definitive status (`Insufficient evidence (as of 2019-06-30)`), zero loading text, `N/A` post-cutoff AI metrics, and explicit separation of active cutoff (`2019-06-19` latest S2) vs. excluded full-season artifacts (`2019-08-28` AI / `2019-12-31` WOFOST).
     - *Minor Non-Blocking Polish:* Bumped SVG chart axis labels to `11px`, enabled 4-digit years in Explorer dates (`Oct 22, 2018`–`Aug 28, 2019`), labeled Research grain/biomass values (`G` / `B`), pinned `.legend-box` so active legends stay accessible when charts expand, clarified undated contextual satellite imagery caption, and updated terrain toggle to `"Switch to 2D"` / `"Switch to 3D"`.

---

## 3. Automated Test Suite & Coverage Status (`feat/m5-interactive-3d-digital-twin`)
- **Python Test Suite:** `71` passing tests (`69` M0–M4 tests + `2` offline M5 static exporter & zero-GT-leakage tests in `tests/test_m5_twin_exporter.py`, executed in CI with `--extra dev --extra sim`) at **93% coverage** of `src/agri_terramind/`, `0` warnings, `ruff` & `mypy` green.
- **Frontend Test Suite (`web/`):** `4` passing `vitest` scientific-guard tests (`web/src/guards.test.ts`), `tsc --noEmit` PASS, `vite build` PASS.
- **Live remote release verification (Colab free CPU):** Confirmed 202-file Bronze reuse (`17.76 s`), zero-warning cloud screening with partial-band `-10000` nodata handling, 10-stage atomic checkpoint execution (`3,825.77 s`) and full verified SHA-256 resume (`33.21 s`).
- **M2 Attempt 2 Scientific Continuity Requirements (Mandatory):**
  1. Compare TerraMind against `lightgbm_balanced` on the **identical 100-patch dataset** (`per_fold_tile=5`, `seed=42`, `dataset_fp = ddd61c983805`) first.
  2. Preserve identical evaluation splits (`Fold 1–3` train, `Fold 4` val, `Fold 5` test, and 4-fold LORO) and metric definitions (`Void=19` excluded, Macro mIoU, Macro F1, Pixel Acc, per-class IoU, confusion matrices).
  3. Use validation data (`Fold 4`) strictly for model selection; **do not tune against the previously evaluated Test Fold 5**.
  4. Explicitly evaluate crop boundary accuracy, rare-class performance, and unseen-region (LORO) generalization.
  5. Repeat conventional ML benchmarks if the dataset expands beyond 100 patches.
  6. Use persistent checkpointing (with off-VM sync) for all expensive computations.
- **Unresolved coverage & scientific gaps:**
  - `scripts/run_pastis_pipeline.py` and `scripts/run_m2_baseline.py` execute on remote Colab CPU rather than inside the lightweight local CI container (which omits GDAL/LightGBM/scikit-learn).
  - Cross-VM checkpoint persistence beyond Colab runtime termination is not yet automated; M2 Attempt 2 should use Kaggle batch outputs or explicit off-VM checkpoint sync.
