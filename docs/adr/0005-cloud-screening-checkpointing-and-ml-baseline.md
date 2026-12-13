# ADR-0005: 10-Band PASTIS Cloud Screening, Atomic Checkpointing & Conventional ML Baseline

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Milestone M2 Attempt 1 requires establishing a scientifically rigorous, leakage-free conventional machine learning crop-mapping baseline on PASTIS before TerraMind fine-tuning (M2 Attempt 2). Three architectural decisions were required:
1. How to perform cloud and cloud-shadow observation quality screening on 10-band PASTIS Sentinel-2 L2A time series without Sen2Cor `SCL` or `B01`/`B09`/`B10`.
2. How to make long-running remote experiments resilient to local server restarts and remote runtime disconnections.
3. Which remote runtime (Colab CPU vs. Kaggle batch CPU/GPU) and conventional ML model (Random Forest vs. LightGBM) best satisfy scientific validity and free-tier resource constraints.

## Decision 1: 10-Band Physical + Multi-Temporal Cloud & Cloud-Shadow Screening
- **Why `s2cloudless` is incompatible:** `s2cloudless` requires `B01` (Coastal Aerosol), `B09` (Water Vapor), and `B10` (1375 nm Cirrus), none of which exist in PASTIS (`B02..B12` only). Fabricating missing bands violates scientific integrity.
- **Adopted method (`src/agri_terramind/data/cloud_screening.py`):** Read-only (raw observations never mutated) 10-band spectral + multi-temporal screening:
  - **Nodata:** `all(bands <= 0)`, partial-band Sen2Cor fill `any(band <= -0.10 * 10000)` (`-10000 DN`), or non-finite values.
  - **Snow/ice:** `NDSI > 0.40`, `B03 > 0.20`, `B08 > 0.15`, `B11 < 0.12`.
  - **Thick clouds & bright haze:** High `B02`/RGB brightness, low achromaticity, warm `B11`, low `NDVI`.
  - **Transient cloud shadows:** Spectral darkness (`B08 < 0.18`, `B11 < 0.14`, `RGB < 0.08`) combined with multi-temporal drop relative to each pixel's own clear-sky temporal median (`B08 < 0.55 * med_B08`, `B11 < 0.65 * med_B11`, `med_B08 > 0.12`), suppressing permanent dark surfaces (water, forest). Strict `max_date` guarding ensures the shadow baseline never leaks future acquisitions.
- **Empirical validation:** Across 100 stratified random patches (`600` selected frames), quality-aware selection cut mean invalid pixel fraction from **`19.74%` → `0.36%`** and reduced severely contaminated frames (`>20%` invalid) from **`163/600` → `0/600`**, boosting Validation Fold 4 Macro mIoU by **`+0.0799`** (`0.2679` → `0.3478`, **+29.8% relative**).
- **Normalization discovery:** PASTIS's precomputed `NORM_S2_patch.json` is computed over unscreened cloudy acquisitions (e.g., `B02 mean = 1187 ± 1979 DN`), inflating visible means ~2.5× and std ~6.6× compared to quality-screened train-only reflectance stats (`0.0482 ± 0.0299`, i.e., `482 ± 299 DN`). M2 Attempt 2 should compute train-only stats on quality-screened acquisitions.

## Decision 2: Persistent Atomic Stage-Level Checkpointing (`StageCheckpointManager`)
- Implemented `src/agri_terramind/experiments/checkpoint.py` providing atomic file writes (`os.replace`), SHA-256 artifact checksums, config+code+dataset stage fingerprinting, automatic invalidation on code/data/config changes, corrupt-manifest backup & recovery, and canonical validation-winner model dispatch (`select_validation_winner` / `resolve_model_spec`).
- Verified live on Colab: cold run (`3,825.77 s`) resumed 10/10 verified stages in **`33.21 s`** with zero retraining.

## Decision 3: Runtime Selection (Colab CPU vs. Kaggle Batch) & Baseline Model Selection
| Criterion | **Colab Free Tier CPU (`m2-baseline`)** — *Selected for M2 Attempt 1* | **Kaggle Batch (CPU / T4×2)** — *Recommended for M2 Attempt 2* |
| --- | --- | --- |
| **Cost** | `$0` (`0.00` compute units) | `$0` (`30h/wk` GPU quota) |
| **Auth & Cache** | Authenticated; **202 Bronze files (`1.48 GB`) already cached** (`17.8 s` verify) | OAuth expired (`kaggle auth login` required); `0` cache (`~20 min` Zenodo re-download) |
| **GPU Benefit for RF/LGBM** | N/A (CPU-only RF; stock OpenMP LightGBM) | **None** for `scikit-learn` RF (CPU-only) or stock `pip` LightGBM wheel without custom CUDA/OpenCL build |
| **Resilience** | Mitigated via atomic stage checkpointing + local artifact sync | Native unattended batch execution (ideal for multi-epoch TerraMind PyTorch GPU training) |

- **Model selection strictly on Official Validation (`Fold 4`):**
  - `lightgbm_balanced`: **Val `mIoU = 0.3478`**, `F1 = 0.4562`, `Acc = 71.79%`, `train = 361.3 s`, serialized size **`4.41 MB`**.
  - `random_forest_balanced`: Val `mIoU = 0.3411`, `F1 = 0.4432`, `Acc = 71.86%`, `train = 418.5 s`, serialized size `56.42 MB` (`12.8×` larger, though faster inference `5.37 s` vs `86.71 s`).
  - `lightgbm_standard`: Val `mIoU = 0.3030`, `F1 = 0.3994`, `Acc = 71.25%`.
- **Selected baseline:** **`lightgbm_balanced`** — highest Validation mIoU and Macro F1, fastest balanced training, and compact `4.41 MB` model footprint.

## Consequences
- Establishes an auditable, leakage-free non-AI benchmark (`Official Test Fold 5 mIoU = 0.3712`, `LORO Aggregate mIoU = 0.2167`) that TerraMind fine-tuning in M2 Attempt 2 must beat on identical splits.
- Confirms a **`-0.1545 mIoU`** unseen-region generalization gap (dropping to `0.1066` on `t31tfj`), making LORO evaluation mandatory for M2 Attempt 2.
