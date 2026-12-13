# Roadmap

## M0 — Foundation & Verified Baselines (`v0.1.0-baseline`) — **Complete**
- Validate remote GPU/CPU compute (Colab T4, Kaggle T4×2, GCP `e2-standard-2`).
- Run and archive `TerraMind-1.0-tiny` any-to-any generation baseline (`exp001`).
- Run and archive `TerraMind-1.0-small` 3-epoch multitemporal crop baseline + leakage audit (`exp002`).
- Establish `agri-terramind` private repo, `sathwikio/terramind` public contribution fork, CI, tests, ADRs, and evaluation governance.

## M1 — European Agricultural Data Foundation (`v0.2.0-m1-data-foundation`) — **Complete**
- Selected and documented **PASTIS** (`DOI: 10.5281/zenodo.5012942`, `CC-BY-4.0`) in ADR-0004.
- Built and verified the Bronze→Silver→Gold pipeline (`src/agri_terramind/data/pastis.py`, `scripts/run_pastis_pipeline.py`) with atomic writes, SHA-256 corrupt-file recovery, `NORM_S2_patch.json` ingestion, Silver GeoParquet (`2,433` rows in `EPSG:2154`), `80/80` validated native-UTM `10.0 m` Gold COGs, and `20` validated OGC STAC Items (`proj` + `sci` extensions).
- Audited all `2,433` official PASTIS patches in `EPSG:2154` (`0` geometric overlaps, min inter-split centroid distance `2,557.23 m`).

## M2 — Cloud Screening, Non-AI Baseline & Controlled TerraMind Fine-Tuning — **In Progress**
- **M2 Attempt 1 (`v0.3.0-m2-ml-baseline`) — Complete:**
  - Implemented and tested read-only 10-band Sentinel-2 cloud, cloud-shadow, snow, and partial-band `-10000` nodata screening (`src/agri_terramind/data/cloud_screening.py`) with `max_date` temporal guarding; reduced mean invalid pixels from `19.74%` → `0.36%` and boosted Val Fold 4 mIoU by `+0.0799` (`0.2679` → `0.3478`). Documented 60-day temporal displacement risk (`t31tfj` Patch `20246`) and lack of `B10`/ground-truth cloud masks.
  - Expanded PASTIS ingestion 5× to 100 unbiased stratified random patches (`1.64M` pixels, `1,480.51 MiB`, `dataset_fp = ddd61c983805`) with train-only normalization, `Void=19` exclusion, and native-CRS `EPSG:2154` leakage audits.
  - Built persistent atomic stage checkpointing & canonical validation-winner dispatch (`src/agri_terramind/experiments/checkpoint.py`), verified live (`33.21 s` full 10-stage resume while VM is active; off-VM sync required for durability across Colab termination).
  - Benchmarked Random Forest vs. LightGBM on Val Fold 4; selected `lightgbm_balanced`, achieving **Official Test Fold 5 `mIoU = 0.3712` (`F1 = 0.4902`, `Acc = 73.33%`)** and **4-fold LORO Aggregate `mIoU = 0.2167` (`F1 = 0.2935`, `Acc = 66.52%`)**.
- **M2 Attempt 2 (Next — Controlled TerraMind Fine-Tuning):**
  - Compare **TerraMind** (`terramind_v1_tiny` / `terramind_v1_small`, 10-band `S2L2A` via `backbone_bands`) against `lightgbm_balanced` on the **identical 100-patch dataset** (`dataset_fp = ddd61c983805`), identical official 5-fold + 4-fold LORO splits, and identical metric definitions (`Void=19` excluded) first.
  - Select models strictly on Validation `Fold 4` (never tune against Test `Fold 5`); evaluate crop boundary accuracy, rare-class performance, and LORO generalization.
  - Repeat conventional ML benchmarks if the dataset expands beyond 100 patches, and use persistent checkpointing with off-VM sync for all expensive runs.

## M3 — Multimodal Fusion & Persistent Spatiotemporal Memory
- Integrate Sentinel-1/2, DEM/LiDAR, soil, and weather observations into a versioned parcel-level spatiotemporal store.
- Enforce strict schema separation between observed measurements and AI-generated estimates.

## M4 — Physical Simulation & System 2 Scientific Reasoning
- Couple perception outputs with established crop/hydrology simulation engines.
- Introduce evidence-grounded System 2 reasoning agents that cite data provenance and simulation outputs.

## M5 — Interactive 3D Terrain & Weather-Style Scientific Visualization
- Build interactive 3D field/terrain visualization over verified geospatial products and simulator outputs.
