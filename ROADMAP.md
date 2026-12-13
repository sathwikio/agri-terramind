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

## M2 — Cloud Screening, Non-AI Baseline & Controlled TerraMind Fine-Tuning — **Next**
- Add **cloud and cloud-shadow quality screening** to PASTIS timestep selection (replacing purely chronological quantiles) and support optional `max_date` in-season cutoffs.
- Scale PASTIS ingestion beyond the 20-patch M1 subset to a representative multi-fold training/evaluation set on Kaggle T4×2 (`30h/wk`) or Colab T4, using train-fold-only `NORM_S2_patch.json` statistics.
- Implement a **conventional non-AI baseline** (e.g., LightGBM / Random Forest on multitemporal spectral indices) on identical splits.
- Fine-tune **TerraMind** (`terramind_v1_tiny` / `terramind_v1_small`, 10-band `S2L2A` via `backbone_bands`, frozen vs. unfrozen, class-weighted / Focal / Dice+CE loss) and evaluate on **both** official 5-fold splits (`Train: 1–3`, `Val: 4`, `Test: 5`) and **Leave-One-Region-Out (LORO)** splits across the 4 French tiles.
- Report per-class IoU, macro mIoU, confusion matrices, calibration/uncertainty, and full reproducibility manifests.

## M3 — Multimodal Fusion & Persistent Spatiotemporal Memory
- Integrate Sentinel-1/2, DEM/LiDAR, soil, and weather observations into a versioned parcel-level spatiotemporal store.
- Enforce strict schema separation between observed measurements and AI-generated estimates.

## M4 — Physical Simulation & System 2 Scientific Reasoning
- Couple perception outputs with established crop/hydrology simulation engines.
- Introduce evidence-grounded System 2 reasoning agents that cite data provenance and simulation outputs.

## M5 — Interactive 3D Terrain & Weather-Style Scientific Visualization
- Build interactive 3D field/terrain visualization over verified geospatial products and simulator outputs.
