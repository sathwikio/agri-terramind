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

## M2 — Cloud Screening, Non-AI Baseline & Controlled TerraMind Fine-Tuning (`v0.4.0-m2-terramind-eval`) — **Complete**
- **M2 Attempt 1 (`v0.3.0-m2-ml-baseline`) — Complete:**
  - Implemented and tested read-only 10-band Sentinel-2 cloud, cloud-shadow, snow, and partial-band `-10000` nodata screening (`src/agri_terramind/data/cloud_screening.py`) with `max_date` temporal guarding; reduced mean invalid pixels from `19.74%` → `0.36%` and boosted Val Fold 4 mIoU by `+0.0799` (`0.2679` → `0.3478`).
  - Expanded PASTIS ingestion 5× to 100 unbiased stratified random patches (`1.64M` pixels, `1,480.51 MiB`, `dataset_fp = ddd61c983805`) with train-only normalization, `Void=19` exclusion, and native-CRS `EPSG:2154` leakage audits.
  - Benchmarked Random Forest vs. LightGBM on Val Fold 4; selected `lightgbm_balanced`, achieving **Official Test Fold 5 `mIoU = 0.3712` (`F1 = 0.4902`, `Acc = 73.33%`)** and **4-fold LORO Aggregate `mIoU = 0.2167` (`F1 = 0.2935`, `Acc = 66.52%`)**.
- **M2 Attempt 2 (`v0.4.0-m2-terramind-eval`, `exp005`) — Complete:**
  - Evaluated `terramind_v1_tiny` and `terramind_v1_small` (10-band `S2L2A`, `224×224` preserving pretrained `pos_emb`, `Void=19` excluded, train-only normalization/weights) against `lightgbm_balanced` on the identical 100-patch PASTIS dataset (`T=6`, `seed=42`).
  - Added acquisition-date `DOYTemporalAttentionFusion` (`+0.0648` Val mIoU over mean pooling; verified monotonic dates with zero leakage) and selective 4-block fine-tuning (`tm_small_ft4_doy_attn_wce`: Val Fold 4 `mIoU = 0.3283`, Official Test Fold 5 `mIoU = 0.3249`, `F1 = 0.4364`, `Acc = 71.89%`, `B-Prec@10m = 0.5936` with coherent `0.71×` boundary density vs. LightGBM refit `B-Prec@10m = 0.5297–0.5395` / `1.67×–1.71×` fragmentation, though TerraMind misses some parcel edges with `BF1@10m = 0.5042` vs `0.6351–0.6410`; 4-fold LORO Aggregate `0.2171` vs `0.2167` = virtual parity within noise).
  - Preserved durable SHA-256-verified weights for both models outside Git (`checkpoints/v0.4.0-m2/`, gitignored) with bit-exact Test Fold 5 restoration & inference parity; expanded automated suite to `39` passing tests (`92%` coverage).

## M3 — System 2 Evidence-Based Agricultural Reasoning & Spatiotemporal Memory (`v0.5.0-m3-system2-reasoning`) — **Complete**
- **M3.1 System 1 Capability-Based Routing (`ADR-0007`):** Unified LightGBM + TerraMind contracts, SHA-256 lineage/fold/LORO guards, Val-Fold-4 capability profiles, explicit `ABSTAINED_CLASS_ID = 255` sentinel, and default `uncertainty_gated_fusion` router.
- **M3.2 Persistent Spatiotemporal Memory (`ADR-0008`):** Versioned DuckDB schema enforcing strict separation of `observed`, `observed_derived`, `ai_estimated`, and schema-ready `simulated` layers, 4-timestamp as-of isolation, synthetic geometry exclusion, GeoParquet 1.1.0 export, and checksummed snapshots with external artifact dependency verification.
- **M3.3 Deterministic System 2 Reasoning (`ADR-0009`):** 5-module deterministic evidence engine (`retrieval`, `uncertainty`, `rules`, `validator`, `renderer`) with 100% citation completeness, provenance-layer purity validation, unsupported spectral diagnosis rejection, and a provider-neutral LLM hook (unconnected).
- **M3.4 Integrated Evaluation (`exp006-m3-system2-reasoning-eval`):** One-shot Test Fold 5 evaluation with official `EPSG:2154` PASTIS patch footprints (`Frozen Router Full mIoU = 0.3531`, `Acc = 75.15%`, `ECE = 0.0616` vs. preserved LightGBM `0.3503`/`73.21%`/`0.0735` and TerraMind `0.3013`/`70.84%`/`0.1155`; Selective `78.4%` cov `mIoU = 0.4358` / `Acc = 82.96%`; `100%` System 2 citation traceability & `100/100` unsupported claim rejection).

## M4 — Physical Simulation Coupling (`v0.6.0-m4-physical-simulation`, `exp007`) — **Complete**
- **M4.1 WOFOST 7.2 / PCSE Coupling (`ADR-0010`):** Pinned optional `sim` dependency (`pcse==6.1.1`), exact IGN `EPSG:2154 → WGS84` projection, SHA-256 verified offline 2019 NASA POWER weather cache (variable-specific `MERRA-2 0.5°×0.625°` / `CERES 1.0°×1.0°` grids), 4 Alsace grain-maize (`patch_40393`) scenarios with verified water-balance closure (`|res| < 1e-6 cm`), DuckDB `simulated_outputs` + daily trajectory JSON persistence for M5, and offline CI execution (`--extra sim`).
- **M4.2 System 2 Simulation Integration & Evaluation (`exp007-m4-wofost-simulation-coupling`):** Extended System 2 reasoning to cite `simulated_output` claims, potential vs. water-limited & sowing/soil sensitivity comparisons, explicit parameter assumptions/limitations, strict historical cutoffs, and `5/5` unsupported diagnostic rejection (`100%` citation traceability, figures, dossiers, validated manifest).

## M5 — Interactive 3D Agricultural Digital Twin (`v1.0.0-agri-terramind`) — **Complete**
- Built deterministic static bundle exporter (`src/agri_terramind/twin/exporter.py`, `385` SHA-256-verified files, zero ground-truth labels) and lightweight `Vite + React 19 + TypeScript + MapLibre GL JS 5` scientific web workspace (`web/`, `DESIGN.md`).
- Delivered `Explorer` (default plain-language) and `Research` (full technical workstation) dual modes sharing identical state over continuous Esri World Imagery + AWS Terrarium 3D DEM, sub-pixel `EPSG:2154 → WGS84` raster draping, dual-axis LAI/NDVI & WOFOST charts, clickable System 2 citations, and verified `As-Of 2019-06-30` causal cutoff isolation (`64 FPS` on MacBook; independent AGY UX acceptance `87/100`, map presentation `95/100`).
