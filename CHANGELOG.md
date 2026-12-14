# Changelog

## 0.1.0 | First Python library release candidate

- Validate GeoTIFF alignment, projected units, band descriptions and masks
  before admitting inputs to an observation cube.
- Normalize CRS failures across environments and validate coordinate inputs.
  Tighten historical PASTIS context to canonical metadata and compatible tiles.
- Package the compact archival fixtures used by the test suite and add Linux
  CI for Python 3.11–3.13, installed-wheel smoke tests and exact coverage.
- Document the API and add standalone synthetic workflows including a
  geographically referenced twin and WOFOST run.
- Stage a disabled Trusted Publishing workflow for independent review.


All notable releases of **TerraDune** are documented in this file based on actual verified Git release tags and archived experiment manifests (`experiments/exp001`–`exp007`).

---

## [v1.0.0-agri-terramind] — 2026-12-13 (Milestone M5 — Complete Research Prototype)
- **Interactive 3D Agricultural Digital Twin (`web/`, `src/agri_terramind/twin/exporter.py`, `DESIGN.md`):**
  - Built deterministic SHA-256 static bundle exporter (`385` files, `9.62 MiB`, `ground_truth_excluded=True`) and `Vite 6 + React 19 + TypeScript 5 + MapLibre GL JS 5` web workspace (`64 FPS` on Apple Silicon MacBook).
  - Implemented `Explorer` (default plain-language) and `Research` (full technical workstation) dual modes sharing identical components, data, and live 3D camera state.
  - Integrated continuous **Esri World Imagery** (undated landscape context, attributed in `NOTICE`), real **AWS Terrarium 3D DEM** (`SRTM / EU-DEM / ALOS`) with flat 2D fallback, custom `patch-tile://` sub-pixel raster draping, dual-axis LAI/NDVI & WOFOST charts, clickable System 2 citations, and verified `As-Of 2019-06-30` causal cutoff isolation.
  - Completed independent AGY UX acceptance review (`87/100` overall, `95/100` map presentation, `94/100` demonstration suitability) and resolved the `As-Of 2019-06-30` inspector state blocker.
- **Testing & CI:** Expanded to `71` Python tests (`93%` coverage) + `4` Vitest frontend tests; added `frontend` CI job.

## [v0.6.0-m4-physical-simulation] — 2026-12-13 (Milestone M4 — Physical Simulation Coupling)
- **WOFOST 7.2 / PCSE Coupling (`src/agri_terramind/simulation/`, `exp007`, `ADR-0010`):**
  - Pinned optional `pcse==6.1.1` dependency (`[project.optional-dependencies] sim`) with EUPL-1.2 and NASA POWER attributions in `NOTICE`.
  - Implemented exact IGN `EPSG:2154 → WGS84` projection, SHA-256 offline NASA POWER 2019 weather cache (variable-specific `MERRA-2 0.5°×0.625°` and `CERES SYN1deg 1.0°×1.0°` grids), and 4 historical 2019 Alsace grain-maize scenarios on `patch_40393` (`8,571.4–11,504.5 kg/ha`, `|WB residual| < 1e-6 cm`, potential-mode soil moisture omitted).
  - Extended System 2 reasoning (`simulated_output` layer) to cite and compare WOFOST scenarios while continuing to reject unsupported yield certification (`100%` citation traceability, `0` rows leaked at `as_of_date="2019-06-30"`).
  - Updated CI to execute offline PCSE simulator integration tests (`69` Python tests, `93%` coverage).

## [v0.5.0-m3-system2-reasoning] — 2026-12-13 (Milestone M3 — Routing, Memory & System 2 Reasoning)
- **System 1 Routing (`src/agri_terramind/perception/`, `ADR-0007`):** Unified LightGBM/TerraMind contracts, SHA-256 lineage/fold/LORO guards, `ABSTAINED_CLASS_ID = 255` sentinel, and Val-Fold-4 calibrated `uncertainty_gated_fusion` router.
- **DuckDB Spatiotemporal Memory (`src/agri_terramind/memory/`, `ADR-0008`):** Strict layer separation (`observed`, `observed_derived`, `ai_estimated`, `simulated`), 4-timestamp as-of isolation, synthetic geometry exclusion, GeoParquet 1.1.0 export, and SHA-256 snapshots.
- **Deterministic System 2 Reasoning (`src/agri_terramind/reasoning/`, `ADR-0009`):** LLM-independent evidence engine (`100%` citation completeness & traceability, `100/100` unsupported diagnostic hypotheses rejected) with unconnected provider-neutral LLM hook.
- **Integrated Test Fold 5 Evaluation (`exp006`):** Frozen router achieved `0.3531` pooled mIoU (`75.15%` acc, `0.0616` ECE) full and `0.4358` mIoU (`82.96%` acc) at `78.4%` selective coverage; `65` Python tests (`92%` coverage).

## [v0.4.0-m2-terramind-eval] — 2026-12-13 (Milestone M2 Attempt 2 — Controlled TerraMind Fine-Tuning)
- Evaluated `TerraMind-1.0-tiny` and `TerraMind-1.0-small` (`224×224`, `Void=19` excluded, `DOYTemporalAttentionFusion`, 4-block fine-tuning) against `LightGBM` on the identical 100-patch PASTIS dataset (`exp005`, `ADR-0006`).
- Recorded Test Fold 5 `mIoU = 0.3249` (`B-Prec@10m = 0.5936`, coherent `0.71×` boundary density) and 4-fold LORO `0.2171` vs. LightGBM `0.2167`; preserved SHA-256 model weights outside Git (`39` Python tests, `92%` coverage).

## [v0.3.0-m2-ml-baseline] — 2026-12-13 (Milestone M2 Attempt 1 — Cloud Screening & ML Baseline)
- Implemented 10-band Sentinel-2 cloud, shadow, snow, and `-10000` nodata screening (`+0.0799` Val Fold 4 mIoU gain, invalid pixels `19.74% → 0.36%`), 100-patch stratified PASTIS subset, atomic stage checkpointing, and `lightgbm_balanced` baseline (`exp004`, `ADR-0005`: Test Fold 5 `mIoU = 0.3712`, LORO `0.2167`).

## [v0.2.0-m1-data-foundation] — 2026-12-13 (Milestone M1 — European Agricultural Data Foundation)
- Built PASTIS Bronze → Silver GeoParquet (`2,433` official `EPSG:2154` rows, `0` overlaps) → Gold native-UTM `10 m` COGs & OGC STAC items (`exp003`, `ADR-0004`).

## [v0.1.0-baseline] — 2026-12-13 (Milestone M0 — Foundation & Verified Baselines)
- Established repository governance, confusion-matrix & spatial-leakage evaluation modules, remote compute CLI workflows, and verified `TerraMind-1.0-tiny` generation (`exp001`) and `TerraMind-1.0-small` multitemporal crop (`exp002`) baselines.
