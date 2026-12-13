# ADR-0008: M3.2 Persistent Spatiotemporal Memory Architecture (DuckDB + GeoParquet)

- **Status:** Accepted (M3.2 — `feat/m3-spatiotemporal-memory`, hardened for M3 integration)
- **Date:** 2026-12-13

## Context

Milestone M3 requires persistent spatiotemporal memory backing M3.3 evidence-based System 2 reasoning and M4 physical simulation coupling while enforcing strict separation between **Observed** satellite measurements, **AI-Estimated** perception outputs, and **Simulated** physical-model outputs ([ADR-0003](0003-scientific-evaluation-and-leakage-gates.md)).

## Key Architectural Decisions

### 1. Storage Engine & Honest Storage Footprint Accounting
- **Engine:** Embedded **DuckDB** (`duckdb>=1.1.0`) + **PyArrow** (`pyarrow>=17.0.0`) for GeoParquet 1.1.0 export. Zero external database server, zero paid cloud infrastructure, deterministic local & CI execution.
- **Raster Artifact References vs. Relational Summaries:** Dense raster arrays (`128×128×10` S2 reflectance, `128×128×19` probability maps) remain in immutable SHA-256-addressed external `.npz`/COG artifacts registered in `artifact_registry`. DuckDB stores relational patch/parcel summaries, spatial metadata, temporal observation records, uncertainty/disagreement metrics, and abstention counts.
- **Measured Storage Footprint (Val Fold 4, 20 patches × 6 dates — reported separately, never conflated):**
  - DuckDB database file: **`5.76 MiB`**
  - External SHA-256 raster artifacts: **`158.18 MiB`**
  - Combined storage footprint: **`163.94 MiB`**

### 2. Geometry Provenance & Synthetic Fixture Isolation (`contracts.py`, `schema.py`, `store.py`)
`spatial_units.boundary_source` explicitly distinguishes four categories via SQL `CHECK` constraint and Python `Literal`:
1. `official_reference_footprint` — official dataset patch footprint geometry (e.g., PASTIS `metadata.geojson`).
2. `reference_parcel_annotation` — reference annotated parcel boundaries (never presented as AI-inferred deployment boundaries).
3. `ai_inferred_geometry` — geometry independently inferred during deployment.
4. `synthetic_test_geometry` — explicitly marked synthetic test/benchmark polygons.

All real-world queries (`query_spatial_units`, `query_observed`, `query_derived_spectral`, `query_ai_estimated`, `query_simulated`) and `export_layer_geoparquet` **exclude `synthetic_test_geometry` by default** (`include_synthetic_geometry=False`). Because PASTIS `metadata.geojson` is not stored locally, the local Val Fold 4 benchmark explicitly marks its synthetic patch polygons as `synthetic_test_geometry`.

### 3. Four-Timestamp Temporal Semantics & Strict As-Of Isolation
Records explicitly distinguish:
1. `acquisition_date` — when the satellite observed the scene.
2. `observation_cutoff_date` — latest evidence date allowed in producing the record (`acquisition_date <= observation_cutoff_date`).
3. `generated_at` — when a derived feature, prediction, or simulation record was generated (`>= observation_cutoff_date`).
4. `available_at` — when the record became available to downstream consumers (`>= acquisition_date` / `observation_cutoff_date`).

All historical `as_of_date` queries enforce `acquisition_date <= as_of_date`, `observation_cutoff_date <= as_of_date`, **and** `substr(available_at, 1, 10) <= as_of_date`, preventing historical queries from silently using records that became available later.

### 4. Dual-Model Prediction Provenance, Abstention & Snapshot Recovery Scope
- `ai_estimated_predictions` enforces `provenance_layer = 'ai_estimated'`, `abstained_sentinel_id = 255` (`ABSTAINED_CLASS_ID`), and for routed multi-model strategies requires `lineage_id`, `secondary_lineage_id`, 64-char `routing_config_sha256`, and both `lightgbm_profile_sha256` & `terramind_profile_sha256` alongside disagreement, JSD, entropy, and abstention metrics.
- `derived_spectral_features` (`provenance_layer = 'observed_derived'`) is separated from raw `observed_measurements` (`provenance_layer = 'observed'`) with foreign-key `source_observation_id` and explicit transformation lineage (`transform_name`, `transform_version`, `transform_params_json`).
- `simulated_outputs` (`provenance_layer = 'simulated'`) is **schema-ready only** for M4 physical simulation engines (zero physical simulation in M3.2).
- **Snapshot Scope:** `create_memory_snapshot()` explicitly marks `self_contained = False` whenever external artifacts are registered, lists every dependency in `external_artifact_dependencies`, and `verify_and_restore_memory_snapshot(..., artifact_root=...)` validates external artifact SHA-256 checksums in addition to DB SHA-256 and per-table content digests. Database-only snapshots are **not** self-contained recovery bundles.

## Measured M3.2 Validation Fold 4 Benchmark (`m3_2_memory_eval.json`)
- **Rows:** `20` `spatial_units` (`synthetic_test_geometry`), `120` `observed_measurements`, `120` `derived_spectral_features`, `20` `ai_estimated_predictions` (all preserving `abstained_sentinel_id = 255`), `0` `simulated_outputs`.
- **Storage:** DuckDB `5.76 MiB` + external rasters `158.18 MiB` = combined `163.94 MiB`.
- **Snapshot Verification:** Restored DB + both external artifact dependencies verified live by SHA-256.
