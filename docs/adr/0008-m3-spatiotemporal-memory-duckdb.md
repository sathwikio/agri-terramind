# ADR-0008: M3.2 Persistent Spatiotemporal Memory Architecture (DuckDB + GeoParquet)

- **Status:** Accepted (M3.2 — `feat/m3-spatiotemporal-memory`, staged for M3 integration)
- **Date:** 2026-12-13

## Context

Milestone M3 requires persistent spatiotemporal memory backing M3.3 evidence-based System 2 reasoning and M4 physical simulation coupling while enforcing strict separation between **Observed** satellite measurements, **AI-Estimated** perception outputs, and **Simulated** physical-model outputs ([ADR-0003](0003-scientific-evaluation-and-leakage-gates.md)).

## Key Architectural Decisions

### 1. Storage Engine & Raster Artifact Reference Pattern
- **Engine:** Embedded **DuckDB** (`duckdb>=1.1.0`, local file-backed) with **PyArrow** (`pyarrow>=17.0.0`) for **GeoParquet 1.1.0** export. Zero external database server, zero paid cloud infrastructure, deterministic local & CI execution.
- **No Per-Pixel DB Duplication:** Dense raster arrays (`128×128×10` S2 reflectance, `128×128×19` probability maps) remain in immutable SHA-256-addressed external `.npz`/COG artifacts registered in `artifact_registry`. DuckDB stores relational patch/parcel summaries, spatial metadata, temporal observation records, uncertainty/disagreement metrics, and abstention counts.
- **Measured Storage Efficiency (Val Fold 4, 20 patches × 6 dates):** DuckDB file = **`5.76 MiB`** vs. external raster artifacts = **`158.18 MiB`** (**`27.45×`** avoided per-pixel duplication).

### 2. Versioned Schema & Strict Provenance Separation (`src/agri_terramind/memory/`)
Enforced at **both** the DuckDB SQL layer (`CHECK` + `FOREIGN KEY` constraints) and Python typed ingestion contracts (`contracts.py`, `store.py`):
- `schema_migrations`: versioned DDL migrations (`SCHEMA_VERSION = 1`) with SHA-256 checksum verification.
- `artifact_registry`: immutable SHA-256 external raster/bundle references tagged by `provenance_layer`. Cross-layer artifact references are rejected.
- `spatial_units`: stable patch/parcel identifiers preserving `native_crs` (`EPSG:2154`), `utm_epsg`, `resolution_m`, `affine_a..f`, `minx..maxy`, `geometry_wkt`, and explicit `boundary_source` (`pastis_reference_annotation` vs. `inferred_deployment` — preventing PASTIS ground-truth parcel boundaries from being presented as independently inferred deployment outputs).
- `model_lineage_registry`: immutable System 1 `ModelLineage` + `routing_config_sha256` references.
- `observed_measurements` (`CHECK (provenance_layer = 'observed')`): raw Sentinel-2 reflectance band summaries, quality fractions, acquisition dates, observation cutoffs (`acquisition_date <= observation_cutoff_date`), and displacement days.
- `derived_spectral_features` (`CHECK (provenance_layer = 'observed_derived')`): derived vegetation/moisture/soil indices (`NDVI`, `NDWI`, `NDMI`, `EVI`, `NDRE1`, `NBR`, `BSI`) explicitly separated from raw observations with foreign-key lineage (`source_observation_id`, `transform_name`, `transform_version`, `transform_params_json`).
- `ai_estimated_predictions` (`CHECK (provenance_layer = 'ai_estimated')`, `CHECK (abstained_sentinel_id = 255)`): System 1 routed predictions preserving explicit `ABSTAINED_CLASS_ID = 255` pixel counts, inter-model disagreement/JSD, predictive entropy, and lineage fold-leakage guards.
- `simulated_outputs` (`CHECK (provenance_layer = 'simulated')`): **schema-ready only** for M4 physical simulators (e.g., WOFOST/PCSE, SWAT) with causal forcing cutoff checks. Zero physical simulation implemented in M3.2.

### 3. Transactionality, Idempotency, As-Of Queries & Snapshots
- **Transactions & Idempotency:** Explicit `store.transaction()` context manager with automatic `ROLLBACK` on error. Deterministic content-addressed IDs (`compute_evidence_id`) and `payload_sha256` provide idempotent replay (`"duplicate_identical"`) while rejecting conflicting duplicates.
- **Strict As-Of Queries:** `query_observed`, `query_derived_spectral`, `query_ai_estimated`, and `query_simulated` enforce `as_of_date` cutoffs with deterministic `ORDER BY` clauses to prevent future-data leakage.
- **GeoParquet & Checksummed Snapshots:** `export_layer_geoparquet()` writes ZSTD GeoParquet 1.1.0 with `geo` (CRS, WKT, bbox) and `agri_terramind_provenance` metadata; `create_memory_snapshot()` and `verify_and_restore_memory_snapshot()` verify SHA-256, row counts, and per-table content digests.

## Measured M3.2 Validation Fold 4 Benchmark (`m3_2_memory_eval.json`)
- **Rows:** `20` `spatial_units`, `120` `observed_measurements`, `120` `derived_spectral_features`, `20` `ai_estimated_predictions`, `0` `simulated_outputs`.
- **Latencies:** Full Val Fold 4 ingestion `229.22 ms`; spatial query `0.529 ms`; observed as-of query `0.578 ms`; AI-estimated query `0.874 ms`; snapshot create `8.76 ms`; snapshot verify & restore `12.72 ms`.
- **GeoParquet Exports:** `observed` (`29.3 KB`), `observed_derived` (`27.0 KB`), `ai_estimated` (`37.2 KB`) — all round-trip verified.

## Remaining Limitations
- Patch footprints in the local Val Fold 4 integration benchmark use deterministic `1280 m × 1280 m` EPSG:2154 patch polygons derived from `ID_PATCH` because full `metadata.geojson` parcel polygons remain in remote/Bronze storage; M3.4/M4 parcel-level ingestion will attach exact `metadata.geojson` geometries directly into `spatial_units`.
- `simulated_outputs` is schema-ready and tested at the contract level only; physical simulation coupling is deferred to M4.
