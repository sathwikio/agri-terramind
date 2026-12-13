# ADR-0004: European Agricultural Dataset Selection — PASTIS (Bounded Stratified Subset)

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Milestone M1 requires an open European agricultural dataset with verified licensing, native projected CRS geometry, multitemporal satellite observations, spatially independent splits, and direct compatibility with TerraMind (`S2L2A`) within free cloud compute limits.

## Official Dataset Comparison

| Criterion | **PASTIS** (Zenodo `5012942`) | **PASTIS-R** (Zenodo `5735646`) | **EuroCrops** (`maja601/EuroCrops`) | **EuroCropsML** (Zenodo `10629610`) |
| --- | --- | --- | --- | --- |
| **License** | **CC-BY-4.0** (permissive) | **CC-BY-4.0** (permissive) | **CC-BY-SA-4.0** (share-alike) | **CC-BY-SA-4.0** (share-alike) |
| **Download Size** | `28.76 GB` (`PASTIS.zip`; HTTP Range 206 supported) | `53.70 GB` (`PASTIS-R.zip`) | Vector shapefiles/GPKG per country (no imagery) | `4.44 GB` (`raw_data` + `preprocess` + `split`) |
| **Format** | `.npy` `(T, 10, 128, 128)` + `metadata.geojson` (`EPSG:2154`) | S2 + S1 `.npy` + `metadata.geojson` | Vector parcel polygons (GeoPackage/Shapefile) | Pixel-set / parcel time series (not 2D dense raster patches) |
| **Geography** | 4 French metropolitan regions (`t30uxv`, `t31tfm`, `t31tfj`, `t32ulu`, ~4,000 km²) | Same 4 French regions | 16+ EU countries | Estonia, Latvia, Portugal |
| **Temporal Coverage** | Sept 2018 – Nov 2019 (`38–61` S2 dates/patch; single growing season) | Same + ~70 S1 asc/desc dates | Multi-year declarations (varies by country) | 2021 growing season |
| **Spatial Resolution** | `10 m` Sentinel-2 L2A (`128 × 128` = `1.28 km` patch) | `10 m` S2 + S1 | Parcel polygons | Parcel-aggregated S2 |
| **Classes** | 18 crop types + background + void (panoptic + semantic) | Same | HCATv2 harmonized crop taxonomy | 176 HCAT classes |
| **TerraMind Compatibility** | **Direct (`S2L2A` 10 bands, dense 2D raster time series)** | Direct (`S2L2A` + `S1RTC`), 2× storage | Requires external Sentinel-2 ingestion | Parcel-level time series; requires custom rasterization for ViT |
| **Free Compute Fit** | **Excellent** via HTTP Range bounded subset (~250 MB) | Heavy (`53.7 GB`) | Medium (needs imagery pipeline) | Good (`4.4 GB`) |

## Decision
Select **PASTIS (`DOI: 10.5281/zenodo.5012942`, `CC-BY-4.0`)** as our M1 European agricultural data engineering foundation, using a **bounded, deterministically stratified 20-patch subset** (1 patch per `(Fold, TILE)` across all 5 official folds and all 4 French regions, extracted via Zenodo HTTP Range requests) alongside the full 2,433-patch `metadata.geojson` for complete spatial leakage auditing.

## Consequences
- **Permissive licensing:** `CC-BY-4.0` avoids share-alike obligations while maintaining clear attribution.
- **Direct TerraMind alignment:** 10 Sentinel-2 L2A bands map cleanly to TerraMind `S2L2A` band names, and 3 phenological timesteps (early/mid/late season) align with TerraMind's temporal wrapper (`backbone_temporal_n_timestamps=3`).
- **Explicit temporal limitation:** PASTIS spans a single agricultural year (2018–2019), so **cross-year temporal holdout is not supported**; M1 validates spatially independent 5-fold splits (`Train: Folds 1–3`, `Val: Fold 4`, `Test: Fold 5`), and multi-year temporal holdouts are deferred until multi-season European data is added.
- **Clean upgrade path:** PASTIS-R (Sentinel-1 radar) shares the exact same patch IDs and `metadata.geojson` schema, allowing zero-rewrite multimodal expansion in M3.
