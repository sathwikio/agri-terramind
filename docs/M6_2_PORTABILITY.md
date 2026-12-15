# M6.2 — Geographic, Dataset, and Model Portability

- **Date:** 2026-12-14
- **Repository:** `https://github.com/sathwikio/terradune`
- **Branch:** `feature/pypi-release` (continuing from M6.1 commit `c2058fc73534d579dbd22082684c1712f3ce5be9`, preserving M6.0 `0ae2bf44b147b9a9df54e6af6a9ce0b7d02c88ac`, `main` @ `d3d62db`, and all release tags)
- **Publication Status:** Not published to PyPI or TestPyPI; not merged into `main`.
- **Updated Library Readiness Score:** **84 / 100** (up from `50 / 100` in M6.0; core packaging, public API, verified provenance gating, global UTM CRS projection, custom taxonomies/bands, and model-independent adapters are complete).

---

## 1. Executive Summary

Milestone **M6.2** decouples TerraDune's reusable scientific core from French PASTIS study-area assumptions while preserving 100% of M0–M6.1 scientific algorithms, French reference outputs, and live digital twin compatibility.

### Key Architectural Upgrades
1. **Explicit Dataset Provenance & Reusable Input Contracts (`src/terradune/contracts.py`):**
   - Added immutable, self-validating contracts: `DatasetProvenance`, `BandSchema` (plus `SENTINEL2_10BAND_SCHEMA`), `CropTaxonomy`, `SatelliteObservationCube`, `CropLabelMask`, and `WeatherTimeSeries`.
   - Isolated PASTIS-specific provenance and taxonomy constructors (`build_pastis_provenance()`, `build_pastis_taxonomy()`) inside `src/terradune/data/pastis.py`.
2. **Strict Verified-Provenance Gating (`src/terradune/reasoning/uncertainty.py`):**
   - Historical French PASTIS M2 LORO benchmark metrics (`exp004`/`exp005`, `0.2167`/`0.2171`, Val Fold 4 `ECE=0.0633`) are **never** inferred from geographic metadata alone (`EPSG:2154` or `tile="t32ulu"`).
   - They are attached **only** when `UncertaintyThresholds.dataset_provenance` carries `verified_benchmark_id == "pastis_france_2018_2019_m2"` (or explicit `include_pastis_historical_context=True`). Unrelated datasets covering France receive `status="not_configured"` with zero PASTIS benchmark leakage.
3. **Global Zero-Dependency CRS Projection & Safe GeoParquet Export (`simulation/weather.py`, `memory/io.py`, `twin/exporter.py`):**
   - Added pure-math WGS84 inverse Transverse Mercator (`utm_to_wgs84`) and an extensible `project_to_wgs84(crs, x, y)` / `register_crs_projector()` registry supporting `EPSG:4326`, `EPSG:2154` (exact IGN Lambert-93 parity), all global WGS84 UTM zones (`EPSG:32601`–`32660` North and `EPSG:32701`–`32760` South), and custom user projectors.
   - Updated `extract_wgs84_quad(..., native_crs="EPSG:2154")` to use `project_to_wgs84`.
   - Fixed `export_layer_geoparquet` to raise `ValueError` on mixed-CRS tables instead of silently labeling them `"EPSG:2154"`.
4. **Configurable Band Mappings & Sentinel-2 PB04.00 Support (`features/spectral.py`, `data/cloud_screening.py`, `models/terramind_config.py`):**
   - Added optional `band_index`, `radiometric_offset` (e.g., `-1000.0` for Sentinel-2 PB04.00+), and `expected_bands` parameters to `scale_s2_reflectance`, `compute_spectral_indices`, and `assess_pixel_quality` without breaking existing 10-band defaults.
   - Made `TerraMindExperimentConfig.band_names` configurable.
5. **Model-Independent Adapters & Extension Registries (`src/terradune/models/adapters.py`, `perception/contracts.py`):**
   - Generalized `ModelFamily` to `str` (preserving `"lightgbm"` and `"terramind"` while enabling `"random_forest"`, `"onnx_vit"`, `"prithvi"`, or custom model families).
   - Extracted `SegmentationModelAdapter` (`Protocol`), `CallableSegmentationAdapter`, and `TabularPixelModelAdapter` (reusable pixel-wise tabular inference extracted from `scripts/run_m2_baseline.py`, zero hard dependency on `lightgbm` or `scikit-learn`).
   - Added lightweight dict-backed registries: `register_model_adapter` / `get_model_adapter` / `list_model_adapters`, `register_dataset_provenance` / `get_dataset_provenance` / `list_dataset_provenances`, and `register_crs_projector`.

---

## 2. Audit of ML Functionality Outside the Package (`scripts/` vs. `src/terradune/`)

| Script | Contents Audited | Decision in M6.2 |
| --- | --- | --- |
| `scripts/run_m2_baseline.py` | Pixel feature matrix assembly, LightGBM/RF batch `predict_proba` with missing-class alignment, Colab stage orchestration, plotting | **Extracted** framework-agnostic batch `predict_proba` + missing-class alignment into `TabularPixelModelAdapter` (`src/terradune/models/adapters.py`). Kept dataset download, Colab stage orchestration, and figure plotting in `scripts/`. |
| `scripts/run_m2_terramind.py` | `PastisTemporalDataset`, `DOYTemporalAttentionFusion`, `TerraMindPastisSegmenter`, `MulticlassSoftDiceLoss`, T4 training loop | **Retained in `scripts/`** for M6.2 (requires `torch` + `terratorch`). Core library remains pure NumPy/DuckDB/PyArrow; users can wrap any PyTorch/TerraTorch/ONNX model via `CallableSegmentationAdapter`. |
| `scripts/run_m3_*`, `scripts/run_m4_*`, `scripts/export_m5_twin_bundle.py`, `scripts/run_pastis_pipeline.py` | Experiment-specific PASTIS/Alsace evaluation runners and CLI wrappers | **Retained in `scripts/`**; all remain backward-compatible via `agri_terramind` alias. |

---

## 3. Documented Extension Mechanism (Future Regions, Datasets, and Models)

1. **Adding a New Geographic CRS / Region:**
   - All WGS84 UTM North (`EPSG:32601`–`32660`) and South (`EPSG:32701`–`32760`) zones plus `EPSG:4326` and `EPSG:2154` work out of the box via `project_to_wgs84(crs, x, y)`.
   - For national or equal-area projections (e.g., `EPSG:5070` CONUS Albers, `EPSG:3035` ETRS89-LAEA), register a projector at runtime: `register_crs_projector("EPSG:5070", fn)`.
2. **Adding a New Agricultural Dataset:**
   - Define a `DatasetProvenance(dataset_id=..., native_crs=..., region=..., verified_benchmark_id=None)`, `BandSchema(...)`, and `CropTaxonomy(...)`, and optionally register via `register_dataset_provenance(prov)`.
   - Wrap arrays in `SatelliteObservationCube` and `CropLabelMask`; pass `dataset_provenance` and `taxonomy` into `UncertaintyThresholds` so System 2 reasoning uses study-specific labels and never inherits French PASTIS metrics.
3. **Adding a New Model Adapter:**
   - Implement `SegmentationModelAdapter` (`predict_cube(cube) -> System1InferenceOutput`), or wrap an existing PyTorch/ONNX/TerraMind function with `CallableSegmentationAdapter` or a fitted sklearn/LightGBM estimator with `TabularPixelModelAdapter`, and optionally register via `register_model_adapter(name, factory)`.

---

## 4. API Changes Summary

- **New module:** `src/terradune/contracts.py` (`PASTIS_M2_BENCHMARK_ID`, `SENTINEL2_10BAND_SCHEMA`, `DatasetProvenance`, `BandSchema`, `CropTaxonomy`, `SatelliteObservationCube`, `CropLabelMask`, `WeatherTimeSeries`).
- **New module:** `src/terradune/models/adapters.py` (`ProbabilityEstimator`, `SegmentationModelAdapter`, `CallableSegmentationAdapter`, `TabularPixelModelAdapter`, `build_adapter_summary`, model & dataset registries).
- **Extended top-level `terradune.__all__`:** Expanded from `51` to **`70` curated symbols** (all new contracts, adapters, registries, and `project_to_wgs84` / `register_crs_projector`).
- **Backward-compatible signature extensions:**
  - `scale_s2_reflectance(..., *, radiometric_offset=0.0, expected_bands=10)`
  - `compute_spectral_indices(..., *, band_index=None)`
  - `assess_pixel_quality(..., *, band_index=None, radiometric_offset=0.0)`
  - `extract_wgs84_quad(..., *, native_crs="EPSG:2154")`
  - `UncertaintyThresholds(..., taxonomy=None, dataset_provenance=None)`
  - `TerraMindExperimentConfig(..., band_names=PASTIS_BAND_NAMES_TERRAMIND)`
  - `ModelFamily = str` (was `Literal["lightgbm", "terramind"]`)
- **Breaking safety improvement:** `export_layer_geoparquet` now raises `ValueError` on mixed-CRS tables instead of silently writing `"EPSG:2154"`.

---

## 5. Distinction: Synthetic Portability Tests vs. Real-World Scientific Validation

> **Important Scientific Boundary:**
> All non-French tests added in `tests/test_portability.py` (US Midwest `EPSG:32614`, Canada Prairies `EPSG:32613`, Brazil Cerrado `EPSG:32722`, India Punjab `EPSG:32643`, 12-band PB04.00 synthetic arrays, and custom 4-class taxonomies) are **synthetic software portability and contract-enforcement tests**. They verify coordinate math, band indexing, schema validation, adapter contracts, and provenance isolation — they do **not** constitute real-world agronomic accuracy, regional generalization, or yield-calibration validation outside the documented French PASTIS 2018–2019 experiments (`exp001`–`exp007`).

Preserved real-world French reference verification:
- Alsace `patch_40393` (`EPSG:2154` `(1026550.2, 6776287.7)`) projects via `project_to_wgs84("EPSG:2154", ...)` to exact `(48.005421, 7.381242)` matching `epsg2154_to_wgs84` and `ADR-0010`.
- All 71 original M0–M5 scientific regression tests (metrics, boundary accuracy, leakage, cloud screening, spectral features, TerraMind config, System 1 routing, DuckDB memory, System 2 reasoning, WOFOST 7.2 simulation, M5 static bundle exporter) pass unchanged.

---

## 6. Remaining Assumptions & Scientific Limitations

1. **M5 Static Bundle Exporter (`terradune.twin.exporter.export_m5_twin_bundle`):** While `extract_wgs84_quad` now accepts any `native_crs`, the top-level `export_m5_twin_bundle()` function still targets the French M5 web bundle (`TILE_REGION_NAMES`, `PASTIS_CLASS_COLORS_RGB`, `default_unit_id="patch_40393"`, Alsace WOFOST disclaimers) to preserve live website compatibility (`https://terradune.vercel.app`).
2. **WOFOST Presets:** `build_alsace_maize_2019_scenarios()` and `EC2`/`EC3` soil presets remain Alsace 2019 historical reconstructions; general international crop/soil presets and weather CSV/ERA5 loaders are deferred to future milestones.
3. **Geospatial File Readers:** Core library operates on validated NumPy cubes (`SatelliteObservationCube`); GeoTIFF/COG/STAC/xarray I/O adapters under an optional `[geo]` extra are deferred.
4. **PyTorch / TerraMind Adapter:** Live GPU fine-tuning/inference remains in `scripts/run_m2_terramind.py` until optional `[terramind]` runtime packaging is prioritized.
5. **Preserved Scientific Limitations (`EVAL.md`):** Single agricultural year in PASTIS, 10-band cirrus/shadow screening limits, rare-class instability, `-0.11` to `-0.15 mIoU` unseen-region LORO drop, unevaluated M3 LORO, uncalibrated WOFOST historical reconstructions, and strict rejection of optical disease/nutrient/drought/yield/boundary overclaiming all remain enforced and documented.

---

## 7. Exact Commands and Recorded Verification Results

### 7.1 Python Lint, Type Check, and Full Regression Suite (82 Tests, 93% Coverage)

```bash
uv run ruff check src tests
uv run mypy src/terradune src/agri_terramind
uv run pytest --cov=src/terradune --cov-report=term-missing
```

```text
All checks passed!
Success: no issues found in 42 source files
........................................................................ [ 87%]
..........                                                               [100%]
TOTAL                                        3872    272    93%
82 passed in 15.03s
```

### 7.2 Distribution Build & Twine Strict Metadata Check

```bash
uv build --out-dir /tmp/terradune_m62_dist
ls -lh /tmp/terradune_m62_dist
uvx twine check --strict /tmp/terradune_m62_dist/*
```

```text
-rw-r--r-- 1 antigravity antigravity 121K Dec 14 22:10 terradune-1.0.0-py3-none-any.whl
-rw-r--r-- 1 antigravity antigravity 134K Dec 14 22:10 terradune-1.0.0.tar.gz
Checking /tmp/terradune_m62_dist/terradune-1.0.0-py3-none-any.whl: PASSED
Checking /tmp/terradune_m62_dist/terradune-1.0.0.tar.gz: PASSED
```

### 7.3 Independent Clean-Environment Wheel Installs (Python 3.11 & 3.12, `CWD=/tmp`)

```text
Python 3.11.18 | terradune=1.0.0 | exports=70
M6.2 clean-env PASS: US=(40.650857, -99.0), BR=(-12.664188, -51.0), FR=(48.005421, 7.381242), unrelated_fr_loro=not_configured
Python 3.12.16 | terradune=1.0.0 | exports=70
M6.2 clean-env PASS: US=(40.650857, -99.0), BR=(-12.664188, -51.0), FR=(48.005421, 7.381242), unrelated_fr_loro=not_configured
```

### 7.4 Frontend Compatibility Verification (`web/`)

```bash
npm ci --silent && npm run typecheck && npm test && npm run build
```

```text
✓ src/guards.test.ts (4 tests) 8ms
Test Files  1 passed (1)
     Tests  4 passed (4)
dist/assets/index-D-V7fFtN.js   1,329.30 kB │ gzip: 369.03 kB
✓ built in 8.51s
```

---

## 8. Release-Readiness Assessment (84 / 100)

| Dimension | M6.0 | M6.2 | Notes |
| --- | ---: | ---: | --- |
| Core Code Quality, Typing & Tests (20) | 18 | **20** | 82/82 tests pass, 93% coverage, `py.typed`, `ruff` & `mypy` green across 42 files, frontend green. |
| Packaging & PyPI Metadata (20) | 8 | **19** | 121 KiB wheel, 134 KiB sdist, Twine strict PASS, `README_PYPI.md` 0 relative links; `-1` pending live TestPyPI upload confirmation. |
| Public API Ergonomics (15) | 5 | **14** | 70 curated exports, `agri_terramind` shim, actionable `[sim]` errors, eager CRS validation. |
| Geographic & Dataset Portability (20) | 7 | **15** | Global UTM N/S + extensible CRS registry, verified provenance gating, custom taxonomies/bands/PB04.00; `-5` for `export_m5_twin_bundle` & WOFOST presets still Alsace-focused. |
| User-Supplied Data & Model Adapters (15) | 5 | **9** | `SatelliteObservationCube`, `CallableSegmentationAdapter`, `TabularPixelModelAdapter`, `WeatherTimeSeries`; `-6` pending optional `[geo]` GeoTIFF/STAC readers & live `[terramind]` adapter. |
| Dependency & License Hygiene (10) | 7 | **7** | Lean 3-package permissive runtime; `[remote]` modularization and `pcse==6.1.1` range check deferred. |
| **TOTAL** | **50** | **84** | **Ready for M6.3 (`[geo]` I/O & general twin exporter) or controlled TestPyPI dry run.** |

---

## 9. Repository Preservation & GitHub Push Status (Reported Separately)

- **GitHub Push Status:** Not pushed from this VM (environment HTTP 403 authorization limitation on `sathwikio/terradune`; no authentication bypass attempted).
- **Checkpoint Commits Added in M6.2:**
  - `002195d` — `feat(m6.2): add provenance/input contracts, strict LORO gating, and global UTM projection`
  - `62cd90f` — `feat(m6.2): add model-independent adapters, registries, and top-level portability API`
  - `80cb5eb` — `test(m6.2): add synthetic portability, verified provenance, and adapter regression tests`
  - *(this commit)* — `docs(m6.2): add M6.2 geographic, dataset, and model portability report`
- **Verified Incremental Git Bundle:** `terradune-m6.2-incremental.bundle` (`main..feature/pypi-release`, verified via `git bundle verify`).
