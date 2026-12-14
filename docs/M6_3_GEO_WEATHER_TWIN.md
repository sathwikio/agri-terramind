# M6.3 — Region-Independent Geospatial I/O, Weather Loaders & Generalized Twin Exporter

- **Date:** 2026-12-14
- **Repository:** `https://github.com/sathwikio/terradune`
- **Branch:** `feature/pypi-release` (continuing from M6.2 commit `9296ebb166604902742811663d88800777635583`, preserving `main` @ `d3d62db` and all release tags)
- **Publication Status:** Not published to PyPI or TestPyPI; not merged into `main`.
- **Updated Library Readiness Score:** **91 / 100** (up from `50 / 100` in M6.0 and `84 / 100` in M6.2).

---

## 1. Executive Summary

Milestone **M6.3** closes the remaining geospatial I/O, weather ingestion, and digital-twin portability gaps while keeping TerraDune's core runtime strictly limited to three permissive packages (`duckdb`, `numpy`, `pyarrow`) and preserving 100% backward compatibility with the French M5 live digital twin (`https://terradune.vercel.app`).

### Key Capabilities Delivered
1. **Optional `[geo]` Extra & GeoTIFF/COG Ingestion (`src/terradune/data/geotiff.py`, `pyproject.toml`):**
   - Added `geo = ["pyproj>=3.6.0", "rasterio>=1.4.0"]` optional dependency group.
   - Implemented `load_geotiff_observation_cube(...)` guarded via `require_optional_module("rasterio", extra="geo", ...)` — extracts CRS, integer EPSG, affine transform, extent, pixel resolution, and multi-date `(T, C, H, W)` arrays into a validated `SatelliteObservationCube`, rejecting missing CRS, band count mismatches, CRS mismatches, and shape mismatches.
   - Added optional `pyproj` fallback inside `project_to_wgs84(crs, x, y)` for arbitrary non-UTM/non-Lambert-93 projections (e.g., `EPSG:5070`, `EPSG:3035`) while keeping `EPSG:4326`, `EPSG:2154`, and all global WGS84 UTM zones (`EPSG:32601`–`32660`, `EPSG:32701`–`32760`) zero-dependency.
2. **Zero-Dependency Daily Weather CSV Loader (`src/terradune/simulation/weather.py`):**
   - Implemented `load_weather_csv(...)` using Python stdlib `csv` to load station or gridded CSV weather into a validated `WeatherTimeSeries`, which converts directly to a `WeatherCacheBundle` for offline WOFOST 7.2 execution (`run_wofost_scenario`) at any global `(latitude, longitude)`.
3. **Region-Independent Digital Twin Exporter (`src/terradune/twin/exporter.py`):**
   - Added `export_twin_bundle(...)` supporting arbitrary `native_crs`, custom `class_names`, custom `class_colors_rgb`, custom `region_names`, configurable `default_unit_id`, optional `cutoff_date`, custom `disclaimers`, and provenance-aware `UncertaintyThresholds`.
   - Retained `export_m5_twin_bundle(...)` as a thin backward-compatible wrapper preserving exact French M5 defaults and live website schema (`epsg2154_centroid` emitted only when `native_crs == "EPSG:2154"`).
   - Expanded curated top-level `terradune.__all__` to **`73` symbols**.

---

## 2. Distinction: Synthetic Portability Verification vs. Real-World Scientific Validation

> **Scientific Boundary:**
> All non-French M6.3 tests (`tests/test_m6_3_geo_weather_twin.py` — synthetic 2025 US Iowa weather CSV + WOFOST 7.2 run, stubbed `EPSG:32614` GeoTIFF cube loading, and synthetic Canada Prairies `EPSG:32613` twin bundle export) verify **software portability, numerical stability, and zero French benchmark leakage**. They do **not** represent real-world agronomic calibration or regional generalization validation outside the documented French PASTIS 2018–2019 experiments (`EVAL.md`).

---

## 3. Exact Commands and Recorded Verification Results

### 3.1 Lint, Type Check, and Full Regression Suite (85 Tests, 93% Coverage)

```bash
uv run ruff check src tests
uv run mypy src/terradune src/agri_terramind
uv run pytest --cov=src/terradune --cov-report=term-missing
```

```text
All checks passed!
Success: no issues found in 43 source files
........................................................................ [ 84%]
.............                                                            [100%]
TOTAL                                        3977    279    93%
85 passed in 15.32s
```

Module highlights: `src/terradune/data/geotiff.py` (**100%**), `src/terradune/twin/exporter.py` (**97%**), `src/terradune/reasoning/uncertainty.py` (**98%**), `src/terradune/__init__.py` (**100%**).

### 3.2 Distribution Build & Twine Strict Metadata Check

```bash
uv build --out-dir /tmp/terradune_m63_dist
ls -lh /tmp/terradune_m63_dist
uvx twine check --strict /tmp/terradune_m63_dist/*
```

```text
-rw-r--r-- 1 antigravity antigravity 124K Dec 14 22:41 terradune-1.0.0-py3-none-any.whl
-rw-r--r-- 1 antigravity antigravity 140K Dec 14 22:41 terradune-1.0.0.tar.gz
Checking /tmp/terradune_m63_dist/terradune-1.0.0-py3-none-any.whl: PASSED
Checking /tmp/terradune_m63_dist/terradune-1.0.0.tar.gz: PASSED
```

### 3.3 Clean-Environment Wheel Installs Outside Repository (Python 3.11 & 3.12, `CWD=/tmp`)

```text
Python 3.11.18 | terradune=1.0.0 | exports=73
M6.3 clean-env PASS: [geo] guard + CSV weather loader + export_twin_bundle ready
Python 3.12.16 | terradune=1.0.0 | exports=73
M6.3 clean-env PASS: [geo] guard + CSV weather loader + export_twin_bundle ready
```

### 3.4 Frontend Compatibility (`web/`)

```bash
npm run typecheck && npm test && npm run build
```

```text
✓ src/guards.test.ts (4 tests) 8ms
Test Files  1 passed (1)
     Tests  4 passed (4)
dist/assets/index-D-V7fFtN.js   1,329.30 kB │ gzip: 369.03 kB
✓ built in 7.27s
```

---

## 4. Updated Release-Readiness Assessment (`91 / 100`)

| Dimension | M6.0 | M6.2 | M6.3 | Notes |
| --- | ---: | ---: | ---: | --- |
| Core Code Quality, Typing & Tests (20) | 18 | 20 | **20** | 85/85 tests pass, 93% coverage, `ruff` & `mypy` green across 43 files, frontend green. |
| Packaging & PyPI Metadata (20) | 8 | 19 | **19** | 124 KiB wheel, 140 KiB sdist, Twine strict PASS; `-1` pending live TestPyPI dry run. |
| Public API Ergonomics (15) | 5 | 14 | **15** | 73 curated exports, `agri_terramind` shim, actionable `[sim]` & `[geo]` guards, eager CRS validation. |
| Geographic & Dataset Portability (20) | 7 | 15 | **19** | Global UTM N/S + `pyproj` fallback, verified provenance gating, region-independent `export_twin_bundle`, CSV weather + non-French WOFOST verified. |
| User-Supplied Data & Model Adapters (15) | 5 | 9 | **11** | Added `load_geotiff_observation_cube` (`[geo]`) and `load_weather_csv`; `-4` pending optional `[terramind]` live PyTorch inference adapter. |
| Dependency & License Hygiene (10) | 7 | 7 | **7** | Lean 3-package permissive runtime + `[geo]` extra; `pcse==6.1.1` range check & `[remote]` cleanup deferred to M6.4. |
| **TOTAL** | **50** | **84** | **91** | **Ready for M6.4 (docs/examples/dependency cleanup) and M6.5 (TestPyPI → PyPI).** |

---

## 5. Checkpoint Commits & Persistent Google Drive Backup

- **M6.3 Checkpoint Commits on `feature/pypi-release`:**
  1. `7b0e0da` — `feat(m6.3): add [geo] GeoTIFF loader, CSV weather loader, and region-independent twin exporter`
  2. `93959ef` — `test(m6.3): add synthetic tests for CSV weather WOFOST, [geo] loader, and twin export`
  3. *(this commit)* — `docs(m6.3): add M6.3 geospatial I/O, weather loader, and twin exporter report`
- **Persistent Backup:** Incremental Git bundle `terradune-m6.3-incremental.bundle` (`main..feature/pypi-release`), `M6_3_GEO_WEATHER_TWIN.md`, and `BACKUP_SHA256SUMS_M63.txt` uploaded to private Google Drive folder `1VTc4ztaxMbu8vXdk_qieahC7Cs2vT_sR` and verified via round-trip download, SHA-256 comparison, and `git bundle verify`.
