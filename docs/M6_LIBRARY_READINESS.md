# M6.0 — TerraDune Python Library Readiness Audit

- **Audit Date:** 2026-12-14
- **Repository:** `https://github.com/sathwikio/terradune`
- **Audited Base Commit:** `d3d62db` (`main`, post-`v1.0.0-agri-terramind` TerraDune branding pass)
- **Audit Branch:** `feature/pypi-release`
- **Current Package Metadata:** `agri-terramind==1.0.0` (import name `agri_terramind`, `requires-python >= 3.11`, `Apache-2.0`)
- **Overall Library Readiness Score:** **50 / 100** (*Strong, well-tested scientific core; not yet ready for general-purpose PyPI publication*)

---

## 1. Executive Summary

TerraDune (`v1.0.0-agri-terramind`) has an unusually disciplined research codebase: `src/agri_terramind/` contains 38 well-typed Python modules (`3,439` statements), passes `ruff` and `mypy` with zero errors, achieves **93% test coverage** across **71 passing tests**, and installs cleanly from a **115 KiB** wheel into an isolated Python environment with only three permissive runtime dependencies (`duckdb`, `numpy`, `pyarrow`). Crucially, **zero modules in `src/agri_terramind/` hardcode repository-relative file paths** (`checkpoints/`, `experiments/`, `data/`).

However, TerraDune is currently structured as a **French PASTIS research prototype** rather than a general-purpose, independently installable open-source library:

1. **Packaging & PyPI Blockers:** The source distribution (`agri_terramind-1.0.0.tar.gz`) is **60 MiB** (197 files) because Hatchling bundles `experiments/` plots, `docs/media/`, `docs/design/`, `web/`, and `uv.lock`. `pyproject.toml` still uses the pre-rebrand name `agri-terramind`, lacks `[project.urls]`, `classifiers`, `keywords`, and a PEP 561 `py.typed` marker, and its `README.md` contains **7 relative image paths** and **17 relative links** that will render broken on PyPI.
2. **No Top-Level Public API or Packaged Inference Runtime:** `agri_terramind/__init__.py` exports **zero** public symbols (only `__version__`), while 171 symbols are scattered across 10 subpackages. All actual model training and inference code (LightGBM, RandomForest, PyTorch/TerraTorch `DOYTemporalAttentionFusion`, TerraMind inference) lives in `scripts/` rather than `src/agri_terramind/`, so external users cannot run model inference on their own satellite imagery out of the box.
3. **French Study-Area & PASTIS Coupling:** Multiple core modules default to or hardcode French Lambert-93 (`EPSG:2154`), the 19-class PASTIS crop taxonomy, the 4 French Sentinel-2 tiles (`t30uxv`, `t31tfj`, `t31tfm`, `t32ulu`), Alsace `patch_40393`, and TerraDune's internal M2 LORO benchmark numbers.

No code refactoring or PyPI publication was performed in M6.0. This audit establishes the evidence baseline, release blockers, minimal public API proposal, and phased milestones (`M6.1`–`M6.5`) required to ship a clean, region-independent open-source Python library while preserving all existing scientific results, tags, and live digital twin functionality.

---

## 2. Current Package Inventory

### 2.1 Packaged Python Modules (`src/agri_terramind/`)

Total: **38 `.py` files**, **3,439 executable statements**, **171 subpackage `__all__` exports**, **0 top-level exports** in `src/agri_terramind/__init__.py`.

| Subpackage | Files | Stmts | Cov | External Imports | `__all__` Exports | Portability & Coupling Assessment |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `agri_terramind` (`__init__.py`) | 1 | 1 | 100% | None | 0 | Exports only `__version__ = "1.0.0"`. No public facade; no `py.typed`. |
| `data/` (`cloud_screening.py`, `pastis.py`) | 3 | 346 | 93% | `numpy` | 27 | `cloud_screening.py` is portable for any 10-band S2L2A `(T,10,H,W)` array (with documented sensor limitations). `pastis.py` is PASTIS/France-specific (`EPSG:2154`, 4 tiles, 20 classes, Zenodo DOI). |
| `eval/` (`metrics.py`, `boundary.py`, `leakage.py`) | 4 | 246 | 92% | `numpy` | 13 | **Highly reusable & portable.** Pure NumPy confusion matrix, mIoU/F1/Acc, boundary precision/recall/F1/IoU, bootstrap CI, and native-CRS spatial leakage audit. |
| `experiments/` (`checkpoint.py`, `manifest.py`) | 3 | 135 | 90% | stdlib only | 7 | **Highly reusable & portable.** Atomic SHA-256 stage checkpointing, manifest validation, and validation-winner selection. |
| `features/` (`spectral.py`) | 3 | 126 | 93% | `numpy` | 10 | **Portable for 10-band S2L2A** (NDVI, NDWI, NDRE, EVI, SAVI, GCVI, MSAVI; train-only channel normalization; multitemporal pixel feature extraction), though band order uses `PASTIS_BAND_INDEX`. |
| `memory/` (`contracts.py`, `schema.py`, `store.py`, `io.py`) | 5 | 726 | 92% | `duckdb`, `pyarrow`, `numpy` | 24 | **Core engine is portable** (4-layer epistemic separation, causal `as_of_date` queries, SHA-256 snapshots, GeoParquet 1.1.0 export). Minor coupling: `io.py` falls back to `"EPSG:2154"` when multiple CRSs appear; `contracts.py` imports `ABSTAINED_CLASS_ID=255`. |
| `models/` (`terramind_config.py`) | 2 | 152 | 87% | `numpy` | 7 | Pure NumPy config/DOY/class-weight/bundle-checksum helpers only. **Contains no PyTorch/TerraTorch/LightGBM model or inference code.** Defaults to PASTIS 10 bands, 19 classes, `Void=19`. |
| `perception/` (`contracts.py`, `lineage.py`, `calibration.py`, `router.py`) | 5 | 737 | 92% | `numpy` | 38 | **High-value reusable routing & calibration engine** (dual-model fusion, JSD, predictive entropy, ECE, `ABSTAINED_CLASS_ID=255`). Defaults to `EPSG:2154`, `PASTIS_SUPERVISED_CLASS_NAMES`, and exports PASTIS-specific lineage constants (`PASTIS_REGIONS`, `EXP004_BRONZE_MANIFEST_SHA256`). |
| `reasoning/` (`contracts.py`, `retrieval.py`, `uncertainty.py`, `rules.py`, `validator.py`, `renderer.py`) | 7 | 407 | 96% | stdlib only | 18 | **High-value deterministic evidence & citation validator.** Coupled to PASTIS in `uncertainty.py` (hardcoded `HISTORICAL_M2_LORO_BY_TILE` for 4 French tiles & `exp004`/`exp005` mIoU, hardcoded rare class names) and `rules.py` (`PASTIS_SUPERVISED_CLASS_NAMES`, PASTIS-specific caveat strings). |
| `simulation/` (`contracts.py`, `weather.py`, `wofost_runner.py`) | 4 | 327 | 91% | `pcse` (lazy) | 18 | `run_wofost_scenario`, `verify_trajectory_sanity`, and `persist_simulation_to_memory` accept arbitrary `WofostScenarioSpec` & `WeatherCacheBundle`. However, `weather.py` only includes `epsg2154_to_wgs84` (French Lambert-93) and NASA POWER via PCSE; `wofost_runner.py` only ships `build_alsace_maize_2019_scenarios()` and `EC2`/`EC3` soil presets. |
| `twin/` (`exporter.py`) | 2 | 236 | 96% | `numpy` | 9 | **Heavily coupled to M5 France demo:** hardcodes `epsg2154_to_wgs84`, `TILE_REGION_NAMES` (4 French regions), `PASTIS_CLASS_COLORS_RGB` (19 classes), `default_unit_id="patch_40393"`, cutoff date `2019-06-30`, and Alsace WOFOST disclaimer text. |

### 2.2 Non-Packaged Repository Assets (`scripts/`, `tests/`, `web/`, `experiments/`, `docs/`)

- **`scripts/` (17 files, ~7,200 LOC):** Contains all executable workflows and **all actual ML training/inference implementations** (`run_pastis_pipeline.py`, `run_m2_baseline.py`, `run_m2_terramind.py`, `preserve_and_verify_m2_models.py`, `run_m3_*`, `run_m4_*`, `export_m5_twin_bundle.py`, `prepare_kaggle_*`, `smoke_test_terramind.py`). Not included in the wheel and not exposed as console entry points.
- **`tests/` (15 files, 71 tests):** Offline unit and integration regression suite covering M0–M5 (`test_metrics.py`, `test_boundary_metrics.py`, `test_leakage.py`, `test_manifests.py`, `test_checkpointing.py`, `test_pastis_pipeline.py`, `test_cloud_screening.py`, `test_spectral_features.py`, `test_terramind_config.py`, `test_system1_routing.py`, `test_spatiotemporal_memory.py`, `test_system2_reasoning.py`, `test_m3_integrated_pipeline.py`, `test_wofost_simulation.py`, `test_m5_twin_exporter.py`).
- **`web/`:** Standalone Vite + React 19 + TypeScript + MapLibre GL JS 5 3D digital twin frontend (`4` Vitest tests, deployed at `https://terradune.vercel.app`). Should remain outside the Python library wheel/sdist.
- **`experiments/` & `docs/`:** `exp001`–`exp007` manifests, metrics, dossiers, figures, 10 ADRs (`docs/adr/0001`–`0010`), `EVAL.md`, `DESIGN.md`, `ARCHITECTURE.md`, `ROADMAP.md`.
- **CI (`.github/workflows/ci.yml`):** Runs `ruff`, `mypy`, and `pytest --cov` on Python 3.11 with `uv sync --extra dev --extra sim`, plus frontend checks. Currently triggers only on `main`, `feat/*`, `fix/*`, `docs/*` (not `feature/*`), does not build/check distributions (`sdist`/`wheel`), and does not test installation in a clean environment or across Python 3.11–3.13.

### 2.3 Modules Depending on Repo-Relative Paths, External Scripts, Private Artifacts, or French Study Areas

| Dependency Category | Affected Files | Exact Evidence |
| --- | --- | --- |
| **Repository-relative paths (`checkpoints/`, `experiments/`, `data/`)** | `scripts/*.py` only (**0 files** in `src/agri_terramind/`) | `src/agri_terramind/` accepts explicit `Path` parameters everywhere. All hardcoded paths (`checkpoints/v0.4.0-m2/`, `experiments/exp00*`, `web/public/data/`) are isolated in `scripts/`. |
| **External scripts required for ML inference/training** | `scripts/run_m2_baseline.py`, `scripts/run_m2_terramind.py`, `scripts/run_m3_val_fold4_inference.py`, `scripts/run_m3_4_test_fold5_inference.py` | LightGBM training/inference and TerraMind + `DOYTemporalAttentionFusion` PyTorch/TerraTorch training/inference are implemented only inside `scripts/`, not in `src/agri_terramind/models/`. |
| **Private / gitignored artifacts** | `checkpoints/v0.4.0-m2/` (gitignored), `data/` (gitignored) | Pretrained/fine-tuned LightGBM (`.joblib`), TerraMind weights (`.pt`), and 100-patch PASTIS `.npz` caches are not distributed with the package or via a public artifact registry. |
| **Hardcoded French CRS (`EPSG:2154`)** | `data/pastis.py`, `perception/contracts.py`, `memory/io.py`, `simulation/weather.py`, `twin/exporter.py` | `PASTIS_NATIVE_CRS = "EPSG:2154"`, `SpatialMetadata.native_crs` default `"EPSG:2154"`, `memory/io.py:90` multi-CRS fallback `"EPSG:2154"`, `epsg2154_to_wgs84()` only inverse projection in `weather.py`, `twin/exporter.py:111,272,432` unconditionally projects coordinates via `epsg2154_to_wgs84`. |
| **Hardcoded French study areas & PASTIS taxonomy** | `data/pastis.py`, `models/terramind_config.py`, `perception/{contracts,calibration,lineage,router}.py`, `reasoning/{uncertainty,rules}.py`, `simulation/wofost_runner.py`, `twin/exporter.py` | 4 French tiles (`t30uxv`, `t31tfj`, `t31tfm`, `t32ulu`), 19 French crop classes (`PASTIS_SUPERVISED_CLASS_NAMES`), `Void=19`, `HISTORICAL_M2_LORO_BY_TILE` injected into every System 2 dossier, Alsace `patch_40393` hardcoded as default unit and sole simulation builder (`build_alsace_maize_2019_scenarios`). |

---

## 3. Independent Installation Results

### 3.1 Distribution Build (`uv build`)

Command: `uv build --out-dir /tmp/terradune_dist` (Python `3.12.16`, `uv 0.13.9`, `hatchling`).

| Artifact | Size | File Count | Findings |
| --- | ---: | ---: | --- |
| `agri_terramind-1.0.0-py3-none-any.whl` | **115 KiB** | 43 | Clean pure-Python wheel containing 38 `.py` files + `METADATA`, `WHEEL`, `RECORD`, `licenses/LICENSE`, `licenses/NOTICE`. **Missing `py.typed` (PEP 561).** |
| `agri_terramind-1.0.0.tar.gz` (sdist) | **60 MiB** | 197 | **Severe bloat (520× wheel size).** Bundles `experiments/` PNGs (up to `5.73 MiB` each), `docs/media/`, `docs/design/reviews/`, `docs/design/references/`, `web/`, `uv.lock`, `.github/`, `AGENTS.md`. Missing `[tool.hatch.build.targets.sdist]` `include`/`exclude` configuration. |

### 3.2 Clean-Environment Wheel Installation Outside Repository

Tested from `CWD=/tmp` in two fresh virtual environments completely outside `/home/antigravity/terradune`:

1. **Core wheel install (`/tmp/clean_venv`, `uv pip install agri_terramind-1.0.0-py3-none-any.whl`):**
   - Installed 4 packages: `agri-terramind==1.0.0`, `duckdb==2.0.1`, `numpy==2.5.5`, `pyarrow==26.0.1` (`2.7s`).
   - **Module import sweep:** `37 / 37` submodules imported with **0 failures** (`pkgutil.walk_packages`).
   - **Top-level discoverability:** `dir(agri_terramind)` exposes `[]` (no public symbols other than `__version__`).
   - **Standalone functional verification (synthetic non-French data, `EPSG:32614`, `custom_tile`):**
     - `assess_pixel_quality` + `scale_s2_reflectance` + `compute_spectral_indices` → `clear_mask=1.0`, `shape=(1, 7, 16, 16)`, `NDVI=0.7647` (**PASS**).
     - `compute_confusion_matrix` + `summarize_confusion_matrix` → `macro_miou=0.5`, `overall_pixel_accuracy=0.6667` (**PASS**).
     - `SpatiotemporalMemoryStore` + `MemoryEvidenceRetriever` + `DeterministicAgriculturalReasoner` → `decision_status='insufficient_evidence'`, `validation.is_valid=True` (**PASS**, but leaked French PASTIS M2 LORO context `{'exp004_lightgbm': 0.2167, 'exp005_terramind': 0.2171}` into the non-French dossier).
     - `SpatialMetadata(utm_epsg="EPSG:32614", ...)` accepted a string without validation and failed later in DuckDB SQL binding with `_duckdb.ConversionException: Could not convert string 'EPSG:32614' to INT32`.
     - Calling `build_pcse_weather_provider(...)` without `[sim]` raised a raw `ModuleNotFoundError: No module named 'pcse'` without an actionable `pip install` guidance message.
2. **Optional `[sim]` wheel install (`/tmp/clean_venv_sim`, `pip install "agri_terramind-1.0.0-py3-none-any.whl[sim]"`):**
   - Installed and verified (`pcse==6.1.1`, `len(build_alsace_maize_2019_scenarios()) == 4`).
   - **Caveat:** `pcse==6.1.1` requires `traitlets-pcse==5.0.0.dev`, which has no wheel on PyPI and must be built from source sdist during installation.

### 3.3 What an External Developer Can Accomplish Immediately After `pip install` (Without Cloning)

| Capability | Immediately Usable Today? | Notes |
| --- | --- | --- |
| 10-band Sentinel-2 cloud/shadow/snow/nodata screening (`assess_pixel_quality`, `select_quality_aware_timesteps`) | **Yes** | Accepts any `(T, 10, H, W)` NumPy array in PASTIS band order (`B02..B12`). |
| Spectral index & multitemporal feature extraction (`compute_spectral_indices`, `extract_multitemporal_pixel_features`, `fit_channel_normalization`) | **Yes** | Pure NumPy; requires caller to load imagery into `(T, 10, H, W)` arrays first. |
| Segmentation, boundary & spatial leakage evaluation (`compute_confusion_matrix`, `compute_boundary_metrics`, `audit_split_leakage`, `bootstrap_patch_metric_ci`) | **Yes** | Fully region- and dataset-agnostic. |
| Atomic SHA-256 stage checkpointing & manifest validation (`StageCheckpointManager`, `validate_manifest`) | **Yes** | Fully generic. |
| Dual-model System 1 capability routing, calibration & abstention (`DeterministicSystem1Router`, `compute_empirical_calibration`, `compute_js_divergence_map`) | **Yes** | Requires user to supply precomputed `[C, H, W]` probability arrays wrapped in `System1InferenceOutput`. |
| DuckDB spatiotemporal memory & GeoParquet export (`SpatiotemporalMemoryStore`, `export_layer_geoparquet`, `create_memory_snapshot`) | **Yes** | Works for any projected CRS (`utm_epsg` as `int`). |
| Deterministic System 2 reasoning & claim validation (`MemoryEvidenceRetriever`, `DeterministicAgriculturalReasoner`, `DeterministicDossierRenderer`) | **Partial** | Works offline on any DuckDB store, but injects French PASTIS M2 LORO context and assumes PASTIS class names unless refactored. |
| WOFOST 7.2 crop simulation (`run_wofost_scenario`, `fetch_and_cache_nasa_power_weather`, `persist_simulation_to_memory`) | **Yes (with `[sim]`)** | Accepts arbitrary `WofostScenarioSpec` and `(lat, lon)` for NASA POWER; built-in presets are Alsace 2019 maize only. |
| Load GeoTIFF / COG / STAC / xarray satellite data directly | **No** | No geospatial I/O readers exist in `src/agri_terramind/`. |
| Run LightGBM or TerraMind model inference / fine-tuning on user imagery | **No** | Model inference/training code lives only in `scripts/`, not in `src/agri_terramind/`. |
| Export a 3D digital twin bundle for a non-French region | **No** | `twin/exporter.py` hardcodes `EPSG:2154`, 4 French tile names, 19 PASTIS classes, and `patch_40393`. |

---

## 4. Dependency, Licensing & PyPI Name Audit

### 4.1 Runtime and Optional Dependencies

| Group | Package Spec (`pyproject.toml`) | Resolved / Latest | License (Verified) | Apache-2.0 Compatibility & Risk Assessment |
| --- | --- | --- | --- | --- |
| **Runtime** | `duckdb>=1.1.0` | `2.0.1` | MIT | Compatible. Lightweight embedded OLAP DB. |
| **Runtime** | `numpy>=1.26.0` | `2.5.5` | BSD-3-Clause / 0BSD / MIT / Zlib / CC0-1.0 | Compatible. Note `numpy>=2.0` works cleanly across all 71 tests. |
| **Runtime** | `pyarrow>=17.0.0` | `26.0.1` | Apache-2.0 | Compatible. Used solely in `memory/io.py` (GeoParquet); could optionally be kept in core or evaluated for `[geo]`. |
| **Extra `sim`** | `pcse==6.1.1` | `6.1.1` | **EUPL-1.2** (upstream; omitted in PyPI wheel metadata) | Compatible as an unvendored optional dependency (`NOTICE` compliant). **Risks:** (1) exact pin `==6.1.1` blocks downstream solver flexibility; (2) depends on `traitlets-pcse==5.0.0.dev` (pre-release sdist-only build) plus `pandas`, `openpyxl`, `PyYAML`, `requests`, `pydispatcher`, `dotmap`. |
| **Extra `remote`** | `terratorch>=1.2.5,<2.0` | `1.2.16` | Apache-2.0 AND MIT | Compatible. **Unused by `src/agri_terramind/`** (only used in `scripts/`). |
| **Extra `remote`** | `diffusers>=0.32.0` | `0.43.0` | Apache-2.0 | Compatible. **Unused by `src/agri_terramind/`**. |
| **Extra `remote`** | `rasterio>=1.4.0` | `1.5.2` | BSD-3-Clause | Compatible. **Unused by `src/agri_terramind/`**. |
| **Extra `remote`** | `rioxarray>=0.17.0` | `0.25.2` | Apache-2.0 | Compatible. **Unused by `src/agri_terramind/`**. |
| **Extra `remote`** | `pyproj>=3.6.0` | `3.8.0` | MIT | Compatible. **Unused by `src/agri_terramind/`** (should replace hardcoded `epsg2154_to_wgs84` when `[geo]` is added). |
| **Extra `remote`** | `albumentations>=2.0.0` | `2.0.8` | MIT | Compatible. **Unused by `src/agri_terramind/`**. |
| **Extra `dev`** | `pytest`, `pytest-cov`, `ruff`, `mypy` | `9.2.0`, `7.1.0`, `0.17.7`, `2.4.1` | MIT | Dev-only; clean. |

**Key Dependency Hygiene Findings:**
- Core runtime dependencies (`duckdb`, `numpy`, `pyarrow`) are minimal, permissive, and Apache-2.0 compatible.
- `LICENSE` (Apache-2.0) and `NOTICE` (attributing IBM/ESA TerraMind, TerraTorch, NASA/IBM dataset, PASTIS CC-BY-4.0, PCSE EUPL-1.2, NASA POWER Public Domain, Unslop CC-BY-4.0, Esri/AWS basemaps) are already bundled into the wheel's `.dist-info/licenses/`.
- `pyproject.toml` uses legacy `license = { text = "Apache-2.0" }`; migrating to PEP 639 `license = "Apache-2.0"` + `license-files = ["LICENSE", "NOTICE"]` is recommended for modern PyPI metadata.
- `[remote]` is a research-script dependency bag rather than a clean library extra; future library extras should be modularized into `[sim]`, `[geo]` (`pyproj`, `rasterio`, `shapely`/`rioxarray`), `[ml]` (`lightgbm`, `scikit-learn`), and `[terramind]` (`torch`, `terratorch`, `diffusers`).

### 4.2 Authoritative PyPI Name Verification

Queried on **2026-12-14** via authoritative PyPI and TestPyPI HTTP endpoints:

| Candidate Name | Endpoint | Observed HTTP Response | Interpretation |
| --- | --- | --- | --- |
| `terradune` | `https://pypi.org/pypi/terradune/json` | `HTTP 404 Not Found` | **Absent on PyPI** (no published project) |
| `terradune` | `https://pypi.org/simple/terradune/` | `HTTP 404 Not Found` | **Absent in PEP 503 Simple index** |
| `terradune` | `https://test.pypi.org/pypi/terradune/json` | `HTTP 404 Not Found` | **Absent on TestPyPI** |
| `agri-terramind` | `https://pypi.org/pypi/agri-terramind/json` | `HTTP 404 Not Found` | **Absent on PyPI** (no published project) |
| `agri-terramind` | `https://pypi.org/simple/agri-terramind/` | `HTTP 404 Not Found` | **Absent in PEP 503 Simple index** |
| `agri-terramind` | `https://test.pypi.org/pypi/agri-terramind/json` | `HTTP 404 Not Found` | **Absent on TestPyPI** |

> **Important Distinction (Absent Project ≠ Confirmed Name Availability):**
> HTTP `404` on PyPI's JSON and Simple Repository APIs confirms only that **no currently published project** exists under `terradune` or `agri-terramind`. It does **not** constitute guaranteed availability: PyPI (Warehouse) maintains internal prohibited-name lists, previously deleted/quarantined project holds, PEP 503 normalization rules, and typosquatting/confusable-name checks that are only enforced at actual registration/upload time. Confirmed availability can only be established upon first authenticated upload (e.g., via PyPI Trusted Publishing) or confirmation from PyPI administrators.

**Naming Recommendation:** Align the PyPI distribution name and primary Python import package with the repository brand (`terradune`), while optionally keeping a thin deprecation/compatibility shim or clean `2.0.0` / `0.1.0` namespace transition decision documented before first upload.

---

## 5. Proposed Minimal, Stable Public API

Rather than exposing all 171 internal symbols at the package root, the library should adopt a **two-tier API surface**:
1. A **small, curated, semver-stable top-level namespace** (`terradune` / `agri_terramind`) covering the primary scientific primitives (~20–25 symbols).
2. **Domain subpackages** (`terradune.screening`, `terradune.features`, `terradune.eval`, `terradune.perception`, `terradune.memory`, `terradune.reasoning`, `terradune.simulation`, `terradune.datasets.pastis`) with explicit `__all__` contracts and PEP 561 `py.typed` typing.

### 5.1 Proposed Curated Top-Level Surface

```python
# Proposed minimal stable public API (target: M6.2)
from terradune import (
    __version__,
    # 1. Observation quality & spectral features (sensor-contracted)
    assess_pixel_quality,
    select_quality_aware_timesteps,
    compute_spectral_indices,
    fit_channel_normalization,
    apply_channel_normalization,
    # 2. Scientific evaluation & leakage governance
    compute_confusion_matrix,
    summarize_confusion_matrix,
    compute_boundary_metrics,
    audit_split_leakage,
    bootstrap_patch_metric_ci,
    # 3. System 1 routing, calibration & abstention
    ABSTAINED_CLASS_ID,
    SpatialMetadata,
    TemporalMetadata,
    System1InferenceOutput,
    RoutingConfig,
    DeterministicSystem1Router,
    compute_empirical_calibration,
    # 4. Epistemic spatiotemporal memory (DuckDB + GeoParquet)
    SpatiotemporalMemoryStore,
    SpatialUnitRecord,
    export_layer_geoparquet,
    # 5. Deterministic System 2 reasoning & claim validation
    MemoryEvidenceRetriever,
    DeterministicAgriculturalReasoner,
    DeterministicDossierRenderer,
    validate_claims,
    # 6. Physical simulation (optional [sim] extra, lazy with helpful ImportError)
    WofostScenarioSpec,
    WeatherCacheBundle,
    run_wofost_scenario,
)
```

### 5.2 Key API Design Principles for M6+

- **Move PASTIS/France artifacts into an explicit dataset namespace** (e.g., `terradune.datasets.pastis`) instead of importing `PASTIS_SUPERVISED_CLASS_NAMES`, `PASTIS_VOID_CLASS`, or `HISTORICAL_M2_LORO_BY_TILE` as implicit defaults inside `perception/`, `reasoning/`, `models/`, and `twin/`.
- **Require explicit `class_names` / `crs` / `regional_context` parameters** (or pass a `TaxonomyConfig` / `RegionContext` object) so non-French datasets never silently inherit French crop labels or M2 France LORO metrics.
- **Friendly optional-dependency guards:** Wrap lazy imports of `pcse`, `pyproj`, `rasterio`, and `terratorch` with a shared helper raising `ImportError("... Install with `pip install terradune[sim]`")` instead of raw `ModuleNotFoundError`.
- **Add `py.typed`** to the package root so downstream `mypy`/`pyright` users benefit from the already-green type annotations.

---

## 6. Geographic Portability & User-Supplied Data Assessment

| Dimension | Current Support Level | Gaps & Hardcoded Assumptions | Future Architecture Direction (Not Implemented in M6.0) |
| --- | --- | --- | --- |
| **Geographic Regions & CRS** | **Partial** | `eval/leakage.py` and `memory/store.py` are CRS-agnostic, but `simulation/weather.py` only implements `epsg2154_to_wgs84`, `twin/exporter.py` assumes `EPSG:2154` + 4 French tiles + `patch_40393`, `memory/io.py` defaults multi-CRS exports to `"EPSG:2154"`, and `reasoning/uncertainty.py` injects French M2 LORO context unconditionally. | Optional `pyproj`-backed CRS registry (`to_wgs84(crs, x, y)`), region-agnostic `RegionContext` protocol, and parameterized digital twin exporter. |
| **User-Supplied Satellite Data** | **NumPy Arrays Only** | `cloud_screening.py` and `features/spectral.py` require pre-loaded `(T, 10, H, W)` NumPy arrays in exact PASTIS 10-band Sentinel-2 order (`B02..B12`, pre-PB04.00 `×10,000` reflectance). No GeoTIFF, COG, STAC, or `xarray` ingestion in `src/`. No support for Sentinel-2 PB04.00 `+1000` radiometric offset, Landsat/HLS 6-band, or SAR (Sentinel-1). | Standardized geospatial data contracts (`RasterCube` / `BandSchema` / sensor adapters for S2L2A PB04.00+, HLS, S1) + optional `[geo]` readers (`rasterio`/`rioxarray`/`pystac`). |
| **User-Supplied Model Checkpoints** | **Metadata / Routing Only** | `System1ModelAdapter` protocol and `PrecomputedSystem1Adapter` exist in `perception/contracts.py`, allowing users to route precomputed probability arrays. However, **no live PyTorch/TerraTorch or LightGBM model loader or inference runner exists in `src/agri_terramind/`** — all inference code is in `scripts/`. | Pluggable `ModelAdapter` registry (`LightGBMAdapter`, `TerraMindAdapter`, generic ONNX/PyTorch adapters) under optional `[ml]` / `[terramind]` extras with checkpoint schema validation. |
| **User-Supplied Weather Data** | **NASA POWER + JSON Cache** | `WeatherCacheBundle` and `build_pcse_weather_provider` are clean and region-independent once populated, and `fetch_and_cache_nasa_power_weather` accepts any `(latitude, longitude, start_date, end_date)`. However, no direct CSV/Parquet/ERA5/local-gauge loader exists, and `WeatherCacheBundle` requires `patch_id: int` and `tile: str` (PASTIS-shaped identifiers). | Region-independent `WeatherProvider` contract accepting station CSV, ERA5/AgERA5, or NASA POWER keyed by generic `unit_id: str` and WGS84 `(lat, lon)`. |
| **Reproducible Benchmark Datasets** | **PASTIS Only** | Built-in dataset helpers cover PASTIS (`DOI: 10.5281/zenodo.5012942`, France 2018–2019) only. | Modular `datasets/` registry supporting international benchmarks (e.g., EuroCrops, USDA CDL / HLS, BreizhCrops, SouthAfrica Crop Type) with standardized native-CRS leakage gates. |

---

## 7. Preserved Scientific Limitations

All scientific limitations documented in `EVAL.md`, `ARCHITECTURE.md`, `NOTICE`, and `docs/adr/0003`–`0010` **must be preserved verbatim in library documentation, docstrings, and System 2 guardrails** during and after library conversion:

1. **Single Agricultural Year & Retrospective Selection:** PASTIS spans a single growing season (`2018-09-17` to `2019-10-27`); cross-year temporal holdout is not supported. Timestep selection is retrospective unless `max_date` is enforced.
2. **10-Band Cloud Screening Limitations:** PASTIS lacks Sen2Cor `SCL`, `B01`, `B09`, `B10` (1375 nm cirrus), solar/viewing geometry, and ground-truth cloud masks; thin cirrus can evade screening and rapid agricultural events (plowing/harvest) can mimic shadows. Quality-aware frame replacement can displace acquisitions by up to `75` days (`p95 = 50.0 d`), creating phenological phase misalignment risk.
3. **Small-Sample & Rare-Class Constraints:** M2 models were trained on 60 stratified PASTIS patches; rare classes (`Potatoes`, `Mixed cereal`, `Sorghum`, `Leguminous fodder`) exhibit severe instability or `0.0000` Test IoU.
4. **Unseen-Region Generalization Gap & M3 LORO Status:** Both LightGBM (`0.2167` LORO vs. `0.3712` Test) and TerraMind (`0.2171` LORO vs. `0.3249` Test) suffer a `-0.11` to `-0.15 mIoU` drop on unseen French regions (`>124 km` away, dropping to `~0.10 mIoU` on `t31tfj`). M3 LORO generalization remains **unevaluated** because preserved `v0.4.0-m2` checkpoints trained on all 4 French regions.
5. **Probability Calibration & Bootstrap CI Misuse Guards:** Raw model probabilities are not calibrated certainty; aggregate bootstrap CIs measure patch-set dispersion and must never be interpreted as per-pixel or per-parcel confidence.
6. **Epistemic Layer Separation & Unsupported Diagnoses:** Optical Sentinel-2 indices alone cannot diagnose crop disease, nutrient deficiency, agronomic drought stress, measured harvest yield, or legal parcel boundaries. System 2 must continue to reject all 5 unsupported diagnostic domains (`100/100` in `exp006`, `5/5` in `exp007`).
7. **Uncalibrated Physical Simulation Scope:** WOFOST 7.2 outputs (`exp007`) are uncalibrated historical 2019 reconstructions for Alsace `patch_40393` using gridded NASA POWER weather (`MERRA-2 0.5°×0.625°` / `CERES 1.0°×1.0°`) and assumed cultivar (`Grain_maize_201`) / soil (`EC3`/`EC2`) parameters — **not** measured harvest yields, forecasts, or probabilistic confidence intervals.
8. **Hardware-Dependent Latency:** Reported TerraMind (`28.79 ms/patch` on Tesla T4 GPU) vs. LightGBM (`4,335 ms/patch` on 2-vCPU CPU) timings reflect hardware differences, not algorithmic acceleration.

---

## 8. Release Blockers Classified by Severity

| ID | Severity | Blocker | Evidence | Required Remediation |
| --- | --- | --- | --- | --- |
| **B1** | **Critical** | **60 MiB bloated sdist** | `agri_terramind-1.0.0.tar.gz` is `60 MiB` (197 files), bundling `experiments/*.png`, `docs/media/`, `docs/design/`, `web/`, `uv.lock`. | Configure `[tool.hatch.build.targets.sdist]` `only-include` (`src/`, `tests/`, `LICENSE`, `NOTICE`, `README.md`, `pyproject.toml`) to bring sdist under `<500 KiB`. |
| **B2** | **Critical** | **Package name mismatch (`agri-terramind` vs. `terradune`)** | `pyproject.toml` declares `name = "agri-terramind"` and `src/agri_terramind/`, while repo/brand is `terradune`. | Decide canonical PyPI name (`terradune`) and import path (`terradune` with optional compatibility shim if needed) before first PyPI upload. |
| **B3** | **Critical** | **Empty top-level public API (`__init__.py`)** | `dir(agri_terramind)` exposes `0` public symbols; external users must hunt across 37 submodules and 171 internal exports. | Define curated top-level `__all__` facade, API stability policy, and quickstart examples that run without cloning the repo. |
| **B4** | **High** | **Broken `README.md` images & links on PyPI** | `README.md` contains 7 relative image paths (`docs/media/...`) and 17 relative markdown links (`EVAL.md`, `docs/adr/`, etc.). | Rewrite PyPI-facing README URLs to absolute GitHub raw/blob URLs (or dedicated PyPI README) and validate with `twine check --strict`. |
| **B5** | **High** | **Incomplete PyPI metadata & missing `py.typed`** | `METADATA` lacks `[project.urls]`, `classifiers`, `keywords`; wheel lacks PEP 561 `py.typed`; uses legacy `license = { text = "Apache-2.0" }`. | Add `[project.urls]`, PyPI classifiers/keywords, PEP 639 `license = "Apache-2.0"`, and `py.typed`. |
| **B6** | **High** | **French PASTIS context leaked into generic workflows** | `reasoning/uncertainty.py` unconditionally injects French M2 LORO stats (`exp004`/`exp005`) into dossiers for non-French tiles (`custom_tile`, `EPSG:32614`); `twin/exporter.py` and `simulation/weather.py` hardcode `EPSG:2154`. | Decouple `PASTIS` constants/presets into `datasets/pastis.py`; make `class_names`, `crs`, and `regional_context` explicit and optional. |
| **B7** | **High** | **No packaged model inference adapters (`src/` vs. `scripts/`)** | LightGBM and TerraMind inference/training live exclusively in `scripts/`; `[remote]` deps are unused by `src/`. | Extract clean, optional model adapters (`[ml]`, `[terramind]`) or clearly scope v1 PyPI release to evaluation/routing/memory/reasoning/simulation and remove unused `[remote]` extra until implemented. |
| **B8** | **Medium** | **`pcse==6.1.1` exact pin & raw `ModuleNotFoundError`** | `pcse==6.1.1` pulls `traitlets-pcse==5.0.0.dev` (sdist build); missing `[sim]` raises raw `ModuleNotFoundError`. | Add friendly `ImportError` install hint; document `[sim]` build prerequisite and test range compatibility (`pcse>=6.1.1,<7`). |
| **B9** | **Medium** | **Missing runtime validation on `SpatialMetadata.utm_epsg`** | Passing `utm_epsg="EPSG:32614"` succeeds at construction and crashes later inside DuckDB SQL binding (`ConversionException`). | Validate `isinstance(utm_epsg, int)` (or parse `"EPSG:XXXX"`) in `SpatialMetadata.__post_init__`. |
| **B10** | **Medium** | **CI does not validate packaging, clean install, or multi-Python matrix** | `.github/workflows/ci.yml` only tests Python 3.11 in-repo and ignores `feature/*` branches; no `uv build`, `twine check`, or clean-venv smoke test. | Add packaging build, `twine check`, clean-venv wheel+sdist install test, Python 3.11–3.13 matrix, and `feature/*` trigger to CI. |

---

## 9. Evidence-Backed Readiness Score (50 / 100)

| Dimension | Weight | Score | Evidence Basis |
| --- | ---: | ---: | --- |
| **1. Core Code Quality, Typing & Tests** | 20 | **18** | 71/71 tests pass, 93% coverage, `ruff` + `mypy` 0 errors, zero repo-relative paths in `src/`. Deducted `-2` for missing `py.typed`, no CI packaging/clean-install job, and Python 3.11-only CI. |
| **2. Packaging & PyPI Metadata Hygiene** | 20 | **8** | Clean 115 KiB wheel, `LICENSE` + `NOTICE` bundled, 37/37 submodules import outside repo. Deducted `-12` for 60 MiB bloated sdist, missing URLs/classifiers/keywords, 7 broken relative images & 17 relative links in `README.md`, and `agri-terramind` vs. `terradune` name mismatch. |
| **3. Public API Ergonomics & Discoverability** | 15 | **5** | Clean subpackage `__all__` and immutable dataclasses. Deducted `-10` for empty top-level `__init__.py`, 171 uncurated symbols, raw `ModuleNotFoundError` on `[sim]`, and unvalidated `utm_epsg` runtime type. |
| **4. Geographic & Dataset Portability** | 20 | **7** | `eval/`, `experiments/`, `memory/store.py`, `cloud_screening.py`, `spectral.py` are portable. Deducted `-13` for `EPSG:2154` hardcoding (`weather.py`, `exporter.py`, `memory/io.py`), hardcoded 19 PASTIS classes, 4 French tiles, Alsace `patch_40393`, and unconditional French M2 LORO context injection. |
| **5. User-Supplied Data, Models & Workflows** | 15 | **5** | NumPy array & custom DuckDB/WOFOST workflows work standalone. Deducted `-10` because ML training/inference is locked inside `scripts/`, no GeoTIFF/STAC/xarray I/O exists in `src/`, and no generic weather CSV/ERA5 loader exists. |
| **6. Dependency & License Hygiene** | 10 | **7** | Minimal 3-package permissive runtime (`duckdb`, `numpy`, `pyarrow`), EUPL-1.2 `pcse` isolated in `[sim]`, thorough `NOTICE`. Deducted `-3` for unused `[remote]` extra and exact `pcse==6.1.1` pin pulling `traitlets-pcse==5.0.0.dev0`. |
| **TOTAL** | **100** | **50** | **Research-grade core; requires M6.1–M6.4 before PyPI release.** |

---

## 10. Proposed Implementation Milestones

| Milestone | Scope & Deliverables | Exit Gate |
| --- | --- | --- |
| **M6.1 — Packaging, Metadata & CI Hardening** | Decide final PyPI name (`terradune`), fix `[tool.hatch.build.targets.sdist]` (`<500 KiB`), add `py.typed`, `[project.urls]`, `classifiers`, `keywords`, PEP 639 license metadata, PyPI-safe README links, friendly `[sim]` `ImportError` guard, `SpatialMetadata.utm_epsg` validation, and CI build + `twine check` + clean-venv install matrix (Python 3.11–3.13). | `uv build` produces `<500 KiB` sdist & wheel; `twine check --strict` passes; clean-venv install + smoke tests pass on 3.11/3.12/3.13. |
| **M6.2 — Minimal Public API & PASTIS Decoupling** | Expose curated top-level `__all__` facade; isolate PASTIS/France constants & presets into `datasets/pastis.py`; make `class_names`, `crs`, and `regional_context` explicit across `perception/`, `reasoning/`, `memory/`, and `twin/` so non-French workflows never inherit French M2 LORO or `EPSG:2154` assumptions; preserve backward-compatible defaults for existing M1–M5 scripts/tests. | Zero French/PASTIS strings leaked on non-French end-to-end test; all 71+ regression tests pass unchanged. |
| **M6.3 — Region-Independent Geospatial & Weather Contracts** | Introduce optional `[geo]` extra (`pyproj`, `rasterio`) for general CRS-to-WGS84 projection and GeoTIFF/COG array ingestion; generalize `WeatherCacheBundle` to accept generic `unit_id: str` and user-supplied CSV/Parquet/NASA POWER weather; generalize `twin/exporter.py` to support arbitrary CRS and class palettes. | End-to-end synthetic non-French workflow (e.g., US/India/Brazil UTM zone) runs from GeoTIFF + CSV weather → DuckDB → System 2 → WOFOST → twin export. |
| **M6.4 — External Model Adapter Interface & Documentation** | Extract clean, optional model adapter interfaces (decoupling `scripts/` from core inference contracts), prune/reorganize `[remote]` into explicit extras (`[sim]`, `[geo]`, `[ml]`, `[terramind]`), and add library quickstart docs + standalone runnable examples. | External user can run full quickstart from PyPI wheel without cloning the repository. |
| **M6.5 — TestPyPI Dry Run & Controlled PyPI Release** | Dry-run publish to TestPyPI via Trusted Publishing, verify fresh `pip install` from TestPyPI in isolated container, verify live website & existing release tags remain untouched, then publish to PyPI. | Verified clean install from TestPyPI and PyPI; all M0–M5 tags and artifacts preserved. |

---

## 11. Exact Commands and Recorded Test Results

All commands below were executed verbatim on **2026-12-14** on Linux (`Ubuntu 24.04`, `Python 3.12.16`, `uv 0.13.9`) on branch `feature/pypi-release` branched from `d3d62db`.

### 11.1 Distribution Build & Inspection

```bash
uv build --out-dir /tmp/terradune_dist
ls -lh /tmp/terradune_dist
```

Recorded output:
```text
Successfully built /tmp/terradune_dist/agri_terramind-1.0.0.tar.gz
Successfully built /tmp/terradune_dist/agri_terramind-1.0.0-py3-none-any.whl
-rw-r--r-- 1 antigravity antigravity 115K Dec 14 21:14 agri_terramind-1.0.0-py3-none-any.whl
-rw-r--r-- 1 antigravity antigravity  60M Dec 14 21:14 agri_terramind-1.0.0.tar.gz
```

### 11.2 Clean-Environment Wheel Installation (Core & `[sim]`)

```bash
# Core wheel in isolated venv outside repository (CWD=/tmp)
uv venv /tmp/clean_venv --python 3.12
uv pip install --python /tmp/clean_venv/bin/python /tmp/terradune_dist/agri_terramind-1.0.0-py3-none-any.whl
```

Recorded output:
```text
Installed 4 packages in 34ms
 + agri-terramind==1.0.0 (from file:///tmp/terradune_dist/agri_terramind-1.0.0-py3-none-any.whl)
 + duckdb==2.0.1
 + numpy==2.5.5
 + pyarrow==26.0.1
Package file: /tmp/clean_venv/lib/python3.12/site-packages/agri_terramind/__init__.py
Version: 1.0.0
Top-level dir: []
Imported 37 submodules, 0 failed
```

Standalone functional smoke test in `/tmp/clean_venv`:
```text
1. Cloud screening clear_mask: 1.0 Spectral indices shape: (1, 7, 16, 16) NDVI: 0.7647
2. Metrics mIoU: 0.5 acc: 0.6667
3. DuckDB + System 2 status: insufficient_evidence valid: True
   loro_ctx: {'status': 'contextual_historical_m2_only', 'm3_regional_generalization': 'unevaluated_no_fold_specific_loro_checkpoints', 'tile': 'custom_tile', 'tile_m2_loro_reference': {'note': 'unseen_tile'}, 'aggregate_m2_loro_miou': {'exp004_lightgbm': 0.2167, 'exp005_terramind': 0.2171}}
4. WOFOST without [sim]: ModuleNotFoundError : No module named 'pcse'
```

Clean `pip install` with `[sim]` extra:
```bash
python3 -m venv /tmp/clean_venv_sim
/tmp/clean_venv_sim/bin/pip install -q "/tmp/terradune_dist/agri_terramind-1.0.0-py3-none-any.whl[sim]"
/tmp/clean_venv_sim/bin/python -c "import pcse, agri_terramind.simulation as sim; print('pcse:', pcse.__version__, 'scenarios:', len(sim.build_alsace_maize_2019_scenarios()))"
```

Recorded output:
```text
pcse: 6.1.1 scenarios: 4
```

### 11.3 Existing Regression Test Suite, Linting & Type Checking

```bash
uv sync --extra dev --extra sim
uv run ruff check src tests
uv run mypy src/agri_terramind
uv run pytest --cov=src/agri_terramind --cov-report=term-missing
```

Recorded output:
```text
All checks passed!
Success: no issues found in 38 source files
.......................................................................  [100%]
================================ tests coverage ================================
_______________ coverage: platform linux, python 3.12.16-final-0 _______________
...
TOTAL                                             3439    246    93%
71 passed in 46.21s
```

### 11.4 PyPI Authoritative Endpoint Verification

Queried `https://pypi.org/pypi/{name}/json`, `https://pypi.org/simple/{name}/`, and `https://test.pypi.org/pypi/{name}/json` for `terradune` and `agri-terramind`:
```text
PyPI JSON (terradune): HTTP 404 Not Found
PyPI Simple (terradune): HTTP 404 Not Found
PyPI JSON (agri-terramind): HTTP 404 Not Found
PyPI Simple (agri-terramind): HTTP 404 Not Found
TestPyPI JSON (terradune): HTTP 404 Not Found
TestPyPI JSON (agri-terramind): HTTP 404 Not Found
```
