# M6.1 — TerraDune Python Library Foundation

- **Date:** 2026-12-14
- **Repository:** `https://github.com/sathwikio/terradune`
- **Branch:** `feature/pypi-release` (branched from `main` @ `d3d62db`, preserving M6.0 audit commit `0ae2bf44b147b9a9df54e6af6a9ce0b7d02c88ac`)
- **Distribution / Import Name:** `terradune` (`1.0.0`, with zero-duplication `agri_terramind` backward-compatibility alias)
- **Publication Status:** Not published to PyPI or TestPyPI; not merged into `main`.

---

## 1. Executive Summary

Milestone **M6.1** establishes TerraDune as a clean, independently installable Python library foundation (`terradune==1.0.0`) while preserving 100% of existing M0–M5 scientific functionality, release tags, live digital twin assets, and backward compatibility with existing `agri_terramind` imports.

### Key Outcomes
- **Package Rename & Compatibility:** Migrated all 38 core modules to `src/terradune/` and added a thin `MetaPathFinder` alias in `src/agri_terramind/__init__.py` so all 71 legacy tests and 17 research scripts continue to import `agri_terramind.*` transparently with zero code duplication and exact module/class identity.
- **Lean Packaging (<500 KiB):** Reduced source distribution size by **99.8%** — from **60 MiB (197 files)** in M6.0 to **122 KiB (64 files)** — alongside a **111 KiB** pure-Python wheel. Both distributions pass `twine check --strict`.
- **PyPI Metadata & Typing:** Added `[project.urls]`, PyPI `classifiers`, `keywords`, PEP 639 `license = "Apache-2.0"` + `license-files = ["LICENSE", "NOTICE"]`, `py.typed` markers (PEP 561), and a dedicated `README_PYPI.md` with **12 verified absolute URLs and 0 relative links**.
- **Minimal Stable Public API:** Exposed **51 curated top-level symbols** in `terradune.__all__` covering observation screening, spectral features, evaluation/leakage metrics, System 1 routing/calibration, DuckDB spatiotemporal memory, System 2 reasoning/validation, and WOFOST simulation.
- **Scientific Safeguards & Pre-Ingestion Validation:**
  - Removed unconditional injection of French PASTIS M2 LORO metrics (`exp004`/`exp005`, `0.2167`/`0.2171`) and Val Fold 4 `ECE=0.0633` from generic non-French uncertainty assessments while preserving them automatically for verified French PASTIS provenance (`EPSG:2154` + PASTIS tile) or explicit configuration.
  - Added eager CRS and type validation in `SpatialMetadata.__post_init__` (catching malformed `EPSG:` strings and non-integer `utm_epsg` before DuckDB SQL binding).
  - Added `terradune._optional.require_optional_module` so missing `[sim]` dependencies raise an actionable `ImportError` (`pip install 'terradune[sim]'`).
- **Verification:** **77 / 77 tests pass** (`71` existing + `6` new M6.1 regression tests), **93% coverage** (`3,516` statements), `ruff` & `mypy` green across 40 files, and clean-environment wheel + `[sim]` installations verified outside the repository on both **Python 3.11.18** and **Python 3.12.16**.

---

## 2. Repository Preservation & GitHub Push Status (Reported Separately)

- **GitHub Push Status (Environment Authorization Limitation):** Direct `git push` from this VM to `https://github.com/sathwikio/terradune.git` returns HTTP 403 (`Permission to sathwikio/terradune.git denied to sathwikio`) because this online web conversation is not inside a Project with `sathwikio/terradune` attached to the scoped GitHub token. No authentication bypass was attempted.
- **Preservation Verification (Revised Gate 0):**
  - `main` remains untouched at `d3d62db01f9f481c4ae1d48df55ef5d99c9fc104`; all release tags (`v0.1.0-baseline` through `v1.0.0-agri-terramind`) are untouched.
  - M6.0 audit commit `0ae2bf44b147b9a9df54e6af6a9ce0b7d02c88ac` is preserved intact on `feature/pypi-release`.
  - Pre-M6.1 verified Git bundle created and verified with `git bundle verify`: `terradune-m6.0-feature-pypi-release.bundle` (`64 MiB`, complete history of `main` + `feature/pypi-release`).
  - Post-M6.1 updated Git bundle created and verified after the final M6.1 commit: `terradune-m6.1-feature-pypi-release.bundle` (see Section 9 for exact restore/push commands).

### Checkpoint Commit History (`feature/pypi-release`)

| Checkpoint | Commit SHA | Summary |
| --- | --- | --- |
| Base (`main`) | `d3d62db` | Merge branch `docs/terradune-branding` into `main` |
| M6.0 Audit | `0ae2bf4` | `docs(m6): add M6.0 library readiness audit report` |
| M6.1 Checkpoint 1 | `24eca7e` | `feat(m6.1): adopt terradune package with agri_terramind shim and lean packaging` |
| M6.1 Checkpoint 2 | `657c5e8` | `feat(m6.1): expose minimal public API, optional dependency guards, and CRS validation` |
| M6.1 Checkpoint 3 | `4974355` | `feat(m6.1): decouple French LORO benchmarks from generic uncertainty and add regression tests` |
| M6.1 Checkpoint 4 | *(this commit)* | `docs(m6.1): add M6.1 library foundation verification report` |

---

## 3. Distribution Sizes & Packaging Validation

| Artifact | M6.0 Size | M6.1 Size | Target (`<500 KiB`) | `twine check --strict` |
| --- | ---: | ---: | --- | --- |
| `terradune-1.0.0-py3-none-any.whl` | 115 KiB (`agri_terramind`) | **111 KiB** | **PASS** | **PASSED** |
| `terradune-1.0.0.tar.gz` (sdist) | 60 MiB (197 files) | **122 KiB** (64 files) | **PASS** | **PASSED** |

- Sdist contents restricted via `[tool.hatch.build.targets.sdist] only-include` to `src/terradune`, `src/agri_terramind`, `tests`, `LICENSE`, `NOTICE`, `pyproject.toml`, and `README_PYPI.md`.
- Wheel packages `src/terradune` (with `py.typed`), `src/agri_terramind` (thin shim + `py.typed`), `LICENSE`, and `NOTICE`.
- Experimental `scripts/`, `experiments/`, `web/`, `docs/media/`, and `uv.lock` are strictly excluded from both wheel and sdist while remaining intact in the repository.

---

## 4. Public API Inventory (`terradune.__all__` — 51 Symbols)

| Domain | Exported Symbols |
| --- | --- |
| **Version** | `__version__` |
| **Observation Quality (`terradune.data`)** | `TimestepQuality`, `QualitySelectionResult`, `assess_pixel_quality`, `score_timesteps`, `select_quality_aware_timesteps` |
| **Spectral Features (`terradune.features`)** | `ChannelNormalizationStats`, `scale_s2_reflectance`, `compute_spectral_indices`, `fit_channel_normalization`, `apply_channel_normalization` |
| **Evaluation & Leakage (`terradune.eval`)** | `SegmentationSummary`, `compute_confusion_matrix`, `summarize_confusion_matrix`, `BoundaryMetrics`, `BootstrapCI`, `compute_boundary_metrics`, `bootstrap_patch_metric_ci`, `ProjectedBBox`, `LeakageReport`, `audit_split_leakage` |
| **System 1 Routing & Calibration (`terradune.perception`)** | `ABSTAINED_CLASS_ID`, `SpatialMetadata`, `TemporalMetadata`, `ModelLineage`, `System1InferenceOutput`, `RoutingConfig`, `RoutedPredictionRecord`, `DeterministicSystem1Router`, `EmpiricalCalibrationMetrics`, `compute_empirical_calibration` |
| **Spatiotemporal Memory (`terradune.memory`)** | `SpatialUnitRecord`, `ObservedMeasurementRecord`, `DerivedSpectralFeatureRecord`, `AIEstimatedPredictionRecord`, `SimulatedOutputRecord`, `SpatiotemporalMemoryStore`, `export_layer_geoparquet` |
| **System 2 Reasoning (`terradune.reasoning`)** | `EvidenceBundle`, `UncertaintyAssessment`, `UncertaintyThresholds`, `EvidenceDossier`, `MemoryEvidenceRetriever`, `assess_uncertainty`, `DeterministicAgriculturalReasoner`, `validate_claims`, `DeterministicDossierRenderer` |
| **Physical Simulation (`terradune.simulation`, `[sim]`)** | `WeatherCacheBundle`, `WofostScenarioSpec`, `WofostSimulationResult`, `run_wofost_scenario` |

Backward compatibility: `agri_terramind` and all `agri_terramind.<submodule>` imports resolve transparently to the identical `terradune.<submodule>` module objects via `src/agri_terramind/__init__.py`.

---

## 5. Dependency Changes & Metadata Hygiene

- **Runtime dependencies (unchanged, permissive):** `duckdb>=1.1.0` (MIT), `numpy>=1.26.0` (BSD-3-Clause), `pyarrow>=17.0.0` (Apache-2.0).
- **Optional `[sim]` (`pcse==6.1.1`, EUPL-1.2 external):** Unchanged pin for M4 deterministic parity; guarded via `terradune._optional.require_optional_module()` so calling `build_pcse_weather_provider`, `fetch_and_cache_nasa_power_weather`, or `run_wofost_scenario` without `[sim]` raises an explicit `ImportError` instructing `pip install 'terradune[sim]'`.
- **Optional `[dev]` & `[remote]`:** Preserved for repository development/experiment scripts; `[remote]` remains scheduled for modularization into `[geo]`, `[ml]`, and `[terramind]` in M6.3–M6.4.
- **Metadata:** Migrated `license` to PEP 639 (`license = "Apache-2.0"`, `license-files = ["LICENSE", "NOTICE"]`), added `[project.urls]`, `classifiers`, `keywords`, `py.typed`, and `README_PYPI.md` (`12` links, `0` relative links).

---

## 6. Scientific Safeguards Implemented & Preserved

1. **Provenance-Aware Regional Benchmark Isolation (`terradune.reasoning.uncertainty`):**
   - Generic / non-French spatial units (any `native_crs != "EPSG:2154"` or non-PASTIS tile) receive `historical_m2_loro_context["status"] == "not_configured"` and a generic calibration guard without French `ECE=0.0633`, `exp004`/`exp005`, `0.2167`, or `0.2171` numbers.
   - French PASTIS units (`native_crs == "EPSG:2154"` and `tile in HISTORICAL_M2_LORO_BY_TILE`) preserve historical M2 LORO context automatically (`build_pastis_m2_benchmark_context(tile)`), and callers can explicitly disable it (`include_pastis_historical_context=False`) or supply study-specific evidence (`regional_benchmark_context=...`, `class_names=...`).
2. **Eager CRS & Spatial Metadata Validation (`terradune.perception.contracts.SpatialMetadata`):**
   - Validates `patch_id` (`int`, non-`bool`), `tile` (non-empty `str`), `native_crs` (non-empty `str`; `"EPSG:<positive_int>"` format check), `utm_epsg` (`int > 0` or `None`, rejecting strings like `"EPSG:32614"`), and `fold` (`int` or `None`) prior to DuckDB ingestion.
3. **Unchanged Scientific Algorithms & Limitations:** Zero modifications were made to cloud screening thresholds, spectral index formulas, confusion-matrix/boundary metrics, System 1 routing/abstention (`ABSTAINED_CLASS_ID=255`), DuckDB 4-layer epistemic separation, System 2 unsupported-diagnosis rejection, or WOFOST 7.2 physics.

---

## 7. Remaining Blockers & Portability Limitations (Deferred to M6.2–M6.4)

1. **Geographic Portability:**
   - `terradune.simulation.weather.epsg2154_to_wgs84` only implements French Lambert-93 inverse projection (general CRS-to-WGS84 via optional `pyproj` deferred to M6.3).
   - `terradune.twin.exporter` remains tied to the M5 French demo (`epsg2154_to_wgs84`, 4 French tile names, 19 PASTIS classes, `patch_40393`, `2019-06-30` cutoff).
   - `terradune.memory.io.export_layer_geoparquet` falls back to `"EPSG:2154"` when a multi-CRS table is exported.
   - `terradune.simulation.wofost_runner` only ships `build_alsace_maize_2019_scenarios()` and `EC2`/`EC3` soil presets; `WeatherCacheBundle` uses PASTIS-shaped `patch_id: int` / `tile: str` identifiers.
2. **Model & Data Portability:**
   - Live LightGBM and PyTorch/TerraTorch TerraMind training/inference code remains in `scripts/`; the core library routes precomputed `[C, H, W]` probability arrays via `System1InferenceOutput`.
   - Core library accepts NumPy arrays (`(T, 10, H, W)` in PASTIS 10-band Sentinel-2 order) rather than direct GeoTIFF/COG/STAC/xarray inputs; `[remote]` extra is not yet imported by `src/terradune/`.
   - `pcse==6.1.1` pins `traitlets-pcse==5.0.0.dev` (sdist build on install); evaluating a version range (`pcse>=6.1.1,<7`) is deferred.
3. **PyPI Name Confirmation:** `terradune` returned HTTP 404 on PyPI JSON/Simple APIs in M6.0 (absent, not yet confirmed registered until first authenticated TestPyPI/PyPI upload in M6.5).

---

## 8. Exact Commands and Recorded Verification Output

### 8.1 Lint, Type Check, and Full Regression Suite (77 Tests, 93% Coverage)

```bash
uv run ruff check src tests
uv run mypy src/terradune src/agri_terramind
uv run pytest --cov=src/terradune --cov-report=term-missing
```

```text
All checks passed!
Success: no issues found in 40 source files
........................................................................ [ 93%]
.....                                                                    [100%]
TOTAL                                        3516    247    93%
77 passed in 14.71s
```

### 8.2 Distribution Build & Twine Strict Metadata Check

```bash
uv build --out-dir /tmp/terradune_m61_dist
ls -lh /tmp/terradune_m61_dist
uvx twine check --strict /tmp/terradune_m61_dist/*
```

```text
-rw-r--r-- 1 antigravity antigravity 111K Dec 14 21:38 terradune-1.0.0-py3-none-any.whl
-rw-r--r-- 1 antigravity antigravity 122K Dec 14 21:38 terradune-1.0.0.tar.gz
Checking /tmp/terradune_m61_dist/terradune-1.0.0-py3-none-any.whl: PASSED
Checking /tmp/terradune_m61_dist/terradune-1.0.0.tar.gz: PASSED
```

### 8.3 Clean-Environment Wheel Installation Outside Repository (Python 3.11 & 3.12)

Executed from `CWD=/tmp` in fresh virtual environments (`base` and `[sim]`):

```text
=== BASE CLEAN VENV: Python 3.11 ===
Python 3.11.18 | terradune=1.0.0 | py.typed=True | exports=51
Imported 38 terradune submodules
Non-French example PASS: clear=1.00, idx_shape=(1, 7, 16, 16), mIoU=0.50, status=insufficient_evidence, loro_status=not_configured
Optional [sim] guard PASS: PCSE weather provider construction (build_pcse_weather_provider) requires the optional dependency 'pcse', which is not installed. Install it with: pip install 'terradune[sim]'

=== BASE CLEAN VENV: Python 3.12 ===
Python 3.12.16 | terradune=1.0.0 | py.typed=True | exports=51
Imported 38 terradune submodules
Non-French example PASS: clear=1.00, idx_shape=(1, 7, 16, 16), mIoU=0.50, status=insufficient_evidence, loro_status=not_configured
Optional [sim] guard PASS: PCSE weather provider construction (build_pcse_weather_provider) requires the optional dependency 'pcse', which is not installed. Install it with: pip install 'terradune[sim]'

=== [sim] CLEAN VENV: Python 3.11 & Python 3.12 ===
sim PASS: 6.1.1 scenarios= 4
```

---

## 9. Portable Git Bundle Restore & Push Instructions

To restore and push `feature/pypi-release` from the verified M6.1 Git bundle on a machine with push access to `sathwikio/terradune`:

```bash
git bundle verify terradune-m6.1-feature-pypi-release.bundle
git fetch /path/to/terradune-m6.1-feature-pypi-release.bundle feature/pypi-release:feature/pypi-release
git push -u origin feature/pypi-release
```
