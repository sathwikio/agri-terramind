<p align="center">
  <img src="docs/media/hero-banner.png" alt="Agri-TerraMind v1.0.0 — Evidence-Grounded Agricultural Digital Twin over Alsace (patch_40393)" width="100%" />
</p>

<p align="center">
  <strong>Release:</strong> <code>v1.0.0-agri-terramind</code> &nbsp;·&nbsp;
  <strong>License:</strong> Apache-2.0 &nbsp;·&nbsp;
  <strong>Python:</strong> 3.11+ (<code>71</code> tests, <code>93%</code> coverage) &nbsp;·&nbsp;
  <strong>Web:</strong> React 19 + TypeScript + MapLibre GL JS 5 (<code>4</code> tests)
</p>

---

## Overview

**Agri-TerraMind** is an **evidence-grounded agricultural digital twin research prototype** built on IBM and ESA's [TerraMind](https://github.com/IBM/terramind) foundation model, [TerraTorch](https://github.com/torchgeo/terratorch), DuckDB spatiotemporal memory, WOFOST 7.2 / PCSE physical crop simulation, and an interactive 3D geospatial web interface.

Most agricultural AI prototypes blur the boundary between satellite measurements, uncalibrated neural predictions, and physical crop-model outputs—often presenting LLM-generated text or unverified classifications as agronomic facts. Agri-TerraMind addresses this by enforcing **strict epistemic layer separation** across every data contract, database table, reasoning rule, and UI surface:

1. **Observed** — quality-screened 10-band Sentinel-2 L2A reflectance and official `EPSG:2154` reference footprints (`PASTIS`).
2. **Observed-Derived** — deterministic spectral vegetation, moisture, and soil indices (`NDVI`, `NDWI`, `NDMI`, `EVI`, `NDRE1`, `NBR`, `BSI`).
3. **AI-Estimated** — dual-model crop perception combining `LightGBM` and fine-tuned `TerraMind-1.0-small` through an uncertainty-gated router with explicit pixel-level abstention (`ABSTAINED_CLASS_ID = 255`).
4. **Simulated** — physics-based WOFOST 7.2 historical crop growth and water-balance reconstructions (`pcse==6.1.1`) driven by SHA-256-verified offline NASA POWER daily weather, never replaced by LLM text generation.

> **Scope Statement:** Agri-TerraMind is a **research prototype**, not a production agricultural forecasting system or certified yield-estimation service. All limitations are preserved transparently below and in [EVAL.md](EVAL.md).

### Live Demo & Walkthrough

- **Interactive Public Demo:** [**https://agri-terramind.vercel.app**](https://agri-terramind.vercel.app) *(public static deployment of the verified `v1.0.0` `web/dist/` bundle, including all 385 SHA-256-verified scientific data files; no login required).*
- **Walkthrough Video:** *Planned — reserved for future demonstration recording.*
- **Quick Local Preview:** See [Reproducibility from a Fresh Clone](#reproducibility-from-a-fresh-clone).

---

## Interactive 3D Digital Twin Showcase

The M5 web interface (`web/`) exposes all verified M1–M4 outputs through a single map-first workspace over continuous satellite imagery (**Esri World Imagery**, undated landscape context) and real 3D elevation (**AWS Open Data / Mapzen Terrarium DEM**, `SRTM / EU-DEM / ALOS`), with a flat 2D fallback. Two presentation modes share identical components, data, and live camera state:

- **Explorer (Default):** Plain-language map views (`See the land`, `Explore vegetation`, `Identify crops`, `Prediction uncertainty`), plain-English findings, progressive disclosure for citations, and collapsed what-if charts on entry.
- **Research:** Full technical workstation exposing exact DuckDB evidence identifiers (`obs_*`, `drv_*`, `pred_*`, `sim_*`), `EPSG:2154` coordinates, individual model layers, dual-axis LAI/NDVI & WOFOST charts, and strict `As-Of 2019-06-30` causal cutoff isolation.

<p align="center">
  <img src="docs/media/demo-walkthrough.gif" alt="Agri-TerraMind animated walkthrough across Explorer and Research modes" width="92%" />
  <br />
  <sub><em>Animated walkthrough of actual application states on Alsace <code>patch_40393</code> (64 FPS on Apple Silicon MacBook). Contextual basemap imagery &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community; dated scientific layers derived from PASTIS Sentinel-2 (CC-BY-4.0).</em></sub>
</p>

<table>
  <tr>
    <td width="50%">
      <img src="docs/media/explorer-mode.png" alt="Explorer Mode — Routed Crop Map with Abstained Pixels" />
      <br />
      <sub><strong>Explorer Mode (Default):</strong> AI-estimated routed crop map with hatched <code>Unclassified</code> abstention pixels, separate agreement vs. abstention stats, and plain-English findings.</sub>
    </td>
    <td width="50%">
      <img src="docs/media/explorer-rgb.png" alt="Explorer Mode — Sentinel-2 True-Color RGB Alignment" />
      <br />
      <sub><strong>Sub-Pixel Georeferencing:</strong> Dated <code>2019-08-28</code> 10 m Sentinel-2 RGB draped over 3D terrain via custom <code>patch-tile://</code> Web Mercator protocol; A35 highway and Alsace fields align seamlessly across the study boundary.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/media/research-mode.png" alt="Research Mode — Overview and Expanded WOFOST Charts" />
      <br />
      <sub><strong>Research Mode:</strong> Evidence overview (<code>Accepted with caveats</code>), pinned active legend, and expanded dual-axis LAI/NDVI, grain/biomass (<code>TWSO</code>/<code>TAGP</code>), and rainfed soil moisture charts.</sub>
    </td>
    <td width="50%">
      <img src="docs/media/cutoff-isolation.png" alt="Research Mode — Strict As-Of 2019-06-30 Causal Cutoff" />
      <br />
      <sub><strong>Causal Cutoff Isolation (<code>As-Of 2019-06-30</code>):</strong> Withholds post-cutoff Sentinel-2 frames, full-season <code>2019-08-28</code> AI classification, and <code>2019-12-31</code> WOFOST simulations with one definitive status (<code>Insufficient evidence</code>).</sub>
    </td>
  </tr>
</table>

---

## System Architecture

<p align="center">
  <img src="docs/media/architecture.svg" alt="Agri-TerraMind v1.0.0 System Architecture Diagram" width="100%" />
</p>

### Core Subsystems

| Subsystem | Implementation | Role & Verified Behavior |
| --- | --- | --- |
| **Data Foundation & Cloud Screening** | `src/agri_terramind/data/{pastis,cloud_screening}.py` | Bronze → Silver GeoParquet (`2,433` official `EPSG:2154` footprints, `0` geometric overlaps) → Gold native-UTM `10 m` COGs & OGC STAC items. Read-only 10-band Sentinel-2 cloud, shadow, snow, and partial-band `-10000` nodata screening reduced invalid pixels from `19.74%` to `0.36%` (`+0.0799` Val Fold 4 mIoU). |
| **Dual-Model System 1 Perception** | `src/agri_terramind/features/spectral.py`, `models/terramind_config.py` | Compares a conventional 124-feature multitemporal `LightGBM` baseline against selectively fine-tuned `TerraMind-1.0-small` (4 unfrozen encoder blocks + cyclic acquisition-date `DOYTemporalAttentionFusion`, resized `128×128 → 224×224` to preserve pretrained `pos_emb`). |
| **Uncertainty-Aware Model Routing** | `src/agri_terramind/perception/{contracts,lineage,calibration,router}.py` | Deterministic `uncertainty_gated_fusion` router calibrated strictly on Val Fold 4 (`ADR-0007`). Enforces spatial/temporal/checkpoint SHA-256 alignment and emits explicit `ABSTAINED_CLASS_ID = 255` where uncertainty or inter-model JSD exceeds threshold. |
| **DuckDB Spatiotemporal Memory** | `src/agri_terramind/memory/{contracts,schema,store,io}.py` | Versioned DuckDB schema separating `observed_measurements`, `derived_spectral_features`, `ai_estimated_predictions`, and `simulated_outputs` with 4-timestamp as-of isolation (`acquisition_date`, `observation_cutoff_date`, `generated_at`, `available_at`), synthetic geometry exclusion, GeoParquet 1.1.0 export, and SHA-256 snapshot verification (`ADR-0008`). |
| **Deterministic System 2 Reasoning** | `src/agri_terramind/reasoning/{contracts,retrieval,uncertainty,rules,validator,renderer}.py` | LLM-independent agricultural evidence engine enforcing `100%` citation completeness, provenance-layer purity (`observed_fact`, `ai_estimate`, `simulated_output`, `derived_conclusion`), and automatic rejection of unsupported diagnoses (`disease`, `nutrient_deficiency`, `drought_stress`, `crop_yield` certification, `field_boundary_inference`). Includes an unconnected provider-neutral LLM hook (`ADR-0009`). |
| **WOFOST 7.2 / PCSE Simulation** | `src/agri_terramind/simulation/{contracts,weather,wofost_runner}.py` | Optional `pcse==6.1.1` adapter (`Wofost72_PP` and `Wofost72_WLP_CWB`) coupled to DuckDB `simulated_outputs` (`ADR-0010`). Uses exact IGN `EPSG:2154 → WGS84` projection, offline SHA-256 NASA POWER weather (`MERRA-2 0.5°×0.625°` meteorology/rain, `CERES SYN1deg 1.0°×1.0°` solar), verified water-balance closure (`\|res\| < 1e-6 cm`), and bit-exact deterministic replay. |
| **Static Exporter & 3D Digital Twin** | `src/agri_terramind/twin/exporter.py`, `web/` | Exports `385` SHA-256-verified static assets (`9.62 MiB`, `ground_truth_excluded=True`) consumed by a zero-backend `Vite + React 19 + TypeScript + MapLibre GL JS 5` app (`DESIGN.md`). |

### Epistemic Layer Separation

| Layer | Data Source | Ground Truth / Certainty Policy |
| --- | --- | --- |
| **Observed** | Quality-screened Sentinel-2 L2A bands & official PASTIS `EPSG:2154` footprints | Direct spaceborne measurements; missing acquisition dates are never interpolated. |
| **Observed-Derived** | Deterministic spectral indices (`NDVI`, etc.) | Mathematical transforms of observed bands; spectral indices alone never diagnose stress, disease, or yield. |
| **AI-Estimated** | `LightGBM`, `TerraMind`, and frozen `uncertainty_gated_fusion` router | Raw probabilities are never presented as calibrated certainty; model agreement measures consistency, not ground accuracy; `ABSTAINED_CLASS_ID = 255` is never treated as an accepted class. |
| **Simulated** | WOFOST 7.2 (`pcse==6.1.1`) driven by gridded NASA POWER weather & assumed reference parameters | Uncalibrated historical 2019 reconstructions—never measured harvest yield, never a forecast, and scenario spans are deterministic sensitivity ranges, not probabilistic confidence intervals. |

---

## Experimental Results

All metrics below are measured results archived in `experiments/exp001`–`exp007` and [EVAL.md](EVAL.md). Evaluation uses the 100-patch stratified random PASTIS subset (`seed=42`, `T=6` quality-screened frames, `Void=19` excluded, `Fold 1–3` train / `Fold 4` val / `Fold 5` test).

### 1. System 1 Perception & Frozen Routing — Held-Out Test Fold 5 (`exp004`–`exp006`)

*20 official Test Fold 5 patches (`303,052` valid pixels). Preserved `v0.4.0-m2` checkpoints evaluated under identical M3.4 conditions (`19` supervised classes, zero Test Fold 5 tuning).*

| Model / Strategy | Evaluation Coverage | Pooled mIoU | Macro F1 | Pixel Acc | Boundary F1 @10 m | Calibration ECE | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `lightgbm_balanced` (`v0.4.0` preserved) | 100.0% | `0.3503` | `0.4626` | `73.21%` | `0.6351` | `0.0735` | Strong tabular baseline; original `exp004` 18-class mean was `0.3712` |
| `tm_small_ft4_doy_attn_wce` (`v0.4.0` preserved) | 100.0% | `0.3013` | `0.4144` | `70.84%` | `0.5049` | `0.1155` | Higher boundary precision (`B-Prec@10m = 0.5936` in `exp005`) with coherent `0.71×` boundary density vs. LightGBM's `1.67×` fragmentation; lower pooled mIoU on 60 training patches |
| **Frozen Router (`uncertainty_gated_fusion`, Full)** | 100.0% | **`0.3531`** | **`0.4655`** | **`75.15%`** | **`0.6415`** | **`0.0616`** | Val-Fold-4 calibrated fusion improves accuracy (`+1.94 pp`) and ECE (`-0.0119`) over both individual models |
| **Frozen Router (Selective Accepted-Only)** | **78.4%** | **`0.4358`** | — | **`82.96%`** | — | — | Excludes `21.6%` abstained pixels (`ABSTAINED_CLASS_ID = 255`); models agree on `73.7%` of pixels (`84.48%` acc) vs. `26.3%` disagreement (`49.00%` acc) |

*Historical M2 4-fold Leave-One-Region-Out (LORO) context (`exp004`/`exp005`): `lightgbm_balanced` aggregate `mIoU = 0.2167` vs. `TerraMind` `0.2171` (virtual parity within noise). M3 LORO remains unevaluated because preserved `v0.4.0` checkpoints trained on all 4 regions.*

### 2. WOFOST 7.2 Historical 2019 Reconstruction — Alsace `patch_40393` (`exp007`)

*Uncalibrated historical reconstruction for grain maize (`Grain_maize_201` assumed cultivar) using SHA-256-verified 2019 NASA POWER weather (`08c5275b7cd0bcba`). Local CPU runtime `42–46 ms` per scenario; bit-exact deterministic replay verified.*

| Scenario | Mode | Sowing Date | Assumed Soil / Initial Water | Final `TWSO` (kg/ha) | Above-Ground Dry Biomass `TAGP` (kg/ha) | Max `LAI` (DOY) | Mean / Min Rootzone `SM` | `\|WB Residual\|` (cm) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `potential_baseline` | Potential | `2019-04-20` | Optimal water (disabled) | `11,504.5` | `21,973.6` | `4.99` (`202`) | N/A (omitted) | N/A |
| `water_limited_reference` | Water-limited | `2019-04-20` | `EC3` medium loam (`WAV=60 cm`) | `11,285.9` (`-1.9%`) | `21,755.0` | `4.99` (`202`) | `0.319 / 0.222` | `< 1e-6` |
| `sowing_date_sensitivity_late` | Water-limited | `2019-05-05` | `EC3` medium loam (`WAV=60 cm`) | `10,977.4` (`-2.7%` vs. WLP) | `22,702.3` | `5.89` (`203`) | `0.315 / 0.211` | `< 1e-6` |
| `soil_sensitivity_sandy_loam` | Water-limited | `2019-04-20` | Combined `EC2` sandy loam (`RDMSOL=80 cm`, `WAV=40 cm`*) | `8,571.4` (`-24.1%` vs. WLP) | `18,699.7` | `4.75` (`197`) | `0.210 / 0.109` | `< 1e-6` |

*\*Audit confirmed both `WAV=40 cm` and `WAV=60 cm` exceed `EC2` saturation capacity (`24.8 cm` above `SMW`), so `EC2` initializes saturated on `2019-04-01` and yields identical `TWSO` under either `WAV`.*

### 3. System 2 Reasoning & Browser Evaluation (`exp006`–`exp007`, M5)

- **System 2 Verification (`20/20` Test Fold 5 units + `patch_40393` M4 simulation dossier):** `1.0000` citation completeness, `1.0000` claim traceability, `100%` unsupported hypothesis rejection (`100/100` in `exp006`; `5/5` in `exp007` including measured-yield certification), `0` future rows leaked under `as_of_date="2019-06-30"`, `4.35 ms` reasoning latency.
- **M5 Browser Performance & Independent UX Review (MacBook, `1280×800` & `1440×900`):** `36 ms` page load, `15.67 ms` avg WebGL 3D frame time (`64 FPS`), `1.05 s` Vite production build; independent AGY UX acceptance score improved from `68/100` to **`87/100`** (`95/100` map presentation, `94/100` demonstration suitability).

---

## Reproducibility from a Fresh Clone

### Prerequisites
- Python `>= 3.11` with [`uv`](https://docs.astral.sh/uv/)
- Node.js `>= 22` with `npm` (for the `web/` digital twin frontend)

### 1. Run Complete Offline Verification Suite (Works Immediately from a Fresh Clone)

All `71` Python unit/integration tests (including offline WOFOST 7.2 / PCSE execution and M5 exporter tests) and all `4` frontend scientific-guard tests run **100% offline** without downloading large datasets or checkpoints:

```bash
git clone https://github.com/sathwikio/agri-terramind.git
cd agri-terramind

# Install Python package + dev tools + optional PCSE/WOFOST 7.2 simulator
uv sync --extra dev --extra sim

# Run Python lint, static typing, and full 71-test regression suite
uv run ruff check src tests
uv run mypy src/agri_terramind
uv run pytest --cov=src/agri_terramind --cov-report=term-missing

# Verify frontend TypeScript types, unit tests, and production bundle
cd web
npm ci
npm run typecheck
npm test
npm run build
```

### 2. Full Application & Experiment Reproduction (Artifacts Excluded from Git)

To keep the repository lightweight and respect upstream dataset/checkpoint governance, raw satellite arrays, trained weights, DuckDB databases, and generated browser PNGs are **gitignored and are not hosted for direct download in this repository**.

- **Runnable immediately from a fresh clone:** All `71` Python tests, `4` frontend unit tests, TypeScript/Vite production build, and inspection of all tracked experiment manifests, figures, System 2 dossiers, and ADRs.
- **Requires local artifact regeneration:** Running the live interactive web app (`cd web && npm run dev`) with actual satellite tiles and WOFOST trajectories, or reproducing M2–M4 inference and DuckDB exports end-to-end from public upstream sources:

| Artifact Path (Gitignored) | Contents & Size | Regeneration / Source |
| --- | --- | --- |
| `checkpoints/v0.4.0-m2/` | Screened 100-patch PASTIS cache (`145 MB`), `LightGBM` (`4.6 MB`), `TerraMind` fine-tuned weights (`105.7 MB`) | Generated from public [PASTIS (Zenodo `10.5281/zenodo.5012942`)](https://doi.org/10.5281/zenodo.5012942) and [IBM/ESA TerraMind](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-small) via `scripts/run_m2_baseline.py` and `scripts/run_m2_terramind_eval.py` (free Colab T4 GPU). |
| `checkpoints/v0.5.0-m3/` | Val Fold 4 & Test Fold 5 probability NPZs, official `EPSG:2154` footprints, DuckDB stores, GeoParquet exports, snapshots | Generated via `scripts/run_m3_4_test_fold5_inference.py` and `scripts/run_m3_4_integrated_eval.py`. |
| `checkpoints/v0.6.0-m4/` | Offline SHA-256 2019 NASA POWER weather cache (`99.8 KB`), M4 DuckDB store (`7.6 MB`), 4 daily WOFOST trajectory JSONs (`176 KB`) | Generated on local CPU via `uv run python scripts/run_m4_1_wofost_eval.py` and `scripts/run_m4_2_integrated_eval.py`. |
| `web/public/data/` | Static M5 browser bundle (`385` SHA-256-verified files, `9.62 MiB`, zero ground-truth labels) | Generated in ~2 s via `uv run python scripts/export_m5_twin_bundle.py`, then served locally with `cd web && npm run dev` (`http://127.0.0.1:5173/`). |

All immutable experiment manifests (`experiments/exp001`–`exp007`), evaluation metrics, scientific figures, System 2 dossiers, ADRs (`docs/adr/0001`–`0010`), and browser review screenshots (`docs/design/`) are tracked directly in Git for immediate inspection without downloading checkpoints.

---

## Scientific Limitations & Appropriate Use Cases

**Appropriate Use Cases:** Reproducible Earth-observation ML benchmarking, uncertainty-gated perception routing research, provenance-strict spatiotemporal memory design, deterministic System 2 reasoning audit, and interactive geospatial visualization demonstration.

**Documented Limitations (Preserved Across `v1.0.0`):**
1. **No Field-Level Agronomic Ground Truth:** PASTIS provides crop-type labels only—zero field-measured harvest yields, sowing dates, cultivar records, irrigation logs, or laboratory soil analyses exist. WOFOST 7.2 outputs are uncalibrated historical reconstructions, not validated yield predictions.
2. **Test Fold 5 Exposure & Unevaluated M3 LORO:** Test Fold 5 was previously evaluated in M2 (`exp004`/`exp005`) for individual models (zero M3 tuning, but not an unseen geographic dataset). M3 LORO regional generalization remains unevaluated because preserved `v0.4.0` checkpoints trained on all 4 French regions.
3. **Single-Patch Simulation Scope:** WOFOST 7.2 simulations cover Alsace `patch_40393` (`1/20` Test Fold 5 units, 2019 grain maize) only; the remaining 19 units expose observed, derived, AI-estimated, and System 2 evidence.
4. **Deterministic Sensitivity vs. Uncertainty Intervals:** The 4-scenario `TWSO` span (`8,571.4–11,504.5 kg/ha`) is a deterministic structural/parameter sensitivity range, not a probabilistic confidence interval.
5. **System 2 Contract Validation:** Verifies citation completeness, provenance-layer purity, abstention, and unsupported-claim rejection—not independent field-level agronomic validation.
6. **Contextual Basemap Licensing:** Esri World Imagery is used strictly as undated landscape context for non-commercial research demonstration; commercial public deployment would require an ArcGIS commercial license or an alternative open basemap.

---

## Completed Milestones (`M0`–`M5`)

| Milestone | Release Tag | Summary | Key Record |
| --- | --- | --- | --- |
| **M0 — Foundation & Baselines** | `v0.1.0-baseline` | Remote GPU/CPU orchestration, `TerraMind` generation & multitemporal crop baselines, spatial leakage audit, governance | `exp001`–`exp002` |
| **M1 — European Agricultural Data Foundation** | `v0.2.0-m1-data-foundation` | PASTIS Bronze → Silver GeoParquet → Gold native-UTM `10 m` COGs & OGC STAC; `2,433`-patch `EPSG:2154` leakage audit | `exp003`, `ADR-0004` |
| **M2.1 — Cloud Screening & ML Baseline** | `v0.3.0-m2-ml-baseline` | 10-band Sentinel-2 cloud/shadow/nodata screening (`+0.0799` Val mIoU), 100-patch subset, `LightGBM` benchmark & LORO | `exp004`, `ADR-0005` |
| **M2.2 — Controlled TerraMind Fine-Tuning** | `v0.4.0-m2-terramind-eval` | `DOYTemporalAttentionFusion`, 4-block fine-tuning, boundary & LORO comparison vs. LightGBM, SHA-256 weight preservation | `exp005`, `ADR-0006` |
| **M3 — Routing, Memory & System 2 Reasoning** | `v0.5.0-m3-system2-reasoning` | Uncertainty-gated router (`ABSTAINED=255`), DuckDB 4-timestamp memory, deterministic System 2 reasoner (`100%` citation traceability) | `exp006`, `ADR-0007`–`0009` |
| **M4 — Physical Simulation Coupling** | `v0.6.0-m4-physical-simulation` | Optional `pcse==6.1.1` WOFOST 7.2 adapter, offline NASA POWER cache, verified water-balance closure (`\|res\| < 1e-6 cm`), System 2 sim citations | `exp007`, `ADR-0010` |
| **M5 — Interactive 3D Digital Twin** | `v1.0.0-agri-terramind` | Static SHA-256 exporter (`0` GT labels), `Explorer` & `Research` MapLibre 3D workspace, dual-axis charts, `As-Of 2019-06-30` cutoff, AGY UX review | [DESIGN.md](DESIGN.md), [EVAL.md](EVAL.md) |

---

## Technology Stack & Engineering Quality

- **Geospatial & ML:** Python 3.11+, NumPy, PyArrow, DuckDB, LightGBM, PyTorch, IBM/ESA TerraMind, TerraTorch, PCSE / WOFOST 7.2 (`pcse==6.1.1`, optional `sim` extra).
- **Interactive 3D Web Interface:** Vite 6, React 19, TypeScript 5 (strict mode), MapLibre GL JS 5, Vitest.
- **Automated Quality Gates (CI on `main`, `feat/*`, `fix/*`, `docs/*`):** `ruff` (0 warnings), `mypy` (`38` source files), `pytest --cov` (`71` passing tests, `93%` coverage across `3,439` statements), `tsc --noEmit`, `vitest` (`4` passing tests), and `vite build`.
- **Documentation Index:** [ARCHITECTURE.md](ARCHITECTURE.md) · [ROADMAP.md](ROADMAP.md) · [EVAL.md](EVAL.md) · [DESIGN.md](DESIGN.md) · [CHANGELOG.md](CHANGELOG.md) · [docs/adr/](docs/adr/).
- **Contributing & Governance:** [CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SECURITY.md](SECURITY.md) · [AGENTS.md](AGENTS.md).

---

## Citation, Licenses & Acknowledgments

### Citation

If you reference this repository or its reproducible evaluation pipeline, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{golamari2026agriterramind,
  author  = {Golamari, Sathwik},
  title   = {agri-terramind: Evidence-Grounded Agricultural Digital Twin Research Prototype},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/sathwikio/agri-terramind},
  license = {Apache-2.0}
}
```

### Licenses & Third-Party Attributions

This repository's original source code is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). Full upstream and data attributions are maintained in [NOTICE](NOTICE):

- **IBM / ESA TerraMind** (`Apache-2.0`) & **TerraTorch** (`Apache-2.0`) — foundation model & fine-tuning framework (Jakubik et al., ICCV 2025, [arXiv:2504.11171](https://arxiv.org/abs/2504.11171)).
- **PASTIS Benchmark** (`CC-BY-4.0`, [DOI: 10.5281/zenodo.5012942](https://doi.org/10.5281/zenodo.5012942)) — Sentinel-2 multitemporal crop imagery & official `EPSG:2154` footprints.
- **PCSE / WOFOST 7.2** (`EUPL-1.2`, Wageningen Environmental Research) — consumed strictly as an optional external dependency (`pcse==6.1.1`).
- **NASA POWER Agroclimatology** (`Public Domain`) — gridded daily meteorological and solar forcing (`MERRA-2` & `CERES SYN1deg`).
- **Esri World Imagery** — undated contextual satellite basemap (`Imagery © Esri, Maxar, Earthstar Geographics, and the GIS User Community`).
- **AWS Open Data / Mapzen Terrarium DEM** (`Public Domain / CC0`) — open 3D elevation tiles (`SRTM / EU-DEM / ALOS`).
- **Unslop UI Design Methodology** (`CC-BY-4.0`, Damir Sokolovsky, [heydamir/unslop](https://github.com/heydamir/unslop)) — adapted for M5 visual hierarchy and progressive disclosure.

---

## Author

**Sathwik Golamari**  
GitHub: [github.com/sathwikio](https://github.com/sathwikio)
