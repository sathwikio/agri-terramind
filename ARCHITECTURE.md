# Architecture

## Design Principle

`agri-terramind` consumes upstream foundation models (`IBM/terramind`, `torchgeo/terratorch`) through their official Python/registry interfaces rather than vendoring model weights or duplicating backbone implementations. Scientific measurements, AI-generated estimates, and physical simulation outputs are strictly separated data layers.

---

## System Boundaries (Implemented vs. Planned)

| Layer | Responsibility | Status |
| --- | --- | --- |
| **0. Evaluation & Governance (`src/agri_terramind/`)** | Confusion-matrix metrics (mIoU, F1, Acc), native-CRS spatial leakage auditing, immutable manifests, atomic stage checkpointing & model selection | **Implemented (`v0.1.0` + M2 Attempt 1)** |
| **1. Remote Compute Orchestration** | Official CLI workflows for Colab T4/CPU, Kaggle T4×2, and approval-gated GCP CPU | **Validated (`v0.1.0`–M2)** |
| **2. Geospatial Data Engineering** | PASTIS Bronze→Silver→Gold (COG, GeoParquet, STAC), 10-band cloud/shadow/nodata screening, train-only normalization & spectral feature engineering | **Implemented (`v0.2.0` + M2 Attempt 1)** |
| **3. System 1 Perception** | Verified dual-model perception: `lightgbm_balanced` (`exp004`: Test mIoU `0.3712`, LORO `0.2167`) + `tm_small_ft4_doy_attn_wce` (`exp005`: Test mIoU `0.3249`, B-Prec@10m `0.5936`, LORO `0.2171`; durable weights in `checkpoints/v0.4.0-m2/`) | **Complete (`v0.4.0-m2-terramind-eval`)** |
| **4. System 1 Routing & Persistent Spatiotemporal Memory (`perception/`, `memory/`)** | Unified dual-model contracts, Val-derived `uncertainty_gated_fusion` routing (`ABSTAINED_CLASS_ID=255`), and DuckDB spatiotemporal memory strictly separating `observed`, `observed_derived`, `ai_estimated`, and schema-ready `simulated` layers | **Implemented (`M3.1–M3.2`)** |
| **5. Deterministic System 2 Agricultural Reasoning (`reasoning/`)** | Evidence retrieval, uncertainty/abstention assessment, deterministic rules (including cited `simulated_output` summaries, potential vs. water-limited & sensitivity comparisons), claim-to-evidence validation (`100%` citation traceability), and provider-neutral LLM hook (unconnected) | **Implemented (`M3.3–M4.2`, `exp006–exp007`)** |
| **6. Physical Simulation Engine (`simulation/`)** | Optional `pcse==6.1.1` (WOFOST 7.2 `Wofost72_PP` / `Wofost72_WLP_CWB`) adapter with offline SHA-256 NASA POWER cache, verified water-balance closure residuals (`|res| < 1e-6 cm`), DuckDB `simulated_outputs` + daily trajectory JSON persistence (`ADR-0010`) — never replaced by LLM text generation | **Implemented (`M4.1–M4.2`, `exp007`)** |
| **7. Interactive 3D Scientific Visualization (`twin/`, `web/`)** | Deterministic SHA-256 static bundle exporter (`ground_truth_excluded=True`) + `Vite + React 19 + TypeScript + MapLibre GL JS 5` dual-mode (`Explorer` / `Research`) 3D digital twin over continuous Esri World Imagery & AWS Terrarium DEM (`DESIGN.md`) | **Complete (`v1.0.0-agri-terramind`)** |

---

## Upstream Relationship

- **Upstream consumption:** Pinned `terratorch` and `diffusers` versions recorded per experiment manifest.
- **Upstream contributions:** Reusable fixes discovered during our research (e.g., notebook inference normalization, dependency compatibility) are developed on isolated branches in `sathwikio/terramind` (fork of `IBM/terramind`) without mixing private research history.
