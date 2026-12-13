# agri-terramind

An agricultural geospatial intelligence platform built on IBM and ESA's [TerraMind](https://github.com/IBM/terramind) foundation model and [TerraTorch](https://github.com/torchgeo/terratorch).

## Current Status (`v0.6.0-m4-physical-simulation`)

This repository has completed **M0 (Foundation & Baselines)**, **M1 (European Agricultural Data Foundation)**, **M2 (Cloud Screening, Conventional ML Baseline & Controlled TerraMind Fine-Tuning)**, **M3 (System 1 Capability-Based Routing, DuckDB Spatiotemporal Memory & Deterministic System 2 Agricultural Reasoning)**, and **M4 (Physical Simulation Coupling — WOFOST 7.2 / PCSE + System 2 Integration)**. The platform is ready for **M5 (Interactive 3D Agricultural Digital Twin)**.

| Capability | Status |
| --- | --- |
| Remote GPU/CPU execution workflow (Colab CLI, Kaggle CLI, GCP CLI) | **Validated (`v0.1.0-baseline`)** |
| Experiment `exp001`: `terramind_v1_tiny_generate` any-to-any inference (`S2L2A → LULC, DEM, NDVI`) | **Completed & archived** (`experiments/exp001-terramind-tiny-generation/`) |
| Experiment `exp002`: `terramind_v1_small` 3-epoch multitemporal crop baseline + leakage audit | **Completed & archived** (`experiments/exp002-multitemporal-crop-baseline/`) |
| Core evaluation, perception routing, DuckDB memory, System 2 reasoning & WOFOST 7.2 simulation (`src/agri_terramind/`) | **Implemented & unit-tested (`69` tests, `93%` coverage)** |
| **M1 — PASTIS European agricultural Bronze→Silver→Gold pipeline (`exp003`)** (GeoParquet, `80/80` native-UTM 10 m COGs, OGC STAC + `proj`/`sci` extensions) | **Completed & released (`v0.2.0-m1-data-foundation`)** |
| **M2 Attempt 1 — 10-Band Cloud/Shadow Screening & Conventional ML Baseline (`exp004`)** (`100` stratified random patches, `+0.0799 mIoU` cloud-screening gain, `lightgbm_balanced` Official Test Fold 5 `mIoU = 0.3712` / LORO `0.2167`) | **Completed & released (`v0.3.0-m2-ml-baseline`)** |
| **M2 Attempt 2 — Controlled TerraMind Fine-Tuning (`exp005`)** (`tm_small_ft4_doy_attn_wce` with DOY temporal attention: Official Test Fold 5 `mIoU = 0.3249`, `B-Prec@10m = 0.5936`, LORO `0.2171`; durable weights verified in `checkpoints/v0.4.0-m2/`) | **Completed & released (`v0.4.0-m2-terramind-eval`)** |
| **M3 — System 1 Routing, DuckDB Spatiotemporal Memory & Deterministic System 2 Reasoning (`exp006`)** (Frozen `uncertainty_gated_fusion` Test Fold 5 `mIoU = 0.3531`, `Acc = 75.15%`, `ECE = 0.0616`; Selective `78.4%` cov `mIoU = 0.4358` / `Acc = 82.96%`; `100%` System 2 citation traceability & `100/100` unsupported claim rejection; `ADR-0007`–`0009`) | **Completed & released (`v0.5.0-m3-system2-reasoning`)** |
| **M4 — Physical Simulation Coupling (`exp007`)** (WOFOST 7.2 via optional `pcse==6.1.1` on Alsace 2019 grain maize `patch_40393`: 4 scenarios `8,571.4–11,504.5 kg/ha`, `\|WB residual\| < 1e-6 cm`, SHA-256 offline NASA POWER cache, DuckDB `simulated_outputs` + daily trajectories, `100%` System 2 citation traceability & `5/5` unsupported claim rejection; `ADR-0010`) | **Completed & released (`v0.6.0-m4-physical-simulation`)** |
| **M5 — Interactive 3D agricultural digital twin** | **Next (M5)** |

## Local Development Setup

Heavy training and inference run remotely (see [AGENTS.md](AGENTS.md)). Local setup is lightweight for orchestration, evaluation utilities, and tests:

```bash
uv sync --extra dev --extra sim
uv run ruff check src tests
uv run mypy src/agri_terramind
uv run pytest --cov=src/agri_terramind --cov-report=term-missing
```

## Reproducing the Baseline Experiments

See the immutable manifests and scripts under:
- `experiments/exp001-terramind-tiny-generation/manifest.json`
- `experiments/exp002-multitemporal-crop-baseline/manifest.json`
- `experiments/exp003-pastis-data-foundation/manifest.json`
- `experiments/exp004-m2-cloud-screening-ml-baseline/manifest.json`
- `experiments/exp005-m2-terramind-finetuning/manifest.json`
- `experiments/exp006-m3-system2-reasoning-eval/manifest.json`
- `experiments/exp007-m4-wofost-simulation-coupling/manifest.json`

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system boundaries (implemented vs. planned)
- [ROADMAP.md](ROADMAP.md) — incremental milestones
- [EVAL.md](EVAL.md) — scientific evaluation protocol and measured baseline metrics
- [AGENTS.md](AGENTS.md) — tool-neutral AI coding agent governance and remote compute instructions
- [CONTRIBUTING.md](CONTRIBUTING.md) — development, review, and upstream contribution workflow
- [SECURITY.md](SECURITY.md) — vulnerability reporting and credential/data safety
- [docs/adr/](docs/adr/) — Architecture Decision Records
- [NOTICE](NOTICE) & [CITATION.cff](CITATION.cff) — Apache-2.0 / CC-BY-4.0 attribution and scientific citations
