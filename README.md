# agri-terramind

An agricultural geospatial intelligence platform built on IBM and ESA's [TerraMind](https://github.com/IBM/terramind) foundation model and [TerraTorch](https://github.com/torchgeo/terratorch).

## Current Status (`v0.3.0-m2-ml-baseline`)

This repository has completed **M0 (Foundation & Baselines)**, **M1 (European Agricultural Data Foundation)**, and **M2 Attempt 1 (10-Band Cloud Screening, Atomic Checkpointing & Conventional ML Baseline)**. It is ready for **M2 Attempt 2 (Controlled TerraMind Fine-Tuning)** and is **not** yet a completed agricultural intelligence platform.

| Capability | Status |
| --- | --- |
| Remote GPU/CPU execution workflow (Colab CLI, Kaggle CLI, GCP CLI) | **Validated (`v0.1.0-baseline`)** |
| Experiment `exp001`: `terramind_v1_tiny_generate` any-to-any inference (`S2L2A → LULC, DEM, NDVI`) | **Completed & archived** (`experiments/exp001-terramind-tiny-generation/`) |
| Experiment `exp002`: `terramind_v1_small` 3-epoch multitemporal crop baseline + leakage audit | **Completed & archived** (`experiments/exp002-multitemporal-crop-baseline/`) |
| Core evaluation, leakage auditing, & atomic stage checkpointing (`src/agri_terramind/`) | **Implemented & unit-tested (`28` tests, `93%` coverage)** |
| **M1 — PASTIS European agricultural Bronze→Silver→Gold pipeline (`exp003`)** (GeoParquet, `80/80` native-UTM 10 m COGs, OGC STAC + `proj`/`sci` extensions) | **Completed & released (`v0.2.0-m1-data-foundation`)** |
| **M2 Attempt 1 — 10-Band Cloud/Shadow Screening & Conventional ML Baseline (`exp004`)** (`100` stratified random patches, `+0.0799 mIoU` cloud-screening gain, `lightgbm_balanced` Official Test Fold 5 `mIoU = 0.3712` / LORO `0.2167`) | **Completed & released (`v0.3.0-m2-ml-baseline`)** |
| **M2 Attempt 2 — Controlled TerraMind Fine-Tuning** (identical 100-patch 5-fold + LORO splits vs. LightGBM) | **Planned — Next** |
| System 2 scientific agents, spatiotemporal memory, physical simulators, 3D visualization | **Planned (M3–M5)** |

## Local Development Setup

Heavy training and inference run remotely (see [AGENTS.md](AGENTS.md)). Local setup is lightweight for orchestration, evaluation utilities, and tests:

```bash
uv sync --extra dev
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

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system boundaries (implemented vs. planned)
- [ROADMAP.md](ROADMAP.md) — incremental milestones
- [EVAL.md](EVAL.md) — scientific evaluation protocol and measured baseline metrics
- [AGENTS.md](AGENTS.md) — tool-neutral AI coding agent governance and remote compute instructions
- [CONTRIBUTING.md](CONTRIBUTING.md) — development, review, and upstream contribution workflow
- [SECURITY.md](SECURITY.md) — vulnerability reporting and credential/data safety
- [docs/adr/](docs/adr/) — Architecture Decision Records
- [NOTICE](NOTICE) & [CITATION.cff](CITATION.cff) — Apache-2.0 / CC-BY-4.0 attribution and scientific citations
