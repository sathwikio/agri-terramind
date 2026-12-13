# agri-terramind

An agricultural geospatial intelligence platform built on IBM and ESA's [TerraMind](https://github.com/IBM/terramind) foundation model and [TerraTorch](https://github.com/torchgeo/terratorch).

## Current Status (`v0.4.0-m2-terramind-eval`)

This repository has completed **M0 (Foundation & Baselines)**, **M1 (European Agricultural Data Foundation)**, and **M2 (Cloud Screening, Conventional ML Baseline & Controlled TerraMind Fine-Tuning)**. Both **System 1 perception models** (LightGBM and TerraMind) are evaluated, preserved with SHA-256 verification outside Git (`checkpoints/v0.4.0-m2/`), and ready for **M3 (System 2 Evidence-Based Agricultural Reasoning & Spatiotemporal Memory)**.

| Capability | Status |
| --- | --- |
| Remote GPU/CPU execution workflow (Colab CLI, Kaggle CLI, GCP CLI) | **Validated (`v0.1.0-baseline`)** |
| Experiment `exp001`: `terramind_v1_tiny_generate` any-to-any inference (`S2L2A → LULC, DEM, NDVI`) | **Completed & archived** (`experiments/exp001-terramind-tiny-generation/`) |
| Experiment `exp002`: `terramind_v1_small` 3-epoch multitemporal crop baseline + leakage audit | **Completed & archived** (`experiments/exp002-multitemporal-crop-baseline/`) |
| Core evaluation, boundary metrics, leakage auditing, & SHA-256 checkpointing (`src/agri_terramind/`) | **Implemented & unit-tested (`39` tests, `92%` coverage)** |
| **M1 — PASTIS European agricultural Bronze→Silver→Gold pipeline (`exp003`)** (GeoParquet, `80/80` native-UTM 10 m COGs, OGC STAC + `proj`/`sci` extensions) | **Completed & released (`v0.2.0-m1-data-foundation`)** |
| **M2 Attempt 1 — 10-Band Cloud/Shadow Screening & Conventional ML Baseline (`exp004`)** (`100` stratified random patches, `+0.0799 mIoU` cloud-screening gain, `lightgbm_balanced` Official Test Fold 5 `mIoU = 0.3712` / LORO `0.2167`) | **Completed & released (`v0.3.0-m2-ml-baseline`)** |
| **M2 Attempt 2 — Controlled TerraMind Fine-Tuning (`exp005`)** (`tm_small_ft4_doy_attn_wce` with DOY temporal attention: Official Test Fold 5 `mIoU = 0.3249`, `B-Prec@10m = 0.5936`, LORO `0.2171`; durable weights verified in `checkpoints/v0.4.0-m2/`) | **Completed & released (`v0.4.0-m2-terramind-eval`)** |
| **M3–M5 — System 2 reasoning agents, spatiotemporal memory, physical simulation, 3D digital twin** | **Next (M3–M5)** |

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
- `experiments/exp005-m2-terramind-finetuning/manifest.json`

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system boundaries (implemented vs. planned)
- [ROADMAP.md](ROADMAP.md) — incremental milestones
- [EVAL.md](EVAL.md) — scientific evaluation protocol and measured baseline metrics
- [AGENTS.md](AGENTS.md) — tool-neutral AI coding agent governance and remote compute instructions
- [CONTRIBUTING.md](CONTRIBUTING.md) — development, review, and upstream contribution workflow
- [SECURITY.md](SECURITY.md) — vulnerability reporting and credential/data safety
- [docs/adr/](docs/adr/) — Architecture Decision Records
- [NOTICE](NOTICE) & [CITATION.cff](CITATION.cff) — Apache-2.0 / CC-BY-4.0 attribution and scientific citations
