# agri-terramind

An agricultural geospatial intelligence platform built on IBM and ESA's [TerraMind](https://github.com/IBM/terramind) foundation model and [TerraTorch](https://github.com/torchgeo/terratorch).

## Current Status (`v0.1.0-baseline`)

This repository is at the **foundation and baseline reproduction** stage. It is **not** yet a completed agricultural intelligence platform.

| Capability | Status |
| --- | --- |
| Remote GPU/CPU execution workflow (Colab CLI, Kaggle CLI, GCP CLI) | **Validated** |
| Experiment 1: `terramind_v1_tiny_generate` any-to-any inference (`S2L2A → LULC, DEM, NDVI`) | **Completed & archived** (`experiments/exp001-terramind-tiny-generation/`) |
| Experiment 2: `terramind_v1_small` 3-epoch multitemporal crop baseline + leakage audit | **Completed & archived** (`experiments/exp002-multitemporal-crop-baseline/`) |
| Core evaluation & native-CRS leakage auditing package (`src/agri_terramind/`) | **Implemented & unit-tested** |
| European agricultural data engineering (STAC / COG / GeoParquet) | **Planned (M1)** |
| Spatially & temporally blocked crop training + non-AI baselines | **Planned (M2)** |
| System 2 scientific agents, spatiotemporal memory, physical simulators, 3D visualization | **Planned (M3–M5)** |

## Local Development Setup

Heavy training and inference run remotely (see [AGENTS.md](AGENTS.md)). Local setup is lightweight for orchestration, evaluation utilities, and tests:

```bash
uv sync --extra dev
uv run ruff check src tests
uv run mypy src/agri_terramind
uv run pytest
```

## Reproducing the Baseline Experiments

See the immutable manifests and scripts under:
- `experiments/exp001-terramind-tiny-generation/manifest.json`
- `experiments/exp002-multitemporal-crop-baseline/manifest.json`

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system boundaries (implemented vs. planned)
- [ROADMAP.md](ROADMAP.md) — incremental milestones
- [EVAL.md](EVAL.md) — scientific evaluation protocol and measured baseline metrics
- [AGENTS.md](AGENTS.md) — tool-neutral AI coding agent governance and remote compute instructions
- [CONTRIBUTING.md](CONTRIBUTING.md) — development, review, and upstream contribution workflow
- [SECURITY.md](SECURITY.md) — vulnerability reporting and credential/data safety
- [docs/adr/](docs/adr/) — Architecture Decision Records
- [NOTICE](NOTICE) & [CITATION.cff](CITATION.cff) — Apache-2.0 / CC-BY-4.0 attribution and scientific citations
