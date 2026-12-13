# ADR-0002: Multi-Backend Remote Compute Routing

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Local development runs on an Apple Silicon MacBook without NVIDIA CUDA GPUs. Substantial ML training, inference, and geospatial processing must run remotely using official, tool-agnostic CLIs with strict cost controls.

## Decision
Route workloads across three validated official CLIs:
1. **Google Colab CLI (`colab`):** Default for interactive/iterative single-GPU experiments (free-tier NVIDIA T4, `15 GiB` VRAM).
2. **Kaggle CLI (`kaggle`):** Default for unattended batch GPU runs (free `30h/week` dual-T4 `30 GiB` VRAM, private notebooks deleted after retrieval).
3. **Google Cloud CLI (`gcloud`):** Reserved for explicitly approved CPU-only workloads (up to `12` vCPUs global Free Trial quota, `--max-run-duration` auto-delete ceiling, `--project` always passed explicitly). Free Trial `GPUS_ALL_REGIONS = 0` precludes GCP GPU VMs.

## Consequences
- Zero GCP credit spend during normal ML experimentation.
- Works identically across OpenCode, Codex CLI, OMP, and standard terminal sessions without proprietary wrappers.
- Requires explicit cleanup verification (`colab sessions`, `kaggle kernels list -m`, `gcloud compute instances list`) after every remote run.
