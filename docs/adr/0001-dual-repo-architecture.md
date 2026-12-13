# ADR-0001: Dual-Repository Architecture (Private Research Repo + Public Contribution Fork)

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
We are building an independent agricultural geospatial intelligence platform based on IBM/ESA TerraMind while also intending to contribute reusable fixes upstream to `IBM/terramind` and `torchgeo/terratorch`.

## Decision
Maintain two strictly separated repositories:
1. **`sathwikio/agri-terramind` (Private):** Independent agricultural research repository consuming `terratorch` and TerraMind via pinned dependencies and official interfaces without vendoring upstream model code.
2. **`sathwikio/terramind` (Public fork of `IBM/terramind`):** Dedicated exclusively to upstream-aligned contribution branches, preserving clean upstream Git history. Local remotes disable pushes to `upstream` (`IBM/terramind`) and require explicit approval before pushing to `origin` (`sathwikio/terramind`).

## Consequences
- Eliminates risk of accidentally publishing private research history or configurations to a public fork.
- Keeps upstream PRs minimal, clean, and easy for IBM/TorchGeo maintainers to review.
- Requires recording exact upstream commit SHAs in every experiment manifest.
