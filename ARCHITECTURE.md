# Architecture

## Design Principle

`agri-terramind` consumes upstream foundation models (`IBM/terramind`, `torchgeo/terratorch`) through their official Python/registry interfaces rather than vendoring model weights or duplicating backbone implementations. Scientific measurements, AI-generated estimates, and physical simulation outputs are strictly separated data layers.

---

## System Boundaries (Implemented vs. Planned)

| Layer | Responsibility | Status |
| --- | --- | --- |
| **0. Evaluation & Governance (`src/agri_terramind/`)** | Confusion-matrix metrics, native-CRS spatial leakage auditing, immutable experiment manifest validation | **Implemented (`v0.1.0`)** |
| **1. Remote Compute Orchestration** | Official CLI workflows for Colab T4, Kaggle T4×2, and approval-gated GCP CPU | **Validated (`v0.1.0`)** |
| **2. Geospatial Data Engineering** | European agricultural datasets (Sentinel-2/1, LiDAR/DEM, weather, soil, parcel boundaries) stored as COG, GeoParquet, and OGC STAC catalogs | **Planned (M1)** |
| **3. System 1 Perception** | TerraMind (tiny/small/base, temporal wrapper, TiM) and justified domain specialist models for crop mapping, anomaly detection, and biophysical estimation | **Baseline validated; European fine-tuning planned (M2)** |
| **4. Persistent Spatiotemporal Memory** | Parcel- and field-level time-series store separating observed sensors, model predictions (with uncertainty), and historical interventions | **Planned (M3)** |
| **5. Physical Simulation Engines** | Integration with established crop growth, hydrology, and environmental simulators (e.g., WOFOST/PCSE, SWAT/hydrological models) — never replaced by LLM text generation | **Planned (M4)** |
| **6. System 2 Scientific Reasoning** | Evidence-based scientific agents and decision models querying memory, perception outputs, and simulator runs with explicit provenance | **Planned (M4–M5)** |
| **7. Interactive 3D Scientific Visualization** | Terrain and weather-style interactive 3D visualization of fields, topography, hydrology, and temporal crop evolution | **Planned (M5)** |

---

## Upstream Relationship

- **Upstream consumption:** Pinned `terratorch` and `diffusers` versions recorded per experiment manifest.
- **Upstream contributions:** Reusable fixes discovered during our research (e.g., notebook inference normalization, dependency compatibility) are developed on isolated branches in `sathwikio/terramind` (fork of `IBM/terramind`) without mixing private research history.
