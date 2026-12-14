# TerraDune

[![Live 3D Digital Twin](https://img.shields.io/badge/Live_Demo-terradune.vercel.app-2d6a4f)](https://terradune.vercel.app)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/sathwikio/terradune/blob/main/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/downloads/)

**TerraDune** is an open-source, evidence-grounded Python library for agricultural Earth observation, epistemic spatiotemporal memory, deterministic System 2 reasoning, and optional physics-based crop simulation (WOFOST 7.2 / PCSE).

- **Live 3D Digital Twin:** [https://terradune.vercel.app](https://terradune.vercel.app)
- **Source Code:** [https://github.com/sathwikio/terradune](https://github.com/sathwikio/terradune)
- **Scientific Evaluation Protocol:** [EVAL.md](https://github.com/sathwikio/terradune/blob/main/EVAL.md)
- **Architecture:** [ARCHITECTURE.md](https://github.com/sathwikio/terradune/blob/main/ARCHITECTURE.md)
- **Changelog:** [CHANGELOG.md](https://github.com/sathwikio/terradune/blob/feature/pypi-release/CHANGELOG.md)

## Installation

Install the lightweight core library (`duckdb`, `numpy`, `pyarrow`):

```bash
pip install terradune
```

Install with optional WOFOST 7.2 / PCSE physical crop simulation support:

```bash
pip install "terradune[sim]"
```

## Installed-wheel workflows

The base examples use generated inputs. Use `[geo]` for
GeoTIFF ingestion and extra coordinate systems, and `[sim]` for WOFOST.
The research-script `[remote]` extra is a legacy dependency set.

- [Quickstart](https://github.com/sathwikio/terradune/blob/feature/pypi-release/docs/QUICKSTART.md)
- [API inventory](https://github.com/sathwikio/terradune/blob/feature/pypi-release/docs/API.md)
- [Dataset extension guide](https://github.com/sathwikio/terradune/blob/feature/pypi-release/docs/DATASET_EXTENSION.md)
- [Model adapter guide](https://github.com/sathwikio/terradune/blob/feature/pypi-release/docs/MODEL_ADAPTERS.md)
- [Scientific limitations](https://github.com/sathwikio/terradune/blob/feature/pypi-release/docs/SCIENTIFIC_LIMITATIONS.md)
- [Versioning policy](https://github.com/sathwikio/terradune/blob/feature/pypi-release/docs/VERSIONING.md)

## Quickstart (Region-Independent)

```python
from pathlib import Path
import tempfile
import numpy as np

from terradune import (
    DeterministicAgriculturalReasoner,
    MemoryEvidenceRetriever,
    SpatialMetadata,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
    assess_pixel_quality,
    compute_confusion_matrix,
    compute_spectral_indices,
    scale_s2_reflectance,
    summarize_confusion_matrix,
)

# 1. 10-band Sentinel-2 quality screening & spectral indices on user arrays (T, 10, H, W)
s2 = np.full((1, 10, 16, 16), 1500, dtype=np.float32)
s2[:, 6] = 4500  # B08 NIR
s2[:, 2] = 600   # B04 Red
quality = assess_pixel_quality(s2)
indices = compute_spectral_indices(scale_s2_reflectance(s2))

# 2. Confusion-matrix evaluation with ignore_index
cm = compute_confusion_matrix(
    np.array([0, 1, 2, 19]),
    np.array([0, 1, 1, 0]),
    num_classes=3,
    ignore_index=19,
)
summary = summarize_confusion_matrix(cm, class_names=["background", "wheat", "maize"])

# 3. Epistemic DuckDB spatiotemporal memory + deterministic System 2 reasoning (any CRS)
with tempfile.TemporaryDirectory() as tmp:
    with SpatiotemporalMemoryStore(Path(tmp) / "memory.duckdb") as store:
        spatial = SpatialMetadata(
            patch_id=1,
            tile="us_midwest_14t",
            fold=1,
            native_crs="EPSG:32614",
            utm_epsg=32614,
            resolution_m=10.0,
            shape_hw=(16, 16),
            affine_transform=(10.0, 0.0, 500000.0, 0.0, -10.0, 4500000.0),
            extent=(500000.0, 4499840.0, 500160.0, 4500000.0),
        )
        store.register_spatial_unit(
            SpatialUnitRecord(
                unit_id="unit_us_001",
                unit_type="patch",
                spatial=spatial,
                geometry_wkt="POLYGON ((500000 4499840, 500160 4499840, 500160 4500000, 500000 4500000, 500000 4499840))",
                boundary_source="official_reference_footprint",
            )
        )
        bundle = MemoryEvidenceRetriever(store).retrieve_unit_evidence("unit_us_001")
        dossier = DeterministicAgriculturalReasoner().reason(bundle)
        assert dossier.validation.is_valid
```

## Core Capabilities

- **Observation Quality & Spectral Features (`terradune.data`, `terradune.features`):** 10-band Sentinel-2 cloud, shadow, snow, and partial-band nodata screening, quality-aware temporal selection with `max_date` causal guarding, vegetation/moisture spectral indices, and train-only channel normalization.
- **Scientific Evaluation & Leakage Gates (`terradune.eval`, `terradune.experiments`):** Confusion-matrix metrics (Macro mIoU, Macro F1, Pixel Accuracy), boundary precision/recall/F1/IoU, patch bootstrap CIs, native-CRS spatial leakage auditing, and atomic SHA-256 stage checkpointing.
- **System 1 Routing & Calibration (`terradune.perception`):** Dual-model capability-based routing with explicit abstention (`ABSTAINED_CLASS_ID = 255`), Jensen-Shannon divergence, predictive entropy, and empirical calibration (ECE).
- **Epistemic Spatiotemporal Memory (`terradune.memory`):** Embedded DuckDB store enforcing strict separation of `observed`, `observed_derived`, `ai_estimated`, and `simulated` layers, causal `as_of_date` queries, GeoParquet 1.1.0 export, and SHA-256 snapshots.
- **Deterministic System 2 Reasoning (`terradune.reasoning`):** Offline evidence retrieval, uncertainty/abstention assessment, deterministic claim synthesis, 100% citation traceability validation, and explicit rejection of unsupported optical diagnoses (disease, nutrient deficiency, drought stress, measured yield, legal parcel boundaries).
- **Physical Crop Simulation (`terradune.simulation`, optional `[sim]`):** WOFOST 7.2 / PCSE adapter with water-balance closure verification and SHA-256 offline weather cache support.

## Scientific Limitations & Governance

- Optical satellite indices alone cannot diagnose crop disease, nutrient deficiency, agronomic drought stress, measured harvest yield, or legal field boundaries.
- Raw model probabilities are not calibrated certainty, and aggregate bootstrap confidence intervals must not be interpreted as per-pixel or per-parcel confidence.
- Built-in WOFOST 7.2 presets (`build_alsace_maize_2019_scenarios`) represent uncalibrated historical 2019 reconstructions under assumed parameters, not measured yields or forecasts.
- Live PyTorch/TerraTorch and LightGBM training/inference scripts reside in the repository's `scripts/` directory; the core library operates on precomputed model probability arrays via `System1InferenceOutput`.

See [EVAL.md](https://github.com/sathwikio/terradune/blob/main/EVAL.md) and [NOTICE](https://github.com/sathwikio/terradune/blob/main/NOTICE) for full scientific methodology, limitations, and third-party attributions.

## License

Licensed under the [Apache License 2.0](https://github.com/sathwikio/terradune/blob/main/LICENSE). Optional `[sim]` dependency `pcse` is external and licensed under EUPL-1.2 (see [NOTICE](https://github.com/sathwikio/terradune/blob/main/NOTICE)).
