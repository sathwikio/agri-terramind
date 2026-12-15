![TerraDune agricultural digital twin over Alsace](docs/media/hero-banner.png)

# TerraDune

[![PyPI](https://img.shields.io/pypi/v/terradune)](https://pypi.org/project/terradune/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://pypi.org/project/terradune/)
[![CI](https://github.com/sathwikio/terradune/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sathwikio/terradune/actions/workflows/ci.yml)
[![Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

TerraDune is a Python library for geospatial agricultural research. It links satellite observations, crop predictions and growth simulations to their sources so researchers can trace each claim to the evidence available on a given date.

[PyPI](https://pypi.org/project/terradune/) · [Documentation](docs/) · [Live digital twin](https://terradune.vercel.app/) · [Python 0.1.0 release](https://github.com/sathwikio/terradune/releases/tag/python-v0.1.0)

## Installation and quickstart

Install the core library with Python 3.11 or later.

```bash
pip install terradune
```

For GeoTIFF ingestion and crop simulation, install the optional dependencies together.

```bash
pip install "terradune[geo,sim]"
```

This core example computes the normalized difference vegetation index (NDVI) for a synthetic Sentinel-2 image. The array axes are time, band, row and column.

```python
import numpy as np
from terradune import compute_spectral_indices, scale_s2_reflectance

image = np.full((1, 10, 16, 16), 1500, dtype=np.float32)
image[:, 2] = 600   # B04, red
image[:, 6] = 4500  # B08, near infrared
indices = compute_spectral_indices(scale_s2_reflectance(image))
ndvi = indices[0, 0]
print(f"Mean NDVI: {ndvi.mean():.3f}")
```

Follow the [Quickstart](docs/QUICKSTART.md) to run the [standalone field example](examples/synthetic_field/README.md). Only the optional twin example requires `lightgbm==4.6.0`. On macOS, run `brew install libomp` before installing LightGBM.

## Capabilities

- Ingest satellite arrays or aligned GeoTIFFs, screen for clouds, shadows and missing data, and extract spectral features.
- Configure dataset schemas, sensor bands and crop taxonomies. Wrap predictors with model adapters and retain uncertainty alongside crop estimates.
- Store dated, georeferenced evidence in DuckDB. Apply deterministic rules to check citations, provenance and support for claims.
- Run WOFOST crop growth scenarios through PCSE and export georeferenced data bundles for a digital twin.

## Scientific principles

TerraDune records how each piece of evidence was produced.

- **Observed** records contain measurements such as satellite reflectance.
- **Observed-derived** records contain calculations from measurements, such as NDVI.
- **AI-estimated** records contain model predictions, such as crop class probabilities.
- **Simulated** records describe what a physical model produces under specified weather, soil and management assumptions.

A low NDVI alone cannot establish drought stress. The validator checks the evidence behind a claim and can reject an unsupported diagnosis. Tests verify that these rules work. Field measurements are still necessary to validate agronomic conclusions.

## Architecture

The [Python package](src/terradune/) connects data ingestion and prediction to a shared evidence store. The reasoner retrieves records available by a selected cutoff date and checks claims against them.

![Original research architecture from satellite ingestion through evidence storage, reasoning, simulation and visualization](docs/media/architecture.svg)

The diagram shows the original research application. See the [architecture notes](ARCHITECTURE.md) for its design and the [API reference](docs/API.md) for the current library.

## Agricultural digital twin

The [live digital twin](https://terradune.vercel.app/) presents the French PASTIS experiments. An uncertainty-aware router combined TerraMind and LightGBM crop predictions and could abstain on uncertain pixels. For a maize study site in Alsace, the application also displays WOFOST growth scenarios. See [EVAL.md](EVAL.md) for protocols and results.

![Walkthrough of Explorer and Research modes](docs/media/demo-walkthrough.gif)

### Explorer

The crop map shows where the router assigned a class and where it abstained.

![Routed crop map with abstained pixels](docs/media/explorer-mode.png)

### Research

Compare satellite-derived vegetation indices with simulated crop development and inspect the supporting evidence.

![Research view with expanded WOFOST charts](docs/media/research-mode.png)

## Verification and reproducibility

The [0.1.0 verification record](https://github.com/sathwikio/terradune/releases/tag/python-v0.1.0) reports 102 passing Python regression tests, 93.07445% statement coverage and 73 declared public API exports. Verification covered Python 3.11 through 3.13 on Linux and Python 3.12 on native Apple Silicon. Independent checks covered the production PyPI artifacts and fresh installations.

Run the development checks from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --extra dev --extra geo --extra sim --python 3.12
uv run --no-sync ruff check src tests examples
uv run --no-sync mypy src/terradune src/agri_terramind
uv run --no-sync pytest --cov=src/terradune --cov-report=json
```

Full [historical reproduction](https://github.com/sathwikio/terradune/issues/6) requires external PASTIS inputs, trained checkpoints, prediction bundles and cached weather data absent from the checkout.

## Scientific limitations

- Synthetic examples verify software behavior. [International agronomic validation](https://github.com/sathwikio/terradune/issues/4) remains open. The French study reused a test fold and lacks the regional holdout checkpoints needed to assess transfer.
- [Stored model lineage](https://github.com/sathwikio/terradune/issues/1) supports LightGBM and TerraMind. [Twin export](https://github.com/sathwikio/terradune/issues/2) still requires two legacy probability inputs and a matching estimate in memory.
- The French WOFOST simulations are uncalibrated. Their spread reflects sensitivity to assumptions and cannot establish field yield or its confidence interval.

See the [scientific limitations](docs/SCIENTIFIC_LIMITATIONS.md) for details.

## Documentation and history

[Dataset extension](docs/DATASET_EXTENSION.md) · [Model adapters](docs/MODEL_ADAPTERS.md) · [Versioning](docs/VERSIONING.md) · [Changelog](CHANGELOG.md)

The library evolved from the [research application v1.0.0-agri-terramind](https://github.com/sathwikio/terradune/releases/tag/v1.0.0-agri-terramind). The public Python release line began with [python-v0.1.0](https://github.com/sathwikio/terradune/releases/tag/python-v0.1.0). M7 and M8 remain future research directions.

## Contributing, citation and license

Sathwik Golamari · [Contributing](CONTRIBUTING.md) · [Citation](CITATION.cff) · [Apache License 2.0](LICENSE) · [NOTICE](NOTICE)

The research application uses IBM and ESA's TerraMind, TerraTorch, LightGBM, the PASTIS benchmark, Wageningen Environmental Research's PCSE/WOFOST and NASA POWER weather data. Esri World Imagery provides undated map context and AWS Open Data hosts Mapzen Terrarium elevation tiles. See NOTICE for upstream credits and terms.
