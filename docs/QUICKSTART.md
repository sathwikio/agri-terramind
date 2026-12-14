# Installed-wheel quickstart

Build the distribution from the release branch with `uv build`. Copy
`examples/synthetic_field` outside the checkout and create a fresh environment
there. Use an absolute path to the built wheel.

```sh
uv venv --python 3.12
uv pip install '/absolute/path/to/terradune-1.0.0-py3-none-any.whl'
.venv/bin/python -I field.py output-base
```

The base workflow generates a small Sentinel-2-like observation, screens it,
computes NDVI, runs a two-class callable adapter, and writes a validated
evidence dossier. Inspect `output-base/evidence.json` for claim categories,
citations, limitations, and the rejected yield hypothesis.

Use a fresh environment or install the matching wheel extra to enable an
additional example.

```sh
uv pip install '/absolute/path/to/terradune-1.0.0-py3-none-any.whl[geo,sim]'
uv pip install 'lightgbm==4.6.0'
.venv/bin/python -I field.py output-combined --geo --sim --twin
```

This run reads a generated projected GeoTIFF, runs PCSE against a generated
weather CSV, and produces a static twin bundle. See the example's README for
individual options and the PCSE first-run cache requirement. All example
inputs and outputs are synthetic.
