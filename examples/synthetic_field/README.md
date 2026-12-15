# Synthetic field example

Copy this directory outside the checkout and install the built TerraDune wheel
into a fresh Python 3.11–3.13 environment. The script uses generated inputs and
does not read from the TerraDune checkout.

| Run | Installed requirements |
|---|---|
| `python field.py output` | TerraDune wheel and its base dependencies |
| `python field.py output --geo` | Wheel with `[geo]` |
| `python field.py output --sim` | Wheel with `[sim]` |
| `python field.py output --geo --sim --twin` | Wheel with `[geo,sim]` and `lightgbm==4.6.0` |

Use a new output directory each time. The simulation uses generated weather.
PCSE can fetch upstream crop-parameter files on its first run and needs a
writable runtime directory. Repeat runs can use its local cache.

The script generates Sentinel-2-like reflectances and optionally writes them
to a GeoTIFF. It screens the pixels, computes NDVI, runs an adapter using a
two-class taxonomy, and validates a cited dossier from DuckDB. The base path
runs a NumPy classifier in memory. The twin path trains LightGBM on generated
samples and persists its lineage, then exports the same probability array in
both legacy model slots. These scores provide no evidence of model agreement
or field performance. The optional WOFOST run writes a separate simulation
summary using synthetic daily weather. The script labels the geometry as
synthetic and explicitly opts into its use.

Outputs include `field.duckdb` and `evidence.json`. Depending on selected
options, the script also writes `observation.tif`, a checksummed `twin/` bundle,
and `weather.csv` with `simulation.json`.
