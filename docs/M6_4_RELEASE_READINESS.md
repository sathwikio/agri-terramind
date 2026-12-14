# M6.4 scientific hardening and release readiness

**Disposition.** Ready for independent M6.4 review. Public distribution still
requires maintainer approval of the first package version, readiness review
of the portability limitations below, and authorized publisher setup.

Starting commit `88edc28419e0dd46b743319026b54b12dfcc3441` on
`feature/pypi-release`. The recovery base, historical release tags, experiment
records, and frontend source are preserved. The engineering distributions
retain version 1.0.0. The proposed first public library version is **0.1.0**.
See the [versioning policy](VERSIONING.md) and the
[branch CI runs](https://github.com/sathwikio/terradune/actions/workflows/ci.yml?query=branch%3Afeature%2Fpypi-release).

## Scientific safeguards and archived parity

- GeoTIFF ingestion now requires a shared projected CRS and dimensions, finite
  square north-up grids, and matching pixel spacing, affine origin and extent.
  The absolute corner tolerance is one millionth of a pixel per axis. Square
  pixel dimensions must agree within 1e-9 relative. Geographic grids need
  deliberate reprojection. An incompatible input reports the failing path and
  grid property. Real fixtures tested a one-pixel shift, resolution change,
  rotation/shear, orientation flip, rectangular pixels, angular coordinates,
  labelled band mismatch, file masks, nodata, and conversion from US survey
  feet to metres. Masking preserves valid raw samples and honours band schema
  nodata. Unlabelled bands depend on the caller's ordering.
- The CRS entry point raises `ValueError` consistently for unknown/invalid CRS
  definitions and invalid coordinates, with or without PyProj. Representative
  northern and southern UTM tests measured **0.024569 m maximum geodesic
  discrepancy** against PyProj across **45** samples and use a 0.10 m test
  tolerance. Precision is limited by six-decimal output and the inverse series.
  The built-in UTM path is limited to WGS84 UTM zones and its documented
  latitude and easting domains. The projection test also checks France
  Lambert-93 reference parity, Web Mercator fallback, and rejected coordinates.
- An isolated benchmark identifier cannot trigger historical PASTIS context.
  The automatic branch checks the canonical dataset declaration, compatible
  CRS, and a recorded study tile. Explicit historical or custom benchmark
  context remains possible through the reasoner's opt-in. The declaration
  itself carries no cryptographic authentication or proof of matching inputs.
- All eight per-tile M2 LORO mIoU values matched archived `exp004` and
  `exp005`. Their aggregate references are 0.2167 and 0.2171. Re-evaluation
  from the archived Fold 5 confusion matrices reproduced mIoU and accuracy
  to four decimals (0.3712 and 0.7333 for LightGBM, 0.3249 and 0.7189 for
  TerraMind). The M3 routing archive records ECE 0.0633. The tests and
  example preserve the separation of observations, derived features,
  AI estimates and simulations. Claims retain layer-specific citations.
- All four current Alsace scenario parameter hashes match `exp007`. Archived
  storage-organ outputs are 11,504.54, 11,285.92, 10,977.39 and 8,571.37 kg/ha.
  Existing synthetic WOFOST replay, water balance and simulation-provenance
  tests passed on PCSE 6.1.1. PCSE and the WOFOST runner were kept at parity.
  The original PASTIS array cache, regional model checkpoints, probability
  bundles, original NASA POWER weather cache, simulation snapshots and M5
  web bundle are absent in this checkout. The archive comparison establishes
  reference parity, with no fresh French inference or scenario reconstruction.
  [Scientific evaluation](../EVAL.md) · [Limitations](SCIENTIFIC_LIMITATIONS.md)

## Verification

Linux Cloud, uv 0.13.9, Ruff 0.17.7, mypy 2.4.1, pytest 9.2.0, coverage
7.18.0, Node 24.22.3 and npm 11.19.1 in the independent run. The lock provides
PyProj 3.7.2 and Rasterio 1.4.4 on 3.11, and PyProj 3.8.0 and Rasterio 1.5.2
on 3.12–3.13.

| Check | Result |
|---|---|
| Python 3.11.18, dev + geo + sim | 102 passed in 22.41 s, two upstream Rasterio/Affine deprecation warnings |
| Python 3.12.14, dev + geo + sim | 102 passed in 19.31 s |
| Python 3.13.18, dev + geo + sim | 102 passed in 20.23 s |
| Exact statement coverage per combined run | 3,763 / 4,043 = **93.07444966608954%**. CI compares integer counts before rounding. |
| Python 3.12.14, dev + sim | 94 passed, 8 skipped in 7.57 s. Skips are new checks that need GeoTIFF or PyProj support. |
| Ruff and mypy | Ruff passed for source, tests and examples with explicit first-party classification. mypy passed for 43 files. |
| Frontend | Type check passed, four tests passed, Vite build passed with a 1.33 MB JavaScript chunk advisory. |
| Build and strict Twine | Wheel and sdist passed. Both are below 500 KiB. |
| Extracted sdist | Rebuilt an identical wheel. All 102 tests in the extracted source archive passed with dev + geo + sim on Python 3.12.14. |
| Clean installed wheel | Base, geo, sim and combined passed on 3.11.18, 3.12.14 and 3.13.18, for 12 configurations. |

The sdist includes the seven archived manifest files and the original
`exp002` metrics JSON used by the regression tests. The wheel contains the
packages and attribution files. Neither artifact embeds native dependency
wheels, model weights, raw imagery or historical weather caches.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `terradune-1.0.0-py3-none-any.whl` | 127,850 | `db23bcd7eb8f9c5731af3f6e64cbfefa1c431a65c240aa364a1a9ab616474801` |
| `terradune-1.0.0.tar.gz` | 157,839 | `1ad0cf899724cceb9565da07daa8180bfb570bf291f5fb4270c6e00401566795` |

Commands used, with workspace paths abbreviated. Repeat the quality block
with `3.11`, `3.12`, and `3.13`. PCSE tried to initialize in the read-only
account home on Cloud. Local checks ran with `env -u USER TMPDIR=<writable-dir>`
so PCSE chose its temporary-folder fallback. GitHub-hosted jobs use their
normal writable account homes.

```sh
uv sync --locked --extra dev --extra geo --extra sim --python 3.12
uv run --no-sync ruff check src tests examples
uv run --no-sync mypy src/terradune src/agri_terramind
uv run --no-sync pytest --cov=src/terradune --cov-report=json --tb=short

uv build --out-dir /absolute/path/to/dist
uvx twine check --strict /absolute/path/to/dist/*
tar -xzf /absolute/path/to/dist/terradune-1.0.0.tar.gz
cd terradune-1.0.0
uv build --wheel --out-dir /absolute/path/to/rebuilt
uv venv --python 3.12
uv pip install --python .venv/bin/python '/absolute/path/to/rebuilt/terradune-1.0.0-py3-none-any.whl[geo,sim,dev]'
.venv/bin/python -m pytest tests --tb=short
```

For wheel tests, copy [the example](../examples/synthetic_field/) outside
the checkout, create a separate `uv venv --python <version>` for each row,
and run `uv pip check` after installing. The commands below assume an active
fresh environment and an absolute `WHEEL_FILE` path.

| Configuration | Install command | Example command |
|---|---|---|
| Base | `uv pip install "$WHEEL_FILE"` | `python -I field.py out-base` |
| Geo | `uv pip install "$WHEEL_FILE[geo]"` | `python -I field.py out-geo --geo` |
| Sim | `uv pip install "$WHEEL_FILE[sim]"` | `python -I field.py out-sim --sim` |
| Combined | `uv pip install "$WHEEL_FILE[geo,sim]" lightgbm==4.6.0` | `python -I field.py out-combined --geo --sim --twin` |

From `web/`, run `npm ci`, `npm run typecheck`, `npm test` and
`npm run build`. The [earlier CI checkpoint](https://github.com/sathwikio/terradune/actions/runs/49415441851)
passed quality and frontend but exposed a missing soil parameter in the new
installed-wheel WOFOST example. The example now uses the full documented EC3
reference soil profile. All 12 local installed-wheel runs passed after the fix.
The [next CI run](https://github.com/sathwikio/terradune/actions/runs/49415911455)
passed the installed-wheel checks but its inherited active environment took
precedence during sdist test setup. Installation now explicitly targets the
extracted archive's new environment.

## Dogfooding

The independent example project ran from a copy outside the checkout, using
only an installed wheel for TerraDune imports. It is 229 physical application
lines in one script, plus a README. The base workflow uses the wheel and NumPy.
Geo adds Rasterio/PyProj, sim adds PCSE, and combined twin mode adds an external
LightGBM installation. Across three interpreters, measured wall times were
0.679–0.795 s base, 0.817–0.969 s geo, 1.704–1.725 s sim, and 8.618–9.039 s
combined. The sim-only runs used an already initialized PCSE cache and the
combined runs included first-use crop-parameter setup. All runs included
interpreter startup and exclude package installation.

The example screened a generated 4×4 scene, found a clear-pixel fraction of
1.000, and computed mean NDVI of 0.760. Its base dossier contained three
claims with complete traceability. The combined run recorded a generated
LightGBM estimate in its own layer and contained four claims including a
rejected yield hypothesis. The twin contained one synthetic unit, seven
hashed files and 10,074 bytes of assets. Its checksums independently matched
the exported manifest. WOFOST ran 136 days with peak LAI 5.428. These values
are application smoke outputs for generated inputs and assumed soil
parameters. They carry no crop accuracy or real field interpretation.

Dogfooding found usability gaps. Memory's historical schema only accepts
LightGBM and TerraMind lineages even though the adapter interface accepts
arbitrary families. Twin export still requires the two legacy probability
NPZ inputs and an AI record in memory. The example supplies the same
synthetic LightGBM probabilities twice and labels this explicitly. PCSE
needs a first-use parameter cache and full soil parameters even for
potential mode. Synthetic twin geometry now has a documented opt-in and
remains visibly labelled.

## Dependencies and redistribution

| Group | Audit outcome |
|---|---|
| Core | DuckDB (MIT), NumPy (BSD-3-Clause with separately licensed bundled components) and PyArrow (Apache-2.0). TerraDune declares them as external packages. |
| Geo | PyProj (MIT) and Rasterio (BSD-3-Clause). Redistributing a binary environment requires reviewing its PROJ, GDAL, database and native-code notices. TerraDune ships no such binaries. |
| Sim | PCSE 6.1.1 is retained. The installed PCSE notice cites EUPL 1.1 or later, and the project NOTICE identifies EUPL 1.2. The pin uses BSD-licensed `traitlets-pcse` 5.0.0.dev0, which may require an sdist build. PCSE's crop parameter cache is separate upstream content. Review its terms before bundling. |
| Remote | Legacy research-runner dependency set. Locked direct dependencies include TerraTorch (Apache-2.0 and MIT metadata for 1.2.16), Diffusers (Apache-2.0), Albumentations (MIT for 2.0.8), rioxarray (Apache-2.0), Rasterio and PyProj. Native and GPU transitive dependencies, external model weights, and CUDA terms require their own application-specific audit. The remote stack was reviewed from metadata and kept for research compatibility. The CI matrix does not install it. |
| Dogfooding | LightGBM 4.6.0 (MIT) is installed only for the standalone twin. Its own binary dependencies retain their upstream terms. Example imagery and weather are generated. |

The sdist redistributes only the selected historical derived metadata with
`LICENSE` and `NOTICE`. Data and model redistribution follow the original
terms. Esri basemap imagery is external and its terms apply to independent
redistribution or deployment. No audit finding requires changing the
verified PCSE pin in this milestone. [Third-party notices](../NOTICE)

## API and release gates

Reviewed all 73 exports and proposed classifications for 42 stable,
30 experimental, and one internal compatibility symbol. The
[API inventory](API.md) links each export to its implementation. The public
distribution version decision, package ownership, and publisher authorization
remain outstanding. Also review the legacy `[remote]` support policy, model
lineage portability, twin input schema, and PCSE's external parameters before
making stronger deployment promises. The workflow is manually gated and
publication remains disabled. No release tag was created.
