# ADR-0010: M4.1 WOFOST 7.2 / PCSE Physical Crop Simulation Coupling

- **Status:** Accepted (M4.1 — `feat/m4-wofost-simulation-coupling`)
- **Date:** 2026-12-13

## Context

Milestone M4 couples an established physics-based crop simulator to the verified M3 perception, DuckDB spatiotemporal memory, and System 2 reasoning platform ([ADR-0007](0007-m3-system1-routing-and-provenance.md)–[ADR-0009](0009-m3-system2-reasoning-architecture.md)), preparing daily crop growth and water-balance trajectories for the M5 interactive agricultural digital twin.

## Decisions

### 1. Simulator Selection, Pinned Optional Dependency & Licensing
- **Selected Simulator:** **WOFOST 7.2** via **PCSE** (`pcse==6.1.1`), installed strictly as an optional dependency group (`[project.optional-dependencies] sim = ["pcse==6.1.1"]`). No PCSE source code is vendored; EUPL-1.2 and NASA POWER public-domain attributions are recorded in `NOTICE`.
- **SWAT Deferred:** Watershed-scale hydrology is deferred because `1.28 km × 1.28 km` disconnected PASTIS patches lack stream networks, DEM sub-basin delineation, and river gauge calibration data.

### 2. Focused Historical Reconstruction Scope (Alsace 2019 Grain Maize)
- **Target Unit:** `patch_40393` (`t32ulu`, Alsace / Upper Rhine Plain, NE France; verified official `EPSG:2154` centroid `(1026550.2, 6776287.7)` → WGS84 `(48.0054°N, 7.3812°E)` via exact IGN Lambert-93 inverse projection in `simulation/weather.py`).
- **Epistemic Separation:**
  - *Observed measurements:* PASTIS Sentinel-2 reflectance & derived NDVI (2018–2019).
  - *AI-Estimated input:* M3 frozen router estimated `38.1%` Corn among accepted pixels (`8.0%` abstained, `ABSTAINED_CLASS_ID = 255` excluded) — **never** treated as a verified farmer crop declaration.
  - *Gridded reanalysis weather:* 365 daily 2019 NASA POWER records with variable-specific native grid resolutions — **MERRA-2 meteorology/precipitation at `0.5° × 0.625°`** (`TMIN`, `TMAX`, `VAP`, `WIND`, `RAIN`) and **CERES SYN1deg solar irradiance at `1.0° × 1.0°`** (`IRRAD`), plus PCSE Penman `E0`/`ES0`/`ET0` derived from those fields — in explicit native units (`J m-2 d-1`, `degC`, `hPa`, `m s-1`, `cm d-1`), cached offline outside Git with SHA-256 `bundle_manifest.json` (`checkpoints/v0.6.0-m4/weather/patch_40393_2019/`).
  - *Assumed reference parameters (explicitly tagged, never optimized against satellite data):* WOFOST 7.2 `Grain_maize_201` cultivar, regional Alsace sowing dates (`2019-04-20` baseline, `2019-05-05` sensitivity), and WOFOST EC reference soils (`EC3` medium loam `SMFCF=0.36/SMW=0.15/SM0=0.43/RDMSOL=100cm/WAV=60cm` vs. combined `EC2` sandy loam + initial water sensitivity `SMFCF=0.25/SMW=0.09/SM0=0.40/RDMSOL=80cm/WAV=40cm`; audit verified that both `WAV=40cm` and `WAV=60cm` exceed `EC2` saturation capacity `24.8cm` above `SMW`, so `EC2` starts saturated on `2019-04-01` and yields identical `TWSO` under either `WAV`).

### 3. DuckDB Persistence & M5 Trajectory Preservation (`src/agri_terramind/simulation/`)
- Reuses the existing DuckDB `simulated_outputs` schema (`SCHEMA_VERSION = 1`) with **zero schema migrations**: scalar end-of-season & phenology summaries persist in `simulated_outputs` (`provenance_layer="simulated"`), while full daily trajectories (`DVS`, `LAI`, `TAGP`, `TWSO`, `SM`, `TRA`, `RD`) persist as SHA-256-indexed external JSON artifacts in `artifact_registry` (`provenance_layer="simulated"`) for future M5 visualization.
- Enforces historical reconstruction semantics (`forcing_observation_cutoff_date="2019-12-31"`, explicit `generated_at` / `available_at` timestamps), numerical sanity, physical water-balance closure residual verification (`|WBALRT|`, `|WBALTT|`, and independent `(WI + WLOWI + TOTINF + TOTIRR) - (W + WLOW + WTRAT + EVST + EVWT + LOSST) < 1e-2 cm` in `Wofost72_WLP_CWB`), omission of potential-mode soil moisture (not a physical water-balance trajectory), and bit-exact deterministic replay.
- GitHub Actions CI installs `--extra dev --extra sim` so offline WOFOST 7.2 integration tests execute on every push/PR without skipping.

## Measured M4.1 Results (`patch_40393`, Alsace 2019, local CPU, `$0` cost)
- `potential_baseline` (`Wofost72_PP`, `2019-04-20`): `TWSO = 11,504.5 kg/ha`, `TAGP = 21,973.6 kg/ha`, `max_LAI = 4.99` (DOY `202`), `DVS = 2.00`, `SM = N/A (potential mode)`.
- `water_limited_reference` (`Wofost72_WLP_CWB`, `EC3`, `2019-04-20`): `TWSO = 11,285.9 kg/ha`, `TAGP = 21,755.0 kg/ha`, `max_LAI = 4.99` (DOY `202`), `mean_SM = 0.319`, `|WB residual| < 1e-6 cm`.
- `sowing_date_sensitivity_late` (`Wofost72_WLP_CWB`, `EC3`, `2019-05-05`): `TWSO = 10,977.4 kg/ha`, `TAGP = 22,702.3 kg/ha`, `max_LAI = 5.89` (DOY `203`), `mean_SM = 0.315`, `|WB residual| < 1e-6 cm`.
- `soil_sensitivity_sandy_loam` (`Wofost72_WLP_CWB`, combined `EC2 + RDMSOL=80cm + WAV=40cm`, `2019-04-20`): `TWSO = 8,571.4 kg/ha`, `TAGP = 18,699.7 kg/ha`, `max_LAI = 4.75` (DOY `197`), `mean_SM = 0.210`, `|WB residual| < 1e-6 cm`.

## Limitations
- Zero field-measured yield, soil, irrigation, or sowing-date ground truth exists in PASTIS; outputs are uncalibrated historical reconstructions, **not** field-validated yield claims or calibrated uncertainty intervals.
- Sentinel-2 NDVI vs. simulated WOFOST LAI provides a qualitative phenology consistency check only.
