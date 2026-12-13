# Experiment `exp007-m4-wofost-simulation-coupling`

- **Milestone:** M4 — Physical Simulation Coupling (`feat/m4-wofost-simulation-coupling` + `feat/m4-system2-sim-integration-eval`)
- **Simulator:** WOFOST 7.2 via PCSE (`pcse==6.1.1`, `Wofost72_PP` and `Wofost72_WLP_CWB`)
- **Target Unit:** `patch_40393` (`t32ulu`, Alsace / Upper Rhine Plain, NE France; verified official `EPSG:2154` centroid `(1026550.21, 6776287.74)` → WGS84 `(48.005421°N, 7.381242°E)`)
- **Crop & Season:** Grain maize (`Grain_maize_201` assumed reference cultivar), historical **2019** growing season reconstruction (**NOT a forecast**).
- **Compute Cost:** `$0.00` (local CPU only; zero model retraining; zero LLM API calls).

## 1. Historical 2019 WOFOST 7.2 Results (`patch_40393`)

| Scenario | Mode | Sowing Date | Assumed Soil / Initial Water | Final `TWSO` (kg/ha) | Final `TAGP` (kg/ha) | Max `LAI` (DOY) | Maturity DOY (`DVS=2.0`) | Mean / Min Rootzone `SM` | `|WB Residual|` (cm) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `potential_baseline` | `potential` | `2019-04-20` | N/A (water balance disabled) | `11,504.5` | `21,973.6` | `4.99` (`202`) | `244` | `N/A (omitted)` | `N/A` |
| `water_limited_reference` | `water_limited` | `2019-04-20` | `EC3` medium loam (`WAV=60 cm`) | `11,285.9` | `21,755.0` | `4.99` (`202`) | `244` | `0.319 / 0.222` | `< 1e-6` |
| `sowing_date_sensitivity_late` | `water_limited` | `2019-05-05` | `EC3` medium loam (`WAV=60 cm`) | `10,977.4` | `22,702.3` | `5.89` (`203`) | `252` | `0.315 / 0.211` | `< 1e-6` |
| `soil_sensitivity_sandy_loam` | `water_limited` | `2019-04-20` | Combined `EC2` sandy loam (`RDMSOL=80 cm`, `WAV=40 cm`*) | `8,571.4` | `18,699.7` | `4.75` (`197`) | `244` | `0.210 / 0.109` | `< 1e-6` |

*\*Soil/WAV audit note: both `WAV=40 cm` and `WAV=60 cm` exceed `EC2` saturation capacity (`24.8 cm` above `SMW`), so `EC2` initializes saturated on `2019-04-01` and yields identical `TWSO = 8,571.37 kg/ha` under either `WAV`.*

## 2. System 2 Integrated Verification (`patch_40393`)
- **Full Dossier:** `dos_7ed37a25a8ef24c6` (`sha256=2d2858430f5fdee2...`), reasoning latency `4.35 ms`, bit-exact deterministic replay verified.
- **Validation:** `is_valid=True`, `citation_completeness=1.0`, `claim_traceability=1.0`, `11` active claims (`4` `simulated_output` + `7` observed/AI/derived), `5/5` unsupported hypotheses rejected (including refusing to certify simulated `TWSO` as measured harvest yield).
- **Historical Cutoff Enforcement (`as_of_date="2019-06-30"`):** `0` simulated rows leaked before the `2019-12-31` forcing cutoff and `2026-12-13` availability timestamp.
- **Artifact & Snapshot Restoration:** Verified end-to-end with external SHA-256 trajectory JSON checks (`snapshot_manifest_sha256: 67137f138841493a...`).

## 3. Archived Figures & Dossiers
- [fig1_wofost_2019_trajectories_patch_40393.png](figures/fig1_wofost_2019_trajectories_patch_40393.png)
- [fig2_wofost_scenario_sensitivity_patch_40393.png](figures/fig2_wofost_scenario_sensitivity_patch_40393.png)
- [patch_40393_full_dossier.md](dossiers/patch_40393_full_dossier.md) / [patch_40393_full_dossier.json](dossiers/patch_40393_full_dossier.json)
- [patch_40393_midseason_cutoff_2019_06_30_dossier.json](dossiers/patch_40393_midseason_cutoff_2019_06_30_dossier.json)

## 4. Scientific Limitations
- Zero field-measured harvest yield, sowing date, cultivar, irrigation, or soil ground truth exists in PASTIS; outputs are uncalibrated historical reconstructions, **not** field-validated yields or forecasts.
- NASA POWER weather is gridded reanalysis/satellite data (`MERRA-2 0.5° × 0.625°` meteorology/precipitation; `CERES SYN1deg 1.0° × 1.0°` solar irradiance), not a field gauge.
- The 4-scenario `TWSO` range (`8,571.4–11,504.5 kg/ha`) is a deterministic parameter-sensitivity span, **not** a probabilistic confidence interval.
- Sentinel-2 NDVI vs. simulated LAI is a qualitative phenology check only (patch-mean NDVI includes non-maize pixels since AI-estimated Corn covers `38.1%` of accepted pixels).
