# Agricultural Evidence Dossier: `patch_40393`
- **Dossier ID:** `dos_7ed37a25a8ef24c6` (`sha256=2d2858430f5fdee2`)
- **Region (Tile):** `t32ulu` | **As-Of Cutoff:** `None`
- **Boundary Source:** `official_reference_footprint`
- **Decision Status:** `accepted_with_caveats`
- **Regional Generalization (M3):** `unevaluated_in_m3`

## Claims & Evidence Citations
- **[observed_fact | ACTIVE]** 6 quality-screened Sentinel-2 observations recorded for patch_40393 from 2018-10-22 to 2019-08-28 (max invalid fraction=0.000, max temporal shift=50d). (Citations: `obs_144f45b6fdd7f850`, `obs_5ea6ebf14a31dbe1`, `obs_7ec96de134de0765`, `obs_cdebdc568c50b9ab`, `obs_42525c36bb6a15f0`, `obs_e21f8a493e01e146`)
- **[derived_conclusion | ACTIVE]** Derived NDVI mean across 6 observations ranges from 0.278 (2019-02-24) to peak 0.645 (2019-08-28); spectral indices alone do not diagnose stress, disease, or yield. (Citations: `drv_5f0721d9bd191333`, `drv_0c21c9a52bb0ad2b`, `drv_9be9677cf4d480c9`, `drv_e5a8bb2ff9dec3eb`, `drv_88a625e9bf889236`, `drv_c15c56b4a0adff76`)
- **[ai_estimate | ACTIVE]** AI-Estimated accepted crop composition (uncertainty_gated_fusion, excluding 1305 abstained pixels [sentinel=255]): Background (58.9% of accepted), Corn (38.1% of accepted), Soft winter wheat (1.5% of accepted). LightGBM/TerraMind agreement=0.910, mean JSD=0.154, mean entropy=0.269. (Citations: `pred_4cc9a162c7b534cc`)
- **[derived_conclusion | ACTIVE]** Decision status for patch_40393: accepted_with_caveats. M3 regional generalization is unevaluated (historical M2 LORO context for tile t32ulu provided for caution only); boundary_source=official_reference_footprint. (Citations: `patch_40393`, `pred_4cc9a162c7b534cc`)
- **[simulated_output | ACTIVE]** Simulated WOFOST 7.2 historical reconstruction 'potential_baseline' (potential, cutoff=2019-12-31): TWSO=11504.5 kg/ha, TAGP=21973.6 kg/ha, max LAI=4.99 (DOY 202), anthesis DOY 189, maturity DOY 244 (DVS=2.00) (potential mode: soil water balance disabled). Uncalibrated simulation — NOT measured harvest yield or a validated forecast. (Citations: `sim_1552d41dd26d06ae`)
- **[simulated_output | ACTIVE]** Simulated WOFOST 7.2 historical reconstruction 'soil_sensitivity_sandy_loam' (water_limited, cutoff=2019-12-31): TWSO=8571.4 kg/ha, TAGP=18699.7 kg/ha, max LAI=4.75 (DOY 197), anthesis DOY 189, maturity DOY 244 (DVS=2.00), mean/min rootzone SM=0.210/0.109, water-balance residual=-0.000000 cm. Uncalibrated simulation — NOT measured harvest yield or a validated forecast. (Citations: `sim_af6560244afabb24`)
- **[simulated_output | ACTIVE]** Simulated WOFOST 7.2 historical reconstruction 'sowing_date_sensitivity_late' (water_limited, cutoff=2019-12-31): TWSO=10977.4 kg/ha, TAGP=22702.3 kg/ha, max LAI=5.89 (DOY 203), anthesis DOY 196, maturity DOY 252 (DVS=2.00), mean/min rootzone SM=0.315/0.211, water-balance residual=-0.000000 cm. Uncalibrated simulation — NOT measured harvest yield or a validated forecast. (Citations: `sim_8211df06b8e0ce6f`)
- **[simulated_output | ACTIVE]** Simulated WOFOST 7.2 historical reconstruction 'water_limited_reference' (water_limited, cutoff=2019-12-31): TWSO=11285.9 kg/ha, TAGP=21755.0 kg/ha, max LAI=4.99 (DOY 202), anthesis DOY 189, maturity DOY 244 (DVS=2.00), mean/min rootzone SM=0.319/0.222, water-balance residual=-0.000000 cm. Uncalibrated simulation — NOT measured harvest yield or a validated forecast. (Citations: `sim_a077a69ad4a72ba2`)
- **[derived_conclusion | ACTIVE]** Simulated water-limited reference ('water_limited_reference', TWSO=11285.9 kg/ha) vs. potential baseline ('potential_baseline', TWSO=11504.5 kg/ha): water-limitation gap of -218.6 kg/ha (-1.9%) under assumed EC3 medium-loam soil and gridded NASA POWER weather. (Citations: `sim_1552d41dd26d06ae`, `sim_a077a69ad4a72ba2`)
- **[derived_conclusion | ACTIVE]** Sensitivity relative to 'water_limited_reference': sowing +15d ('sowing_date_sensitivity_late'): -308.5 kg/ha (-2.7%, maturity DOY 252); combined EC2 sandy-loam + RDMSOL=80cm + WAV=40cm ('soil_sensitivity_sandy_loam'): -2714.5 kg/ha (-24.1%, min SM=0.109). Across all 4 scenarios, simulated TWSO spans 8571.4–11504.5 kg/ha — a deterministic parameter-sensitivity range, NOT a probabilistic confidence interval. (Citations: `sim_a077a69ad4a72ba2`, `sim_8211df06b8e0ce6f`, `sim_af6560244afabb24`)
- **[derived_conclusion | ACTIVE]** Simulation assumptions and limitations for patch_40393: crop identity relies on AI-estimated presence (not farmer declaration); weather is gridded NASA POWER (MERRA-2 0.5x0.625 deg, CERES 1.0x1.0 deg, not gauge); cultivar (Grain_maize_201), sowing dates, rainfed management, and EC3/EC2 soil hydraulics are assumed reference parameters; zero field-measured harvest yield or soil ground truth exists in PASTIS. (Citations: `sim_1552d41dd26d06ae`, `sim_af6560244afabb24`, `sim_8211df06b8e0ce6f`, `sim_a077a69ad4a72ba2`)
- **[unsupported_hypothesis | REJECTED]** Claim: Spectral NDVI dip proves northern corn leaf blight infection. (Citations: `drv_5f0721d9bd191333`)
  - *Rejection Reason:* Cannot diagnose plant disease solely from 10-band Sentinel-2 spectral indices; requires field pathology/scouting or verified agronomic diagnostic evidence.
- **[unsupported_hypothesis | REJECTED]** Claim: Optical bands diagnose acute nitrogen deficiency. (Citations: `drv_5f0721d9bd191333`)
  - *Rejection Reason:* Cannot diagnose nutrient deficiency solely from satellite spectral indices; requires soil/tissue testing and management records.
- **[unsupported_hypothesis | REJECTED]** Claim: Sentinel-2 NDVI alone diagnoses severe agronomic drought stress. (Citations: `drv_5f0721d9bd191333`)
  - *Rejection Reason:* Cannot diagnose drought stress solely from optical spectral indices without meteorological water-balance, soil moisture, or verified hydrological simulation evidence.
- **[unsupported_hypothesis | REJECTED]** Claim: Simulated WOFOST TWSO certifies measured harvest yield of 11.3 t/ha. (Citations: `drv_5f0721d9bd191333`)
  - *Rejection Reason:* Cannot certify measured harvest yield or validated yield forecasts from optical spectral indices, crop-type maps, or uncalibrated historical WOFOST reconstructions; field harvest measurements and site-calibrated parameters are required.
- **[unsupported_hypothesis | REJECTED]** Claim: Official patch footprint certifies individual farmer parcel boundaries. (Citations: `patch_40393`)
  - *Rejection Reason:* Field boundary inference requires verified high-resolution boundary delineation evidence beyond patch-level classification.

## Warnings & Reliability Cautions
- Severe temporal displacement (50d >= 45d) on obs_144f45b6fdd7f850 (2018-10-22); phenological phase misalignment risk.
- Rare class 'Leguminous fodder' predicted on 64 accepted pixels; low historical reliability on 60-patch M2 training subset.

## Statistical & Governance Guards
- Raw model probabilities (mean_max_probability) are NOT calibrated certainty; empirical calibration (Val Fold 4 ECE=0.0633 for uncertainty_gated_fusion) is evaluated separately.
- Aggregate bootstrap confidence intervals characterize patch-set metric dispersion and must NOT be interpreted as individual pixel or parcel prediction confidence.
- Simulated WOFOST 7.2 outputs are uncalibrated historical reconstructions under documented assumed parameters — NOT measured harvest yields, NOT validated forecasts, and scenario ranges are NOT probabilistic confidence intervals.
- Validation: `is_valid=True`, `citation_completeness=1.0`, `claim_traceability=1.0`
