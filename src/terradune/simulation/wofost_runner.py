"""Minimal WOFOST 7.2 / PCSE runner, sanity verification, and DuckDB persistence adapter."""

from __future__ import annotations

import json
import math
import os
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from terradune._optional import require_optional_module
from terradune.data.pastis import compute_sha256
from terradune.memory.contracts import ArtifactReference, compute_evidence_id
from terradune.memory.store import SpatiotemporalMemoryStore
from terradune.simulation.contracts import (
    WeatherCacheBundle,
    WofostScenarioSpec,
    WofostSimulationResult,
)
from terradune.simulation.weather import build_pcse_weather_provider

# Documented WOFOST 7.2 reference soil profiles (explicitly classified as ASSUMED parameters)
EC3_MEDIUM_LOAM_SOIL: dict[str, Any] = {
    "SOLNAM": "EC3_medium_loam_assumed_reference",
    "SMW": 0.150,
    "SMFCF": 0.360,
    "SM0": 0.430,
    "CRAIRC": 0.060,
    "K0": 10.0,
    "SOPE": 10.0,
    "KSUB": 10.0,
    "RDMSOL": 100.0,
    "IZT": 0,
}

EC2_SANDY_LOAM_SOIL: dict[str, Any] = {
    "SOLNAM": "EC2_sandy_loam_assumed_sensitivity",
    "SMW": 0.090,
    "SMFCF": 0.250,
    "SM0": 0.400,
    "CRAIRC": 0.060,
    "K0": 25.0,
    "SOPE": 25.0,
    "KSUB": 25.0,
    "RDMSOL": 80.0,
    "IZT": 0,
}


def build_alsace_maize_2019_scenarios() -> tuple[WofostScenarioSpec, ...]:
    """Build the 4 approved historical 2019 Alsace grain-maize WOFOST 7.2 scenarios."""
    base_assumptions = {
        "crop_identity": (
            "AI-estimated Corn presence (M3 frozen router, excluding abstained sentinel 255); "
            "NOT a verified farmer crop declaration."
        ),
        "cultivar": "Assumed WOFOST 7.2 reference cultivar Grain_maize_201 (JRC/MARS EU library).",
        "weather": (
            "Gridded NASA POWER daily estimates: MERRA-2 meteorology/precipitation at "
            "0.5 x 0.625 deg and CERES SYN1deg solar irradiance at 1.0 x 1.0 deg (not gauge)."
        ),
        "management": (
            "Assumed rainfed management with zero irrigation/fertilizer optimization; "
            "historical reconstruction only (not a forecast)."
        ),
    }

    return (
        WofostScenarioSpec(
            scenario_id="potential_baseline",
            description=(
                "WOFOST 7.2 Potential production (radiation/temperature-limited upper bound)"
            ),
            mode="potential",
            crop_name="maize",
            variety_name="Grain_maize_201",
            campaign_start_date="2019-04-01",
            sowing_date="2019-04-20",
            max_duration_days=220,
            soil_profile_name="not_used_in_potential_mode",
            soil_params=dict(EC3_MEDIUM_LOAM_SOIL),
            site_params={"WAV": 60.0},
            parameter_assumptions={
                **base_assumptions,
                "sowing_date": "Assumed regional Alsace mid-April sowing (2019-04-20).",
                "soil": "Potential mode assumes optimal water availability (no water stress).",
            },
        ),
        WofostScenarioSpec(
            scenario_id="water_limited_reference",
            description="WOFOST 7.2 Water-Limited production with EC3 medium-loam reference soil",
            mode="water_limited",
            crop_name="maize",
            variety_name="Grain_maize_201",
            campaign_start_date="2019-04-01",
            sowing_date="2019-04-20",
            max_duration_days=220,
            soil_profile_name="EC3_medium_loam_assumed_reference",
            soil_params=dict(EC3_MEDIUM_LOAM_SOIL),
            site_params={"WAV": 60.0},
            parameter_assumptions={
                **base_assumptions,
                "sowing_date": "Assumed regional Alsace mid-April sowing (2019-04-20).",
                "soil": (
                    "Assumed WOFOST EC3 medium-loam soil profile (SMFCF=0.36, SMW=0.15, WAV=60cm)."
                ),
            },
        ),
        WofostScenarioSpec(
            scenario_id="sowing_date_sensitivity_late",
            description="WOFOST 7.2 Water-Limited sowing-date sensitivity (+15d late sowing)",
            mode="water_limited",
            crop_name="maize",
            variety_name="Grain_maize_201",
            campaign_start_date="2019-04-01",
            sowing_date="2019-05-05",
            max_duration_days=220,
            soil_profile_name="EC3_medium_loam_assumed_reference",
            soil_params=dict(EC3_MEDIUM_LOAM_SOIL),
            site_params={"WAV": 60.0},
            parameter_assumptions={
                **base_assumptions,
                "sowing_date": "Sensitivity assumption: +15 days late sowing (2019-05-05).",
                "soil": (
                    "Assumed WOFOST EC3 medium-loam soil profile (SMFCF=0.36, SMW=0.15, WAV=60cm)."
                ),
            },
        ),
        WofostScenarioSpec(
            scenario_id="soil_sensitivity_sandy_loam",
            description="WOFOST 7.2 Water-Limited soil sensitivity (EC2 lighter sandy-loam)",
            mode="water_limited",
            crop_name="maize",
            variety_name="Grain_maize_201",
            campaign_start_date="2019-04-01",
            sowing_date="2019-04-20",
            max_duration_days=220,
            soil_profile_name="EC2_sandy_loam_assumed_sensitivity",
            soil_params=dict(EC2_SANDY_LOAM_SOIL),
            site_params={"WAV": 40.0},
            parameter_assumptions={
                **base_assumptions,
                "sowing_date": "Assumed regional Alsace mid-April sowing (2019-04-20).",
                "soil": (
                    "Combined soil + initial-water sensitivity assumption: lighter EC2 sandy-loam "
                    "(SMFCF=0.25, SMW=0.09, SM0=0.40, RDMSOL=80cm vs EC3 100cm, K0/SOPE/KSUB=25.0) "
                    "with WAV=40cm (vs 60cm); note both WAV=40cm and WAV=60cm exceed EC2 "
                    "saturation capacity (24.8cm above SMW) so EC2 initializes saturated on "
                    "2019-04-01 and yields identical TWSO under either WAV."
                ),
            },
        ),
    )


def verify_trajectory_sanity(
    trajectory: tuple[dict[str, Any], ...],
    *,
    mode: str,
    sm0: float,
    water_balance_residuals_cm: dict[str, float] | None = None,
    residual_tolerance_cm: float = 1e-2,
) -> tuple[bool, bool]:
    """Check numerical validity, SM bounds, and physical water-balance closure residuals."""
    if not trajectory:
        return False, False
    num_ok = True
    wb_ok = True
    prev_dvs = -1.0
    for row in trajectory:
        dvs = row.get("DVS")
        lai = row.get("LAI")
        tagp = row.get("TAGP")
        twso = row.get("TWSO")
        sm = row.get("SM")
        if dvs is not None:
            if not math.isfinite(dvs) or dvs < prev_dvs - 1e-6 or dvs > 2.05:
                num_ok = False
            prev_dvs = float(dvs)
        for v in (lai, tagp, twso):
            if v is not None and (not math.isfinite(v) or v < -1e-6):
                num_ok = False
        if tagp is not None and twso is not None and twso > tagp + 1e-3:
            num_ok = False
        if mode == "water_limited" and sm is not None:
            if not math.isfinite(sm) or sm < -1e-4 or sm > sm0 + 1e-2:
                wb_ok = False
    if mode == "water_limited" and water_balance_residuals_cm is not None:
        for res_val in water_balance_residuals_cm.values():
            if not math.isfinite(res_val) or abs(res_val) > residual_tolerance_cm:
                wb_ok = False
    return num_ok, wb_ok


def run_wofost_scenario(
    spec: WofostScenarioSpec,
    weather_bundle: WeatherCacheBundle,
    *,
    unit_id: str,
    input_observed_ids: tuple[str, ...],
    input_ai_estimated_ids: tuple[str, ...],
    forcing_observation_cutoff_date: str,
    generated_at: str | None = None,
    available_at: str | None = None,
) -> WofostSimulationResult:
    """Execute a single deterministic WOFOST 7.2 scenario using offline cached weather."""
    pcse = require_optional_module(
        "pcse",
        extra="sim",
        feature="WOFOST 7.2 crop simulation (run_wofost_scenario)",
    )
    pcse_base = require_optional_module(
        "pcse.base",
        extra="sim",
        feature="WOFOST 7.2 crop simulation (run_wofost_scenario)",
    )
    pcse_input = require_optional_module(
        "pcse.input",
        extra="sim",
        feature="WOFOST 7.2 crop simulation (run_wofost_scenario)",
    )
    pcse_models = require_optional_module(
        "pcse.models",
        extra="sim",
        feature="WOFOST 7.2 crop simulation (run_wofost_scenario)",
    )
    ParameterProvider = pcse_base.ParameterProvider
    WOFOST72SiteDataProvider = pcse_input.WOFOST72SiteDataProvider
    YAMLCropDataProvider = pcse_input.YAMLCropDataProvider
    Wofost72_PP = pcse_models.Wofost72_PP
    Wofost72_WLP_CWB = pcse_models.Wofost72_WLP_CWB

    weather_bundle.validate_completeness(spec.campaign_start_date, forcing_observation_cutoff_date)
    wdp = build_pcse_weather_provider(weather_bundle)

    cropd = YAMLCropDataProvider(force_reload=False)
    cropd.set_active_crop(spec.crop_name, spec.variety_name)
    sited = WOFOST72SiteDataProvider(**spec.site_params)
    params = ParameterProvider(cropdata=cropd, soildata=dict(spec.soil_params), sitedata=sited)

    d_camp = date.fromisoformat(spec.campaign_start_date)
    d_sow = date.fromisoformat(spec.sowing_date)
    agromanagement = [
        {
            d_camp: {
                "CropCalendar": {
                    "crop_name": spec.crop_name,
                    "variety_name": spec.variety_name,
                    "crop_start_date": d_sow,
                    "crop_start_type": "sowing",
                    "crop_end_date": None,
                    "crop_end_type": "maturity",
                    "max_duration": spec.max_duration_days,
                },
                "TimedEvents": None,
                "StateEvents": None,
            }
        }
    ]

    t0 = time.perf_counter()
    if spec.mode == "potential":
        model = Wofost72_PP(params, wdp, agromanagement)
    else:
        model = Wofost72_WLP_CWB(params, wdp, agromanagement)
    model.run_till_terminate()
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    raw_out = model.get_output()
    trajectory: list[dict[str, Any]] = []
    for row in raw_out:
        rec: dict[str, Any] = {"day": row["day"].isoformat()}
        for key in ("DVS", "LAI", "TAGP", "TWSO", "TWLV", "TWST", "TWRT", "TRA", "RD", "SM"):
            # Potential mode disables soil water balance; never emit SM as physical trajectory
            if key == "SM" and spec.mode == "potential":
                rec[key] = None
                continue
            val = row.get(key)
            rec[key] = round(float(val), 5) if val is not None else None
        trajectory.append(rec)

    wb_residuals: dict[str, float] | None = None
    wb_cumulative: dict[str, float] = {}
    if spec.mode == "water_limited":
        st = model.soil.states
        wbalrt = float(getattr(st, "WBALRT", 0.0))
        wbaltt = float(getattr(st, "WBALTT", 0.0))
        inflow = (
            float(getattr(st, "WI", 0.0))
            + float(getattr(st, "WLOWI", 0.0))
            + float(getattr(st, "TOTINF", 0.0))
            + float(getattr(st, "TOTIRR", 0.0))
        )
        outflow_and_storage = (
            float(getattr(st, "W", 0.0))
            + float(getattr(st, "WLOW", 0.0))
            + float(getattr(st, "WTRAT", 0.0))
            + float(getattr(st, "EVST", 0.0))
            + float(getattr(st, "EVWT", 0.0))
            + float(getattr(st, "LOSST", 0.0))
        )
        indep_res = inflow - outflow_and_storage
        wb_residuals = {
            "water_balance_residual_rt_cm": round(wbalrt, 6),
            "water_balance_residual_tt_cm": round(wbaltt, 6),
            "independent_wb_residual_cm": round(indep_res, 6),
        }
        wb_cumulative = {
            "cumulative_rain_cm": round(float(getattr(st, "RAINT", 0.0)), 4),
            "cumulative_infiltration_cm": round(float(getattr(st, "TOTINF", 0.0)), 4),
            "cumulative_transpiration_cm": round(float(getattr(st, "WTRAT", 0.0)), 4),
            "cumulative_soil_evap_cm": round(float(getattr(st, "EVST", 0.0)), 4),
            "cumulative_percolation_cm": round(float(getattr(st, "PERCT", 0.0)), 4),
            "cumulative_runoff_cm": round(float(getattr(st, "TSR", 0.0)), 4),
        }

    traj_tuple = tuple(trajectory)
    num_ok, wb_ok = verify_trajectory_sanity(
        traj_tuple,
        mode=spec.mode,
        sm0=float(spec.soil_params.get("SM0", 0.5)),
        water_balance_residuals_cm=wb_residuals,
    )
    if not num_ok or not wb_ok:
        raise RuntimeError(
            f"WOFOST sanity check failed for {spec.scenario_id}: num_ok={num_ok}, wb_ok={wb_ok}"
        )

    # Extract concise scalar summary variables for DuckDB simulated_outputs
    lai_vals = [(r["day"], r["LAI"]) for r in traj_tuple if r["LAI"] is not None]
    peak_lai_day, peak_lai = max(lai_vals, key=lambda x: x[1]) if lai_vals else ("", 0.0)
    last_valid = next((r for r in reversed(traj_tuple) if r["TWSO"] is not None), traj_tuple[-1])
    anthesis_row = next(
        (r for r in traj_tuple if r["DVS"] is not None and r["DVS"] >= 1.0), None
    )
    maturity_row = next(
        (r for r in traj_tuple if r["DVS"] is not None and r["DVS"] >= 2.0), None
    )

    summary_vars: dict[str, float] = {
        "final_twso_kg_ha": round(float(last_valid["TWSO"] or 0.0), 2),
        "final_tagp_kg_ha": round(float(last_valid["TAGP"] or 0.0), 2),
        "max_lai": round(float(peak_lai), 4),
        "peak_lai_doy": float(date.fromisoformat(peak_lai_day).timetuple().tm_yday)
        if peak_lai_day
        else 0.0,
        "anthesis_doy": float(date.fromisoformat(anthesis_row["day"]).timetuple().tm_yday)
        if anthesis_row
        else 0.0,
        "maturity_doy": float(date.fromisoformat(maturity_row["day"]).timetuple().tm_yday)
        if maturity_row
        else 0.0,
        "final_dvs": round(float(last_valid["DVS"] or 0.0), 4),
        "n_simulated_days": float(len(traj_tuple)),
    }
    if spec.mode == "water_limited":
        sm_vals = [float(r["SM"]) for r in traj_tuple if r["SM"] is not None]
        if sm_vals:
            summary_vars["mean_rootzone_sm"] = round(sum(sm_vals) / len(sm_vals), 4)
            summary_vars["min_rootzone_sm"] = round(min(sm_vals), 4)
        if wb_residuals is not None:
            summary_vars.update(wb_residuals)
        summary_vars.update(wb_cumulative)

    now_iso = datetime.now(UTC).isoformat()
    gen_ts = generated_at or now_iso
    avail_ts = available_at or gen_ts

    return WofostSimulationResult(
        scenario_id=spec.scenario_id,
        unit_id=unit_id,
        simulator_name="WOFOST72",
        simulator_version=f"pcse-{pcse.__version__}",
        mode=spec.mode,
        forcing_observation_cutoff_date=forcing_observation_cutoff_date,
        generated_at=gen_ts,
        available_at=avail_ts,
        parameter_set_sha256=spec.parameter_set_sha256(),
        input_observed_ids=input_observed_ids,
        input_ai_estimated_ids=input_ai_estimated_ids,
        summary_variables=summary_vars,
        daily_trajectory=traj_tuple,
        numerical_sanity_ok=num_ok,
        water_balance_sanity_ok=wb_ok,
        runtime_ms=runtime_ms,
        input_provenance={
            "scenario_spec": spec.canonical_dict(),
            "weather_cache_sha256": weather_bundle.cache_sha256,
            "weather_source": weather_bundle.source_name,
            "weather_variable_spatial_resolutions": dict(
                weather_bundle.variable_spatial_resolutions
            ),
            "potential_mode_water_balance_note": (
                "Potential mode disables physical soil water balance (assumes optimal water "
                "availability); soil moisture is intentionally omitted."
                if spec.mode == "potential"
                else "Water-limited CWB mode simulates physical soil water balance with verified "
                "closure residuals."
            ),
            "reconstruction_note": (
                "Historical 2019 reconstruction using gridded NASA POWER weather and documented "
                "assumed reference crop/soil/management parameters; NOT a field-validated yield."
            ),
        },
    )


def persist_simulation_to_memory(
    store: SpatiotemporalMemoryStore,
    result: WofostSimulationResult,
    *,
    trajectory_dir: Path,
    repo_root: Path,
) -> tuple[str, str]:
    """Persist daily trajectory artifact (SHA-256) and DuckDB simulated_outputs row."""
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{result.unit_id}_{result.scenario_id}_trajectory.json"
    traj_path = trajectory_dir / fname
    tmp_path = traj_path.with_suffix(".json.tmp")
    payload = {
        "scenario_id": result.scenario_id,
        "unit_id": result.unit_id,
        "provenance_layer": "simulated",
        "simulator_name": result.simulator_name,
        "simulator_version": result.simulator_version,
        "mode": result.mode,
        "parameter_set_sha256": result.parameter_set_sha256,
        "summary_variables": result.summary_variables,
        "input_provenance": result.input_provenance,
        "daily_trajectory": list(result.daily_trajectory),
    }
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, traj_path)

    rel_path = str(traj_path.resolve().relative_to(repo_root.resolve()))
    traj_sha = compute_sha256(traj_path)
    art_id = compute_evidence_id(
        "art", {"unit_id": result.unit_id, "scenario_id": result.scenario_id, "sha256": traj_sha}
    )
    art_ref = ArtifactReference(
        artifact_id=art_id,
        provenance_layer="simulated",
        artifact_type="wofost72_daily_trajectory_json",
        relative_path=rel_path,
        sha256=traj_sha,
        size_bytes=traj_path.stat().st_size,
        metadata={
            "scenario_id": result.scenario_id,
            "mode": result.mode,
            "parameter_set_sha256": result.parameter_set_sha256,
        },
    )
    sim_rec = result.to_simulated_output_record(artifact_id=art_id)
    with store.transaction():
        store.register_artifact(art_ref)
        store.ingest_simulated(sim_rec)
    return sim_rec.simulation_id, art_id
