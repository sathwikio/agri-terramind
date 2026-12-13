"""M4.1 WOFOST 7.2 / PCSE historical 2019 Alsace grain-maize simulation coupling (patch_40393).

Executes 4 approved scenarios on local CPU ($0 cost, zero retraining, zero LLM calls):
  1. potential_baseline (Wofost72_PP, sowing 2019-04-20)
  2. water_limited_reference (Wofost72_WLP_CWB, EC3 medium loam, sowing 2019-04-20)
  3. sowing_date_sensitivity_late (Wofost72_WLP_CWB, EC3 medium loam, sowing 2019-05-05)
  4. soil_sensitivity_sandy_loam (Wofost72_WLP_CWB, EC2 sandy loam, sowing 2019-04-20)

Caches historical NASA POWER 2019 daily weather with SHA-256 verification, verifies
numerical/water-balance sanity and deterministic replay, persists daily trajectories and
DuckDB simulated_outputs rows, and archives staged exp007 evidence.
"""

from __future__ import annotations

import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pcse

from agri_terramind.memory import (
    SpatiotemporalMemoryStore,
    create_memory_snapshot,
    verify_and_restore_memory_snapshot,
)
from agri_terramind.simulation import (
    build_alsace_maize_2019_scenarios,
    epsg2154_to_wgs84,
    fetch_and_cache_nasa_power_weather,
    load_verified_weather_cache,
    persist_simulation_to_memory,
    run_wofost_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3_FOOTPRINTS = (
    REPO_ROOT
    / "checkpoints"
    / "v0.5.0-m3"
    / "m3.4_test_fold5_inference"
    / "test_fold5_official_footprints.json"
)
M3_MEMORY_DB = (
    REPO_ROOT
    / "checkpoints"
    / "v0.5.0-m3"
    / "m3.4_integrated_memory"
    / "agri_memory_test_fold5.duckdb"
)
M4_CKPT_ROOT = REPO_ROOT / "checkpoints" / "v0.6.0-m4"
WEATHER_CACHE_DIR = M4_CKPT_ROOT / "weather" / "patch_40393_2019"
M4_RUNTIME_DIR = M4_CKPT_ROOT / "m4.1_wofost_memory"
STAGED_EXP007_DIR = (
    REPO_ROOT / "experiments" / "exp007-m4-wofost-simulation-coupling" / "m4_1_wofost_coupling"
)

TARGET_PATCH_ID = 40393
TARGET_UNIT_ID = f"patch_{TARGET_PATCH_ID}"


def main() -> None:
    # 1. Load verified official EPSG:2154 footprint for patch_40393 (Alsace, t32ulu)
    fp_data = json.loads(M3_FOOTPRINTS.read_text(encoding="utf-8"))
    fp_rec = fp_data["footprints"][str(TARGET_PATCH_ID)]
    minx, miny, maxx, maxy = [float(v) for v in fp_rec["extent"]]
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    lat, lon = epsg2154_to_wgs84(cx, cy)
    tile = str(fp_rec["tile"])
    print(
        f"Target unit: {TARGET_UNIT_ID} ({tile}), EPSG:2154 centroid=({cx:.1f}, {cy:.1f}) "
        f"-> WGS84=({lat:.4f}N, {lon:.4f}E)",
        flush=True,
    )

    # 2. Fetch or load SHA-256 verified 2019 NASA POWER weather cache
    if (WEATHER_CACHE_DIR / "bundle_manifest.json").exists():
        weather_bundle = load_verified_weather_cache(WEATHER_CACHE_DIR)
        weather_manifest = json.loads(
            (WEATHER_CACHE_DIR / "bundle_manifest.json").read_text(encoding="utf-8")
        )
        print(f"Loaded verified offline weather cache: {weather_bundle.cache_sha256[:16]}...", flush=True)
    else:
        print("Fetching 2019 daily NASA POWER weather for Alsace centroid...", flush=True)
        weather_bundle, weather_manifest = fetch_and_cache_nasa_power_weather(
            patch_id=TARGET_PATCH_ID,
            tile=tile,
            latitude=lat,
            longitude=lon,
            cache_dir=WEATHER_CACHE_DIR,
            start_date="2019-01-01",
            end_date="2019-12-31",
        )
        print(
            f"Cached & SHA-256 verified {len(weather_bundle.records)} days "
            f"(sha256={weather_bundle.cache_sha256[:16]}...)",
            flush=True,
        )

    # 3. Copy M3.4 DuckDB into M4.1 working copy (preserving M3 artifact untouched)
    if M4_RUNTIME_DIR.exists():
        shutil.rmtree(M4_RUNTIME_DIR)
    M4_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    m4_db_path = M4_RUNTIME_DIR / "agri_memory_m4_1.duckdb"
    shutil.copy2(M3_MEMORY_DB, m4_db_path)

    scenarios = build_alsace_maize_2019_scenarios()
    scenario_reports: dict[str, Any] = {}
    traj_dir = M4_RUNTIME_DIR / "trajectories"
    now_iso = datetime.now(UTC).isoformat()

    with SpatiotemporalMemoryStore(m4_db_path) as store:
        obs_rows = store.query_observed(unit_id=TARGET_UNIT_ID)
        drv_rows = store.query_derived_spectral(unit_id=TARGET_UNIT_ID)
        ai_rows = store.query_ai_estimated(unit_id=TARGET_UNIT_ID)
        assert obs_rows and ai_rows, f"Missing M3 evidence for {TARGET_UNIT_ID}"

        obs_ids = tuple(str(r["observation_id"]) for r in obs_rows)
        ai_ids = tuple(str(r["prediction_id"]) for r in ai_rows)
        obs_ndvi_series = [
            {
                "date": str(r["acquisition_date"]),
                "ndvi_mean": json.loads(str(r["index_summary_stats_json"]))["NDVI"]["mean"],
            }
            for r in drv_rows
        ]
        # Historical 2019 reconstruction: forcing cutoff covers the 2019 growing season
        forcing_cutoff = "2019-12-31"

        for spec in scenarios:
            res1 = run_wofost_scenario(
                spec,
                weather_bundle,
                unit_id=TARGET_UNIT_ID,
                input_observed_ids=obs_ids,
                input_ai_estimated_ids=ai_ids,
                forcing_observation_cutoff_date=forcing_cutoff,
                generated_at=now_iso,
                available_at=now_iso,
            )
            res2 = run_wofost_scenario(
                spec,
                weather_bundle,
                unit_id=TARGET_UNIT_ID,
                input_observed_ids=obs_ids,
                input_ai_estimated_ids=ai_ids,
                forcing_observation_cutoff_date=forcing_cutoff,
                generated_at=now_iso,
                available_at=now_iso,
            )
            deterministic = (
                res1.summary_variables == res2.summary_variables
                and res1.daily_trajectory == res2.daily_trajectory
            )
            assert deterministic, f"Non-deterministic replay for {spec.scenario_id}!"

            sim_id, art_id = persist_simulation_to_memory(
                store, res1, trajectory_dir=traj_dir, repo_root=REPO_ROOT
            )

            # Qualitative phenology alignment at Sentinel-2 observation dates (2019 only)
            lai_by_day = {r["day"]: r["LAI"] for r in res1.daily_trajectory}
            phenology_check = [
                {
                    "date": item["date"],
                    "observed_s2_ndvi_mean": item["ndvi_mean"],
                    "simulated_wofost_lai": lai_by_day.get(item["date"]),
                }
                for item in obs_ndvi_series
                if item["date"].startswith("2019-")
            ]

            scenario_reports[spec.scenario_id] = {
                "simulation_id": sim_id,
                "artifact_id": art_id,
                "mode": spec.mode,
                "sowing_date": spec.sowing_date,
                "soil_profile_name": spec.soil_profile_name,
                "parameter_set_sha256": res1.parameter_set_sha256,
                "parameter_assumptions": spec.parameter_assumptions,
                "summary_variables": res1.summary_variables,
                "numerical_sanity_ok": res1.numerical_sanity_ok,
                "water_balance_sanity_ok": res1.water_balance_sanity_ok,
                "deterministic_replay_exact": deterministic,
                "runtime_ms": res1.runtime_ms,
                "qualitative_ndvi_vs_lai_2019": phenology_check,
            }

        row_counts = store.layer_row_counts()
        sim_rows = store.query_simulated(unit_id=TARGET_UNIT_ID)
        assert len(sim_rows) == 4
        snap_dir = M4_RUNTIME_DIR / "snapshot"
        snap_manifest = create_memory_snapshot(store, snap_dir, snapshot_id="m4_1_wofost_alsace")

    # Verify full snapshot + external artifact SHA-256 restoration (including all 4 trajectory JSONs)
    verify_and_restore_memory_snapshot(
        snap_dir, M4_RUNTIME_DIR / "restored_verify.duckdb", artifact_root=REPO_ROOT
    )

    STAGED_EXP007_DIR.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "stage_id": "m4.1-wofost-simulation-coupling",
        "parent_experiment_id": "exp007-m4-wofost-simulation-coupling",
        "status": "staged_for_m4_2_consolidation",
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "pcse": pcse.__version__,
            "duckdb": duckdb.__version__,
        },
        "target_unit": {
            "unit_id": TARGET_UNIT_ID,
            "patch_id": TARGET_PATCH_ID,
            "tile": tile,
            "region_label": "Alsace / Upper Rhine Plain (NE France)",
            "epsg2154_centroid": [round(cx, 2), round(cy, 2)],
            "wgs84_centroid": [lat, lon],
            "boundary_source": "official_reference_footprint",
            "ai_estimated_corn_note": (
                "M3 frozen router estimated 38.1% Corn among accepted pixels (8.0% abstained); "
                "treated strictly as AI-estimated presence, NOT verified farmer crop declaration."
            ),
        },
        "weather_provenance": {
            "source_name": weather_bundle.source_name,
            "epistemic_category": weather_bundle.epistemic_category,
            "variable_spatial_resolutions": weather_bundle.variable_spatial_resolutions,
            "elevation_m": weather_bundle.elevation_m,
            "units": weather_bundle.units,
            "n_days": len(weather_bundle.records),
            "cache_sha256": weather_bundle.cache_sha256,
            "bundle_manifest": weather_manifest,
        },
        "historical_reconstruction_note": (
            "Historical 2019 reconstruction (NOT a forecast) with documented assumed reference "
            "cultivar, sowing date, and soil hydraulic parameters. NDVI vs. LAI is a qualitative "
            "phenology consistency check only; zero field-level yield validation is claimed."
        ),
        "scenarios": scenario_reports,
        "duckdb_row_counts": row_counts,
        "snapshot_restoration_and_external_artifacts_verified": True,
        "snapshot_manifest_sha256": snap_manifest["sha256"],
    }

    out_json = STAGED_EXP007_DIR / "m4_1_wofost_eval.json"
    out_json.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== M4.1 WOFOST 7.2 Historical 2019 Alsace Grain Maize Results (patch_40393) ===")
    for sid, r in scenario_reports.items():
        sv = r["summary_variables"]
        sm_str = (
            f"mean_SM={sv['mean_rootzone_sm']:.3f}, wb_res={sv['independent_wb_residual_cm']:.6f}cm"
            if "mean_rootzone_sm" in sv
            else "SM=N/A (potential mode)"
        )
        print(
            f"  {sid:28s} [{r['mode']:13s}]: TWSO={sv['final_twso_kg_ha']:8.1f} kg/ha, "
            f"TAGP={sv['final_tagp_kg_ha']:8.1f} kg/ha, max_LAI={sv['max_lai']:.2f} "
            f"(DOY {int(sv['peak_lai_doy'])}), DVS={sv['final_dvs']:.2f}, "
            f"{sm_str}, runtime={r['runtime_ms']} ms"
        )
    print(f"DuckDB row counts: {row_counts}")
    print(f"Saved staged exp007 evidence to {out_json}")


if __name__ == "__main__":
    main()
