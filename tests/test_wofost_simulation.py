"""Offline unit and integration tests for M4.1 WOFOST 7.2 / PCSE simulation coupling."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from agri_terramind.data.pastis import compute_sha256
from agri_terramind.memory import (
    AIEstimatedPredictionRecord,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
)
from agri_terramind.perception import ABSTAINED_CLASS_ID, ModelLineage, SpatialMetadata
from agri_terramind.simulation import (
    NASA_POWER_UNITS,
    WeatherCacheBundle,
    WeatherRecord,
    WofostScenarioSpec,
    WofostSimulationResult,
    build_alsace_maize_2019_scenarios,
    epsg2154_to_wgs84,
    load_verified_weather_cache,
    persist_simulation_to_memory,
    run_wofost_scenario,
    verify_trajectory_sanity,
)

SAMPLE_WKT = (
    "POLYGON ((1025910 6775647, 1027190 6775647, 1027190 6776927, "
    "1025910 6776927, 1025910 6775647))"
)


def _synthetic_weather_records(year: int = 2019) -> tuple[WeatherRecord, ...]:
    """Deterministic 365-day synthetic temperate Alsace-like weather (100% offline)."""
    d0 = date(year, 1, 1)
    recs: list[WeatherRecord] = []
    for i in range(365):
        d = d0 + timedelta(days=i)
        # Smooth seasonal sinusoid peaking in July
        import math

        phase = math.sin(2.0 * math.pi * (i - 105) / 365.0)
        tmin = round(6.5 + 8.5 * phase, 2)
        tmax = round(15.5 + 10.5 * phase, 2)
        irrad = round(max(2.5e6, 1.35e7 + 9.5e6 * phase), 1)
        rain = 0.35 if (i % 5 == 0) else 0.0
        recs.append(
            WeatherRecord(
                day=d.isoformat(),
                irrad_j_m2_d=irrad,
                tmin_c=tmin,
                tmax_c=tmax,
                vap_hpa=11.0,
                wind_m_s=2.2,
                rain_cm_d=rain,
                e0_cm_d=0.32,
                es0_cm_d=0.28,
                et0_cm_d=0.26,
            )
        )
    return tuple(recs)


def _write_offline_weather_bundle(cache_dir: Path) -> WeatherCacheBundle:
    cache_dir.mkdir(parents=True, exist_ok=True)
    recs = _synthetic_weather_records(2019)
    bundle = WeatherCacheBundle(
        patch_id=40393,
        tile="t32ulu",
        latitude=48.0054,
        longitude=7.3812,
        elevation_m=200.0,
        source_name="Synthetic Offline Weather Fixture",
        spatial_resolution_deg=0.5,
        units=dict(NASA_POWER_UNITS),
        start_date="2019-01-01",
        end_date="2019-12-31",
        retrieved_utc="2026-12-13T00:00:00Z",
        records=recs,
    )
    wjson = cache_dir / "weather_cache.json"
    wjson.write_text(json.dumps(bundle.to_dict(), indent=2), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "run_id": "offline-weather-test",
        "files": [
            {
                "relative_path": "weather_cache.json",
                "size_bytes": wjson.stat().st_size,
                "sha256": compute_sha256(wjson),
            }
        ],
    }
    (cache_dir / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return load_verified_weather_cache(cache_dir)


def _seed_memory_with_unit(db_path: Path) -> SpatiotemporalMemoryStore:
    store = SpatiotemporalMemoryStore(db_path)
    lin_l = ModelLineage(
        "lightgbm_balanced",
        "lightgbm",
        "r1",
        {"w": "a" * 64},
        (1, 2, 3),
        (4,),
        (5,),
        ("t32ulu",),
        {"d": "d" * 64},
        False,
        "seed=42",
    )
    lin_t = ModelLineage(
        "tm_small_ft4_doy_attn_wce",
        "terramind",
        "r2",
        {"w": "b" * 64},
        (1, 2, 3),
        (4,),
        (5,),
        ("t32ulu",),
        {"d": "d" * 64},
        True,
        "seed=42",
    )
    store.register_model_lineage(ModelLineageReference("lin_l", lin_l))
    store.register_model_lineage(ModelLineageReference("lin_t", lin_t))
    store.register_spatial_unit(
        SpatialUnitRecord(
            unit_id="patch_40393",
            unit_type="patch",
            spatial=SpatialMetadata(patch_id=40393, tile="t32ulu", fold=5, shape_hw=(128, 128)),
            geometry_wkt=SAMPLE_WKT,
            boundary_source="official_reference_footprint",
        )
    )
    store.ingest_observed(
        ObservedMeasurementRecord(
            observation_id="obs_1",
            unit_id="patch_40393",
            acquisition_date="2019-06-21",
            observation_cutoff_date="2019-08-30",
            date_provenance="pastis_s2_quality_screened",
            band_summary_stats={"B02": {"mean": 0.05}},
            invalid_pixel_fraction=0.0,
        )
    )
    store.ingest_ai_estimated(
        AIEstimatedPredictionRecord(
            prediction_id="pred_1",
            unit_id="patch_40393",
            lineage_id="lin_l",
            secondary_lineage_id="lin_t",
            routing_config_sha256="9" * 64,
            capability_profile_sha256s={
                "lightgbm_profile_sha256": "7" * 64,
                "terramind_profile_sha256": "8" * 64,
            },
            acquisition_dates=("2019-06-21",),
            observation_cutoff_date="2019-08-30",
            date_provenance="pastis_s2_quality_screened",
            routing_strategy="uncertainty_gated_fusion",
            accepted_class_pixel_counts={"3": 5746, str(ABSTAINED_CLASS_ID): 100},
            abstained_pixel_count=100,
            abstention_rate=0.08,
            agreement_rate=0.92,
            disagreement_rate=0.08,
            mean_js_divergence=0.09,
            mean_predictive_entropy=0.21,
            mean_max_probability=0.81,
            rare_class_caution_fraction=0.0,
            provenance={},
        ),
        allow_test_fold=True,
    )
    return store


def test_epsg2154_projection_and_weather_validation(tmp_path: Path) -> None:
    lat, lon = epsg2154_to_wgs84(1026550.2, 6776287.7)
    assert abs(lat - 48.0054) < 0.002
    assert abs(lon - 7.3812) < 0.002

    # Invalid weather record bounds rejected
    with pytest.raises(ValueError, match="TMIN"):
        WeatherRecord("2019-05-01", 1e7, 22.0, 18.0, 10.0, 2.0, 0.0)
    with pytest.raises(ValueError, match="Negative radiation"):
        WeatherRecord("2019-05-01", -1.0, 10.0, 20.0, 10.0, 2.0, 0.0)

    # Offline verified cache + missing-day completeness + SHA-256 tamper rejection
    cache_dir = tmp_path / "weather"
    bundle = _write_offline_weather_bundle(cache_dir)
    assert len(bundle.records) == 365
    assert len(bundle.cache_sha256) == 64
    assert "1.0 deg" in bundle.variable_spatial_resolutions["irrad_j_m2_d"]
    assert "0.5 deg x 0.625 deg" in bundle.variable_spatial_resolutions["tmin_c"]

    incomplete = WeatherCacheBundle(
        patch_id=40393,
        tile="t32ulu",
        latitude=48.0,
        longitude=7.38,
        elevation_m=200.0,
        source_name="test",
        spatial_resolution_deg=0.5,
        units=dict(NASA_POWER_UNITS),
        start_date="2019-01-01",
        end_date="2019-01-03",
        retrieved_utc="2026-12-13T00:00:00Z",
        records=(bundle.records[0], bundle.records[2]),
    )
    with pytest.raises(ValueError, match="missing dates"):
        incomplete.validate_completeness("2019-01-01", "2019-01-03")

    (cache_dir / "weather_cache.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Size mismatch"):
        load_verified_weather_cache(cache_dir)


def test_scenario_specs_sanity_checks_and_memory_persistence(tmp_path: Path) -> None:
    scenarios = build_alsace_maize_2019_scenarios()
    assert len(scenarios) == 4
    hashes = {s.parameter_set_sha256() for s in scenarios}
    assert len(hashes) == 4

    with pytest.raises(ValueError, match="campaign_start_date"):
        WofostScenarioSpec(
            "bad", "bad", "potential", "maize", "Grain_maize_201",
            "2019-05-01", "2019-04-20", 200, "ec3", {}, {}, {"a": "b"}
        )

    # Trajectory sanity verifier
    good_traj = (
        {"day": "2019-04-20", "DVS": 0.0, "LAI": 0.1, "TAGP": 10.0, "TWSO": 0.0, "SM": 0.30},
        {"day": "2019-09-20", "DVS": 2.0, "LAI": 3.5, "TAGP": 18000.0, "TWSO": 9500.0, "SM": 0.25},
    )
    assert verify_trajectory_sanity(good_traj, mode="water_limited", sm0=0.43) == (True, True)

    bad_num = (
        {"day": "2019-04-20", "DVS": 0.5, "LAI": -1.0, "TAGP": 10.0, "TWSO": 50.0, "SM": 0.30},
    )
    assert verify_trajectory_sanity(bad_num, mode="water_limited", sm0=0.43)[0] is False

    bad_wb = (
        {"day": "2019-04-20", "DVS": 0.1, "LAI": 0.1, "TAGP": 10.0, "TWSO": 0.0, "SM": 0.99},
    )
    assert verify_trajectory_sanity(bad_wb, mode="water_limited", sm0=0.43)[1] is False
    # Non-zero water-balance closure residual rejected
    assert (
        verify_trajectory_sanity(
            good_traj,
            mode="water_limited",
            sm0=0.43,
            water_balance_residuals_cm={"independent_wb_residual_cm": 0.5},
        )[1]
        is False
    )

    # Persist simulated result into DuckDB simulated_outputs + artifact_registry
    res = WofostSimulationResult(
        scenario_id="water_limited_reference",
        unit_id="patch_40393",
        simulator_name="WOFOST72",
        simulator_version="pcse-6.1.1",
        mode="water_limited",
        forcing_observation_cutoff_date="2019-12-31",
        generated_at="2026-12-13T00:00:00Z",
        available_at="2026-12-13T00:00:00Z",
        parameter_set_sha256=scenarios[1].parameter_set_sha256(),
        input_observed_ids=("obs_1",),
        input_ai_estimated_ids=("pred_1",),
        summary_variables={"final_twso_kg_ha": 9500.0, "max_lai": 3.5},
        daily_trajectory=good_traj,
        numerical_sanity_ok=True,
        water_balance_sanity_ok=True,
        runtime_ms=10.0,
        input_provenance={"note": "offline_test"},
    )
    with _seed_memory_with_unit(tmp_path / "m4.duckdb") as store:
        sim_id, art_id = persist_simulation_to_memory(
            store, res, trajectory_dir=tmp_path / "traj", repo_root=tmp_path
        )
        rows = store.query_simulated(unit_id="patch_40393")
        assert len(rows) == 1
        assert rows[0]["simulation_id"] == sim_id
        assert rows[0]["artifact_id"] == art_id
        assert rows[0]["provenance_layer"] == "simulated"


def test_offline_wofost_execution_and_deterministic_replay(tmp_path: Path) -> None:
    pytest.importorskip("pcse")
    bundle = _write_offline_weather_bundle(tmp_path / "weather")
    scenarios = build_alsace_maize_2019_scenarios()

    r1 = run_wofost_scenario(
        scenarios[0],
        bundle,
        unit_id="patch_40393",
        input_observed_ids=("obs_1",),
        input_ai_estimated_ids=("pred_1",),
        forcing_observation_cutoff_date="2019-12-31",
        generated_at="2026-12-13T00:00:00Z",
        available_at="2026-12-13T00:00:00Z",
    )
    r2 = run_wofost_scenario(
        scenarios[0],
        bundle,
        unit_id="patch_40393",
        input_observed_ids=("obs_1",),
        input_ai_estimated_ids=("pred_1",),
        forcing_observation_cutoff_date="2019-12-31",
        generated_at="2026-12-13T00:00:00Z",
        available_at="2026-12-13T00:00:00Z",
    )
    assert r1.numerical_sanity_ok is True
    assert r1.water_balance_sanity_ok is True
    assert r1.summary_variables == r2.summary_variables
    assert r1.summary_variables["final_twso_kg_ha"] > 0.0
    # Potential mode must NOT expose soil moisture as a physical water-balance trajectory
    assert "mean_rootzone_sm" not in r1.summary_variables
    assert "min_rootzone_sm" not in r1.summary_variables
    assert all(row["SM"] is None for row in r1.daily_trajectory)

    r_wlp = run_wofost_scenario(
        scenarios[1],
        bundle,
        unit_id="patch_40393",
        input_observed_ids=("obs_1",),
        input_ai_estimated_ids=("pred_1",),
        forcing_observation_cutoff_date="2019-12-31",
        generated_at="2026-12-13T00:00:00Z",
        available_at="2026-12-13T00:00:00Z",
    )
    assert (
        r_wlp.summary_variables["final_twso_kg_ha"]
        <= r1.summary_variables["final_twso_kg_ha"] + 1e-2
    )
    assert abs(r_wlp.summary_variables["water_balance_residual_rt_cm"]) < 1e-3
    assert abs(r_wlp.summary_variables["water_balance_residual_tt_cm"]) < 1e-3
    assert abs(r_wlp.summary_variables["independent_wb_residual_cm"]) < 1e-3


def test_m4_2_system2_simulated_reasoning_and_provenance_guards(tmp_path: Path) -> None:
    """End-to-end offline M4.2 test: WOFOST 7.2 -> DuckDB -> System 2 reasoning & validation."""
    pytest.importorskip("pcse")
    from agri_terramind.reasoning import (
        DeterministicAgriculturalReasoner,
        DeterministicDossierRenderer,
        MemoryEvidenceRetriever,
        ReasoningClaim,
        validate_claims,
    )

    bundle = _write_offline_weather_bundle(tmp_path / "weather")
    scenarios = build_alsace_maize_2019_scenarios()
    db_path = tmp_path / "m4_2_reasoning.duckdb"
    traj_dir = tmp_path / "trajectories"

    with _seed_memory_with_unit(db_path) as store:
        for spec in scenarios:
            res = run_wofost_scenario(
                spec,
                bundle,
                unit_id="patch_40393",
                input_observed_ids=("obs_1",),
                input_ai_estimated_ids=("pred_1",),
                forcing_observation_cutoff_date="2019-12-31",
                generated_at="2026-12-13T00:00:00Z",
                available_at="2026-12-13T00:00:00Z",
            )
            persist_simulation_to_memory(store, res, trajectory_dir=traj_dir, repo_root=tmp_path)

        retriever = MemoryEvidenceRetriever(store)
        reasoner = DeterministicAgriculturalReasoner()
        renderer = DeterministicDossierRenderer()

        # Full dossier with all 4 scenarios + all 5 unsupported hypotheses
        ev_full = retriever.retrieve_unit_evidence("patch_40393")
        assert len(ev_full.simulated) == 4
        hyps = (
            ("disease", "Claim: NDVI proves leaf blight."),
            ("nutrient_deficiency", "Claim: Spectral bands prove nitrogen deficiency."),
            ("drought_stress", "Claim: NDVI alone proves drought stress."),
            ("crop_yield", "Claim: Simulated TWSO certifies measured harvest yield."),
            ("field_boundary_inference", "Claim: Patch footprint certifies field boundaries."),
        )
        d1 = reasoner.reason(ev_full, hypotheses_to_evaluate=hyps)
        d2 = reasoner.reason(ev_full, hypotheses_to_evaluate=hyps)
        assert d1.dossier_sha256() == d2.dossier_sha256()
        assert d1.validation.is_valid is True
        assert d1.validation.citation_completeness == 1.0
        assert d1.validation.claim_traceability == 1.0
        assert d1.validation.rejected_hypotheses == 5

        sim_claims = [c for c in d1.claims if c.category == "simulated_output"]
        assert len(sim_claims) == 4
        assert all("NOT measured harvest yield" in c.statement for c in sim_claims)
        assert any("NOT a probabilistic confidence interval" in c.statement for c in d1.claims)

        md = renderer.render_markdown(d1)
        assert "simulated_output" in md
        assert "NOT probabilistic confidence intervals" in md

        # Historical mid-season cutoff (2019-06-30) must leak zero simulated outputs
        ev_mid = retriever.retrieve_unit_evidence("patch_40393", as_of_date="2019-06-30")
        assert len(ev_mid.simulated) == 0

        # Negative test: simulated_output claim citing observed evidence is rejected by validator
        bad_claim = ReasoningClaim(
            claim_id="clm_bad_sim",
            category="simulated_output",
            statement="Contaminated simulated claim citing observed_measurements",
            evidence_ids=("obs_1",),
            confidence_qualifier="invalid",
        )
        rep = validate_claims([bad_claim], ev_full.evidence_items)
        assert rep.is_valid is False
        assert any("Provenance contamination" in v for v in rep.violations)
