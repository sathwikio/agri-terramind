"""End-to-end M3 integration test: System 1 Router -> DuckDB Memory -> System 2 Reasoner."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agri_terramind.experiments.manifest import validate_manifest
from agri_terramind.memory import (
    AIEstimatedPredictionRecord,
    DerivedSpectralFeatureRecord,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
    compute_evidence_id,
    create_memory_snapshot,
    export_layer_geoparquet,
    read_geoparquet_with_metadata,
    verify_and_restore_memory_snapshot,
)
from agri_terramind.perception import (
    ABSTAINED_CLASS_ID,
    DeterministicSystem1Router,
    ModelLineage,
    RoutingConfig,
    SpatialMetadata,
    System1InferenceOutput,
    TemporalMetadata,
    build_validation_capability_profile,
)
from agri_terramind.reasoning import (
    DeterministicAgriculturalReasoner,
    DeterministicDossierRenderer,
    MemoryEvidenceRetriever,
)

SHORT_CLASSES = ("Background", "Wheat", "Corn", "Grapevine")
SAMPLE_WKT = (
    "POLYGON ((500000 6000000, 501280 6000000, 501280 6001280, "
    "500000 6001280, 500000 6000000))"
)


def _lineage(family: str) -> ModelLineage:
    return ModelLineage(
        model_id="lightgbm_balanced" if family == "lightgbm" else "tm_small_ft4_doy_attn_wce",
        model_family="lightgbm" if family == "lightgbm" else "terramind",
        run_id=f"integ-{family}",
        bundle_sha256={"weights": ("a" if family == "lightgbm" else "b") * 64},
        training_folds=(1, 2, 3),
        validation_folds=(4,),
        held_out_test_folds=(5,),
        training_regions=("t30uxv", "t31tfj", "t31tfm", "t32ulu"),
        dataset_fingerprints={"exp004": "d" * 64, "cache": "e" * 64},
        validation_used_for_early_stopping=(family == "terramind"),
        seed_convention="seed=42",
    )


def test_end_to_end_m3_system1_memory_system2_pipeline(tmp_path: Path) -> None:
    # 1. Calibrate frozen router strictly on Val Fold 4
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[:2, :] = 1
    p_l = np.full((4, 4, 4), 0.05, dtype=np.float32)
    p_l[1, :2, :] = 0.85
    p_l[0, 2:, :] = 0.85
    p_l /= p_l.sum(axis=0, keepdims=True)
    p_t = np.full((4, 4, 4), 0.05, dtype=np.float32)
    p_t[1, :2, :] = 0.80
    p_t[0, 2:, :] = 0.80
    p_t /= p_t.sum(axis=0, keepdims=True)

    sp_val = SpatialMetadata(patch_id=101, tile="t31tfm", fold=4, shape_hw=(4, 4))
    tp = TemporalMetadata(acquisition_dates=("2019-04-15", "2019-07-20"), max_date="2019-08-30")
    lin_l, lin_t = _lineage("lightgbm"), _lineage("terramind")

    out_l_val = System1InferenceOutput(
        lin_l.model_id,
        "lightgbm",
        lin_l,
        sp_val,
        tp,
        p_l,
        np.argmax(p_l, 0).astype(np.uint8),
        SHORT_CLASSES,
    )
    out_t_val = System1InferenceOutput(
        lin_t.model_id,
        "terramind",
        lin_t,
        sp_val,
        tp,
        p_t,
        np.argmax(p_t, 0).astype(np.uint8),
        SHORT_CLASSES,
    )
    prof_l = build_validation_capability_profile(
        [out_l_val],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        n_bootstrap=20,
    )
    prof_t = build_validation_capability_profile(
        [out_t_val],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        n_bootstrap=20,
    )
    cfg = RoutingConfig(strategy="uncertainty_gated_fusion")
    router = DeterministicSystem1Router(prof_l, prof_t, config=cfg, class_names=SHORT_CLASSES)

    # 2. Route held-out Test Fold 5 patch
    sp_test = SpatialMetadata(patch_id=205, tile="t31tfm", fold=5, shape_hw=(4, 4))
    out_l_test = System1InferenceOutput(
        lin_l.model_id,
        "lightgbm",
        lin_l,
        sp_test,
        tp,
        p_l,
        np.argmax(p_l, 0).astype(np.uint8),
        SHORT_CLASSES,
    )
    out_t_test = System1InferenceOutput(
        lin_t.model_id,
        "terramind",
        lin_t,
        sp_test,
        tp,
        p_t,
        np.argmax(p_t, 0).astype(np.uint8),
        SHORT_CLASSES,
    )
    routed = router.route_patch(out_l_test, out_t_test)

    # 3. Persist into DuckDB memory, export GeoParquet, snapshot & restore, and reason
    db_path = tmp_path / "m3_e2e.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        with store.transaction():
            store.register_model_lineage(
                ModelLineageReference("lin_l", lin_l, cfg.config_sha256(), cfg.to_dict())
            )
            store.register_model_lineage(
                ModelLineageReference("lin_t", lin_t, cfg.config_sha256(), cfg.to_dict())
            )
            store.register_spatial_unit(
                SpatialUnitRecord(
                    unit_id="patch_205",
                    unit_type="patch",
                    spatial=sp_test,
                    geometry_wkt=SAMPLE_WKT,
                    boundary_source="official_reference_footprint",
                )
            )
            obs_id = compute_evidence_id("obs", {"unit": "patch_205", "date": "2019-04-15"})
            store.ingest_observed(
                ObservedMeasurementRecord(
                    observation_id=obs_id,
                    unit_id="patch_205",
                    acquisition_date="2019-04-15",
                    observation_cutoff_date="2019-08-30",
                    date_provenance="pastis_s2_quality_screened",
                    band_summary_stats={"B02": {"mean": 0.05, "std": 0.01}},
                    invalid_pixel_fraction=0.0,
                )
            )
            store.ingest_derived_spectral(
                DerivedSpectralFeatureRecord(
                    derived_id=compute_evidence_id("drv", {"obs": obs_id}),
                    source_observation_id=obs_id,
                    unit_id="patch_205",
                    acquisition_date="2019-04-15",
                    observation_cutoff_date="2019-08-30",
                    transform_name="compute_spectral_indices",
                    transform_version="0.1.0",
                    transform_params={"reflectance_scale": 10000.0},
                    index_summary_stats={"NDVI": {"mean": 0.72, "std": 0.05}},
                )
            )
            ai_rec = AIEstimatedPredictionRecord.from_routed_record(
                routed,
                unit_id="patch_205",
                primary_lineage_id="lin_l",
                secondary_lineage_id="lin_t",
            )
            store.ingest_ai_estimated(ai_rec, allow_test_fold=True)

        pq_path = tmp_path / "ai_test.parquet"
        export_layer_geoparquet(store, "ai_estimated", pq_path)
        tbl, geo_m, prov_m = read_geoparquet_with_metadata(pq_path)
        assert tbl.num_rows == 1
        assert geo_m["columns"]["geometry_wkt"]["crs"] == "EPSG:2154"
        assert prov_m["abstained_sentinel_id"] == ABSTAINED_CLASS_ID

        bundle = MemoryEvidenceRetriever(store).retrieve_unit_evidence(
            "patch_205", as_of_date="2019-12-31"
        )
        dos = DeterministicAgriculturalReasoner().reason(
            bundle,
            hypotheses_to_evaluate=(("crop_yield", "Certified yield 9 t/ha from NDVI."),),
        )
        assert dos.decision_status == "accepted_with_caveats"
        assert dos.validation.is_valid is True
        assert dos.validation.rejected_hypotheses == 1
        assert "patch_205" in DeterministicDossierRenderer().render_markdown(dos)

        snap_dir = tmp_path / "snap"
        create_memory_snapshot(store, snap_dir, snapshot_id="e2e")

    verify_and_restore_memory_snapshot(snap_dir, tmp_path / "restored.duckdb")


def test_exp006_manifest_is_valid_if_present() -> None:
    import json

    mpath = Path("experiments/exp006-m3-system2-reasoning-eval/manifest.json")
    if mpath.exists():
        data = json.loads(mpath.read_text(encoding="utf-8"))
        validate_manifest(data)
        assert data["experiment_id"] == "exp006-m3-system2-reasoning-eval"
