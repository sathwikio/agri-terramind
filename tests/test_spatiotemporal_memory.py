"""Comprehensive acceptance-gate tests for M3.2 DuckDB spatiotemporal memory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agri_terramind.memory import (
    SCHEMA_VERSION,
    AIEstimatedPredictionRecord,
    ArtifactReference,
    DerivedSpectralFeatureRecord,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SimulatedOutputRecord,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
    apply_migrations,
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

SHORT_CLASSES = ("Background", "Wheat", "Corn", "Grapevine")
SAMPLE_WKT = (
    "POLYGON ((500000 6000000, 501280 6000000, 501280 6001280, "
    "500000 6001280, 500000 6000000))"
)
SAMPLE_EXTENT = (500000.0, 6000000.0, 501280.0, 6001280.0)
SAMPLE_AFFINE = (10.0, 0.0, 500000.0, 0.0, -10.0, 6001280.0)


def _lineage(family: str = "lightgbm") -> ModelLineage:
    return ModelLineage(
        model_id="lightgbm_balanced" if family == "lightgbm" else "tm_small_ft4_doy_attn_wce",
        model_family="lightgbm" if family == "lightgbm" else "terramind",
        run_id=f"test-{family}",
        bundle_sha256={"weights": ("a" if family == "lightgbm" else "b") * 64},
        training_folds=(1, 2, 3),
        validation_folds=(4,),
        held_out_test_folds=(5,),
        training_regions=("t30uxv", "t31tfj", "t31tfm", "t32ulu"),
        dataset_fingerprints={"exp004": "d" * 64, "cache": "e" * 64},
        validation_used_for_early_stopping=(family == "terramind"),
        seed_convention="seed=42",
    )


def _unit(
    unit_id: str = "patch_10124",
    patch_id: int = 10124,
    fold: int = 4,
    boundary_source: str = "official_reference_footprint",
) -> SpatialUnitRecord:
    return SpatialUnitRecord(
        unit_id=unit_id,
        unit_type="patch",
        spatial=SpatialMetadata(
            patch_id=patch_id,
            tile="t30uxv",
            native_crs="EPSG:2154",
            resolution_m=10.0,
            shape_hw=(4, 4),
            utm_epsg=32630,
            affine_transform=SAMPLE_AFFINE,
            extent=SAMPLE_EXTENT,
            fold=fold,
        ),
        geometry_wkt=SAMPLE_WKT,
        boundary_source=boundary_source,  # type: ignore[arg-type]
    )


def _artifact(layer: str, art_id: str | None = None) -> ArtifactReference:
    return ArtifactReference(
        artifact_id=art_id or f"art_{layer}_01",
        provenance_layer=layer,  # type: ignore[arg-type]
        artifact_type=f"{layer}_bundle",
        relative_path=f"checkpoints/{layer}.npz",
        sha256="1" * 64,
        size_bytes=1024,
        metadata={"layer": layer},
    )


def _observed(
    obs_id: str = "obs_01",
    unit_id: str = "patch_10124",
    acq_date: str = "2019-04-15",
    cutoff: str = "2019-04-30",
    artifact_id: str | None = "art_observed_01",
) -> ObservedMeasurementRecord:
    return ObservedMeasurementRecord(
        observation_id=obs_id,
        unit_id=unit_id,
        acquisition_date=acq_date,
        observation_cutoff_date=cutoff,
        date_provenance="pastis_s2_quality_screened",
        band_summary_stats={"B02": {"mean": 0.05, "std": 0.01}},
        invalid_pixel_fraction=0.01,
        cloud_fraction=0.005,
        shadow_fraction=0.005,
        displacement_days=4,
        artifact_id=artifact_id,
    )


def _derived(
    drv_id: str = "drv_01",
    source_obs_id: str = "obs_01",
    unit_id: str = "patch_10124",
    acq_date: str = "2019-04-15",
    cutoff: str = "2019-04-30",
) -> DerivedSpectralFeatureRecord:
    return DerivedSpectralFeatureRecord(
        derived_id=drv_id,
        source_observation_id=source_obs_id,
        unit_id=unit_id,
        acquisition_date=acq_date,
        observation_cutoff_date=cutoff,
        transform_name="compute_spectral_indices",
        transform_version="0.1.0",
        transform_params={"reflectance_scale": 10000.0},
        index_summary_stats={"NDVI": {"mean": 0.62, "std": 0.08}},
    )


def _ai_pred(
    pred_id: str = "pred_01",
    unit_id: str = "patch_10124",
    lineage_id: str = "lin_lgbm",
    secondary_lineage_id: str | None = "lin_tm",
    cutoff: str = "2019-08-30",
    artifact_id: str | None = "art_ai_estimated_01",
    available_at: str | None = None,
) -> AIEstimatedPredictionRecord:
    return AIEstimatedPredictionRecord(
        prediction_id=pred_id,
        unit_id=unit_id,
        lineage_id=lineage_id,
        secondary_lineage_id=secondary_lineage_id,
        artifact_id=artifact_id,
        routing_config_sha256="9" * 64,
        capability_profile_sha256s={
            "lightgbm_profile_sha256": "7" * 64,
            "terramind_profile_sha256": "8" * 64,
        },
        available_at=available_at,
        acquisition_dates=("2019-04-15", "2019-07-20"),
        observation_cutoff_date=cutoff,
        date_provenance="pastis_s2_quality_screened",
        routing_strategy="uncertainty_gated_fusion",
        accepted_class_pixel_counts={"0": 10, "1": 4, str(ABSTAINED_CLASS_ID): 2},
        abstained_pixel_count=2,
        abstention_rate=0.125,
        agreement_rate=0.875,
        disagreement_rate=0.125,
        mean_js_divergence=0.08,
        mean_predictive_entropy=0.22,
        mean_max_probability=0.79,
        rare_class_caution_fraction=0.0,
        provenance={"routing_strategy": "uncertainty_gated_fusion"},
    )


def test_cross_layer_contamination_and_invalid_metadata_rejected(tmp_path: Path) -> None:
    with SpatiotemporalMemoryStore(tmp_path / "mem.duckdb") as store:
        assert store.schema_version == SCHEMA_VERSION
        store.register_spatial_unit(_unit())
        store.register_artifact(_artifact("observed"))
        store.register_artifact(_artifact("ai_estimated"))
        store.register_model_lineage(ModelLineageReference("lin_lgbm", _lineage("lightgbm")))
        store.register_model_lineage(ModelLineageReference("lin_tm", _lineage("terramind")))

        # Wrong record type passed to ingestion method
        with pytest.raises(TypeError, match="Cross-layer ingestion blocked"):
            store.ingest_observed(_ai_pred())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Cross-layer ingestion blocked"):
            store.ingest_ai_estimated(_observed())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Cross-layer ingestion blocked"):
            store.ingest_derived_spectral(_observed())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Cross-layer ingestion blocked"):
            store.ingest_simulated(_ai_pred())  # type: ignore[arg-type]

        # Cross-layer artifact reference blocked
        with pytest.raises(ValueError, match="Cross-layer artifact contamination blocked"):
            store.ingest_observed(_observed(artifact_id="art_ai_estimated_01"))
        with pytest.raises(ValueError, match="Cross-layer artifact contamination blocked"):
            store.ingest_ai_estimated(_ai_pred(artifact_id="art_observed_01"))

        # Derived spectral feature referencing missing observation blocked
        with pytest.raises(ValueError, match="Missing source_observation_id"):
            store.ingest_derived_spectral(_derived(source_obs_id="obs_missing"))

    # Invalid spatial / temporal / abstention contracts rejected at construction
    with pytest.raises(ValueError, match="Future observation leakage"):
        _observed(acq_date="2019-06-01", cutoff="2019-05-01")
    with pytest.raises(ValueError, match="ISO YYYY-MM-DD"):
        _observed(acq_date="20190415")
    with pytest.raises(ValueError, match="Abstention mismatch"):
        AIEstimatedPredictionRecord(
            prediction_id="bad_abs",
            unit_id="patch_10124",
            lineage_id="lin_lgbm",
            secondary_lineage_id="lin_tm",
            routing_config_sha256="9" * 64,
            capability_profile_sha256s={
                "lightgbm_profile_sha256": "7" * 64,
                "terramind_profile_sha256": "8" * 64,
            },
            acquisition_dates=("2019-04-15",),
            observation_cutoff_date="2019-04-30",
            date_provenance="pastis_s2_quality_screened",
            routing_strategy="uncertainty_gated_fusion",
            accepted_class_pixel_counts={"0": 14},  # Missing '255' sentinel count!
            abstained_pixel_count=2,
            abstention_rate=0.125,
            agreement_rate=0.875,
            disagreement_rate=0.125,
            mean_js_divergence=0.05,
            mean_predictive_entropy=0.2,
            mean_max_probability=0.8,
            rare_class_caution_fraction=0.0,
            provenance={},
        )
    with pytest.raises(ValueError, match="Invalid boundary_source"):
        SpatialUnitRecord(
            unit_id="u1",
            unit_type="patch",
            spatial=SpatialMetadata(patch_id=1, tile="t30uxv"),
            geometry_wkt=SAMPLE_WKT,
            boundary_source="unknown_source",  # type: ignore[arg-type]
        )


def test_missing_lineage_and_prohibited_folds_rejected(tmp_path: Path) -> None:
    with SpatiotemporalMemoryStore(tmp_path / "mem.duckdb") as store:
        store.register_spatial_unit(_unit("patch_train", patch_id=10001, fold=1))
        store.register_spatial_unit(_unit("patch_test", patch_id=10005, fold=5))
        store.register_spatial_unit(_unit("patch_val", patch_id=10004, fold=4))
        store.register_artifact(_artifact("ai_estimated"))
        store.register_model_lineage(ModelLineageReference("lin_lgbm", _lineage("lightgbm")))
        store.register_model_lineage(ModelLineageReference("lin_tm", _lineage("terramind")))

        # Unregistered lineage rejected
        with pytest.raises(ValueError, match="Missing model lineage_id"):
            store.ingest_ai_estimated(_ai_pred(unit_id="patch_val", lineage_id="lin_unknown"))

        # Training fold (1) rejected
        with pytest.raises(ValueError, match="Leakage blocked"):
            store.ingest_ai_estimated(_ai_pred(unit_id="patch_train"))

        # Held-out Test Fold (5) rejected by default
        with pytest.raises(ValueError, match="Test fold guard blocked"):
            store.ingest_ai_estimated(_ai_pred(unit_id="patch_test"))


def test_future_data_leakage_prevention_and_as_of_queries(tmp_path: Path) -> None:
    with SpatiotemporalMemoryStore(tmp_path / "mem.duckdb") as store:
        store.register_spatial_unit(_unit())
        store.register_artifact(_artifact("observed"))
        store.register_artifact(_artifact("ai_estimated"))
        store.register_model_lineage(ModelLineageReference("lin_lgbm", _lineage("lightgbm")))
        store.register_model_lineage(ModelLineageReference("lin_tm", _lineage("terramind")))

        store.ingest_observed(_observed("obs_early", acq_date="2019-03-15", cutoff="2019-03-31"))
        store.ingest_observed(_observed("obs_late", acq_date="2019-07-15", cutoff="2019-07-31"))
        store.ingest_derived_spectral(
            _derived("drv_early", "obs_early", acq_date="2019-03-15", cutoff="2019-03-31")
        )
        store.ingest_derived_spectral(
            _derived("drv_late", "obs_late", acq_date="2019-07-15", cutoff="2019-07-31")
        )
        store.ingest_ai_estimated(_ai_pred("pred_early", cutoff="2019-07-20"))
        store.ingest_ai_estimated(_ai_pred("pred_late", cutoff="2019-09-30"))

        # Strict as-of queries exclude future observations & predictions
        obs_q = store.query_observed(as_of_date="2019-05-01")
        assert [r["observation_id"] for r in obs_q] == ["obs_early"]

        drv_q = store.query_derived_spectral(as_of_date="2019-05-01")
        assert [r["derived_id"] for r in drv_q] == ["drv_early"]

        ai_q = store.query_ai_estimated(as_of_date="2019-08-01")
        assert [r["prediction_id"] for r in ai_q] == ["pred_early"]

        # Schema-ready simulated record blocks future forcing leakage
        with pytest.raises(ValueError, match="Future forcing leakage"):
            store.ingest_simulated(
                SimulatedOutputRecord(
                    simulation_id="sim_bad",
                    unit_id="patch_10124",
                    simulator_name="WOFOST",
                    simulator_version="8.0",
                    forcing_observation_cutoff_date="2019-05-01",
                    parameter_set_sha256="c" * 64,
                    input_observed_ids=("obs_late",),
                    input_ai_estimated_ids=(),
                    output_variables={"yield_kg_ha": 7500.0},
                )
            )

        # Valid simulated record ingests and queries cleanly
        status = store.ingest_simulated(
            SimulatedOutputRecord(
                simulation_id="sim_ok",
                unit_id="patch_10124",
                simulator_name="WOFOST",
                simulator_version="8.0",
                forcing_observation_cutoff_date="2019-08-01",
                parameter_set_sha256="c" * 64,
                input_observed_ids=("obs_early",),
                input_ai_estimated_ids=("pred_early",),
                output_variables={"yield_kg_ha": 7500.0},
            )
        )
        assert status == "inserted"
        assert len(store.query_simulated(as_of_date="2019-06-01")) == 0
        assert len(store.query_simulated(as_of_date="2019-08-01")) == 1


def test_idempotency_conflict_detection_and_transaction_rollback(tmp_path: Path) -> None:
    with SpatiotemporalMemoryStore(tmp_path / "mem.duckdb") as store:
        u = _unit()
        assert store.register_spatial_unit(u) == "inserted"
        assert store.register_spatial_unit(u) == "duplicate_identical"

        # Conflicting duplicate with same unit_id raises
        u_conflict = SpatialUnitRecord(
            unit_id=u.unit_id,
            unit_type="patch",
            spatial=u.spatial,
            geometry_wkt=SAMPLE_WKT,
            boundary_source="ai_inferred_geometry",
        )
        with pytest.raises(ValueError, match="Conflicting duplicate"):
            store.register_spatial_unit(u_conflict)

        # Transaction rollback leaves DB untouched on failure
        store.register_artifact(_artifact("observed"))
        with pytest.raises(RuntimeError, match="boom"):
            with store.transaction():
                store.ingest_observed(_observed("obs_tx"))
                raise RuntimeError("boom")
        assert store.layer_row_counts()["observed_measurements"] == 0


def test_routed_record_abstention_geoparquet_and_snapshot_restoration(tmp_path: Path) -> None:
    # Build real M3.1 RoutedPredictionRecord with abstained pixels
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[:2, :] = 1
    p_l = np.full((4, 4, 4), 0.05, dtype=np.float32)
    p_l[1, :2, :] = 0.85
    p_l[0, 2:, :] = 0.85
    p_l /= p_l.sum(axis=0, keepdims=True)
    p_t = np.full((4, 4, 4), 0.05, dtype=np.float32)
    p_t[3, :2, :] = 0.85  # Disagrees on top half -> triggers abstention!
    p_t[0, 2:, :] = 0.85
    p_t /= p_t.sum(axis=0, keepdims=True)

    sp = _unit().spatial
    tp = TemporalMetadata(acquisition_dates=("2019-04-15", "2019-07-20"), max_date="2019-08-30")
    out_l = System1InferenceOutput(
        "lightgbm_balanced",
        "lightgbm",
        _lineage("lightgbm"),
        sp,
        tp,
        p_l,
        np.argmax(p_l, 0).astype(np.uint8),
        SHORT_CLASSES,
    )
    out_t = System1InferenceOutput(
        "tm_small_ft4_doy_attn_wce",
        "terramind",
        _lineage("terramind"),
        sp,
        tp,
        p_t,
        np.argmax(p_t, 0).astype(np.uint8),
        SHORT_CLASSES,
    )
    prof_l = build_validation_capability_profile(
        [out_l],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        n_bootstrap=20,
    )
    prof_t = build_validation_capability_profile(
        [out_t],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        n_bootstrap=20,
    )
    router = DeterministicSystem1Router(
        prof_l,
        prof_t,
        config=RoutingConfig(disagreement_jsd_threshold=0.20),
        class_names=SHORT_CLASSES,
    )
    routed = router.route_patch(out_l, out_t)
    assert np.any(routed.abstention_mask)

    db_path = tmp_path / "memory.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        store.register_spatial_unit(_unit())
        store.register_artifact(_artifact("observed"))
        store.register_artifact(_artifact("ai_estimated"))
        store.register_model_lineage(ModelLineageReference("lin_l", _lineage("lightgbm")))
        store.register_model_lineage(ModelLineageReference("lin_t", _lineage("terramind")))
        store.ingest_observed(_observed())
        store.ingest_derived_spectral(_derived())

        ai_rec = AIEstimatedPredictionRecord.from_routed_record(
            routed,
            unit_id="patch_10124",
            primary_lineage_id="lin_l",
            secondary_lineage_id="lin_t",
            artifact_id="art_ai_estimated_01",
        )
        assert store.ingest_ai_estimated(ai_rec) == "inserted"

        # Deterministic query results across repeated calls
        q1 = store.query_ai_estimated()
        q2 = store.query_ai_estimated()
        assert q1 == q2
        assert q1[0]["abstained_sentinel_id"] == ABSTAINED_CLASS_ID
        counts = json.loads(q1[0]["accepted_class_pixel_counts_json"])
        assert counts[str(ABSTAINED_CLASS_ID)] == q1[0]["abstained_pixel_count"] > 0

        # GeoParquet export & round-trip integrity
        pq_path = tmp_path / "ai_estimated.parquet"
        rep = export_layer_geoparquet(store, "ai_estimated", pq_path)
        tbl, geo_m, prov_m = read_geoparquet_with_metadata(pq_path)
        assert tbl.num_rows == 1
        assert geo_m["version"] == "1.1.0"
        assert geo_m["columns"]["geometry_wkt"]["crs"] == "EPSG:2154"
        assert prov_m["provenance_layer"] == "ai_estimated"
        assert prov_m["abstained_sentinel_id"] == ABSTAINED_CLASS_ID
        assert rep["row_count"] == 1

        # Missing GeoParquet metadata rejected
        plain_pq = tmp_path / "plain.parquet"
        pq.write_table(pa.table({"a": [1]}), plain_pq)
        with pytest.raises(ValueError, match="Missing GeoParquet 'geo' metadata"):
            read_geoparquet_with_metadata(plain_pq)

        # Checksummed snapshot & restoration verification
        snap_dir = tmp_path / "snap"
        manifest = create_memory_snapshot(store, snap_dir, snapshot_id="snap_v1")
        assert manifest["row_counts"]["ai_estimated_predictions"] == 1

    # Restore and verify bit-exact table digests
    restored_db = tmp_path / "restored.duckdb"
    restored_manifest = verify_and_restore_memory_snapshot(snap_dir, restored_db)
    assert restored_manifest["sha256"] == manifest["sha256"]

    # Tampered snapshot rejected
    (snap_dir / "snap_v1.duckdb").write_bytes(b"corrupted-db")
    with pytest.raises(ValueError, match="Snapshot size mismatch"):
        verify_and_restore_memory_snapshot(snap_dir, tmp_path / "bad_restore.duckdb")

    # Verify idempotent re-migration & evidence ID determinism
    with SpatiotemporalMemoryStore(restored_db) as store2:
        assert apply_migrations(store2.conn) == SCHEMA_VERSION
    id_a = compute_evidence_id("obs", {"a": 1, "b": 2})
    id_b = compute_evidence_id("obs", {"b": 2, "a": 1})
    assert id_a == id_b


def test_spatial_temporal_query_filters_idempotency_and_as_of_geoparquet(tmp_path: Path) -> None:
    db_path = tmp_path / "query_test.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        u = _unit()
        art_obs = _artifact("observed")
        art_ai = _artifact("ai_estimated")
        lin = ModelLineageReference("lin_lgbm", _lineage("lightgbm"))
        lin_tm = ModelLineageReference("lin_tm", _lineage("terramind"))
        obs = _observed("obs_q1", acq_date="2019-04-15", cutoff="2019-04-30")
        drv = _derived("drv_q1", "obs_q1", acq_date="2019-04-15", cutoff="2019-04-30")
        ai = _ai_pred("pred_q1", cutoff="2019-08-30")
        sim = SimulatedOutputRecord(
            simulation_id="sim_q1",
            unit_id="patch_10124",
            simulator_name="WOFOST",
            simulator_version="8.0",
            forcing_observation_cutoff_date="2019-09-15",
            parameter_set_sha256="c" * 64,
            input_observed_ids=("obs_q1",),
            input_ai_estimated_ids=("pred_q1",),
            output_variables={"yield_kg_ha": 7200.0},
        )

        # Idempotent replay across all tables
        with store.transaction():
            assert store.register_spatial_unit(u) == "inserted"
            assert store.register_artifact(art_obs) == "inserted"
            assert store.register_artifact(art_obs) == "duplicate_identical"
            assert store.register_artifact(art_ai) == "inserted"
            assert store.register_model_lineage(lin) == "inserted"
            assert store.register_model_lineage(lin) == "duplicate_identical"
            assert store.register_model_lineage(lin_tm) == "inserted"
            assert store.ingest_observed(obs) == "inserted"
            assert store.ingest_observed(obs) == "duplicate_identical"
            assert store.ingest_derived_spectral(drv) == "inserted"
            assert store.ingest_derived_spectral(drv) == "duplicate_identical"
            assert store.ingest_ai_estimated(ai) == "inserted"
            assert store.ingest_ai_estimated(ai) == "duplicate_identical"
            assert store.ingest_simulated(sim) == "inserted"
            assert store.ingest_simulated(sim) == "duplicate_identical"

        # Exercise all spatial/temporal filter parameters
        units = store.query_spatial_units(
            tile="t30uxv",
            fold=4,
            bbox=(500100.0, 6000100.0, 500500.0, 6000500.0),
            boundary_source="official_reference_footprint",
        )
        assert len(units) == 1
        assert len(
            store.query_observed(
                unit_id="patch_10124",
                tile="t30uxv",
                start_date="2019-04-01",
                end_date="2019-04-30",
            )
        ) == 1
        assert len(
            store.query_derived_spectral(
                unit_id="patch_10124",
                source_observation_id="obs_q1",
                transform_name="compute_spectral_indices",
            )
        ) == 1
        assert len(
            store.query_ai_estimated(
                unit_id="patch_10124",
                tile="t30uxv",
                routing_strategy="uncertainty_gated_fusion",
            )
        ) == 1
        assert len(store.query_simulated(unit_id="patch_10124", simulator_name="WOFOST")) == 1

        # GeoParquet exports with as_of_date across all layers
        for layer, cutoff in (
            ("observed", "2019-05-01"),
            ("observed_derived", "2019-05-01"),
            ("ai_estimated", "2019-09-01"),
            ("simulated", "2019-10-01"),
        ):
            pq_out = tmp_path / f"{layer}_asof.parquet"
            rep = export_layer_geoparquet(store, layer, pq_out, as_of_date=cutoff)  # type: ignore[arg-type]
            assert rep["row_count"] == 1

        # Snapshot same-size SHA-256 tamper check
        snap_dir = tmp_path / "snap_sha"
        create_memory_snapshot(store, snap_dir, snapshot_id="s1")

    db_file = snap_dir / "s1.duckdb"
    raw = bytearray(db_file.read_bytes())
    raw[-1] ^= 0xFF
    db_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Snapshot SHA-256 mismatch"):
        verify_and_restore_memory_snapshot(snap_dir, tmp_path / "tampered.duckdb")

    # In-memory DB snapshot rejected
    with SpatiotemporalMemoryStore(":memory:") as mem_store:
        with pytest.raises(ValueError, match="in-memory"):
            create_memory_snapshot(mem_store, tmp_path / "mem_snap", snapshot_id="m1")


def test_synthetic_geometry_isolation_availability_time_and_external_artifact_deps(
    tmp_path: Path,
) -> None:
    art_root = tmp_path / "artifacts"
    (art_root / "checkpoints").mkdir(parents=True)
    obs_file = art_root / "checkpoints" / "observed.npz"
    obs_file.write_bytes(b"real-raster-bytes")
    from agri_terramind.data.pastis import compute_sha256

    obs_art = ArtifactReference(
        artifact_id="art_obs_real",
        provenance_layer="observed",
        artifact_type="npz",
        relative_path="checkpoints/observed.npz",
        sha256=compute_sha256(obs_file),
        size_bytes=obs_file.stat().st_size,
    )

    db_path = tmp_path / "hardened.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        store.register_artifact(obs_art)
        store.register_model_lineage(ModelLineageReference("lin_lgbm", _lineage("lightgbm")))
        store.register_model_lineage(ModelLineageReference("lin_tm", _lineage("terramind")))

        # Register one real reference unit and one synthetic test unit
        store.register_spatial_unit(
            _unit("patch_real", patch_id=10124, boundary_source="official_reference_footprint")
        )
        store.register_spatial_unit(
            _unit("patch_synth", patch_id=99999, boundary_source="synthetic_test_geometry")
        )

        # Real-world queries MUST exclude synthetic_test_geometry by default
        assert [r["unit_id"] for r in store.query_spatial_units()] == ["patch_real"]
        assert len(store.query_spatial_units(include_synthetic_geometry=True)) == 2

        # Record acquired early (2019-04-15) but only became available later (2019-10-01)
        store.ingest_observed(
            ObservedMeasurementRecord(
                observation_id="obs_delayed",
                unit_id="patch_real",
                acquisition_date="2019-04-15",
                observation_cutoff_date="2019-04-30",
                available_at="2019-10-01T00:00:00Z",
                date_provenance="pastis_s2_quality_screened",
                band_summary_stats={"B02": {"mean": 0.05}},
                invalid_pixel_fraction=0.0,
                artifact_id=obs_art.artifact_id,
            )
        )
        # Historical as-of query on 2019-06-01 must NOT see a record that became available in Oct
        assert store.query_observed(as_of_date="2019-06-01") == []
        assert len(store.query_observed(as_of_date="2019-10-01")) == 1

        # Routed prediction missing secondary_lineage_id or capability profiles is rejected
        with pytest.raises(ValueError, match="requires secondary_lineage_id"):
            _ai_pred(secondary_lineage_id=None)

        # Snapshot marks self_contained=False and records external artifact dependencies
        snap_dir = tmp_path / "snap_deps"
        manifest = create_memory_snapshot(store, snap_dir, snapshot_id="deps_v1")
        assert manifest["self_contained"] is False
        assert len(manifest["external_artifact_dependencies"]) == 1

    # Valid external artifact root passes verification
    verify_and_restore_memory_snapshot(snap_dir, tmp_path / "ok.duckdb", artifact_root=art_root)

    # Corrupt external artifact fails verification
    obs_file.write_bytes(b"tampered-raster!")
    with pytest.raises(ValueError, match="External artifact SHA-256 mismatch"):
        verify_and_restore_memory_snapshot(
            snap_dir, tmp_path / "fail.duckdb", artifact_root=art_root
        )


