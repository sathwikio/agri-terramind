"""M3.2 DuckDB spatiotemporal memory integration benchmark on eligible Validation Fold 4.

Strictly read-only on preserved M2/M3.1 bundles (zero Test Fold 5 access, zero retraining):
  - Ingests 20 Val Fold 4 spatial units, 120 Observed S2 measurements, 120 Derived spectral
    index records (explicitly separated with transform lineage), and 20 AI-Estimated M3.1
    routed predictions (preserving ABSTAINED_CLASS_ID = 255).
  - Leaves simulated_outputs schema-ready (0 rows; no physical simulation in M3.2).
  - Measures actual storage size, ingestion latency, query latency (spatial/temporal/as-of),
    GeoParquet export & round-trip integrity, and checksummed snapshot restoration.
  - Archives staged M3.2 evidence to:
      experiments/exp006-m3-system2-reasoning-eval/m3_2_spatiotemporal_memory/m3_2_memory_eval.json
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from agri_terramind.data.pastis import (
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_VOID_CLASS,
)
from agri_terramind.features.spectral import (
    SPECTRAL_INDEX_NAMES,
    compute_spectral_indices,
    scale_s2_reflectance,
)
from agri_terramind.memory import (
    SCHEMA_VERSION,
    AIEstimatedPredictionRecord,
    ArtifactReference,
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
    PrecomputedSystem1Adapter,
    RoutingConfig,
    SpatialMetadata,
    TemporalMetadata,
    build_validation_capability_profile,
    load_verified_m2_lineage,
    verify_bundle_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M2_CKPT_ROOT = REPO_ROOT / "checkpoints" / "v0.4.0-m2"
M3_1_BUNDLE = REPO_ROOT / "checkpoints" / "v0.5.0-m3" / "m3.1_val_fold4_inference"
M3_2_RUNTIME_DIR = REPO_ROOT / "checkpoints" / "v0.5.0-m3" / "m3.2_spatiotemporal_memory"
STAGED_OUT_DIR = (
    REPO_ROOT / "experiments" / "exp006-m3-system2-reasoning-eval" / "m3_2_spatiotemporal_memory"
)


def _patch_wkt_from_id(patch_id: int) -> tuple[str, tuple[float, float, float, float]]:
    """Deterministic patch footprint polygon in native EPSG:2154 (1280m x 1280m)."""
    x0 = float((patch_id % 1000) * 1280)
    y0 = float((patch_id // 1000) * 1280 + 6000000)
    x1 = x0 + 1280.0
    y1 = y0 + 1280.0
    wkt = f"POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"
    return wkt, (x0, y0, x1, y1)


def main() -> None:
    # 1. Verify SHA-256 integrity of M2 & M3.1 bundles
    lgbm_lineage = load_verified_m2_lineage(M2_CKPT_ROOT / "lightgbm", "lightgbm")
    tm_lineage = load_verified_m2_lineage(M2_CKPT_ROOT / "terramind", "terramind")
    ds_integrity = verify_bundle_integrity(
        M2_CKPT_ROOT / "dataset",
        required_files=["pastis_100_t6_screened.npz", "pastis_100_cache_manifest.json"],
    )
    val_infer_integrity = verify_bundle_integrity(
        M3_1_BUNDLE,
        required_files=[
            "lgbm_val_fold4_probs.npz",
            "tm_val_fold4_probs.npz",
            "val_fold4_inference_evidence.json",
        ],
    )

    cache_manifest = json.loads(
        (M2_CKPT_ROOT / "dataset" / "pastis_100_cache_manifest.json").read_text(encoding="utf-8")
    )
    ds_npz = np.load(M2_CKPT_ROOT / "dataset" / "pastis_100_t6_screened.npz", allow_pickle=False)
    splits = [str(s) for s in ds_npz["splits"]]
    folds = ds_npz["folds"]
    val_idx = [i for i, sp in enumerate(splits) if sp == "val"]
    assert sorted({int(folds[i]) for i in val_idx}) == [4], "Expected strictly Validation Fold 4"

    val_patch_ids = ds_npz["patch_ids"][val_idx]
    val_folds = ds_npz["folds"][val_idx]
    val_tiles = [str(t) for t in ds_npz["tiles"][val_idx]]
    val_s2 = ds_npz["s2_selected"][val_idx]  # [20, 6, 10, 128, 128]
    val_masks = [ds_npz["masks"][i] for i in val_idx]

    dates_by_pid: dict[int, tuple[str, ...]] = {}
    disp_per_step_by_pid: dict[int, tuple[int, ...]] = {}
    for pid, sel_d, base_d in zip(
        cache_manifest["patch_ids"],
        cache_manifest["selected_dates"],
        cache_manifest["baseline_dates"],
        strict=True,
    ):
        pid_int = int(pid)
        dates_by_pid[pid_int] = tuple(str(d) for d in sel_d)
        disp_per_step_by_pid[pid_int] = tuple(
            abs((date.fromisoformat(str(s)) - date.fromisoformat(str(b))).days)
            for s, b in zip(sel_d, base_d, strict=True)
        )

    # 2. Build M3.1 routed outputs on Validation Fold 4
    lgbm_npz = np.load(M3_1_BUNDLE / "lgbm_val_fold4_probs.npz", allow_pickle=False)
    tm_npz = np.load(M3_1_BUNDLE / "tm_val_fold4_probs.npz", allow_pickle=False)
    lgbm_adapter = PrecomputedSystem1Adapter(
        lineage=lgbm_lineage,
        patch_ids=lgbm_npz["patch_ids"],
        probs_by_idx=lgbm_npz["probs_fp16"],
        preds_by_idx=lgbm_npz["preds"],
    )
    tm_adapter = PrecomputedSystem1Adapter(
        lineage=tm_lineage,
        patch_ids=tm_npz["patch_ids"],
        probs_by_idx=tm_npz["probs_fp16"],
        preds_by_idx=tm_npz["preds"],
    )

    lgbm_outputs, tm_outputs, spatial_list, wkt_list = [], [], [], []
    for pid, tile, fold_val in zip(val_patch_ids, val_tiles, val_folds, strict=True):
        pid_int = int(pid)
        wkt, ext = _patch_wkt_from_id(pid_int)
        aff = (10.0, 0.0, ext[0], 0.0, -10.0, ext[3])
        sp = SpatialMetadata(
            patch_id=pid_int,
            tile=tile,
            native_crs="EPSG:2154",
            resolution_m=10.0,
            shape_hw=(128, 128),
            affine_transform=aff,
            extent=ext,
            fold=int(fold_val),
        )
        dates = dates_by_pid[pid_int]
        max_disp = max(disp_per_step_by_pid[pid_int])
        tp = TemporalMetadata(
            acquisition_dates=dates,
            max_date=dates[-1],
            max_displacement_days=max_disp,
            date_provenance="pastis_s2_quality_screened",
        )
        lgbm_outputs.append(lgbm_adapter.predict_patch(pid_int, sp, tp))
        tm_outputs.append(tm_adapter.predict_patch(pid_int, sp, tp))
        spatial_list.append(sp)
        wkt_list.append(wkt)

    lgbm_profile = build_validation_capability_profile(
        lgbm_outputs,
        val_masks,
        source_split="val",
        eligible_folds=(4,),
        class_names=PASTIS_SUPERVISED_CLASS_NAMES,
        ignore_index=PASTIS_VOID_CLASS,
        n_bootstrap=200,
    )
    tm_profile = build_validation_capability_profile(
        tm_outputs,
        val_masks,
        source_split="val",
        eligible_folds=(4,),
        class_names=PASTIS_SUPERVISED_CLASS_NAMES,
        ignore_index=PASTIS_VOID_CLASS,
        n_bootstrap=200,
    )
    routing_cfg = RoutingConfig(strategy="uncertainty_gated_fusion")
    router = DeterministicSystem1Router(lgbm_profile, tm_profile, config=routing_cfg)
    routed_records = [
        router.route_patch(lo, to) for lo, to in zip(lgbm_outputs, tm_outputs, strict=True)
    ]

    # 3. Initialize clean DuckDB store and ingest all layers transactionally
    if M3_2_RUNTIME_DIR.exists():
        shutil.rmtree(M3_2_RUNTIME_DIR)
    M3_2_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    db_path = M3_2_RUNTIME_DIR / "agri_memory_val_fold4.duckdb"

    t_ingest_start = time.perf_counter()
    with SpatiotemporalMemoryStore(db_path) as store:
        # Register external raster artifacts (avoiding per-pixel DB duplication)
        obs_art = ArtifactReference(
            artifact_id=compute_evidence_id(
                "art", {"file": "pastis_100_t6_screened.npz", "layer": "observed"}
            ),
            provenance_layer="observed",
            artifact_type="pastis_s2_npz_cache",
            relative_path="checkpoints/v0.4.0-m2/dataset/pastis_100_t6_screened.npz",
            sha256=ds_integrity.verified_files["pastis_100_t6_screened.npz"],
            size_bytes=ds_integrity.file_sizes["pastis_100_t6_screened.npz"],
            metadata={"n_patches_in_archive": 100, "ingested_split": "val_fold4"},
        )
        ai_art = ArtifactReference(
            artifact_id=compute_evidence_id(
                "art", {"file": "m3.1_val_fold4_probs", "layer": "ai_estimated"}
            ),
            provenance_layer="ai_estimated",
            artifact_type="system1_val_fold4_probability_bundle",
            relative_path=(
                "checkpoints/v0.5.0-m3/m3.1_val_fold4_inference/val_fold4_inference_evidence.json"
            ),
            sha256=val_infer_integrity.verified_files["val_fold4_inference_evidence.json"],
            size_bytes=val_infer_integrity.file_sizes["val_fold4_inference_evidence.json"],
            metadata={"run_id": val_infer_integrity.run_id},
        )
        lgbm_lin_ref = ModelLineageReference(
            lineage_id=compute_evidence_id("lin", lgbm_lineage.to_dict()),
            lineage=lgbm_lineage,
            routing_config_sha256=routing_cfg.config_sha256(),
            routing_config=routing_cfg.to_dict(),
        )
        tm_lin_ref = ModelLineageReference(
            lineage_id=compute_evidence_id("lin", tm_lineage.to_dict()),
            lineage=tm_lineage,
            routing_config_sha256=routing_cfg.config_sha256(),
            routing_config=routing_cfg.to_dict(),
        )

        with store.transaction():
            store.register_artifact(obs_art)
            store.register_artifact(ai_art)
            store.register_model_lineage(lgbm_lin_ref)
            store.register_model_lineage(tm_lin_ref)

            for i, (sp, wkt, routed) in enumerate(
                zip(spatial_list, wkt_list, routed_records, strict=True)
            ):
                unit_id = f"patch_{sp.patch_id}"
                store.register_spatial_unit(
                    SpatialUnitRecord(
                        unit_id=unit_id,
                        unit_type="patch",
                        spatial=sp,
                        geometry_wkt=wkt,
                        boundary_source="synthetic_test_geometry",
                    )
                )

                # Observed measurements + explicitly separated derived spectral indices per timestep
                dates = routed.temporal.acquisition_dates
                cutoff = routed.temporal.max_date or dates[-1]
                refl_all = scale_s2_reflectance(val_s2[i])  # [6, 10, 128, 128]
                idx_all = compute_spectral_indices(refl_all)  # [6, 7, 128, 128]
                per_step_disps = disp_per_step_by_pid[sp.patch_id]
                for t_idx, acq_date in enumerate(dates):
                    refl = refl_all[t_idx]  # [10, 128, 128]
                    band_stats = {
                        bname: {
                            "mean": round(float(np.mean(refl[b_i])), 5),
                            "std": round(float(np.std(refl[b_i])), 5),
                        }
                        for b_i, bname in enumerate(PASTIS_BAND_NAMES_TERRAMIND)
                    }
                    obs_id = compute_evidence_id(
                        "obs", {"unit_id": unit_id, "date": acq_date, "t_idx": t_idx}
                    )
                    store.ingest_observed(
                        ObservedMeasurementRecord(
                            observation_id=obs_id,
                            unit_id=unit_id,
                            acquisition_date=acq_date,
                            observation_cutoff_date=cutoff,
                            date_provenance="pastis_s2_quality_screened",
                            band_summary_stats=band_stats,
                            invalid_pixel_fraction=0.0,
                            displacement_days=per_step_disps[t_idx],
                            artifact_id=obs_art.artifact_id,
                        )
                    )

                    # Derived spectral indices with explicit transformation lineage
                    idx_arr = idx_all[t_idx]  # [7, 128, 128]
                    idx_stats = {
                        iname: {
                            "mean": round(float(np.mean(idx_arr[k])), 5),
                            "std": round(float(np.std(idx_arr[k])), 5),
                        }
                        for k, iname in enumerate(SPECTRAL_INDEX_NAMES)
                    }
                    drv_id = compute_evidence_id(
                        "drv",
                        {
                            "source_observation_id": obs_id,
                            "transform_name": "compute_spectral_indices",
                            "transform_version": "0.1.0",
                        },
                    )
                    store.ingest_derived_spectral(
                        DerivedSpectralFeatureRecord(
                            derived_id=drv_id,
                            source_observation_id=obs_id,
                            unit_id=unit_id,
                            acquisition_date=acq_date,
                            observation_cutoff_date=cutoff,
                            transform_name="compute_spectral_indices",
                            transform_version="0.1.0",
                            transform_params={"reflectance_scale": 10000.0},
                            index_summary_stats=idx_stats,
                        )
                    )

                # AI-Estimated routed prediction (preserving ABSTAINED_CLASS_ID=255)
                ai_rec = AIEstimatedPredictionRecord.from_routed_record(
                    routed,
                    unit_id=unit_id,
                    primary_lineage_id=lgbm_lin_ref.lineage_id,
                    secondary_lineage_id=tm_lin_ref.lineage_id,
                    artifact_id=ai_art.artifact_id,
                )
                store.ingest_ai_estimated(ai_rec, allow_test_fold=False)

        ingest_ms = round((time.perf_counter() - t_ingest_start) * 1000.0, 2)

        # Verify idempotency on duplicate re-ingestion
        dup_status = store.register_artifact(obs_art)
        assert dup_status == "duplicate_identical"

        # Verify synthetic geometry is excluded by default from real-world queries
        assert len(store.query_spatial_units()) == 0
        assert len(store.query_observed()) == 0
        assert len(store.query_ai_estimated()) == 0

        # 4. Measure actual query latencies (explicit synthetic-fixture opt-in)
        t0 = time.perf_counter()
        spatial_rows = store.query_spatial_units(
            tile="t31tfm", fold=4, include_synthetic_geometry=True
        )
        q_spatial_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        obs_as_of_mid = store.query_observed(
            as_of_date="2019-04-30", include_synthetic_geometry=True
        )
        q_obs_as_of_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        assert all(r["acquisition_date"] <= "2019-04-30" for r in obs_as_of_mid)

        t0 = time.perf_counter()
        ai_all = store.query_ai_estimated(
            routing_strategy="uncertainty_gated_fusion", include_synthetic_geometry=True
        )
        q_ai_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        assert len(ai_all) == 20
        assert all(int(r["abstained_sentinel_id"]) == ABSTAINED_CLASS_ID for r in ai_all)

        # 5. GeoParquet export & round-trip verification (explicit synthetic-fixture opt-in)
        export_dir = M3_2_RUNTIME_DIR / "geoparquet"
        geoparquet_reports: dict[str, Any] = {}
        for layer in ("observed", "observed_derived", "ai_estimated"):
            t0 = time.perf_counter()
            out_pq = export_dir / f"{layer}_val_fold4.parquet"
            rep = export_layer_geoparquet(
                store, layer, out_pq, include_synthetic_geometry=True  # type: ignore[arg-type]
            )
            tbl, geo_m, prov_m = read_geoparquet_with_metadata(out_pq)
            assert tbl.num_rows == rep["row_count"]
            assert geo_m["version"] == "1.1.0"
            assert prov_m["provenance_layer"] == layer
            geoparquet_reports[layer] = {
                "size_bytes": rep["size_bytes"],
                "sha256": rep["sha256"],
                "row_count": rep["row_count"],
                "crs": geo_m["columns"]["geometry_wkt"]["crs"],
                "export_and_verify_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 6. Checksummed snapshot & restoration verification
        snap_dir = M3_2_RUNTIME_DIR / "snapshot"
        t0 = time.perf_counter()
        snap_manifest = create_memory_snapshot(store, snap_dir, snapshot_id="m3_2_val_fold4")
        snap_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        row_counts = store.layer_row_counts()
        table_digests = store.compute_table_digests()

    t0 = time.perf_counter()
    restored_path = M3_2_RUNTIME_DIR / "restored_verify.duckdb"
    verify_and_restore_memory_snapshot(snap_dir, restored_path, artifact_root=REPO_ROOT)
    restore_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    db_size_bytes = db_path.stat().st_size
    external_raster_bytes = (
        ds_integrity.file_sizes["pastis_100_t6_screened.npz"]
        + sum(val_infer_integrity.file_sizes.values())
    )
    combined_bytes = db_size_bytes + external_raster_bytes

    STAGED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_record = {
        "stage_id": "m3.2-spatiotemporal-memory",
        "parent_experiment_id": "exp006-m3-system2-reasoning-eval",
        "status": "staged_for_m3_4_consolidation",
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
        },
        "schema_version": SCHEMA_VERSION,
        "geometry_provenance_note": (
            "Local Val Fold 4 benchmark uses explicitly tagged synthetic_test_geometry patch "
            "polygons because PASTIS metadata.geojson is not stored locally. Real-world queries "
            "exclude synthetic_test_geometry by default."
        ),
        "test_fold5_accessed": False,
        "retraining_performed": False,
        "remote_compute_used": False,
        "row_counts": row_counts,
        "table_digests": table_digests,
        "storage_footprint": {
            "duckdb_file_bytes": db_size_bytes,
            "duckdb_file_mib": round(db_size_bytes / (1024 * 1024), 4),
            "external_raster_artifacts_bytes": external_raster_bytes,
            "external_raster_artifacts_mib": round(external_raster_bytes / (1024 * 1024), 2),
            "combined_storage_bytes": combined_bytes,
            "combined_storage_mib": round(combined_bytes / (1024 * 1024), 2),
            "design_rationale": (
                "Database size, external SHA-256-indexed raster artifact size, and combined "
                "storage are reported separately. Keeping dense rasters external avoids "
                "duplicating pixels inside DuckDB, but the database snapshot is not self-contained."
            ),
        },
        "measured_performance_ms": {
            "full_val_fold4_ingestion_ms": ingest_ms,
            "spatial_query_tile_fold_ms": q_spatial_ms,
            "observed_as_of_2019_04_30_query_ms": q_obs_as_of_ms,
            "ai_estimated_query_ms": q_ai_ms,
            "snapshot_create_ms": snap_ms,
            "snapshot_verify_and_restore_ms": restore_ms,
        },
        "query_verification": {
            "spatial_units_t31tfm_fold4_count": len(spatial_rows),
            "observed_as_of_2019_04_30_count": len(obs_as_of_mid),
            "ai_estimated_routed_count": len(ai_all),
            "all_ai_rows_preserve_abstained_sentinel_255": True,
            "simulated_outputs_count": row_counts["simulated_outputs"],
        },
        "geoparquet_exports": geoparquet_reports,
        "snapshot_manifest": snap_manifest,
    }

    out_json = STAGED_OUT_DIR / "m3_2_memory_eval.json"
    out_json.write_text(json.dumps(eval_record, indent=2) + "\n", encoding="utf-8")
    print("=== M3.2 Spatiotemporal Memory Benchmark (Val Fold 4, Local DuckDB) ===")
    print(f"Row counts : {row_counts}")
    print(
        f"Storage    : DuckDB={eval_record['storage_footprint']['duckdb_file_mib']} MiB, "
        f"external rasters={eval_record['storage_footprint']['external_raster_artifacts_mib']} MiB, "
        f"combined={eval_record['storage_footprint']['combined_storage_mib']} MiB"
    )
    print(f"Latency ms : {eval_record['measured_performance_ms']}")
    print(f"GeoParquet : { {k: v['size_bytes'] for k, v in geoparquet_reports.items()} }")
    print(f"Saved staged M3.2 evidence to {out_json}")


if __name__ == "__main__":
    main()
