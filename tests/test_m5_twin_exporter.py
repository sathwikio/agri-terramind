"""Offline unit and integration tests for M5 static digital twin exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agri_terramind.data.pastis import compute_sha256
from agri_terramind.memory import (
    AIEstimatedPredictionRecord,
    ArtifactReference,
    DerivedSpectralFeatureRecord,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SimulatedOutputRecord,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
)
from agri_terramind.perception import ABSTAINED_CLASS_ID, ModelLineage, SpatialMetadata
from agri_terramind.twin import (
    export_m5_twin_bundle,
    extract_wgs84_quad,
    render_categorical_crop_rgba,
    render_continuous_metric_rgba,
    render_ndvi_rgba,
    render_s2_rgb_rgba,
    write_png_rgba,
)

PATCH_40393_WKT = (
    "POLYGON ((1025863.449 6776876.730, 1027139.213 6776974.501, "
    "1027236.977 6775698.738, 1025961.220 6775600.973, 1025863.449 6776876.730))"
)


def test_wgs84_quad_orientation_and_png_rendering(tmp_path: Path) -> None:
    quad = extract_wgs84_quad(PATCH_40393_WKT)
    assert len(quad) == 4
    tl, tr, br, bl = quad
    # Strictly NW -> NE -> SE -> SW clockwise order for MapLibre image source
    assert tl[1] > bl[1] and tr[1] > br[1]
    assert tr[0] > tl[0] and br[0] > bl[0]

    # S2 RGB & NDVI rendering with nodata transparency
    s2 = np.full((10, 8, 8), 1400, dtype=np.int16)
    s2[6, :, :] = 3200  # high NIR
    s2[:, 0, 0] = -10000  # nodata pixel
    rgb = render_s2_rgb_rgba(s2)
    ndvi = render_ndvi_rgba(s2)
    assert rgb.shape == (8, 8, 4) and rgb.dtype == np.uint8
    assert rgb[0, 0, 3] == 0 and rgb[4, 4, 3] == 255
    assert ndvi[0, 0, 3] == 0 and ndvi[4, 4, 3] == 255

    # Categorical crop rendering with hatched ABSTAINED_CLASS_ID=255
    cls = np.full((8, 8), 3, dtype=np.uint8)
    cls[:4, :4] = ABSTAINED_CLASS_ID
    cat = render_categorical_crop_rgba(cls)
    assert cat.shape == (8, 8, 4)
    # Abstained region has two distinct hatch tones
    abstained_pixels = np.unique(cat[:4, :4, 0])
    assert len(abstained_pixels) == 2

    # Continuous uncertainty & JSD rendering
    ent = render_continuous_metric_rgba(
        np.linspace(0.0, 1.8, 64, dtype=np.float32).reshape(8, 8),
        vmin=0.0,
        vmax=1.8,
        palette="entropy",
    )
    jsd = render_continuous_metric_rgba(
        np.linspace(0.0, 0.693, 64, dtype=np.float32).reshape(8, 8),
        vmin=0.0,
        vmax=0.693,
        palette="jsd",
    )
    assert ent.shape == (8, 8, 4) and jsd.shape == (8, 8, 4)

    png_path = tmp_path / "sample.png"
    write_png_rgba(png_path, cat)
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    with pytest.raises(ValueError, match="Expected"):
        write_png_rgba(tmp_path / "bad.png", np.zeros((4, 4, 3), dtype=np.uint8))


def test_export_m5_twin_bundle_end_to_end_and_zero_gt_leakage(tmp_path: Path) -> None:
    db_path = tmp_path / "m4.duckdb"
    traj_dir = tmp_path / "traj"
    traj_dir.mkdir()
    traj_file = traj_dir / "patch_40393_water_limited_reference_trajectory.json"
    traj_file.write_text(
        json.dumps(
            {
                "scenario_id": "water_limited_reference",
                "mode": "water_limited",
                "daily_trajectory": [{"day": "2019-04-20", "DVS": 0.0, "LAI": 0.05, "SM": 0.35}],
            }
        ),
        encoding="utf-8",
    )

    with SpatiotemporalMemoryStore(db_path) as store:
        lin_l = ModelLineage(
            "lightgbm_balanced", "lightgbm", "r1", {"w": "a" * 64},
            (1, 2, 3), (4,), (5,), ("t32ulu",), {"d": "d" * 64}, False, "seed=42"
        )
        lin_t = ModelLineage(
            "tm_small_ft4_doy_attn_wce", "terramind", "r2", {"w": "b" * 64},
            (1, 2, 3), (4,), (5,), ("t32ulu",), {"d": "d" * 64}, True, "seed=42"
        )
        store.register_model_lineage(ModelLineageReference("lin_l", lin_l))
        store.register_model_lineage(ModelLineageReference("lin_t", lin_t))
        store.register_spatial_unit(
            SpatialUnitRecord(
                unit_id="patch_40393",
                unit_type="patch",
                spatial=SpatialMetadata(patch_id=40393, tile="t32ulu", fold=5, shape_hw=(8, 8)),
                geometry_wkt=PATCH_40393_WKT,
                boundary_source="official_reference_footprint",
            )
        )
        store.ingest_observed(
            ObservedMeasurementRecord(
                observation_id="obs_1",
                unit_id="patch_40393",
                acquisition_date="2019-06-19",
                observation_cutoff_date="2019-08-28",
                date_provenance="pastis_s2_quality_screened",
                band_summary_stats={"B02": {"mean": 0.05}},
                invalid_pixel_fraction=0.0,
            )
        )
        store.ingest_derived_spectral(
            DerivedSpectralFeatureRecord(
                derived_id="drv_1",
                unit_id="patch_40393",
                source_observation_id="obs_1",
                acquisition_date="2019-06-19",
                observation_cutoff_date="2019-08-28",
                transform_name="pastis_s2_spectral_indices",
                transform_version="1.0",
                transform_params={"scale": 10000.0},
                index_summary_stats={"NDVI": {"mean": 0.56}},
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
                acquisition_dates=("2019-06-19",),
                observation_cutoff_date="2019-08-28",
                date_provenance="pastis_s2_quality_screened",
                routing_strategy="uncertainty_gated_fusion",
                accepted_class_pixel_counts={"3": 50, str(ABSTAINED_CLASS_ID): 14},
                abstained_pixel_count=14,
                abstention_rate=0.21875,
                agreement_rate=0.85,
                disagreement_rate=0.15,
                mean_js_divergence=0.09,
                mean_predictive_entropy=0.25,
                mean_max_probability=0.82,
                rare_class_caution_fraction=0.0,
                provenance={},
            ),
            allow_test_fold=True,
        )
        art_ref = ArtifactReference(
            artifact_id="art_sim_1",
            provenance_layer="simulated",
            artifact_type="wofost72_daily_trajectory_json",
            relative_path=str(traj_file.name),
            sha256=compute_sha256(traj_file),
            size_bytes=traj_file.stat().st_size,
            metadata={"scenario_id": "water_limited_reference", "mode": "water_limited"},
        )
        store.register_artifact(art_ref)
        store.ingest_simulated(
            SimulatedOutputRecord(
                simulation_id="sim_1",
                unit_id="patch_40393",
                simulator_name="WOFOST72_water_limited",
                simulator_version="pcse-6.1.1",
                forcing_observation_cutoff_date="2019-12-31",
                generated_at="2026-12-13T00:00:00Z",
                available_at="2026-12-13T00:00:00Z",
                parameter_set_sha256="c" * 64,
                input_observed_ids=("obs_1",),
                input_ai_estimated_ids=("pred_1",),
                output_variables={"final_twso_kg_ha": 11285.9, "final_tagp_kg_ha": 21755.0},
                artifact_id="art_sim_1",
            )
        )

    fp_path = tmp_path / "footprints.json"
    fp_path.write_text(
        json.dumps(
            {
                "footprints": {
                    "40393": {
                        "patch_id": 40393,
                        "tile": "t32ulu",
                        "extent": [1025863.45, 6775600.97, 1027236.98, 6776974.50],
                        "geometry_wkt": PATCH_40393_WKT,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    ds_path = tmp_path / "ds.npz"
    np.savez(
        ds_path,
        patch_ids=np.array([40393], dtype=np.int64),
        s2_selected=np.full((1, 1, 10, 8, 8), 1500, dtype=np.int16),
        masks=np.full((1, 8, 8), 3, dtype=np.uint8),  # Must NEVER be exported!
    )
    probs = np.full((1, 19, 8, 8), 0.01, dtype=np.float16)
    probs[:, 3, :, :] = 0.82
    lgbm_p = tmp_path / "lgbm.npz"
    tm_p = tmp_path / "tm.npz"
    np.savez(lgbm_p, patch_ids=np.array([40393], dtype=np.int64), probs_fp16=probs)
    np.savez(tm_p, patch_ids=np.array([40393], dtype=np.int64), probs_fp16=probs)

    out_dir = tmp_path / "bundle"
    manifest = export_m5_twin_bundle(
        db_path=db_path,
        footprints_path=fp_path,
        dataset_npz_path=ds_path,
        lgbm_probs_path=lgbm_p,
        tm_probs_path=tm_p,
        trajectories_dir=traj_dir,
        output_dir=out_dir,
    )
    assert manifest["n_units"] == 1
    assert manifest["ground_truth_excluded"] is True
    for entry in manifest["files"]:
        f = out_dir / entry["relative_path"]
        assert f.exists()
        assert compute_sha256(f) == entry["sha256"]
        assert "mask" not in entry["relative_path"].lower()
        assert "ground_truth" not in entry["relative_path"].lower()

    idx = json.loads((out_dir / "twin_index.json").read_text(encoding="utf-8"))
    assert idx["default_unit_id"] == "patch_40393"
    assert idx["ground_truth_excluded"] is True
    assert idx["units"][0]["has_simulation"] is True
    # Mid-season cutoff dossier must have zero simulated claims
    mid_dos = json.loads(
        (out_dir / idx["units"][0]["dossiers"]["cutoff_2019_06_30_path"]).read_text(
            encoding="utf-8"
        )
    )
    assert not any(c["category"] == "simulated_output" for c in mid_dos["claims"])
