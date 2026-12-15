"""Synthetic regression tests for M6.3: [geo] GeoTIFF loader, CSV weather loader, and twin exporter.

NOTE: All non-French tests use synthetic arrays, weather CSVs, and metadata to verify
software portability and contract enforcement. They do NOT represent real-world
agronomic or yield calibration outside the documented French PASTIS experiments.
"""

from __future__ import annotations

import csv
import json
import sys
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from terradune import (
    SENTINEL2_10BAND_SCHEMA,
    AIEstimatedPredictionRecord,
    CropTaxonomy,
    DatasetProvenance,
    DerivedSpectralFeatureRecord,
    ObservedMeasurementRecord,
    SpatialMetadata,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
    UncertaintyThresholds,
    WofostScenarioSpec,
    export_twin_bundle,
    load_geotiff_observation_cube,
    load_weather_csv,
    run_wofost_scenario,
)
from terradune.simulation import EC3_MEDIUM_LOAM_SOIL


def _write_synthetic_weather_csv(path: Path, year: int = 2025) -> None:
    d0 = date(year, 1, 1)
    d1 = date(year, 12, 31)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "day",
                "irrad_j_m2_d",
                "tmin_c",
                "tmax_c",
                "vap_hpa",
                "wind_m_s",
                "rain_cm_d",
                "e0_cm_d",
                "es0_cm_d",
                "et0_cm_d",
            ]
        )
        cur = d0
        while cur <= d1:
            doy = cur.timetuple().tm_yday
            temp_wave = 14.0 * np.sin(2.0 * np.pi * (doy - 105) / 365.0)
            tmin = round(8.0 + float(temp_wave) - 4.0, 2)
            tmax = round(8.0 + float(temp_wave) + 6.0, 2)
            irrad = round(14e6 + 9e6 * max(0.0, float(np.sin(np.pi * doy / 365.0))), 1)
            rain = 0.45 if (doy % 5 == 0) else 0.0
            writer.writerow(
                [cur.isoformat(), irrad, tmin, tmax, 12.0, 2.5, rain, 0.35, 0.30, 0.28]
            )
            cur += timedelta(days=1)


def test_load_weather_csv_and_non_french_wofost_run(tmp_path: Path) -> None:
    """Load synthetic US Midwest weather CSV and run offline WOFOST 7.2 without French presets."""
    csv_path = tmp_path / "iowa_2025.csv"
    _write_synthetic_weather_csv(csv_path, year=2025)

    us_prov = DatasetProvenance(
        dataset_id="synthetic_us_iowa_weather",
        native_crs="EPSG:32614",
        region="Iowa, USA",
    )
    wts = load_weather_csv(
        csv_path,
        unit_id="us_iowa_01",
        latitude=42.03,
        longitude=-93.62,
        elevation_m=287.0,
        source_name="Synthetic Iowa Station CSV",
        dataset=us_prov,
    )
    assert len(wts.records) == 365
    assert wts.records[0].day == "2025-01-01"
    assert wts.records[-1].day == "2025-12-31"

    bundle = wts.to_weather_cache_bundle(patch_id=501)
    spec = WofostScenarioSpec(
        scenario_id="us_iowa_synthetic_pp",
        description="Synthetic non-French WOFOST potential-production portability test",
        mode="potential",
        crop_name="maize",
        variety_name="Grain_maize_201",
        campaign_start_date="2025-04-01",
        sowing_date="2025-04-25",
        max_duration_days=220,
        soil_profile_name="not_used_in_potential_mode",
        soil_params=dict(EC3_MEDIUM_LOAM_SOIL),
        site_params={"WAV": 60.0},
        parameter_assumptions={"note": "Synthetic portability test only (not calibrated yield)."},
    )
    res = run_wofost_scenario(
        spec=spec,
        weather_bundle=bundle,
        unit_id="us_iowa_01",
        input_observed_ids=("obs_us_1",),
        input_ai_estimated_ids=("pred_us_1",),
        forcing_observation_cutoff_date="2025-12-31",
    )
    assert res.numerical_sanity_ok is True
    assert res.summary_variables["max_lai"] > 0.0
    assert res.summary_variables["final_twso_kg_ha"] > 0.0

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("day,tmin_c\n2025-01-01,0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_weather_csv(bad_csv, unit_id="u", latitude=42.0, longitude=-93.0)


def test_load_geotiff_observation_cube_guard_and_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify [geo] ImportError guard when rasterio is absent and metadata parsing with stub."""
    with pytest.raises(ValueError, match="at least one GeoTIFF"):
        load_geotiff_observation_cube(
            [],
            acquisition_dates=[],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=1,
            tile="14T",
        )
    with pytest.raises(ValueError, match="Length mismatch"):
        load_geotiff_observation_cube(
            [tmp_path / "a.tif"],
            acquisition_dates=["2025-05-01", "2025-06-01"],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=1,
            tile="14T",
        )

    # Without rasterio installed, actionable ImportError must point to terradune[geo]
    monkeypatch.setitem(sys.modules, "rasterio", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match=r"pip install 'terradune\[geo\]'"):
        load_geotiff_observation_cube(
            [tmp_path / "a.tif"],
            acquisition_dates=["2025-05-01"],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=1,
            tile="14T",
        )

    # With a stub rasterio module, verify full cube construction & validation guards
    class _FakeCRS:
        is_projected = True
        linear_units_factor = ("metre", 1.0)

        def __init__(self, code: int) -> None:
            self._code = code

        def to_string(self) -> str:
            return f"EPSG:{self._code}"

        def to_epsg(self) -> int:
            return self._code

    configs: dict[str, dict[str, Any]] = {
        "t1.tif": {"crs": _FakeCRS(32614), "bands": 10, "hw": (8, 8)},
        "t2.tif": {"crs": _FakeCRS(32614), "bands": 10, "hw": (8, 8)},
        "bad_crs.tif": {"crs": _FakeCRS(32613), "bands": 10, "hw": (8, 8)},
        "no_crs.tif": {"crs": None, "bands": 10, "hw": (8, 8)},
        "bad_bands.tif": {"crs": _FakeCRS(32614), "bands": 4, "hw": (8, 8)},
        "bad_hw.tif": {"crs": _FakeCRS(32614), "bands": 10, "hw": (4, 4)},
    }

    @contextmanager
    def _fake_open(path: Path) -> Any:
        cfg = configs[path.name]
        h, w = cfg["hw"]
        yield SimpleNamespace(
            crs=cfg["crs"],
            height=h,
            width=w,
            transform=SimpleNamespace(a=10.0, b=0.0, c=500000.0, d=0.0, e=-10.0, f=4500000.0),
            bounds=SimpleNamespace(
                left=500000.0, bottom=4500000.0 - 10.0 * h, right=500000.0 + 10.0 * w, top=4500000.0
            ),
            count=cfg["bands"],
            descriptions=(None,) * cfg["bands"],
            nodatavals=(None,) * cfg["bands"],
            read=lambda *, masked: np.ma.array(
                np.full((cfg["bands"], h, w), 1500, dtype=np.uint16)
            ),
        )

    monkeypatch.setitem(sys.modules, "rasterio", SimpleNamespace(open=_fake_open))  # type: ignore[arg-type]

    cube = load_geotiff_observation_cube(
        [tmp_path / "t1.tif", tmp_path / "t2.tif"],
        acquisition_dates=["2025-05-01", "2025-06-15"],
        band_schema=SENTINEL2_10BAND_SCHEMA,
        patch_id=42,
        tile="us_14t",
    )
    assert cube.data.shape == (2, 10, 8, 8)
    assert cube.spatial.native_crs == "EPSG:32614"
    assert cube.spatial.utm_epsg == 32614

    with pytest.raises(ValueError, match="no CRS metadata"):
        load_geotiff_observation_cube(
            [tmp_path / "no_crs.tif"],
            acquisition_dates=["2025-05-01"],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=42,
            tile="us_14t",
        )
    with pytest.raises(ValueError, match="has 4 bands"):
        load_geotiff_observation_cube(
            [tmp_path / "bad_bands.tif"],
            acquisition_dates=["2025-05-01"],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=42,
            tile="us_14t",
        )
    with pytest.raises(ValueError, match="CRS mismatch"):
        load_geotiff_observation_cube(
            [tmp_path / "t1.tif", tmp_path / "bad_crs.tif"],
            acquisition_dates=["2025-05-01", "2025-06-01"],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=42,
            tile="us_14t",
        )
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_geotiff_observation_cube(
            [tmp_path / "t1.tif", tmp_path / "bad_hw.tif"],
            acquisition_dates=["2025-05-01", "2025-06-01"],
            band_schema=SENTINEL2_10BAND_SCHEMA,
            patch_id=42,
            tile="us_14t",
        )


def test_region_independent_twin_bundle_export_canada_utm(tmp_path: Path) -> None:
    """Export a complete SHA-256 static twin bundle for Canada Prairies (EPSG:32613)."""
    db_path = tmp_path / "ca_twin.duckdb"
    ca_tax = CropTaxonomy(
        taxonomy_id="ca_prairie_4class",
        class_names=("Background", "Canola", "Spring Wheat", "Lentils"),
        void_class_id=99,
    )
    ca_prov = DatasetProvenance(
        dataset_id="synthetic_canada_prairies",
        native_crs="EPSG:32613",
        region="Saskatchewan, Canada",
    )
    wkt = (
        "POLYGON ((500000 5599000, 501000 5599000, "
        "501000 5600000, 500000 5600000, 500000 5599000))"
    )
    extent = (500000.0, 5599000.0, 501000.0, 5600000.0)
    with SpatiotemporalMemoryStore(db_path) as store:
        sm = SpatialMetadata(
            patch_id=701,
            tile="13U_sask",
            fold=3,
            native_crs="EPSG:32613",
            utm_epsg=32613,
            resolution_m=10.0,
            shape_hw=(8, 8),
            affine_transform=(10.0, 0.0, 500000.0, 0.0, -10.0, 5600000.0),
            extent=extent,
        )
        store.register_spatial_unit(
            SpatialUnitRecord(
                unit_id="ca_unit_701",
                unit_type="patch",
                spatial=sm,
                geometry_wkt=wkt,
                boundary_source="official_reference_footprint",
            )
        )
        for idx, dt in enumerate(("2025-05-15", "2025-07-20")):
            obs_id = f"obs_ca_{idx}"
            store.ingest_observed(
                ObservedMeasurementRecord(
                    observation_id=obs_id,
                    unit_id="ca_unit_701",
                    acquisition_date=dt,
                    observation_cutoff_date=dt,
                    date_provenance="synthetic_ca_s2",
                    band_summary_stats={"RED_mean": 0.06, "NIR_BROAD_mean": 0.44},
                    invalid_pixel_fraction=0.0,
                    cloud_fraction=0.0,
                    shadow_fraction=0.0,
                    displacement_days=0,
                    artifact_id=None,
                    available_at=dt,
                )
            )
            store.ingest_derived_spectral(
                DerivedSpectralFeatureRecord(
                    derived_id=f"drv_ca_{idx}",
                    unit_id="ca_unit_701",
                    source_observation_id=obs_id,
                    acquisition_date=dt,
                    observation_cutoff_date=dt,
                    transform_name="spectral_indices",
                    transform_version="1.0",
                    transform_params={},
                    index_summary_stats={"NDVI_mean": 0.65, "NDWI_mean": 0.10},
                    available_at=dt,
                )
            )
        from terradune import ModelLineage
        from terradune.memory import ModelLineageReference

        store.register_model_lineage(
            ModelLineageReference(
                lineage_id="lin_ca_1",
                lineage=ModelLineage(
                    model_id="ca_model_1",
                    model_family="lightgbm",
                    run_id="run_ca_1",
                    bundle_sha256={"m.joblib": "a" * 64},
                    training_folds=(1, 2),
                    validation_folds=(3,),
                    held_out_test_folds=(4,),
                    training_regions=("13U_sask",),
                    dataset_fingerprints={"ca_synth": "b" * 64},
                    validation_used_for_early_stopping=True,
                    seed_convention="seed=42",
                ),
            )
        )
        store.ingest_ai_estimated(
            AIEstimatedPredictionRecord(
                prediction_id="pred_ca_701",
                unit_id="ca_unit_701",
                lineage_id="lin_ca_1",
                secondary_lineage_id="lin_ca_1",
                routing_config_sha256="9" * 64,
                capability_profile_sha256s={
                    "lightgbm_profile_sha256": "7" * 64,
                    "terramind_profile_sha256": "8" * 64,
                },
                acquisition_dates=("2025-05-15", "2025-07-20"),
                observation_cutoff_date="2025-07-20",
                date_provenance="synthetic_ca_s2",
                routing_strategy="uncertainty_gated_fusion",
                accepted_class_pixel_counts={"1": 40, "2": 20, "255": 4},
                abstained_pixel_count=4,
                abstention_rate=0.0625,
                agreement_rate=0.90,
                disagreement_rate=0.10,
                mean_js_divergence=0.04,
                mean_predictive_entropy=0.25,
                mean_max_probability=0.88,
                rare_class_caution_fraction=0.0,
                provenance={},
                available_at="2025-07-21",
            )
        )

    fp_path = tmp_path / "footprints.json"
    fp_path.write_text(
        json.dumps({"footprints": {"701": {"geometry_wkt": wkt, "extent": list(extent)}}}),
        encoding="utf-8",
    )
    ds_path = tmp_path / "ds.npz"
    s2 = np.full((1, 2, 10, 8, 8), 1500, dtype=np.float32)
    s2[:, :, 6] = 4400
    s2[:, :, 2] = 600
    np.savez(ds_path, patch_ids=np.array([701]), s2_selected=s2)

    probs = np.zeros((1, 4, 8, 8), dtype=np.float32)
    probs[:, 1] = 0.75
    probs[:, 2] = 0.25
    lgbm_path = tmp_path / "lgbm.npz"
    tm_path = tmp_path / "tm.npz"
    np.savez(lgbm_path, patch_ids=np.array([701]), probs_fp16=probs.astype(np.float16))
    np.savez(tm_path, patch_ids=np.array([701]), probs_fp16=probs.astype(np.float16))

    out_dir = tmp_path / "bundle_out"
    manifest = export_twin_bundle(
        db_path=db_path,
        footprints_path=fp_path,
        dataset_npz_path=ds_path,
        lgbm_probs_path=lgbm_path,
        tm_probs_path=tm_path,
        trajectories_dir=tmp_path / "no_traj",
        output_dir=out_dir,
        class_names=ca_tax.class_names,
        class_colors_rgb=((200, 200, 200), (245, 222, 66), (230, 184, 76), (90, 174, 97)),
        region_names={"13U_sask": "Saskatchewan Prairies (Canada)"},
        default_unit_id="ca_unit_701",
        cutoff_date="2025-06-15",
        uncertainty_thresholds=UncertaintyThresholds(
            taxonomy=ca_tax, dataset_provenance=ca_prov
        ),
    )

    assert manifest["ground_truth_excluded"] is True
    assert manifest["n_units"] == 1
    index_text = (out_dir / "twin_index.json").read_text(encoding="utf-8")
    index = json.loads(index_text)
    assert index["default_unit_id"] == "ca_unit_701"
    assert len(index["class_legend"]) == 5  # 4 classes + Abstained
    u = index["units"][0]
    assert u["native_crs"] == "EPSG:32613"
    assert "epsg2154_centroid" not in u
    assert -106.0 < u["wgs84_centroid"][0] < -104.0
    assert 50.0 < u["wgs84_centroid"][1] < 51.0

    # Zero French/PASTIS benchmark leakage in index or exported dossier
    dossier_text = (out_dir / u["dossiers"]["full_path"]).read_text(encoding="utf-8")
    forbidden_terms = ("Alsace", "patch_40393", "exp004", "exp005", "0.2167", "0.0633", "PASTIS")
    for text in (index_text, dossier_text):
        for forbidden in forbidden_terms:
            assert forbidden not in text, f"Leaked {forbidden!r} into Canadian twin bundle"
