"""Synthetic portability regression tests for M6.2.

NOTE: All non-French tests in this file use synthetic arrays and metadata to verify
software portability, contract validation, and provenance isolation. They do NOT
constitute real-world agronomic or regional generalization validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from terradune import (
    SENTINEL2_10BAND_SCHEMA,
    BandSchema,
    CallableSegmentationAdapter,
    CropLabelMask,
    CropTaxonomy,
    DatasetProvenance,
    DeterministicAgriculturalReasoner,
    MemoryEvidenceRetriever,
    ModelLineage,
    SatelliteObservationCube,
    SpatialMetadata,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
    TabularPixelModelAdapter,
    TemporalMetadata,
    UncertaintyThresholds,
    WeatherTimeSeries,
    assess_pixel_quality,
    compute_spectral_indices,
    export_layer_geoparquet,
    fit_channel_normalization,
    get_dataset_provenance,
    get_model_adapter,
    list_dataset_provenances,
    list_model_adapters,
    project_to_wgs84,
    register_crs_projector,
    register_dataset_provenance,
    register_model_adapter,
    scale_s2_reflectance,
)
from terradune.data import build_pastis_provenance, build_pastis_taxonomy
from terradune.models import TerraMindExperimentConfig, build_adapter_summary
from terradune.simulation.contracts import WeatherRecord
from terradune.simulation.weather import epsg2154_to_wgs84, utm_to_wgs84
from terradune.twin.exporter import extract_wgs84_quad


def test_global_crs_projections_and_french_reference_parity() -> None:
    """Verify non-French UTM N/S, WGS84, custom CRS, and exact Alsace EPSG:2154 parity."""
    # 1. Preserved French reference parity (Alsace patch_40393 centroid from ADR-0010)
    lat_fr, lon_fr = project_to_wgs84("EPSG:2154", 1026550.2, 6776287.7)
    assert (lat_fr, lon_fr) == epsg2154_to_wgs84(1026550.2, 6776287.7)
    assert lat_fr == pytest.approx(48.0054, abs=1e-3)
    assert lon_fr == pytest.approx(7.3812, abs=1e-3)

    # 2. US Midwest (UTM Zone 14N, EPSG:32614)
    lat_us, lon_us = project_to_wgs84("EPSG:32614", 500000.0, 4500000.0)
    assert 40.5 < lat_us < 40.7
    assert lon_us == pytest.approx(-99.0, abs=1e-4)

    # 3. Canada Prairies (UTM Zone 13N, EPSG:32613)
    lat_ca, lon_ca = project_to_wgs84("EPSG:32613", 500000.0, 5600000.0)
    assert 50.4 < lat_ca < 50.7
    assert lon_ca == pytest.approx(-105.0, abs=1e-4)

    # 4. Brazil Cerrado Southern Hemisphere (UTM Zone 22S, EPSG:32722)
    lat_br, lon_br = project_to_wgs84("EPSG:32722", 500000.0, 8600000.0)
    assert -12.8 < lat_br < -12.5
    assert lon_br == pytest.approx(-51.0, abs=1e-4)

    # 5. India Punjab (UTM Zone 43N, EPSG:32643)
    lat_in, lon_in = project_to_wgs84("EPSG:32643", 500000.0, 3400000.0)
    assert 30.6 < lat_in < 30.8
    assert lon_in == pytest.approx(75.0, abs=1e-4)

    # 6. WGS84 passthrough (lon, lat -> lat, lon)
    assert project_to_wgs84("EPSG:4326", -105.25, 50.5) == (50.5, -105.25)

    # 7. MapLibre quad extraction in non-French UTM CRS
    quad_wkt = (
        "POLYGON ((500000 5599000, 501000 5599000, "
        "501000 5600000, 500000 5600000, 500000 5599000))"
    )
    quad = extract_wgs84_quad(quad_wkt, native_crs="EPSG:32613")
    assert len(quad) == 4
    assert all(-106.0 < pt[0] < -104.0 and 50.0 < pt[1] < 51.0 for pt in quad)

    # 8. Extensible custom CRS projector registration
    register_crs_projector("EPSG:99999", lambda x, y: (y / 1000.0, x / 1000.0))
    assert project_to_wgs84("EPSG:99999", -100000.0, 45000.0) == (45.0, -100.0)

    with pytest.raises(ValueError, match="Unsupported CRS"):
        project_to_wgs84("EPSG:987654", 0.0, 0.0)
    with pytest.raises(ValueError, match="UTM zone"):
        utm_to_wgs84(61, 500000.0, 4500000.0)
    with pytest.raises(ValueError, match="non-empty"):
        register_crs_projector("  ", lambda x, y: (0.0, 0.0))


def test_unrelated_french_dataset_cannot_inherit_pastis_benchmarks(tmp_path: Path) -> None:
    """An unrelated dataset on EPSG:2154 / tile='t32ulu' must NEVER inherit PASTIS benchmarks."""
    db_path = tmp_path / "eurocrops_fr.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        sm = SpatialMetadata(
            patch_id=90001,
            tile="t32ulu",
            fold=1,
            native_crs="EPSG:2154",
            utm_epsg=32632,
            resolution_m=10.0,
            shape_hw=(16, 16),
            affine_transform=(10.0, 0.0, 1025910.0, 0.0, -10.0, 6776927.0),
            extent=(1025910.0, 6776767.0, 1026070.0, 6776927.0),
        )
        store.register_spatial_unit(
            SpatialUnitRecord(
                unit_id="ec_fr_90001",
                unit_type="patch",
                spatial=sm,
                geometry_wkt=(
                    "POLYGON ((1025910 6776767, 1026070 6776767, "
                    "1026070 6776927, 1025910 6776927, 1025910 6776767))"
                ),
                boundary_source="official_reference_footprint",
            )
        )
        bundle = MemoryEvidenceRetriever(store).retrieve_unit_evidence("ec_fr_90001")

    unrelated_prov = DatasetProvenance(
        dataset_id="eurocrops_france_2025",
        version="2025.1",
        native_crs="EPSG:2154",
        region="Alsace",
        verified_benchmark_id=None,
    )
    dossier = DeterministicAgriculturalReasoner(
        thresholds=UncertaintyThresholds(dataset_provenance=unrelated_prov)
    ).reason(bundle)

    assert dossier.uncertainty.historical_m2_loro_context["status"] == "not_configured"
    assert dossier.uncertainty.historical_m2_loro_context["dataset_id"] == "eurocrops_france_2025"
    serialized = json.dumps(dossier.to_dict())
    for forbidden in ("exp004", "exp005", "0.2167", "0.2171", "0.0633"):
        assert forbidden not in serialized


def test_configurable_band_mapping_and_pb0400_radiometric_offset() -> None:
    """Custom 12-band S2L2A PB04.00 cube with +1000 offset works in screening & spectral indices."""
    schema_12 = BandSchema(
        sensor="S2L2A_12BAND_PB04",
        band_names=(
            "COASTAL",
            "BLUE",
            "GREEN",
            "RED",
            "RED_EDGE_1",
            "RED_EDGE_2",
            "RED_EDGE_3",
            "NIR_BROAD",
            "NIR_NARROW",
            "WATER_VAPOR",
            "SWIR_1",
            "SWIR_2",
        ),
        scale_factor=10000.0,
        radiometric_offset=-1000.0,
    )
    assert schema_12.num_bands == 12
    bidx = schema_12.band_index()
    assert schema_12.resolve_indices(["RED", "NIR_BROAD"]) == {"RED": 3, "NIR_BROAD": 7}

    # Simulate PB04.00 DN (+1000 offset): true reflectance 0.15 -> DN 2500; NIR 0.45 -> DN 5500
    arr12 = np.full((2, 12, 8, 8), 2500, dtype=np.float32)
    arr12[:, bidx["NIR_BROAD"]] = 5500
    arr12[:, bidx["RED"]] = 1600  # true reflectance 0.06

    q = assess_pixel_quality(arr12, band_index=bidx, radiometric_offset=-1000.0)
    assert float(q["clear_mask"].mean()) == pytest.approx(1.0)

    refl = scale_s2_reflectance(arr12, radiometric_offset=-1000.0, expected_bands=None)
    assert float(refl[:, bidx["RED"]].mean()) == pytest.approx(0.06, abs=1e-4)

    indices = compute_spectral_indices(refl, band_index=bidx)
    assert indices.shape == (2, 7, 8, 8)
    # NDVI = (0.45 - 0.06) / (0.45 + 0.06) = 0.7647
    assert float(indices[:, 0].mean()) == pytest.approx(0.7647, abs=1e-3)

    # Custom TerraMind config band_names
    cfg = TerraMindExperimentConfig(
        name="custom_12b",
        backbone_name="terramind_v1_small",
        freeze_backbone=True,
        num_classes=4,
        ignore_index=99,
        band_names=schema_12.band_names,
    )
    assert cfg.to_dict()["backbone_bands"]["S2L2A"] == list(schema_12.band_names)


def test_custom_taxonomy_model_adapters_and_registries() -> None:
    """Test CallableSegmentationAdapter, TabularPixelModelAdapter, and extension registries."""
    ca_prov = DatasetProvenance(
        dataset_id="synthetic_canada_prairies",
        version="0.1",
        native_crs="EPSG:32613",
        region="Saskatchewan",
    )
    assert ca_prov.to_dict()["dataset_id"] == "synthetic_canada_prairies"
    register_dataset_provenance(ca_prov)
    assert get_dataset_provenance("synthetic_canada_prairies") == ca_prov
    assert "pastis_france_2018_2019" in list_dataset_provenances()

    taxonomy = CropTaxonomy(
        taxonomy_id="ca_prairie_4class",
        class_names=("background", "canola", "spring_wheat", "lentils"),
        void_class_id=99,
    )
    assert taxonomy.label_for(1) == "canola"
    assert taxonomy.label_for(99) == "Void"
    assert taxonomy.label_for(255) == "Abstained"
    assert build_pastis_taxonomy().num_classes == 19
    assert build_pastis_provenance().dataset_id == "pastis_france_2018_2019"

    spatial = SpatialMetadata(
        patch_id=101,
        tile="13U_sask",
        fold=1,
        native_crs="EPSG:32613",
        utm_epsg=32613,
        resolution_m=10.0,
        shape_hw=(4, 4),
    )
    temporal = TemporalMetadata(
        acquisition_dates=("2025-05-10", "2025-06-15"),
        max_date="2025-07-01",
    )
    data = np.full((2, 10, 4, 4), 1500, dtype=np.float32)
    cube = SatelliteObservationCube(
        data=data,
        band_schema=SENTINEL2_10BAND_SCHEMA,
        spatial=spatial,
        temporal=temporal,
        dataset=ca_prov,
    )
    mask = CropLabelMask(
        labels=np.array(
            [[0, 1, 2, 99], [1, 1, 2, 3], [0, 2, 2, 3], [3, 3, 1, 0]], dtype=np.int32
        ),
        taxonomy=taxonomy,
        spatial=spatial,
        dataset=ca_prov,
    )
    assert mask.labels.shape == (4, 4)

    lineage = ModelLineage(
        model_id="custom_onnx_v1",
        model_family="onnx_vit",
        run_id="run_ca_001",
        bundle_sha256={"weights.onnx": "a" * 64},
        training_folds=(1, 2),
        validation_folds=(3,),
        held_out_test_folds=(4,),
        training_regions=("13U_sask",),
        dataset_fingerprints={"ca_synth": "b" * 64},
        validation_used_for_early_stopping=True,
        seed_convention="seed=42",
    )

    # 1. CallableSegmentationAdapter
    def _dummy_predict(c: SatelliteObservationCube) -> np.ndarray:
        h, w = c.spatial.shape_hw
        p = np.zeros((4, h, w), dtype=np.float32)
        p[1] = 0.7
        p[2] = 0.3
        return p

    call_adapter = CallableSegmentationAdapter(
        model_id="custom_onnx_v1",
        model_family="onnx_vit",
        taxonomy=taxonomy,
        lineage=lineage,
        predict_fn=_dummy_predict,
    )
    out1 = call_adapter.predict_cube(cube)
    assert out1.model_family == "onnx_vit"
    assert out1.class_names == taxonomy.class_names
    assert int(out1.predicted_class[0, 0]) == 1
    assert build_adapter_summary(call_adapter)["taxonomy_id"] == "ca_prairie_4class"

    # 2. TabularPixelModelAdapter (simulating missing class 3 in fitted estimator)
    class _FakeEstimator:
        classes_ = np.array([0, 1, 2])

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            n = x.shape[0]
            out = np.zeros((n, 3), dtype=np.float32)
            out[:, 2] = 0.8
            out[:, 1] = 0.2
            return out

    norm = fit_channel_normalization([data])
    tab_lineage = ModelLineage(
        model_id="tab_rf_ca",
        model_family="random_forest",
        run_id="run_ca_002",
        bundle_sha256={"rf.joblib": "c" * 64},
        training_folds=(1, 2),
        validation_folds=(3,),
        held_out_test_folds=(4,),
        training_regions=("13U_sask",),
        dataset_fingerprints={"ca_synth": "b" * 64},
        validation_used_for_early_stopping=False,
        seed_convention="seed=42",
    )
    tab_adapter = TabularPixelModelAdapter(
        model_id="tab_rf_ca",
        estimator=_FakeEstimator(),
        norm_stats=norm,
        taxonomy=taxonomy,
        lineage=tab_lineage,
        model_family="random_forest",
        batch_size=8,
    )
    out2 = tab_adapter.predict_cube(cube)
    assert out2.probabilities.shape == (4, 4, 4)
    assert float(out2.probabilities[3].sum()) == 0.0  # missing class 3 zero-filled cleanly
    assert int(out2.predicted_class[0, 0]) == 2

    # 3. Model adapter registry
    register_model_adapter("dummy_callable", lambda: call_adapter)
    assert "dummy_callable" in list_model_adapters()
    assert get_model_adapter("dummy_callable")() is call_adapter

    # 4. Generic WeatherTimeSeries -> WeatherCacheBundle
    wts = WeatherTimeSeries(
        unit_id="ca_sask_01",
        latitude=50.5,
        longitude=-105.0,
        elevation_m=550.0,
        source_name="Synthetic Station",
        spatial_resolution_deg=0.1,
        units={"rain_cm_d": "cm d-1"},
        records=(
            WeatherRecord(
                day="2025-05-01",
                irrad_j_m2_d=18e6,
                tmin_c=5.0,
                tmax_c=18.0,
                vap_hpa=8.0,
                wind_m_s=3.5,
                rain_cm_d=0.2,
            ),
        ),
        dataset=ca_prov,
    )
    wcb = wts.to_weather_cache_bundle()
    assert wcb.tile == "ca_sask_01"
    assert wcb.start_date == "2025-05-01"


def test_invalid_and_incompatible_contracts_rejected(tmp_path: Path) -> None:
    """Verify strict contract validation rejects malformed inputs and mixed-CRS GeoParquet."""
    with pytest.raises(ValueError, match="dataset_id"):
        DatasetProvenance(dataset_id=" ")
    with pytest.raises(ValueError, match="native_crs"):
        DatasetProvenance(dataset_id="ok", native_crs=" ")

    with pytest.raises(ValueError, match="sensor"):
        BandSchema(sensor="", band_names=("RED",))
    with pytest.raises(ValueError, match="unique"):
        BandSchema(sensor="S2", band_names=("RED", "RED"))
    with pytest.raises(ValueError, match="scale_factor"):
        BandSchema(sensor="S2", band_names=("RED",), scale_factor=0.0)
    with pytest.raises(KeyError, match="missing required bands"):
        SENTINEL2_10BAND_SCHEMA.resolve_indices(["CIRRUS_B10"])

    with pytest.raises(ValueError, match="overlap"):
        CropTaxonomy(taxonomy_id="bad", class_names=("a", "b"), void_class_id=1)
    with pytest.raises(ValueError, match="equal void_class_id"):
        CropTaxonomy(taxonomy_id="bad", class_names=("a",), void_class_id=255)
    tax = CropTaxonomy(taxonomy_id="ok", class_names=("a", "b"))
    with pytest.raises(ValueError, match="out of range"):
        tax.label_for(5)

    sm = SpatialMetadata(patch_id=1, tile="t", native_crs="EPSG:32614", shape_hw=(4, 4))
    tm = TemporalMetadata(acquisition_dates=("2025-05-01",), max_date="2025-06-01")
    with pytest.raises(ValueError, match="Temporal length mismatch"):
        SatelliteObservationCube(
            data=np.zeros((2, 10, 4, 4), dtype=np.float32),
            band_schema=SENTINEL2_10BAND_SCHEMA,
            spatial=sm,
            temporal=tm,
        )
    with pytest.raises(ValueError, match="Band count mismatch"):
        SatelliteObservationCube(
            data=np.zeros((1, 4, 4, 4), dtype=np.float32),
            band_schema=SENTINEL2_10BAND_SCHEMA,
            spatial=sm,
            temporal=tm,
        )
    with pytest.raises(ValueError, match="not in taxonomy"):
        CropLabelMask(labels=np.full((4, 4), 7, dtype=np.int32), taxonomy=tax, spatial=sm)

    with pytest.raises(ValueError, match="latitude"):
        WeatherTimeSeries(
            unit_id="u",
            latitude=95.0,
            longitude=0.0,
            elevation_m=0.0,
            source_name="s",
            spatial_resolution_deg=0.5,
            units={},
            records=(
                WeatherRecord("2025-01-01", 1e7, 0.0, 10.0, 5.0, 2.0, 0.0),
            ),
        )

    with pytest.raises(KeyError, match="Unknown model adapter"):
        get_model_adapter("does_not_exist")
    with pytest.raises(KeyError, match="Unknown dataset_id"):
        get_dataset_provenance("does_not_exist")

    # Multi-CRS GeoParquet export must fail loudly rather than defaulting to EPSG:2154
    from terradune import ObservedMeasurementRecord

    db_path = tmp_path / "mixed_crs.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        for uid, pid, crs, epsg in (
            ("u_us", 1, "EPSG:32614", 32614),
            ("u_ca", 2, "EPSG:32613", 32613),
        ):
            store.register_spatial_unit(
                SpatialUnitRecord(
                    unit_id=uid,
                    unit_type="patch",
                    spatial=SpatialMetadata(
                        patch_id=pid,
                        tile=uid,
                        native_crs=crs,
                        utm_epsg=epsg,
                        shape_hw=(4, 4),
                        extent=(0.0, 0.0, 40.0, 40.0),
                    ),
                    geometry_wkt="POLYGON ((0 0, 40 0, 40 40, 0 40, 0 0))",
                    boundary_source="official_reference_footprint",
                )
            )
            store.ingest_observed(
                ObservedMeasurementRecord(
                    observation_id=f"obs_{uid}",
                    unit_id=uid,
                    acquisition_date="2025-06-01",
                    observation_cutoff_date="2025-06-01",
                    date_provenance="synthetic_portability_test",
                    band_summary_stats={"RED_mean": 0.06, "NIR_BROAD_mean": 0.45},
                    invalid_pixel_fraction=0.0,
                    cloud_fraction=0.0,
                    shadow_fraction=0.0,
                    displacement_days=0,
                    artifact_id=None,
                    available_at="2025-06-02",
                )
            )
        with pytest.raises(ValueError, match="multi-CRS GeoParquet"):
            export_layer_geoparquet(store, "observed", tmp_path / "out.parquet")
