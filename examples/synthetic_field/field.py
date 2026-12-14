"""Run a synthetic field workflow with an installed TerraDune wheel."""

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

import terradune as td
from terradune.memory import ModelLineageReference
from terradune.simulation import EC3_MEDIUM_LOAM_SOIL

DAY = "2025-05-01"
FIELD = "synthetic_field"
SCHEMA = td.SENTINEL2_10BAND_SCHEMA
DATASET = td.DatasetProvenance(FIELD, native_crs="EPSG:32614", region="Synthetic Iowa")
TAXONOMY = td.CropTaxonomy("demo", ("Other", "Maize"), void_class_id=99)
WKT = "POLYGON ((500000 4499960, 500040 4499960, 500040 4500000, 500000 4500000, 500000 4499960))"


def observation(output: Path, use_geo: bool) -> td.SatelliteObservationCube:
    data = np.full((1, 10, 4, 4), 1500, dtype=np.uint16)
    data[:, 2] = 600
    data[:, 6] = 4400
    if use_geo:
        import rasterio

        path = output / "observation.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=4, height=4, count=10,
            dtype="uint16", crs=DATASET.native_crs,
            transform=rasterio.transform.from_origin(500000, 4500000, 10, 10),
        ) as raster:
            raster.write(data[0])
            raster.descriptions = SCHEMA.band_names
        return td.load_geotiff_observation_cube(
            [path], acquisition_dates=[DAY], band_schema=SCHEMA, patch_id=1,
            tile=FIELD, fold=1, dataset=DATASET, date_provenance="generated_example",
        )
    return td.SatelliteObservationCube(
        data=data, band_schema=SCHEMA, dataset=DATASET,
        spatial=td.SpatialMetadata(
            patch_id=1, tile=FIELD, native_crs="EPSG:32614", utm_epsg=32614,
            resolution_m=10, shape_hw=(4, 4), fold=1,
            affine_transform=(10, 0, 500000, 0, -10, 4500000),
            extent=(500000, 4499960, 500040, 4500000),
        ),
        temporal=td.TemporalMetadata((DAY,), DAY, "generated_example"),
    )


def adapter(*, twin: bool) -> td.CallableSegmentationAdapter:
    def toy_model(cube: td.SatelliteObservationCube) -> np.ndarray:
        maize = np.where(cube.data[-1, 6] > 3000, 0.9, 0.1)
        return np.stack([1 - maize, maize])

    family = "numpy_demo"
    predict = toy_model
    model_bytes = b"demo: NIR DN > 3000"
    training_bytes = b"no training data"
    if twin:
        from lightgbm import Dataset, train

        training = np.array([[800], [1200], [2000], [3600], [4300], [5000]])
        labels = np.array([0, 0, 0, 1, 1, 1])
        model = train(
            {"objective": "binary", "min_data_in_leaf": 1, "learning_rate": 0.3,
             "seed": 0, "num_threads": 1, "verbosity": -1},
            Dataset(training, label=labels), num_boost_round=8,
        )

        def lightgbm_model(cube: td.SatelliteObservationCube) -> np.ndarray:
            nir = cube.data[-1, 6]
            maize = model.predict(nir.reshape(-1, 1), num_threads=1).reshape(nir.shape)
            return np.stack([1 - maize, maize])

        family = "lightgbm"
        predict = lightgbm_model
        model_bytes = model.model_to_string().encode()
        training_bytes = training.tobytes() + labels.tobytes()

    lineage = td.ModelLineage(
        model_id="synthetic_classifier", model_family=family, run_id="generated",
        bundle_sha256={"model": hashlib.sha256(model_bytes).hexdigest()},
        dataset_fingerprints={FIELD: hashlib.sha256(training_bytes).hexdigest()},
        training_folds=(), validation_folds=(), held_out_test_folds=(),
        training_regions=(), validation_used_for_early_stopping=False, seed_convention="seed=0",
    )
    return td.CallableSegmentationAdapter(
        model_id=lineage.model_id, model_family=lineage.model_family,
        taxonomy=TAXONOMY, lineage=lineage, predict_fn=predict,
    )


def run(output: Path, *, geo: bool, sim: bool, twin: bool) -> None:
    cube = observation(output, geo)
    quality = td.assess_pixel_quality(cube.data)
    reflectance = td.scale_s2_reflectance(cube.data)
    indices = td.compute_spectral_indices(reflectance)
    clear = quality["clear_mask"][0]
    assert clear.any(), "Generated scene must contain clear pixels"
    ndvi = float(indices[0, 0][clear].mean())
    predicted = adapter(twin=twin).predict_cube(cube)
    assert predicted.provenance_layer == "ai_estimated"
    db = output / "field.duckdb"
    thresholds = td.UncertaintyThresholds(taxonomy=TAXONOMY, dataset_provenance=DATASET)
    with td.SpatiotemporalMemoryStore(db) as memory:
        memory.register_spatial_unit(td.SpatialUnitRecord(
            unit_id=FIELD, unit_type="patch", spatial=cube.spatial, geometry_wkt=WKT,
            boundary_source="synthetic_test_geometry",
        ))
        memory.ingest_observed(td.ObservedMeasurementRecord(
            observation_id="synthetic_observation", unit_id=FIELD, acquisition_date=DAY,
            observation_cutoff_date=DAY, date_provenance="generated_example",
            band_summary_stats={"RED_mean": float(reflectance[0, 2].mean())},
            invalid_pixel_fraction=float(quality["invalid_mask"].mean()),
            cloud_fraction=float(quality["cloud_mask"].mean()),
            shadow_fraction=float(quality["shadow_mask"].mean()), displacement_days=0,
            artifact_id=None, available_at=DAY,
        ))
        memory.ingest_derived_spectral(td.DerivedSpectralFeatureRecord(
            derived_id="synthetic_ndvi", unit_id=FIELD,
            source_observation_id="synthetic_observation",
            acquisition_date=DAY, observation_cutoff_date=DAY, transform_name="spectral_indices",
            transform_version="1", transform_params={}, index_summary_stats={"NDVI_mean": ndvi},
            available_at=DAY,
        ))
        if twin:
            memory.register_model_lineage(ModelLineageReference(
                lineage_id="synthetic_rule", lineage=predicted.lineage,
            ))
            probabilities = predicted.probabilities
            rule_digest = predicted.lineage.bundle_sha256["model"]
            memory.ingest_ai_estimated(td.AIEstimatedPredictionRecord(
                prediction_id="synthetic_prediction", unit_id=FIELD, lineage_id="synthetic_rule",
                secondary_lineage_id=None, routing_config_sha256=rule_digest,
                capability_profile_sha256s={}, acquisition_dates=(DAY,),
                observation_cutoff_date=DAY, date_provenance="generated_example",
                routing_strategy="synthetic_single_model", accepted_class_pixel_counts={"1": 16},
                abstained_pixel_count=0, abstention_rate=0.0, agreement_rate=1.0,
                disagreement_rate=0.0, mean_js_divergence=0.0, mean_predictive_entropy=float(
                    -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-7)), axis=0).mean()
                ),
                mean_max_probability=float(probabilities.max(axis=0).mean()),
                rare_class_caution_fraction=0.0, provenance={"synthetic": True},
                available_at=DAY,
            ))
        evidence = td.MemoryEvidenceRetriever(memory).retrieve_unit_evidence(
            FIELD, include_synthetic_geometry=True
        )
        dossier = td.DeterministicAgriculturalReasoner(thresholds=thresholds).reason(
            evidence, hypotheses_to_evaluate=(("crop_yield", "Estimate measured yield"),),
        )
    validation = td.validate_claims(dossier.claims, dossier.evidence_index)
    assert validation.is_valid and validation.claim_traceability == 1.0
    assert dossier.uncertainty.historical_m2_loro_context["status"] == "not_configured"
    (output / "evidence.json").write_text(json.dumps(dossier.to_dict(), indent=2), encoding="utf-8")
    print(f"synthetic clear={clear.mean():.3f} NDVI={ndvi:.3f} "
          f"claims={validation.total_claims} traceability={validation.claim_traceability:.1f}")

    if twin:
        footprints = output / "footprints.json"
        footprints.write_text(json.dumps({"footprints": {"1": {
            "geometry_wkt": WKT, "extent": cube.spatial.extent,
        }}}), encoding="utf-8")
        dataset = output / "observations.npz"
        scores = output / "toy_scores.npz"
        np.savez(dataset, patch_ids=[1], s2_selected=cube.data[None])
        np.savez(scores, patch_ids=[1], probs_fp16=predicted.probabilities[None].astype(np.float16))
        manifest = td.export_twin_bundle(
            db_path=db, footprints_path=footprints, dataset_npz_path=dataset,
            lgbm_probs_path=scores, tm_probs_path=scores, trajectories_dir=output,
            output_dir=output / "twin", class_names=TAXONOMY.class_names,
            uncertainty_thresholds=thresholds, default_unit_id=FIELD,
            include_synthetic_geometry=True,
            disclaimers={
                "synthetic": "Identical synthetic LightGBM scores in both compatibility slots. "
                "No field evidence."
            },
        )
        assert manifest["n_units"] == 1 and manifest["ground_truth_excluded"]
        index = json.loads((output / "twin" / "twin_index.json").read_text(encoding="utf-8"))
        assert index["units"][0]["boundary_source"] == "synthetic_test_geometry"
        print(f"synthetic twin units={manifest['n_units']} ground_truth_excluded=True")

    if sim:
        run_weather(output)


def run_weather(output: Path) -> None:
    csv_path = output / "weather.csv"
    header = "day,irrad_j_m2_d,tmin_c,tmax_c,vap_hpa,wind_m_s,rain_cm_d,e0_cm_d,es0_cm_d,et0_cm_d"
    days = (date(2025, 1, 1) + timedelta(days=i) for i in range(365))
    rows = [f"{day},22000000,15,26,12,2.5,0.2,0.35,0.30,0.28" for day in days]
    csv_path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    weather = td.load_weather_csv(
        csv_path, unit_id=FIELD, latitude=42.03, longitude=-93.62,
        source_name="Synthetic constant weather", dataset=DATASET,
    )
    spec = td.WofostScenarioSpec(
        scenario_id="synthetic_potential", description="Generated weather demonstration",
        mode="potential", crop_name="maize", variety_name="Grain_maize_201",
        campaign_start_date="2025-04-01", sowing_date="2025-04-25", max_duration_days=190,
        soil_profile_name="assumed_ec3_medium_loam", soil_params=dict(EC3_MEDIUM_LOAM_SOIL),
        site_params={"WAV": 60.0},
        parameter_assumptions={"weather": "generated; not calibrated against a field"},
    )
    result = td.run_wofost_scenario(
        spec=spec, weather_bundle=weather.to_weather_cache_bundle(patch_id=1), unit_id=FIELD,
        input_observed_ids=(), input_ai_estimated_ids=(),
        forcing_observation_cutoff_date="2025-12-31",
    )
    assert result.numerical_sanity_ok
    summary = result.summary_variables
    (output / "simulation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"simulated days={len(result.daily_trajectory)} max_LAI={summary['max_lai']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for generated artifacts")
    parser.add_argument("--geo", action="store_true", help="read a generated GeoTIFF ([geo])")
    parser.add_argument("--sim", action="store_true", help="simulate generated weather ([sim])")
    parser.add_argument("--twin", action="store_true", help="export a synthetic static twin")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args.output, geo=args.geo, sim=args.sim, twin=args.twin)
