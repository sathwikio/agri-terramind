"""Unit, integration, and negative regression tests for M3.1 System 1 routing & provenance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES, compute_sha256
from agri_terramind.perception import (
    ABSTAINED_CLASS_ID,
    MODEL_CODE_ABSTAINED,
    MODEL_CODE_LIGHTGBM,
    MODEL_CODE_TERRAMIND,
    MODEL_CODE_WEIGHTED_FUSION,
    DeterministicSystem1Router,
    ModelLineage,
    PrecomputedSystem1Adapter,
    RoutedPredictionRecord,
    RoutingConfig,
    SpatialMetadata,
    System1InferenceOutput,
    TemporalMetadata,
    audit_loro_checkpoint_availability,
    build_validation_capability_profile,
    compute_empirical_calibration,
    compute_js_divergence_map,
    evaluate_routed_predictions,
    load_verified_m2_lineage,
    reconcile_dataset_fingerprints,
    verify_bundle_integrity,
)

SHORT_CLASSES = ("Background", "Wheat", "Corn", "Grapevine")
DEFAULT_AFFINE = (10.0, 0.0, 500000.0, 0.0, -10.0, 5200000.0)
DEFAULT_EXTENT = (500000.0, 5199920.0, 500080.0, 5200000.0)


def _make_lineage(
    family: str = "lightgbm",
    training_regions: tuple[str, ...] = ("t30uxv", "t31tfj", "t31tfm", "t32ulu"),
    sha: str | None = None,
    dataset_fp: str = "d" * 64,
) -> ModelLineage:
    digest = sha or ("a" * 64 if family == "lightgbm" else "b" * 64)
    return ModelLineage(
        model_id="lightgbm_balanced" if family == "lightgbm" else "tm_small_ft4_doy_attn_wce",
        model_family="lightgbm" if family == "lightgbm" else "terramind",
        run_id=f"test-{family}",
        bundle_sha256={"weights": digest},
        training_folds=(1, 2, 3),
        validation_folds=(4,),
        held_out_test_folds=(5,),
        training_regions=training_regions,
        dataset_fingerprints={"exp004": dataset_fp, "cache": "e" * 64},
        validation_used_for_early_stopping=(family == "terramind"),
        seed_convention="seed=42",
    )


def _make_spatial(
    *,
    patch_id: int = 10124,
    tile: str = "t30uxv",
    native_crs: str = "EPSG:2154",
    resolution_m: float = 10.0,
    shape_hw: tuple[int, int] = (4, 4),
    utm_epsg: int | None = 32630,
    affine_transform: tuple[float, float, float, float, float, float] | None = DEFAULT_AFFINE,
    extent: tuple[float, float, float, float] | None = DEFAULT_EXTENT,
    fold: int | None = 4,
) -> SpatialMetadata:
    return SpatialMetadata(
        patch_id=patch_id,
        tile=tile,
        native_crs=native_crs,
        resolution_m=resolution_m,
        shape_hw=shape_hw,
        utm_epsg=utm_epsg,
        affine_transform=affine_transform,
        extent=extent,
        fold=fold,
    )


def _make_temporal(
    *,
    acquisition_dates: tuple[str, ...] = ("2018-10-01", "2019-04-15", "2019-07-20"),
    max_date: str | None = "2019-08-31",
    max_displacement_days: int | None = 12,
    date_provenance: str = "pastis_s2_quality_screened",
) -> TemporalMetadata:
    return TemporalMetadata(
        acquisition_dates=acquisition_dates,
        max_date=max_date,
        max_displacement_days=max_displacement_days,
        date_provenance=date_provenance,
    )


def _make_output(
    probs: np.ndarray,
    family: str = "lightgbm",
    *,
    spatial: SpatialMetadata | None = None,
    temporal: TemporalMetadata | None = None,
    lineage: ModelLineage | None = None,
    class_names: tuple[str, ...] = SHORT_CLASSES,
) -> System1InferenceOutput:
    _, h, w = probs.shape
    pred = np.argmax(probs, axis=0).astype(np.uint8)
    lin = lineage or _make_lineage(family)
    sp = spatial or _make_spatial(shape_hw=(h, w))
    tp = temporal or _make_temporal()
    return System1InferenceOutput(
        model_id=lin.model_id,
        model_family=lin.model_family,
        lineage=lin,
        spatial=sp,
        temporal=tp,
        probabilities=probs.astype(np.float32),
        predicted_class=pred,
        class_names=class_names,
        infer_ms=10.0,
    )


def _build_router_fixture(strategy: str = "uncertainty_gated_fusion"):
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4, :4] = 1  # Wheat
    mask[:4, 4:] = 3  # Grapevine
    mask[4:, :] = 0  # Background

    p_lgbm = np.full((4, 8, 8), 0.05, dtype=np.float32)
    p_lgbm[0, 4:, :] = 0.85
    p_lgbm[1, :4, :4] = 0.85
    p_lgbm[1, :4, 4:] = 0.70
    p_lgbm[3, :4, 4:] = 0.20
    p_lgbm /= p_lgbm.sum(axis=0, keepdims=True)

    p_tm = np.full((4, 8, 8), 0.05, dtype=np.float32)
    p_tm[0, 4:, :] = 0.85
    p_tm[3, :4, 4:] = 0.85
    p_tm[0, :4, :4] = 0.60
    p_tm[1, :4, :4] = 0.30
    p_tm /= p_tm.sum(axis=0, keepdims=True)

    out_l = _make_output(p_lgbm, "lightgbm")
    out_t = _make_output(p_tm, "terramind")

    prof_l = build_validation_capability_profile(
        [out_l],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        n_bootstrap=50,
    )
    prof_t = build_validation_capability_profile(
        [out_t],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        n_bootstrap=50,
    )
    cfg = RoutingConfig(
        strategy=strategy,  # type: ignore[arg-type]
        disagreement_jsd_threshold=0.20,
        abstention_entropy_threshold=0.75,
        abstention_min_prob_threshold=0.35,
    )
    router = DeterministicSystem1Router(prof_l, prof_t, config=cfg, class_names=SHORT_CLASSES)
    return router, out_l, out_t, mask


def test_temporal_metadata_blocks_future_leakage_and_unsorted_dates() -> None:
    tm = _make_temporal(acquisition_dates=("2018-10-01", "2019-05-01"), max_date="2019-06-01")
    assert tm.n_timesteps == 2
    assert tm.to_dict()["date_provenance"] == "pastis_s2_quality_screened"

    with pytest.raises(ValueError, match="Future acquisition date leakage"):
        _make_temporal(acquisition_dates=("2018-10-01", "2019-07-15"), max_date="2019-06-01")
    with pytest.raises(ValueError, match="non-decreasing"):
        _make_temporal(acquisition_dates=("2019-05-01", "2018-10-01"))
    with pytest.raises(ValueError, match="must not be empty"):
        _make_temporal(acquisition_dates=())
    with pytest.raises(ValueError, match="date_provenance"):
        _make_temporal(date_provenance="   ")


def test_model_lineage_blocks_training_fold_test_fold_and_in_region_loro() -> None:
    lin = _make_lineage("lightgbm")
    lin.assert_eligible_for_fold(4)
    lin.assert_eligible_for_fold(5, allow_test=True)

    with pytest.raises(ValueError, match="Leakage blocked"):
        lin.assert_eligible_for_fold(1)
    with pytest.raises(ValueError, match="Test fold guard blocked"):
        lin.assert_eligible_for_fold(5, allow_test=False)
    with pytest.raises(ValueError, match="LORO leakage blocked"):
        lin.assert_eligible_for_loro_region("t31tfj")

    loro_lin = _make_lineage("terramind", training_regions=("t30uxv", "t31tfm", "t32ulu"))
    loro_lin.assert_eligible_for_loro_region("t31tfj")


def test_negative_invalid_probabilities_rejected() -> None:
    # Non-unit simplex
    with pytest.raises(ValueError, match="do not sum to 1"):
        _make_output(np.full((4, 4, 4), 0.5, dtype=np.float32))

    # NaN values
    nan_p = np.full((4, 4, 4), 0.25, dtype=np.float32)
    nan_p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _make_output(nan_p)

    # Negative probability
    neg_p = np.full((4, 4, 4), 0.35, dtype=np.float32)
    neg_p[3] = -0.05
    with pytest.raises(ValueError, match="negative"):
        _make_output(neg_p)

    # Out-of-range predicted_class
    valid_p = np.full((4, 4, 4), 0.25, dtype=np.float32)
    with pytest.raises(ValueError, match="num_classes"):
        System1InferenceOutput(
            model_id="lightgbm_balanced",
            model_family="lightgbm",
            lineage=_make_lineage("lightgbm"),
            spatial=_make_spatial(),
            temporal=_make_temporal(),
            probabilities=valid_p,
            predicted_class=np.full((4, 4), 9, dtype=np.uint8),
            class_names=SHORT_CLASSES,
        )


def test_negative_spatial_and_class_ordering_mismatches_blocked_by_router() -> None:
    router, out_l, out_t, _ = _build_router_fixture()

    # CRS mismatch
    bad_crs = _make_output(
        out_t.probabilities,
        "terramind",
        spatial=_make_spatial(shape_hw=(8, 8), native_crs="EPSG:32631"),
    )
    with pytest.raises(ValueError, match="Spatial CRS mismatch"):
        router.route_patch(out_l, bad_crs)

    # Affine transform mismatch
    bad_aff = _make_output(
        out_t.probabilities,
        "terramind",
        spatial=_make_spatial(
            shape_hw=(8, 8),
            affine_transform=(10.0, 0.0, 500010.0, 0.0, -10.0, 5200000.0),
        ),
    )
    with pytest.raises(ValueError, match="affine_transform mismatch"):
        router.route_patch(out_l, bad_aff)

    # Resolution mismatch
    bad_res = _make_output(
        out_t.probabilities, "terramind", spatial=_make_spatial(shape_hw=(8, 8), resolution_m=20.0)
    )
    with pytest.raises(ValueError, match="resolution mismatch"):
        router.route_patch(out_l, bad_res)

    # Extent mismatch
    bad_ext = _make_output(
        out_t.probabilities,
        "terramind",
        spatial=_make_spatial(shape_hw=(8, 8), extent=(500010.0, 5199920.0, 500090.0, 5200000.0)),
    )
    with pytest.raises(ValueError, match="extent mismatch"):
        router.route_patch(out_l, bad_ext)

    # Class ordering mismatch
    swapped_classes = ("Background", "Corn", "Wheat", "Grapevine")
    bad_cls = _make_output(out_t.probabilities, "terramind", class_names=swapped_classes)
    with pytest.raises(ValueError, match="Class ordering mismatch"):
        router.route_patch(out_l, bad_cls)


def test_negative_temporal_mismatches_blocked_by_router() -> None:
    router, out_l, out_t, _ = _build_router_fixture()

    # Different acquisition dates
    bad_dates = _make_output(
        out_t.probabilities,
        "terramind",
        temporal=_make_temporal(acquisition_dates=("2018-10-01", "2019-04-20", "2019-07-20")),
    )
    with pytest.raises(ValueError, match="acquisition_dates mismatch"):
        router.route_patch(out_l, bad_dates)

    # Different observation cutoff (max_date)
    bad_cutoff = _make_output(
        out_t.probabilities,
        "terramind",
        temporal=_make_temporal(max_date="2019-09-30"),
    )
    with pytest.raises(ValueError, match="max_date"):
        router.route_patch(out_l, bad_cutoff)

    # Different date provenance
    bad_prov = _make_output(
        out_t.probabilities,
        "terramind",
        temporal=_make_temporal(date_provenance="unscreened_chronological"),
    )
    with pytest.raises(ValueError, match="date_provenance mismatch"):
        router.route_patch(out_l, bad_prov)


def test_negative_checkpoint_and_dataset_lineage_mismatches_blocked() -> None:
    router, out_l, out_t, _ = _build_router_fixture()

    # Checkpoint SHA-256 mismatch
    bad_sha = _make_output(
        out_t.probabilities, "terramind", lineage=_make_lineage("terramind", sha="f" * 64)
    )
    with pytest.raises(ValueError, match="Checkpoint SHA-256 mismatch"):
        router.route_patch(out_l, bad_sha)

    # Dataset fingerprint mismatch
    bad_ds = _make_output(
        out_t.probabilities, "terramind", lineage=_make_lineage("terramind", dataset_fp="9" * 64)
    )
    with pytest.raises(ValueError, match="Dataset lineage mismatch"):
        router.route_patch(out_l, bad_ds)


def test_negative_prohibited_folds_blocked_in_capability_profile() -> None:
    probs = np.full((4, 4, 4), 0.25, dtype=np.float32)
    mask = np.zeros((4, 4), dtype=np.uint8)

    # Missing per-record fold blocked even if caller claims source_split="val"
    no_fold = _make_output(probs, "lightgbm", spatial=_make_spatial(fold=None))
    with pytest.raises(ValueError, match="Per-record spatial.fold is required"):
        build_validation_capability_profile(
            [no_fold], [mask], source_split="val", eligible_folds=(4,), class_names=SHORT_CLASSES
        )

    # Training fold (1) smuggled under source_split="val" blocked
    train_fold_rec = _make_output(probs, "lightgbm", spatial=_make_spatial(fold=1))
    with pytest.raises(ValueError, match="Leakage blocked"):
        build_validation_capability_profile(
            [train_fold_rec],
            [mask],
            source_split="val",
            eligible_folds=(4,),
            class_names=SHORT_CLASSES,
        )

    # Held-out Test Fold (5) smuggled under source_split="val" blocked
    test_fold_rec = _make_output(probs, "lightgbm", spatial=_make_spatial(fold=5))
    with pytest.raises(ValueError, match="Test fold guard blocked"):
        build_validation_capability_profile(
            [test_fold_rec],
            [mask],
            source_split="val",
            eligible_folds=(4,),
            class_names=SHORT_CLASSES,
        )


def test_precomputed_adapter_and_bundle_integrity(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "lgbm_bundle"
    bundle_dir.mkdir()
    weights = bundle_dir / "lightgbm_balanced.joblib"
    weights.write_bytes(b"fake-joblib-bytes")
    meta = bundle_dir / "model_config_and_eval.json"
    meta.write_text(
        json.dumps(
            {
                "model_name": "lightgbm_balanced",
                "seed_convention": "SEED + i_local",
                "dataset_fingerprint_sha256": "d" * 64,
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "run_id": "v0.4.0-lightgbm-test",
        "files": [
            {
                "relative_path": "lightgbm_balanced.joblib",
                "size_bytes": weights.stat().st_size,
                "sha256": compute_sha256(weights),
            },
            {
                "relative_path": "model_config_and_eval.json",
                "size_bytes": meta.stat().st_size,
                "sha256": compute_sha256(meta),
            },
        ],
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report = verify_bundle_integrity(bundle_dir, required_files=["lightgbm_balanced.joblib"])
    assert report.run_id == "v0.4.0-lightgbm-test"
    lineage = load_verified_m2_lineage(bundle_dir, "lightgbm")
    assert lineage.training_folds == (1, 2, 3)

    probs = np.full((1, 4, 4, 4), 0.25, dtype=np.float16)
    adapter = PrecomputedSystem1Adapter(
        lineage=lineage,
        patch_ids=np.array([10124], dtype=np.int64),
        probs_by_idx=probs,
        class_names=SHORT_CLASSES,
        infer_ms_per_patch=12.5,
    )
    out = adapter.predict_patch(10124, _make_spatial(), _make_temporal())
    assert out.infer_ms == 12.5
    with pytest.raises(KeyError):
        adapter.predict_patch(99999, _make_spatial(patch_id=99999), _make_temporal())

    weights.write_bytes(b"corrupted-bytes!!")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_integrity(bundle_dir)


def test_reconcile_fingerprints_and_loro_unavailable_status() -> None:
    ns = {"mean": [0.05, 0.07], "std": [0.03, 0.04], "n_pixels_fitted": 1000}
    audit = reconcile_dataset_fingerprints("d" * 64, "e" * 64, ns, ns, [101, 102], [101, 102])
    assert audit.patch_ids_identical is True
    assert audit.norm_stats_identical is True

    loro = audit_loro_checkpoint_availability(
        [_make_lineage("lightgbm"), _make_lineage("terramind")]
    )
    assert loro["loro_evaluation_status"] == "unavailable"
    assert loro["loro_evaluation_eligible"] is False
    assert "UNAVAILABLE" in loro["blocking_reason"]


def test_zero_sample_calibration_is_unavailable_not_perfect() -> None:
    cal_empty = compute_empirical_calibration(
        np.full((4, 2, 2), 0.25, dtype=np.float32),
        np.full((2, 2), 19, dtype=np.uint8),
        ignore_index=19,
    )
    assert cal_empty.is_available is False
    assert cal_empty.unavailable_reason == "zero_valid_pixels_after_ignore_mask"
    assert cal_empty.ece is None
    assert cal_empty.mce is None
    assert cal_empty.brier_score is None
    assert cal_empty.n_valid_pixels == 0


@pytest.mark.parametrize(
    "strategy",
    ["capability_weighted_prob", "uncertainty_gated_fusion", "class_specialist_switch"],
)
def test_deterministic_router_abstention_sentinel_and_evaluation(strategy: str) -> None:
    router, out_l, out_t, mask = _build_router_fixture(strategy)
    rec1 = router.route_patch(out_l, out_t)
    rec2 = router.route_patch(out_l, out_t)

    assert np.array_equal(rec1.accepted_class, rec2.accepted_class)
    assert np.array_equal(rec1.routed_class, rec1.accepted_class)
    assert np.array_equal(rec1.abstention_mask, rec2.abstention_mask)
    assert rec1.provenance_layer == "ai_estimated"

    # Explicit abstention sentinel prevents downstream misuse
    assert np.any(rec1.abstention_mask)
    assert np.all(rec1.accepted_class[rec1.abstention_mask] == ABSTAINED_CLASS_ID)
    assert np.all(rec1.selected_model_map[rec1.abstention_mask] == MODEL_CODE_ABSTAINED)

    abs_y, abs_x = np.argwhere(rec1.abstention_mask)[0]
    with pytest.raises(ValueError, match="ABSTAINED"):
        rec1.require_accepted_pixel(int(abs_y), int(abs_x))

    acc_y, acc_x = np.argwhere(~rec1.abstention_mask)[0]
    assert 0 <= rec1.require_accepted_pixel(int(acc_y), int(acc_x)) < len(SHORT_CLASSES)

    # Violating abstention invariant directly raises
    with pytest.raises(ValueError, match="Abstention invariant violated"):
        RoutedPredictionRecord(
            spatial=rec1.spatial,
            temporal=rec1.temporal,
            routed_probabilities=rec1.routed_probabilities,
            accepted_class=rec1.raw_argmax_class,  # Missing sentinel on abstained pixels!
            raw_argmax_class=rec1.raw_argmax_class,
            selected_model_map=rec1.selected_model_map,
            disagreement_mask=rec1.disagreement_mask,
            js_divergence_map=rec1.js_divergence_map,
            predictive_entropy_map=rec1.predictive_entropy_map,
            max_probability_map=rec1.max_probability_map,
            abstention_mask=rec1.abstention_mask,
            rare_class_caution_mask=rec1.rare_class_caution_mask,
            evidence_provenance=rec1.evidence_provenance,
        )

    non_abs = ~rec1.abstention_mask
    if strategy == "class_specialist_switch":
        assert np.all(
            np.isin(rec1.selected_model_map[non_abs], [MODEL_CODE_LIGHTGBM, MODEL_CODE_TERRAMIND])
        )
    else:
        assert np.all(rec1.selected_model_map[non_abs] == MODEL_CODE_WEIGHTED_FUSION)

    ev = evaluate_routed_predictions([rec1], [mask], class_names=SHORT_CLASSES, n_bootstrap=50)
    assert ev["full_coverage_diagnostic"]["pooled_overall_pixel_accuracy"] > 0.5
    assert (
        ev["selective_accepted_only"]["pooled_overall_pixel_accuracy"]
        >= ev["full_coverage_diagnostic"]["pooled_overall_pixel_accuracy"]
    )
    assert ev["selective_accepted_only"]["abstained_sentinel_id"] == ABSTAINED_CLASS_ID
    assert "mean_patch_miou_ci" in ev["full_coverage_diagnostic"]["patch_level_bootstrap_cis"]


def test_js_divergence_and_routing_config_validation(tmp_path: Path) -> None:
    p = np.zeros((4, 2, 2), dtype=np.float32)
    p[0] = 1.0
    q = np.zeros((4, 2, 2), dtype=np.float32)
    q[1] = 1.0
    assert np.allclose(compute_js_divergence_map(p, p), 0.0, atol=1e-5)
    assert np.allclose(compute_js_divergence_map(p, q), 1.0, atol=1e-4)
    assert len(PASTIS_SUPERVISED_CLASS_NAMES) == 19
    with pytest.raises(ValueError, match="Expected matching"):
        compute_js_divergence_map(p, np.zeros((4, 3, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="capability_floor"):
        RoutingConfig(capability_floor=0.0)
    with pytest.raises(ValueError, match="entropy_penalty_alpha"):
        RoutingConfig(entropy_penalty_alpha=1.5)
    with pytest.raises(ValueError, match="disagreement_jsd_threshold"):
        RoutingConfig(disagreement_jsd_threshold=-0.1)
    with pytest.raises(ValueError, match="abstention_entropy_threshold"):
        RoutingConfig(abstention_entropy_threshold=2.0)
    with pytest.raises(ValueError, match="abstention_min_prob_threshold"):
        RoutingConfig(abstention_min_prob_threshold=-0.2)

    tm_dir = tmp_path / "tm_bundle"
    tm_dir.mkdir()
    w = tm_dir / "tm_small_ft4_doy_attn_wce_weights.pt"
    w.write_bytes(b"fake-pt")
    m = tm_dir / "model_config_and_eval.json"
    m.write_text(json.dumps({"exp_name": "tm_small_ft4_doy_attn_wce"}), encoding="utf-8")
    (tm_dir / "bundle_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "v0.4.0-tm-test",
                "files": [
                    {
                        "relative_path": w.name,
                        "size_bytes": w.stat().st_size,
                        "sha256": compute_sha256(w),
                    },
                    {
                        "relative_path": m.name,
                        "size_bytes": m.stat().st_size,
                        "sha256": compute_sha256(m),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    tm_lin = load_verified_m2_lineage(tm_dir, "terramind")
    assert tm_lin.validation_used_for_early_stopping is True
