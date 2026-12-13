"""Unit and integration tests for M3.1 System 1 contracts, lineage, calibration, and routing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES, compute_sha256
from agri_terramind.perception import (
    MODEL_CODE_ABSTAINED,
    MODEL_CODE_LIGHTGBM,
    MODEL_CODE_TERRAMIND,
    MODEL_CODE_WEIGHTED_FUSION,
    DeterministicSystem1Router,
    ModelLineage,
    PrecomputedSystem1Adapter,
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


def _make_lineage(
    family: str = "lightgbm",
    training_regions: tuple[str, ...] = ("t30uxv", "t31tfj", "t31tfm", "t32ulu"),
) -> ModelLineage:
    return ModelLineage(
        model_id="lightgbm_balanced" if family == "lightgbm" else "tm_small_ft4_doy_attn_wce",
        model_family="lightgbm" if family == "lightgbm" else "terramind",
        run_id=f"test-{family}",
        bundle_sha256={"weights": "a" * 64},
        training_folds=(1, 2, 3),
        validation_folds=(4,),
        held_out_test_folds=(5,),
        training_regions=training_regions,
        dataset_fingerprints={"exp004": "d" * 64, "cache": "e" * 64},
        validation_used_for_early_stopping=(family == "terramind"),
        seed_convention="seed=42",
    )


def _make_output(
    probs: np.ndarray,
    family: str = "lightgbm",
    patch_id: int = 10124,
    tile: str = "t30uxv",
) -> System1InferenceOutput:
    c, h, w = probs.shape
    pred = np.argmax(probs, axis=0).astype(np.uint8)
    return System1InferenceOutput(
        model_id="lightgbm_balanced" if family == "lightgbm" else "tm_small_ft4_doy_attn_wce",
        model_family="lightgbm" if family == "lightgbm" else "terramind",
        lineage=_make_lineage(family),
        spatial=SpatialMetadata(patch_id=patch_id, tile=tile, shape_hw=(h, w)),
        temporal=TemporalMetadata(
            acquisition_dates=("2018-10-01", "2019-04-15", "2019-07-20"),
            max_date="2019-08-31",
            max_displacement_days=12,
        ),
        probabilities=probs.astype(np.float32),
        predicted_class=pred,
        infer_ms=10.0,
    )


def test_temporal_metadata_blocks_future_leakage_and_unsorted_dates() -> None:
    tm = TemporalMetadata(
        acquisition_dates=("2018-10-01", "2019-05-01"),
        max_date="2019-06-01",
    )
    assert tm.n_timesteps == 2
    assert tm.to_dict()["max_date"] == "2019-06-01"

    with pytest.raises(ValueError, match="Future acquisition date leakage"):
        TemporalMetadata(
            acquisition_dates=("2018-10-01", "2019-07-15"),
            max_date="2019-06-01",
        )
    with pytest.raises(ValueError, match="non-decreasing"):
        TemporalMetadata(acquisition_dates=("2019-05-01", "2018-10-01"))
    with pytest.raises(ValueError, match="must not be empty"):
        TemporalMetadata(acquisition_dates=())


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


def test_system1_inference_output_validation_and_uncertainty_maps() -> None:
    probs = np.zeros((4, 4, 4), dtype=np.float32)
    probs[0] = 0.7
    probs[1] = 0.2
    probs[2] = 0.05
    probs[3] = 0.05
    out = _make_output(probs, "lightgbm")
    assert out.provenance_layer == "ai_estimated"
    assert out.num_classes == 4
    assert np.allclose(out.max_probability_map(), 0.7, atol=1e-5)
    assert np.allclose(out.top2_margin_map(), 0.5, atol=1e-5)
    ent = out.normalized_entropy_map()
    assert 0.0 < float(ent.mean()) < 1.0

    # Uniform distribution -> normalized entropy == 1.0
    unif = np.full((4, 4, 4), 0.25, dtype=np.float32)
    out_u = _make_output(unif, "terramind")
    assert np.allclose(out_u.normalized_entropy_map(), 1.0, atol=1e-4)

    # Invalid simplex raises
    bad = np.full((4, 4, 4), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="do not sum to 1"):
        _make_output(bad, "lightgbm")


def test_precomputed_adapter_and_bundle_integrity(tmp_path: Path) -> None:
    # Build synthetic verified bundle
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
    assert lineage.validation_used_for_early_stopping is False

    # Precomputed adapter serves normalized probabilities
    probs = np.full((1, 4, 4, 4), 0.25, dtype=np.float16)
    adapter = PrecomputedSystem1Adapter(
        lineage=lineage,
        patch_ids=np.array([10124], dtype=np.int64),
        probs_by_idx=probs,
        infer_ms_per_patch=12.5,
    )
    out = adapter.predict_patch(
        10124,
        SpatialMetadata(patch_id=10124, tile="t30uxv", shape_hw=(4, 4)),
        TemporalMetadata(acquisition_dates=("2019-05-01",)),
    )
    assert out.infer_ms == 12.5
    with pytest.raises(KeyError):
        adapter.predict_patch(
            99999,
            SpatialMetadata(patch_id=99999, tile="t30uxv", shape_hw=(4, 4)),
            TemporalMetadata(acquisition_dates=("2019-05-01",)),
        )

    # Corrupt file -> SHA-256 mismatch
    weights.write_bytes(b"corrupted-bytes!!")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_integrity(bundle_dir)


def test_reconcile_fingerprints_and_loro_audit() -> None:
    ns = {"mean": [0.05, 0.07], "std": [0.03, 0.04], "n_pixels_fitted": 1000}
    audit = reconcile_dataset_fingerprints(
        "d" * 64, "e" * 64, ns, ns, [101, 102], [101, 102]
    )
    assert audit.patch_ids_identical is True
    assert audit.norm_stats_identical is True
    assert audit.max_norm_abs_diff == 0.0

    lin_l = _make_lineage("lightgbm")
    lin_t = _make_lineage("terramind")
    loro = audit_loro_checkpoint_availability([lin_l, lin_t])
    assert loro["loro_evaluation_eligible"] is False
    assert loro["blocking_reason"] is not None


def test_empirical_calibration_and_capability_profile() -> None:
    # 4x4 patch where class 0 & 1 are predicted with 0.90 prob and 100% correct
    probs = np.zeros((4, 4, 4), dtype=np.float32)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[:, 2:] = 1
    probs[0, :, :2] = 0.9
    probs[1, :, :2] = 0.1
    probs[1, :, 2:] = 0.9
    probs[0, :, 2:] = 0.1

    cal = compute_empirical_calibration(probs, mask, ignore_index=19, n_bins=10)
    assert cal.n_valid_pixels == 16
    assert abs(cal.ece - 0.1) < 1e-3
    assert cal.brier_score < 0.05

    out = _make_output(probs, "lightgbm")
    profile = build_validation_capability_profile(
        [out],
        [mask],
        source_split="val",
        eligible_folds=(4,),
        class_names=SHORT_CLASSES,
        ignore_index=19,
        n_bootstrap=50,
    )
    assert profile.macro_miou == 1.0
    assert profile.empirical_calibration.n_valid_pixels == 16
    assert len(profile.profile_sha256()) == 64

    with pytest.raises(ValueError, match="NEVER be built from held-out test"):
        build_validation_capability_profile(
            [out], [mask], source_split="test", eligible_folds=(5,), class_names=SHORT_CLASSES
        )


@pytest.mark.parametrize(
    "strategy",
    ["capability_weighted_prob", "uncertainty_gated_fusion", "class_specialist_switch"],
)
def test_deterministic_router_strategies_disagreement_and_abstention(strategy: str) -> None:
    # Build two complementary synthetic models:
    # LightGBM strong on class 1 (Wheat), TerraMind strong on class 3 (Grapevine)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4, :4] = 1  # Wheat
    mask[:4, 4:] = 3  # Grapevine
    mask[4:, :] = 0  # Background

    p_lgbm = np.full((4, 8, 8), 0.05, dtype=np.float32)
    p_lgbm[0, 4:, :] = 0.85
    p_lgbm[1, :4, :4] = 0.85
    p_lgbm[1, :4, 4:] = 0.70  # LightGBM confuses Grapevine with Wheat
    p_lgbm[3, :4, 4:] = 0.20
    p_lgbm /= p_lgbm.sum(axis=0, keepdims=True)

    p_tm = np.full((4, 8, 8), 0.05, dtype=np.float32)
    p_tm[0, 4:, :] = 0.85
    p_tm[3, :4, 4:] = 0.85  # TerraMind nails Grapevine
    p_tm[0, :4, :4] = 0.60  # TerraMind misses Wheat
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
    rec1 = router.route_patch(out_l, out_t)
    rec2 = router.route_patch(out_l, out_t)

    # Strict determinism
    assert np.array_equal(rec1.routed_class, rec2.routed_class)
    assert np.array_equal(rec1.abstention_mask, rec2.abstention_mask)
    assert rec1.provenance_layer == "ai_estimated"
    assert rec1.evidence_provenance["routing_strategy"] == strategy

    # Models agree on bottom half (Background), disagree on top half
    assert 0.4 <= rec1.agreement_rate <= 0.6
    assert np.any(rec1.disagreement_mask)
    assert np.any(rec1.abstention_mask)
    assert np.all(rec1.selected_model_map[rec1.abstention_mask] == MODEL_CODE_ABSTAINED)

    non_abs = ~rec1.abstention_mask
    if strategy == "class_specialist_switch":
        assert np.all(
            np.isin(rec1.selected_model_map[non_abs], [MODEL_CODE_LIGHTGBM, MODEL_CODE_TERRAMIND])
        )
    else:
        assert np.all(rec1.selected_model_map[non_abs] == MODEL_CODE_WEIGHTED_FUSION)

    # Evaluate routed predictions
    ev = evaluate_routed_predictions([rec1], [mask], class_names=SHORT_CLASSES, n_bootstrap=50)
    assert ev["full_coverage"]["overall_pixel_accuracy"] > 0.5
    assert (
        ev["selective_non_abstained"]["overall_pixel_accuracy"]
        >= ev["full_coverage"]["overall_pixel_accuracy"]
    )
    assert ev["disagreement_analysis"]["accuracy_when_models_agree"] == 1.0


def test_js_divergence_bounds() -> None:
    p = np.zeros((4, 2, 2), dtype=np.float32)
    p[0] = 1.0
    q = np.zeros((4, 2, 2), dtype=np.float32)
    q[1] = 1.0
    assert np.allclose(compute_js_divergence_map(p, p), 0.0, atol=1e-5)
    assert np.allclose(compute_js_divergence_map(p, q), 1.0, atol=1e-4)
    assert len(PASTIS_SUPERVISED_CLASS_NAMES) == 19
    with pytest.raises(ValueError, match="Expected matching"):
        compute_js_divergence_map(p, np.zeros((4, 3, 3), dtype=np.float32))


def test_routing_config_validation_and_terramind_lineage(tmp_path: Path) -> None:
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

    # Synthetic TerraMind bundle verification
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
    assert tm_lin.model_family == "terramind"
    assert tm_lin.to_dict()["run_id"] == "v0.4.0-tm-test"

    # Empty calibration (all void)
    cal_empty = compute_empirical_calibration(
        np.full((4, 2, 2), 0.25, dtype=np.float32),
        np.full((2, 2), 19, dtype=np.uint8),
        ignore_index=19,
    )
    assert cal_empty.n_valid_pixels == 0
    assert cal_empty.ece == 0.0

