"""Run M3.1 System 1 deterministic routing evaluation on Validation Fold 4 and archive staged exp006.

Strictly read-only on preserved M2 checkpoints and Validation Fold 4 probability caches:
  - Zero model retraining.
  - Zero Test Fold 5 evaluation.
  - Verifies SHA-256 checksums for all input bundles before evaluation.
  - Produces staged M3.1 evaluation record in:
      experiments/exp006-m3-system2-reasoning-eval/m3_1_system1_routing/
"""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES, PASTIS_VOID_CLASS
from agri_terramind.perception import (
    DeterministicSystem1Router,
    PrecomputedSystem1Adapter,
    RoutingConfig,
    RoutingStrategy,
    SpatialMetadata,
    TemporalMetadata,
    audit_loro_checkpoint_availability,
    build_validation_capability_profile,
    evaluate_routed_predictions,
    load_verified_m2_lineage,
    reconcile_dataset_fingerprints,
    verify_bundle_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M2_CKPT_ROOT = REPO_ROOT / "checkpoints" / "v0.4.0-m2"
M3_INFER_BUNDLE = REPO_ROOT / "checkpoints" / "v0.5.0-m3" / "m3.1_val_fold4_inference"
STAGED_OUT_DIR = (
    REPO_ROOT / "experiments" / "exp006-m3-system2-reasoning-eval" / "m3_1_system1_routing"
)


def main() -> None:
    # 1. Verify SHA-256 integrity of all M2 preserved bundles and M3.1 Val Fold 4 inference cache
    lgbm_lineage = load_verified_m2_lineage(M2_CKPT_ROOT / "lightgbm", "lightgbm")
    tm_lineage = load_verified_m2_lineage(M2_CKPT_ROOT / "terramind", "terramind")
    ds_integrity = verify_bundle_integrity(
        M2_CKPT_ROOT / "dataset",
        required_files=["pastis_100_t6_screened.npz", "pastis_100_cache_manifest.json"],
    )
    val_infer_integrity = verify_bundle_integrity(
        M3_INFER_BUNDLE,
        required_files=[
            "lgbm_val_fold4_probs.npz",
            "tm_val_fold4_probs.npz",
            "val_fold4_inference_evidence.json",
        ],
    )

    # 2. Enforce strict Validation Fold 4 eligibility (never trained on Fold 4; never touch Test 5)
    lgbm_lineage.assert_eligible_for_fold(4, allow_test=False)
    tm_lineage.assert_eligible_for_fold(4, allow_test=False)

    # 3. Reconcile dataset fingerprints & audit LORO checkpoint availability
    lgbm_meta = json.loads(
        (M2_CKPT_ROOT / "lightgbm" / "model_config_and_eval.json").read_text(encoding="utf-8")
    )
    tm_meta = json.loads(
        (M2_CKPT_ROOT / "terramind" / "model_config_and_eval.json").read_text(encoding="utf-8")
    )
    cache_manifest = json.loads(
        (M2_CKPT_ROOT / "dataset" / "pastis_100_cache_manifest.json").read_text(encoding="utf-8")
    )
    ds_npz = np.load(M2_CKPT_ROOT / "dataset" / "pastis_100_t6_screened.npz", allow_pickle=False)
    fp_audit = reconcile_dataset_fingerprints(
        exp004_fp=str(lgbm_meta["dataset_fingerprint_sha256"]),
        cache_fp=str(cache_manifest["computed_dataset_fp"]),
        norm_stats_a=lgbm_meta["norm_stats"],
        norm_stats_b=tm_meta["norm_stats"],
        patch_ids_a=cache_manifest["patch_ids"],
        patch_ids_b=[int(x) for x in ds_npz["patch_ids"]],
    )
    loro_audit = audit_loro_checkpoint_availability([lgbm_lineage, tm_lineage])

    # 4. Load Validation Fold 4 masks, dates, and cached probabilities
    splits = [str(s) for s in ds_npz["splits"]]
    folds = ds_npz["folds"]
    val_idx = [i for i, sp in enumerate(splits) if sp == "val"]
    assert sorted({int(folds[i]) for i in val_idx}) == [4], "Expected strictly Fold 4!"

    val_patch_ids = ds_npz["patch_ids"][val_idx]
    val_folds_arr = ds_npz["folds"][val_idx]
    val_tiles = [str(t) for t in ds_npz["tiles"][val_idx]]
    val_masks = [ds_npz["masks"][i] for i in val_idx]

    # Pull per-patch selected acquisition dates from pastis_100_cache_manifest.json
    dates_by_pid: dict[int, tuple[str, ...]] = {}
    disp_by_pid: dict[int, int] = {}
    for entry in cache_manifest.get("patch_dates", []):
        pid = int(entry["patch_id"])
        dates_by_pid[pid] = tuple(str(d) for d in entry["selected_dates"])
        disp_by_pid[pid] = int(entry.get("max_abs_shift_days", 0))

    infer_evidence = json.loads(
        (M3_INFER_BUNDLE / "val_fold4_inference_evidence.json").read_text(encoding="utf-8")
    )
    lgbm_npz = np.load(M3_INFER_BUNDLE / "lgbm_val_fold4_probs.npz", allow_pickle=False)
    tm_npz = np.load(M3_INFER_BUNDLE / "tm_val_fold4_probs.npz", allow_pickle=False)

    lgbm_adapter = PrecomputedSystem1Adapter(
        lineage=lgbm_lineage,
        patch_ids=lgbm_npz["patch_ids"],
        probs_by_idx=lgbm_npz["probs_fp16"],
        preds_by_idx=lgbm_npz["preds"],
        infer_ms_per_patch=round(
            1000.0 * float(infer_evidence["runtime_sec"]["lightgbm_val_fold4_infer_sec"]) / 20.0,
            2,
        ),
    )
    tm_adapter = PrecomputedSystem1Adapter(
        lineage=tm_lineage,
        patch_ids=tm_npz["patch_ids"],
        probs_by_idx=tm_npz["probs_fp16"],
        preds_by_idx=tm_npz["preds"],
        infer_ms_per_patch=round(
            1000.0 * float(infer_evidence["runtime_sec"]["terramind_val_fold4_infer_sec"]) / 20.0,
            2,
        ),
    )

    lgbm_outputs = []
    tm_outputs = []
    for pid, tile, fold_val in zip(val_patch_ids, val_tiles, val_folds_arr, strict=True):
        pid_int = int(pid)
        sp = SpatialMetadata(
            patch_id=pid_int,
            tile=tile,
            native_crs="EPSG:2154",
            resolution_m=10.0,
            fold=int(fold_val),
        )
        dates = dates_by_pid.get(pid_int, ("2018-10-01", "2019-08-30"))
        tp = TemporalMetadata(
            acquisition_dates=dates,
            max_date=dates[-1],
            max_displacement_days=disp_by_pid.get(pid_int),
            date_provenance="pastis_s2_quality_screened",
        )
        lgbm_outputs.append(lgbm_adapter.predict_patch(pid_int, sp, tp))
        tm_outputs.append(tm_adapter.predict_patch(pid_int, sp, tp))

    # 5. Build Validation Fold 4 capability profiles
    lgbm_profile = build_validation_capability_profile(
        lgbm_outputs,
        val_masks,
        source_split="val",
        eligible_folds=(4,),
        class_names=PASTIS_SUPERVISED_CLASS_NAMES,
        ignore_index=PASTIS_VOID_CLASS,
    )
    tm_profile = build_validation_capability_profile(
        tm_outputs,
        val_masks,
        source_split="val",
        eligible_folds=(4,),
        class_names=PASTIS_SUPERVISED_CLASS_NAMES,
        ignore_index=PASTIS_VOID_CLASS,
    )

    # 6. Evaluate all 3 deterministic routing strategies on Validation Fold 4
    strategies: list[RoutingStrategy] = [
        "capability_weighted_prob",
        "uncertainty_gated_fusion",
        "class_specialist_switch",
    ]
    strategy_results: dict[str, Any] = {}
    sample_provenance: dict[str, Any] | None = None
    class_weights_table: dict[str, Any] = {}
    rare_caution_classes: list[str] = []

    for strat in strategies:
        cfg = RoutingConfig(strategy=strat)
        router = DeterministicSystem1Router(lgbm_profile, tm_profile, config=cfg)
        routed = [
            router.route_patch(lo, to) for lo, to in zip(lgbm_outputs, tm_outputs, strict=True)
        ]
        ev = evaluate_routed_predictions(
            routed,
            val_masks,
            class_names=PASTIS_SUPERVISED_CLASS_NAMES,
            ignore_index=PASTIS_VOID_CLASS,
        )
        strategy_results[strat] = {
            "routing_config": cfg.to_dict(),
            "routing_config_sha256": cfg.config_sha256(),
            "evaluation": ev,
        }
        if strat == "uncertainty_gated_fusion":
            sample_provenance = routed[0].evidence_provenance
            class_weights_table = router.class_weight_table
            rare_caution_classes = list(router.rare_caution_class_names)

    # 7. Archive staged M3.1 evaluation record
    STAGED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "stage_id": "m3.1-system1-routing",
        "parent_experiment_id": "exp006-m3-system2-reasoning-eval",
        "status": "staged_for_m3_4_consolidation",
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "scientific_preflight": {
            "retraining_performed": False,
            "test_fold5_evaluated": False,
            "val_fold4_eligible": True,
            "terramind_val_early_stopping_caveat": (
                "tm_small_ft4_doy_attn_wce did NOT train gradients or norm stats on Val Fold 4, "
                "but used Val Fold 4 for best-epoch selection (patience=9); lightgbm_balanced "
                "used zero Val Fold 4 feedback during fitting."
            ),
            "m2_original_vs_preserved_reconciliation": {
                "lightgbm_balanced": {
                    "original_exp004": {"val_fold4_miou": 0.3478, "test_fold5_miou": 0.3712, "test_classes_averaged": 18},
                    "preserved_v0_4_0": {"val_fold4_miou": 0.3523, "test_fold5_miou": 0.3503, "test_classes_averaged": 19},
                    "measured_causes": [
                        "Sparse false-positive Potatoes predictions on Test Fold 5 (where Potatoes has 0 GT pixels) changed Potatoes IoU from None (excluded) to 0.0000 (included), shifting the macro denominator from 18 to 19 classes (18-class equivalent: 0.3503 * 19/18 = 0.3698, accounting for -0.0195 of the -0.0209 delta).",
                        "Exact SEED + i_local sampling, lightgbm 4.6.0, and bit-identical train-fold norm stats were verified."
                    ],
                    "plausible_unisolated_explanations": [
                        "Residual Val Fold 4 (+0.0045) and 18-class Test Fold 5 (-0.0014) differences are plausibly attributable to multithreaded histogram-binning non-determinism under n_jobs=-1 across Colab 2-vCPU vs. T4-host CPU hardware (not isolated via a single-threaded n_jobs=1 ablation)."
                    ],
                },
                "tm_small_ft4_doy_attn_wce": {
                    "original_exp005": {"val_fold4_miou": 0.3283, "test_fold5_miou": 0.3249},
                    "preserved_v0_4_0": {"val_fold4_miou": 0.3310, "test_fold5_miou": 0.3013},
                    "measured_causes": [
                        "Identical dataset cache, train-only normalization, architecture, hyperparameters, and SEED=42 were verified across both runs."
                    ],
                    "plausible_unisolated_explanations": [
                        "Run-to-run difference (Val +0.0027, Test -0.0236) is plausibly attributable to small-sample (N=60 train patches) GPU/cuDNN/DataLoader non-determinism across independent training runs (not isolated by deterministic cuDNN-locked multi-seed ablations)."
                    ],
                },
            },
            "dataset_fingerprint_reconciliation": fp_audit.to_dict(),
            "loro_checkpoint_audit": loro_audit,
        },
        "verified_input_bundles": {
            "lightgbm": {
                "run_id": lgbm_lineage.run_id,
                "sha256": lgbm_lineage.bundle_sha256,
            },
            "terramind": {
                "run_id": tm_lineage.run_id,
                "sha256": tm_lineage.bundle_sha256,
            },
            "dataset": {
                "run_id": ds_integrity.run_id,
                "sha256": ds_integrity.verified_files,
                "metadata": ds_integrity.metadata,
            },
            "val_fold4_inference_cache": {
                "run_id": val_infer_integrity.run_id,
                "sha256": val_infer_integrity.verified_files,
                "remote_compute_evidence": infer_evidence,
            },
        },
        "individual_model_val_fold4_profiles": {
            "lightgbm_balanced": lgbm_profile.to_dict(),
            "tm_small_ft4_doy_attn_wce": tm_profile.to_dict(),
        },
        "routing_class_weights_val_fold4": class_weights_table,
        "rare_class_caution_classes_val_fold4": rare_caution_classes,
        "routing_strategy_comparison_val_fold4": strategy_results,
        "sample_patch_provenance": sample_provenance,
    }

    out_json = STAGED_OUT_DIR / "m3_1_routing_eval.json"
    out_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    # Summary print
    print("=== M3.1 Validation Fold 4 Comparative Results ===")
    print(
        f"LightGBM  : mIoU={lgbm_profile.macro_miou:.4f}, F1={lgbm_profile.macro_f1:.4f}, "
        f"Acc={lgbm_profile.overall_pixel_accuracy:.4f}, "
        f"BF1@10m={lgbm_profile.boundary_tol1_10m['boundary_f1']:.4f}, "
        f"ECE={lgbm_profile.empirical_calibration.ece:.4f}, "
        f"Brier={lgbm_profile.empirical_calibration.brier_score:.4f}, "
        f"Entropy={lgbm_profile.predictive_uncertainty.mean_normalized_entropy:.4f}"
    )
    print(
        f"TerraMind : mIoU={tm_profile.macro_miou:.4f}, F1={tm_profile.macro_f1:.4f}, "
        f"Acc={tm_profile.overall_pixel_accuracy:.4f}, "
        f"BF1@10m={tm_profile.boundary_tol1_10m['boundary_f1']:.4f}, "
        f"ECE={tm_profile.empirical_calibration.ece:.4f}, "
        f"Brier={tm_profile.empirical_calibration.brier_score:.4f}, "
        f"Entropy={tm_profile.predictive_uncertainty.mean_normalized_entropy:.4f}"
    )
    for strat, res in strategy_results.items():
        fc = res["evaluation"]["full_coverage_diagnostic"]
        sel = res["evaluation"]["selective_accepted_only"]
        dis = res["evaluation"]["disagreement_analysis"]
        print(
            f"Router[{strat}]: pooled mIoU={fc['pooled_macro_miou']:.4f}, "
            f"F1={fc['pooled_macro_f1']:.4f}, Acc={fc['pooled_overall_pixel_accuracy']:.4f}, "
            f"BF1@10m={fc['boundary_tol1_10m']['boundary_f1']:.4f}, "
            f"ECE={fc['empirical_calibration']['ece']:.4f} | "
            f"selective ({sel['coverage_fraction']*100:.1f}% cov, sentinel={sel['abstained_sentinel_id']}) "
            f"pooled mIoU={sel['pooled_macro_miou']:.4f}, Acc={sel['pooled_overall_pixel_accuracy']:.4f} | "
            f"agree={dis['valid_pixel_agreement_rate']*100:.1f}% "
            f"(acc_agree={dis['accuracy_when_models_agree']:.4f}, "
            f"acc_disagree={dis['accuracy_when_models_disagree']:.4f})"
        )
    print(f"Saved staged M3.1 evaluation record to {out_json}")


if __name__ == "__main__":
    main()
