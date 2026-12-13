"""Reproduce, preserve, and verify restoration/inference for both M2 models (LightGBM & TerraMind).

Runs on Colab Free Tier T4 (0.00 compute units, $0 GCP cost):
  1. Reproduces exp004 lightgbm_balanced with exact seed=SEED+i sampling, saves joblib weights,
     prediction arrays, and SHA-256 bundle manifest, then verifies clean restoration & bit-exact
     inference parity.
  2. Reproduces the selected Validation Fold 4 TerraMind winner (tm_small_ft4_doy_attn_wce),
     saves best_checkpoint.pt, prediction arrays, and SHA-256 bundle manifest, then verifies
     clean restoration & bit-exact inference parity on Test Fold 5.
"""

from __future__ import annotations

import gc
import json
import platform
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import torch
from torch.utils.data import DataLoader

for _p in (Path("/content/repo/src"), Path("/content/scripts")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agri_terramind.data import (  # noqa: E402
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_CLASS_NAMES,
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_VOID_CLASS,
    compute_sha256,
)
from agri_terramind.eval import (  # noqa: E402
    aggregate_boundary_metrics,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.experiments import resolve_model_spec  # noqa: E402
from agri_terramind.features import (  # noqa: E402
    extract_multitemporal_pixel_features,
    fit_channel_normalization,
    sample_supervised_pixels,
)
from agri_terramind.models import (  # noqa: E402
    export_checkpoint_bundle,
    verify_and_restore_checkpoint_bundle,
)
from run_m2_terramind import (  # noqa: E402
    PastisTemporalDataset,
    TerraMindPastisSegmenter,
    evaluate_model,
    seed_everything,
    train_experiment,
)

SEED = 42
TRAIN_MAX_PIXELS_PER_PATCH = 3000
NUM_CLASSES = 19
IGNORE_INDEX = PASTIS_VOID_CLASS


def eval_lgbm_on_indices(
    clf: lgb.LGBMClassifier,
    indices: list[int],
    s2_all: np.ndarray,
    masks_all: np.ndarray,
    patch_ids: np.ndarray,
    tiles: np.ndarray,
    norm_stats: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    preds = []
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    bm1_list, bm2_list = [], []
    patch_mious, patch_accs, patch_bf1s = [], [], []
    per_patch = []
    t0 = time.perf_counter()
    for i in indices:
        feat, _ = extract_multitemporal_pixel_features(s2_all[i], norm_stats=norm_stats)
        pred = clf.predict(feat.reshape(-1, feat.shape[-1])).reshape(128, 128).astype(np.uint8)
        preds.append(pred)
        cm_p = compute_confusion_matrix(masks_all[i], pred, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
        cm += cm_p
        ps = summarize_confusion_matrix(cm_p, PASTIS_SUPERVISED_CLASS_NAMES)
        bm1 = compute_boundary_metrics(masks_all[i], pred, ignore_index=IGNORE_INDEX, tolerance_px=1)
        bm2 = compute_boundary_metrics(masks_all[i], pred, ignore_index=IGNORE_INDEX, tolerance_px=2)
        bm1_list.append(bm1)
        bm2_list.append(bm2)
        patch_mious.append(ps.macro_miou)
        patch_accs.append(ps.overall_pixel_accuracy)
        patch_bf1s.append(bm1.boundary_f1)
        per_patch.append(
            {
                "patch_id": int(patch_ids[i]),
                "tile": str(tiles[i]),
                "macro_miou": ps.macro_miou,
                "pixel_acc": ps.overall_pixel_accuracy,
                "bf1_tol1": bm1.boundary_f1,
                "biou_tol1": bm1.boundary_iou,
            }
        )
    infer_sec = time.perf_counter() - t0
    summary = summarize_confusion_matrix(cm, PASTIS_SUPERVISED_CLASS_NAMES)
    agg1 = aggregate_boundary_metrics(bm1_list)
    agg2 = aggregate_boundary_metrics(bm2_list)
    b1_dict = {**agg1.__dict__, "boundary_density_ratio": agg1.boundary_density_ratio}
    b2_dict = {**agg2.__dict__, "boundary_density_ratio": agg2.boundary_density_ratio}
    out = {
        "macro_miou": summary.macro_miou,
        "macro_f1": summary.macro_f1,
        "overall_pixel_accuracy": summary.overall_pixel_accuracy,
        "per_class_iou": summary.per_class_iou,
        "per_class_precision": summary.per_class_precision,
        "per_class_recall": summary.per_class_recall,
        "absent_gt_classes": list(summary.absent_gt_classes),
        "absent_total_classes": list(summary.absent_total_classes),
        "boundary_tol1_10m": b1_dict,
        "boundary_tol2_20m": b2_dict,
        "patch_miou_ci": bootstrap_patch_metric_ci(patch_mious).__dict__,
        "patch_acc_ci": bootstrap_patch_metric_ci(patch_accs).__dict__,
        "patch_bf1_tol1_ci": bootstrap_patch_metric_ci(patch_bf1s).__dict__,
        "per_patch_metrics": per_patch,
        "infer_sec": round(infer_sec, 3),
        "infer_ms_per_patch": round(1000.0 * infer_sec / max(1, len(indices)), 2),
    }
    return out, np.stack(preds, axis=0)


def main() -> None:
    seed_everything(SEED)
    cache_dir = Path("/content/pastis_cache")
    out_root = Path("/content/v0_4_0_artifacts")
    out_root.mkdir(parents=True, exist_ok=True)

    cache_manifest = json.loads((cache_dir / "pastis_100_cache_manifest.json").read_text())
    data = np.load(cache_dir / "pastis_100_t6_screened.npz", allow_pickle=False)
    s2_all = data["s2_selected"]
    masks_all = data["masks"]
    doy_all = data["doy_features"]
    patch_ids = data["patch_ids"]
    tiles = data["tiles"]
    splits = data["splits"]

    train_idx = [i for i, sp in enumerate(splits) if str(sp) == "train"]
    val_idx = [i for i, sp in enumerate(splits) if str(sp) == "val"]
    test_idx = [i for i, sp in enumerate(splits) if str(sp) == "test"]
    official_norm = fit_channel_normalization([s2_all[i] for i in train_idx])

    # === 1. Exact exp004 LightGBM reproduction (seed = SEED + i) ===
    print("=== Step 1: Exact exp004 LightGBM reproduction (seed = SEED + i) ===", flush=True)
    x_tr_parts, y_tr_parts = [], []
    for i_local, global_idx in enumerate(train_idx):
        feat, _ = extract_multitemporal_pixel_features(s2_all[global_idx], norm_stats=official_norm)
        xp, yp = sample_supervised_pixels(
            feat,
            masks_all[global_idx],
            max_pixels=TRAIN_MAX_PIXELS_PER_PATCH,
            ignore_index=IGNORE_INDEX,
            num_classes=NUM_CLASSES,
            seed=SEED + i_local,  # Exact exp004 seed convention!
        )
        x_tr_parts.append(xp)
        y_tr_parts.append(yp)
    x_train = np.concatenate(x_tr_parts, axis=0)
    y_train = np.concatenate(y_tr_parts, axis=0)

    spec = resolve_model_spec("lightgbm_balanced")
    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(random_state=SEED, **spec["params"])
    clf.fit(x_train, y_train)
    lgbm_fit_sec = round(time.perf_counter() - t0, 2)

    lgbm_val_eval, _ = eval_lgbm_on_indices(
        clf, val_idx, s2_all, masks_all, patch_ids, tiles, official_norm
    )
    lgbm_test_eval, lgbm_test_preds = eval_lgbm_on_indices(
        clf, test_idx, s2_all, masks_all, patch_ids, tiles, official_norm
    )
    print(
        f"Exact exp004 LightGBM reproduction: Val mIoU={lgbm_val_eval['macro_miou']:.4f} "
        f"(exp004=0.3478) | Test mIoU={lgbm_test_eval['macro_miou']:.4f} (exp004=0.3712), "
        f"F1={lgbm_test_eval['macro_f1']:.4f}, Acc={lgbm_test_eval['overall_pixel_accuracy']:.4f}, "
        f"B-Prec@10m={lgbm_test_eval['boundary_tol1_10m']['boundary_precision']:.4f}, "
        f"BF1@10m={lgbm_test_eval['boundary_tol1_10m']['boundary_f1']:.4f}, "
        f"density={lgbm_test_eval['boundary_tol1_10m']['boundary_density_ratio']}x",
        flush=True,
    )

    lgbm_src = Path("/tmp/lgbm_preserve")
    lgbm_src.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, lgbm_src / "lightgbm_balanced.joblib", compress=3)
    np.savez_compressed(
        lgbm_src / "lgbm_exact_test_fold5_preds.npz",
        test_patch_ids=patch_ids[test_idx],
        preds=lgbm_test_preds,
    )
    lgbm_meta = {
        "model_name": "lightgbm_balanced",
        "model_spec": spec,
        "seed_convention": "SEED + i_local (exact exp004)",
        "lightgbm_version": lgb.__version__,
        "python_version": platform.python_version(),
        "dataset_fingerprint_sha256": "ddd61c983805025fc58e481b9b0b6fc4b1d8ffc0d2de94c27c57ebc732a360a6",
        "class_taxonomy": list(PASTIS_CLASS_NAMES),
        "norm_stats": official_norm.to_dict(),
        "fit_sec": lgbm_fit_sec,
        "val_fold4": lgbm_val_eval,
        "test_fold5": lgbm_test_eval,
    }
    (lgbm_src / "model_config_and_eval.json").write_text(json.dumps(lgbm_meta, indent=2))
    lgbm_bundle_dir = out_root / "lightgbm"
    lgbm_manifest = export_checkpoint_bundle(
        source_dir=lgbm_src,
        bundle_dir=lgbm_bundle_dir,
        run_id="v0.4.0-lightgbm-balanced",
        metadata={"val_miou": lgbm_val_eval["macro_miou"], "test_miou": lgbm_test_eval["macro_miou"]},
        required_files=[
            "lightgbm_balanced.joblib",
            "lgbm_exact_test_fold5_preds.npz",
            "model_config_and_eval.json",
        ],
    )

    # Verify clean restoration & inference parity for LightGBM
    lgbm_restored = Path("/tmp/lgbm_restored_verify")
    shutil.rmtree(lgbm_restored, ignore_errors=True)
    verify_and_restore_checkpoint_bundle(lgbm_bundle_dir, lgbm_restored)
    clf_reloaded = joblib.load(lgbm_restored / "lightgbm_balanced.joblib")
    lgbm_re_eval, lgbm_re_preds = eval_lgbm_on_indices(
        clf_reloaded, test_idx, s2_all, masks_all, patch_ids, tiles, official_norm
    )
    assert np.array_equal(lgbm_test_preds, lgbm_re_preds), "LightGBM restored prediction mismatch!"
    print("VERIFIED LightGBM SHA-256 restoration & bit-exact Test Fold 5 inference parity!", flush=True)
    del clf, clf_reloaded, x_train, y_train
    gc.collect()

    # === 2. TerraMind Winner (tm_small_ft4_doy_attn_wce) preservation & restoration ===
    print("\n=== Step 2: Train & preserve selected TerraMind winner (tm_small_ft4_doy_attn_wce) ===", flush=True)
    train_ds = PastisTemporalDataset(
        s2_all[train_idx], masks_all[train_idx], doy_all[train_idx],
        patch_ids[train_idx], tiles[train_idx], official_norm, augment=True,
    )
    val_ds = PastisTemporalDataset(
        s2_all[val_idx], masks_all[val_idx], doy_all[val_idx],
        patch_ids[val_idx], tiles[val_idx], official_norm, augment=False,
    )
    test_ds = PastisTemporalDataset(
        s2_all[test_idx], masks_all[test_idx], doy_all[test_idx],
        patch_ids[test_idx], tiles[test_idx], official_norm, augment=False,
    )
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    tm_work = Path("/tmp/tm_preserve_work")
    tm_bundle_root = Path("/tmp/tm_preserve_bundles")
    tm_res, best_ckpt = train_experiment(
        exp_name="tm_small_ft4_doy_attn_wce",
        backbone_name="terramind_v1_small",
        temporal_mode="doy_attn",
        freeze_backbone=True,
        unfreeze_last_n=4,
        class_weight_mode="sqrt_inv",
        use_dice=False,
        train_loader=train_loader,
        val_loader=val_loader,
        train_masks=[masks_all[i] for i in train_idx],
        work_dir=tm_work,
        bundle_root=tm_bundle_root,
        max_epochs=35,
        patience=9,
        head_lr=1e-3,
        backbone_lr=1e-4,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TerraMindPastisSegmenter(
        backbone_name="terramind_v1_small",
        temporal_mode="doy_attn",
        freeze_backbone=True,
        unfreeze_last_n_blocks=4,
    ).to(device)
    state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    tm_test_eval = evaluate_model(model, test_loader, device, return_preds=True)
    tm_preds = tm_test_eval.pop("preds_array")
    tm_pids = tm_test_eval.pop("pred_patch_ids")

    # Save weights-only inference checkpoint (half the disk size, faster durable sync) + full state metadata
    tm_src = Path("/tmp/tm_export_src")
    tm_src.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "exp_name": "tm_small_ft4_doy_attn_wce",
            "backbone_name": "terramind_v1_small",
            "backbone_bands": list(PASTIS_BAND_NAMES_TERRAMIND),
            "temporal_mode": "doy_attn",
            "unfreeze_last_n_blocks": 4,
            "best_epoch": tm_res["best_epoch"],
            "val_miou": tm_res["val_metrics"]["macro_miou"],
            "test_miou": tm_test_eval["macro_miou"],
            "norm_stats": official_norm.to_dict(),
            "class_taxonomy": list(PASTIS_CLASS_NAMES),
            "model_state_dict": state["model_state_dict"],
        },
        tm_src / "tm_small_ft4_doy_attn_wce_weights.pt",
    )
    np.savez_compressed(
        tm_src / "tm_test_fold5_preds.npz",
        test_patch_ids=tm_pids,
        preds=tm_preds,
    )
    tm_meta = {
        "exp_name": "tm_small_ft4_doy_attn_wce",
        "config": tm_res["config"],
        "dataset_fingerprint_sha256": "ddd61c983805025fc58e481b9b0b6fc4b1d8ffc0d2de94c27c57ebc732a360a6",
        "class_taxonomy": list(PASTIS_CLASS_NAMES),
        "norm_stats": official_norm.to_dict(),
        "val_fold4": tm_res["val_metrics"],
        "test_fold5": tm_test_eval,
        "train_sec": tm_res["train_sec"],
        "best_epoch": tm_res["best_epoch"],
        "peak_vram_mib": tm_res["peak_vram_mib"],
    }
    (tm_src / "model_config_and_eval.json").write_text(json.dumps(tm_meta, indent=2))

    tm_bundle_dir = out_root / "terramind"
    tm_manifest = export_checkpoint_bundle(
        source_dir=tm_src,
        bundle_dir=tm_bundle_dir,
        run_id="v0.4.0-terramind-small-ft4-doy",
        metadata={"val_miou": tm_res["val_metrics"]["macro_miou"], "test_miou": tm_test_eval["macro_miou"]},
        required_files=[
            "tm_small_ft4_doy_attn_wce_weights.pt",
            "tm_test_fold5_preds.npz",
            "model_config_and_eval.json",
        ],
    )

    # Verify clean restoration & bit-exact Test Fold 5 inference parity from preserved bundle
    tm_restored = Path("/tmp/tm_restored_verify")
    shutil.rmtree(tm_restored, ignore_errors=True)
    verify_and_restore_checkpoint_bundle(tm_bundle_dir, tm_restored)
    re_model = TerraMindPastisSegmenter(
        backbone_name="terramind_v1_small",
        temporal_mode="doy_attn",
        freeze_backbone=True,
        unfreeze_last_n_blocks=4,
    ).to(device)
    re_ckpt = torch.load(
        tm_restored / "tm_small_ft4_doy_attn_wce_weights.pt",
        map_location=device,
        weights_only=False,
    )
    re_model.load_state_dict(re_ckpt["model_state_dict"])
    re_eval = evaluate_model(re_model, test_loader, device, return_preds=True)
    re_preds = re_eval.pop("preds_array")
    assert np.array_equal(tm_preds, re_preds), "TerraMind restored prediction mismatch!"
    print(
        f"VERIFIED TerraMind SHA-256 restoration & bit-exact Test Fold 5 inference parity! "
        f"(Val mIoU={tm_res['val_metrics']['macro_miou']:.4f}, Test mIoU={re_eval['macro_miou']:.4f}, "
        f"weights={ (tm_bundle_dir / 'tm_small_ft4_doy_attn_wce_weights.pt').stat().st_size / (1024**2):.2f} MiB)",
        flush=True,
    )

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "lightgbm_repro_val_miou": lgbm_val_eval["macro_miou"],
        "lightgbm_repro_test_miou": lgbm_test_eval["macro_miou"],
        "lightgbm_restoration_bit_exact": True,
        "lightgbm_bundle_manifest": lgbm_manifest,
        "terramind_val_miou": tm_res["val_metrics"]["macro_miou"],
        "terramind_test_miou": re_eval["macro_miou"],
        "terramind_restoration_bit_exact": True,
        "terramind_bundle_manifest": tm_manifest,
    }
    (out_root / "preservation_verification_report.json").write_text(json.dumps(summary, indent=2))
    print("Saved preservation_verification_report.json", flush=True)


if __name__ == "__main__":
    main()
