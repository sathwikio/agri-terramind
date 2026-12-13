"""Read-only Validation Fold 4 probability & prediction inference for M3.1 System 1 routing.

Executes on Google Colab Free Tier T4 ($0 cost, zero retraining, zero Test Fold 5 access):
  1. Verifies SHA-256 manifests for preserved M2 LightGBM, TerraMind, and PASTIS dataset bundles.
  2. Asserts strict Validation Fold 4 isolation (folds == {4}; Test Fold 5 never loaded into inference).
  3. Runs read-only probability inference for both models using their preserved train-only norm stats.
  4. Verifies exact Val Fold 4 Macro mIoU parity against model_config_and_eval.json.
  5. Exports compressed probability arrays, runtime/dependency metadata, and SHA-256 bundle_manifest.json.
"""

from __future__ import annotations

import gc
import json
import platform
import shutil
import subprocess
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

if Path("/content/m3_val_payload.tar").exists() and not Path("/content/v0_4_0_bundles").exists():
    subprocess.run(
        "mkdir -p /content/repo /content/v0_4_0_bundles && "
        "tar -xf /content/m3_val_payload.tar -C /content/repo && "
        "mv /content/repo/lightgbm /content/repo/terramind /content/repo/dataset /content/v0_4_0_bundles/ && "
        "mv /content/repo/scripts /content/scripts",
        shell=True,
        check=True,
    )

for _p in (Path("/content/repo/src"), Path("/content/scripts")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agri_terramind.data import (  # noqa: E402
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_VOID_CLASS,
)
from agri_terramind.eval import (  # noqa: E402
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.features import (  # noqa: E402
    ChannelNormalizationStats,
    extract_multitemporal_pixel_features,
)
from agri_terramind.models import (  # noqa: E402
    export_checkpoint_bundle,
    verify_and_restore_checkpoint_bundle,
)
from run_m2_terramind import (  # noqa: E402
    PastisTemporalDataset,
    TerraMindPastisSegmenter,
)

NUM_CLASSES = 19
IGNORE_INDEX = PASTIS_VOID_CLASS


def _load_norm_stats(meta: dict[str, Any]) -> ChannelNormalizationStats:
    ns = meta["norm_stats"]
    return ChannelNormalizationStats(
        mean=np.asarray(ns["mean"], dtype=np.float32),
        std=np.asarray(ns["std"], dtype=np.float32),
        n_pixels_fitted=int(ns["n_pixels_fitted"]),
        reflectance_scale=float(ns.get("reflectance_scale", 10000.0)),
    )


def main() -> None:
    t_all = time.perf_counter()
    bundle_root = Path("/content/v0_4_0_bundles")
    work_root = Path("/tmp/m3_1_restored")
    out_src = Path("/tmp/m3_1_val_fold4_src")
    out_bundle = Path("/content/m3_1_val_fold4_bundle")

    for d in (work_root, out_src, out_bundle):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify SHA-256 integrity of all three preserved bundles
    lgbm_dir = work_root / "lightgbm"
    tm_dir = work_root / "terramind"
    ds_dir = work_root / "dataset"

    lgbm_bundle_manifest = verify_and_restore_checkpoint_bundle(bundle_root / "lightgbm", lgbm_dir)
    tm_bundle_manifest = verify_and_restore_checkpoint_bundle(bundle_root / "terramind", tm_dir)
    ds_bundle_manifest = verify_and_restore_checkpoint_bundle(bundle_root / "dataset", ds_dir)
    print("VERIFIED SHA-256 integrity of LightGBM, TerraMind, and dataset bundles.", flush=True)

    lgbm_meta = json.loads((lgbm_dir / "model_config_and_eval.json").read_text())
    tm_meta = json.loads((tm_dir / "model_config_and_eval.json").read_text())

    # 2. Load strictly Validation Fold 4 (NEVER touch Test Fold 5)
    data = np.load(ds_dir / "pastis_100_t6_screened.npz", allow_pickle=False)
    splits = [str(s) for s in data["splits"]]
    folds = data["folds"]
    val_idx = [i for i, sp in enumerate(splits) if sp == "val"]
    val_folds = sorted({int(folds[i]) for i in val_idx})
    if val_folds != [4] or len(val_idx) != 20:
        raise RuntimeError(f"Expected 20 Validation Fold 4 patches, got len={len(val_idx)}, folds={val_folds}")

    s2_val = data["s2_selected"][val_idx]
    masks_val = data["masks"][val_idx]
    doy_val = data["doy_features"][val_idx]
    patch_ids_val = data["patch_ids"][val_idx]
    tiles_val = data["tiles"][val_idx]

    lgbm_norm = _load_norm_stats(lgbm_meta)
    tm_norm = _load_norm_stats(tm_meta)
    assert np.allclose(lgbm_norm.mean, tm_norm.mean, atol=1e-6), "Norm mean mismatch between models!"
    assert np.allclose(lgbm_norm.std, tm_norm.std, atol=1e-6), "Norm std mismatch between models!"

    # 3. Read-only LightGBM Validation Fold 4 probability inference
    print("=== Step 1: Read-only LightGBM Val Fold 4 probability inference ===", flush=True)
    clf = joblib.load(lgbm_dir / "lightgbm_balanced.joblib")
    lgbm_probs_list = []
    lgbm_preds_list = []
    cm_lgbm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    t0 = time.perf_counter()
    for i in range(len(val_idx)):
        feat, _ = extract_multitemporal_pixel_features(s2_val[i], norm_stats=lgbm_norm)
        x_flat = feat.reshape(-1, feat.shape[-1])
        probs_flat = clf.predict_proba(x_flat)  # [16384, 19]
        probs = probs_flat.T.reshape(NUM_CLASSES, 128, 128).astype(np.float32)
        pred = np.argmax(probs, axis=0).astype(np.uint8)
        lgbm_probs_list.append(probs.astype(np.float16))
        lgbm_preds_list.append(pred)
        cm_lgbm += compute_confusion_matrix(
            masks_val[i], pred, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX
        )
    lgbm_infer_sec = round(time.perf_counter() - t0, 3)
    lgbm_summary = summarize_confusion_matrix(cm_lgbm, PASTIS_SUPERVISED_CLASS_NAMES)
    expected_lgbm_val = float(lgbm_meta["val_fold4"]["macro_miou"])
    lgbm_parity_diff = abs(lgbm_summary.macro_miou - expected_lgbm_val)
    print(
        f"LightGBM Val Fold 4: mIoU={lgbm_summary.macro_miou:.4f} (expected {expected_lgbm_val:.4f}, "
        f"diff={lgbm_parity_diff:.6f}), Acc={lgbm_summary.overall_pixel_accuracy:.4f}, "
        f"time={lgbm_infer_sec}s",
        flush=True,
    )
    assert lgbm_parity_diff < 1e-4, f"LightGBM Val Fold 4 parity mismatch: {lgbm_parity_diff}"
    del clf
    gc.collect()

    # 4. Read-only TerraMind Validation Fold 4 probability inference
    print("=== Step 2: Read-only TerraMind Val Fold 4 probability inference ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    val_ds = PastisTemporalDataset(
        s2_val, masks_val, doy_val, patch_ids_val, tiles_val, tm_norm, augment=False
    )
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    model = TerraMindPastisSegmenter(
        backbone_name="terramind_v1_small",
        temporal_mode="doy_attn",
        freeze_backbone=True,
        unfreeze_last_n_blocks=4,
    ).to(device)
    ckpt = torch.load(
        tm_dir / "tm_small_ft4_doy_attn_wce_weights.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tm_probs_list = []
    tm_preds_list = []
    cm_tm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in val_loader:
            x = batch["x"].to(device, non_blocking=True)
            doy = batch["doy"].to(device, non_blocking=True)
            y = batch["y"].numpy()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x, doy)
            probs_batch = torch.softmax(logits.float(), dim=1).cpu().numpy()  # [B, 19, 128, 128]
            preds_batch = np.argmax(probs_batch, axis=1).astype(np.uint8)
            for b in range(probs_batch.shape[0]):
                tm_probs_list.append(probs_batch[b].astype(np.float16))
                tm_preds_list.append(preds_batch[b])
                cm_tm += compute_confusion_matrix(
                    y[b], preds_batch[b], num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX
                )
    tm_infer_sec = round(time.perf_counter() - t0, 3)
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    tm_summary = summarize_confusion_matrix(cm_tm, PASTIS_SUPERVISED_CLASS_NAMES)
    expected_tm_val = float(tm_meta["val_fold4"]["macro_miou"])
    tm_parity_diff = abs(tm_summary.macro_miou - expected_tm_val)
    print(
        f"TerraMind Val Fold 4: mIoU={tm_summary.macro_miou:.4f} (expected {expected_tm_val:.4f}, "
        f"diff={tm_parity_diff:.6f}), Acc={tm_summary.overall_pixel_accuracy:.4f}, "
        f"time={tm_infer_sec}s, peak_vram={peak_vram_mib} MiB",
        flush=True,
    )
    assert tm_parity_diff < 1e-4, f"TerraMind Val Fold 4 parity mismatch: {tm_parity_diff}"

    # 5. Export compressed probability arrays, evidence manifest, and SHA-256 bundle_manifest.json
    np.savez_compressed(
        out_src / "lgbm_val_fold4_probs.npz",
        patch_ids=patch_ids_val,
        tiles=tiles_val,
        probs_fp16=np.stack(lgbm_probs_list, axis=0),
        preds=np.stack(lgbm_preds_list, axis=0),
    )
    np.savez_compressed(
        out_src / "tm_val_fold4_probs.npz",
        patch_ids=patch_ids_val,
        tiles=tiles_val,
        probs_fp16=np.stack(tm_probs_list, axis=0),
        preds=np.stack(tm_preds_list, axis=0),
    )

    import terratorch  # noqa: E402

    evidence = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "mode": "read_only_inference_val_fold4_only",
        "test_fold5_accessed": False,
        "retraining_performed": False,
        "eligible_folds": val_folds,
        "n_patches": len(val_idx),
        "patch_ids": [int(x) for x in patch_ids_val],
        "tiles": [str(x) for x in tiles_val],
        "hardware": {
            "backend": "Google Colab Free Tier T4 (0.00 compute units)",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "peak_vram_mib": peak_vram_mib,
        },
        "dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "lightgbm": lgb.__version__,
            "terratorch": getattr(terratorch, "__version__", "unknown"),
        },
        "runtime_sec": {
            "lightgbm_val_fold4_infer_sec": lgbm_infer_sec,
            "terramind_val_fold4_infer_sec": tm_infer_sec,
            "total_script_sec": round(time.perf_counter() - t_all, 3),
        },
        "parity_verification": {
            "lightgbm_val_fold4_miou": lgbm_summary.macro_miou,
            "lightgbm_expected_miou": expected_lgbm_val,
            "lightgbm_abs_diff": round(lgbm_parity_diff, 6),
            "terramind_val_fold4_miou": tm_summary.macro_miou,
            "terramind_expected_miou": expected_tm_val,
            "terramind_abs_diff": round(tm_parity_diff, 6),
        },
        "input_bundle_run_ids": {
            "lightgbm": lgbm_bundle_manifest["run_id"],
            "terramind": tm_bundle_manifest["run_id"],
            "dataset": ds_bundle_manifest["run_id"],
        },
    }
    (out_src / "val_fold4_inference_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")

    bundle_manifest = export_checkpoint_bundle(
        source_dir=out_src,
        bundle_dir=out_bundle,
        run_id="m3.1-val-fold4-readonly-inference",
        metadata={
            "lightgbm_val_miou": lgbm_summary.macro_miou,
            "terramind_val_miou": tm_summary.macro_miou,
            "test_fold5_accessed": False,
        },
        required_files=[
            "lgbm_val_fold4_probs.npz",
            "tm_val_fold4_probs.npz",
            "val_fold4_inference_evidence.json",
        ],
    )
    print("Exported m3_1_val_fold4_bundle with SHA-256 manifest:", json.dumps(bundle_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
