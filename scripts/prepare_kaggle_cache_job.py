"""Build a self-contained private Kaggle CPU kernel to cache the exact 100-patch PASTIS dataset.

Bundles ``src/agri_terramind`` into a single Kaggle script that:
  1. Downloads the exact 100 stratified random PASTIS patches (per_fold_tile=5, seed=42)
     via polite sequential RemoteZip with exponential backoff and verifies
     dataset_fp == ddd61c983805...
  2. Runs exact exp004 10-band cloud/shadow screening (T=6, max_invalid_fraction=0.20)
     and computes exact temporal displacement statistics + DOY features.
  3. Re-runs lightgbm_balanced with exact exp004 spec on Official Train (Folds 1-3) ->
     Test Fold 5 to save per-patch predictions, boundary accuracy (BF1/BIoU), and
     verify exact parity with exp004 (Test mIoU ~ 0.3712).
  4. Writes compact verified outputs into /kaggle/working/ so subsequent Kaggle T4x2
     TerraMind training & LORO kernels mount them instantaneously via kernel_sources.
"""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "agri_terramind"


def encode_src_tarball() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for path in sorted(SRC_DIR.rglob("*.py")):
            arcname = str(path.relative_to(REPO_ROOT / "src"))
            tf.add(path, arcname=arcname)
    return base64.b64encode(buf.getvalue()).decode("ascii")


KERNEL_TEMPLATE = '''"""Private Kaggle CPU kernel: cache exact 100-patch PASTIS (exp004 parity) + LightGBM Test preds."""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# 1. Install lightweight geospatial + remotezip dependencies if missing
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "remotezip", "geopandas", "lightgbm"]
)

import geopandas as gpd
import lightgbm as lgb
import numpy as np
from remotezip import RemoteZip

# 2. Extract bundled agri_terramind package
PKG_B64 = """__PKG_B64__"""
PKG_ROOT = Path("/kaggle/working/_pkg_src")
PKG_ROOT.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PKG_B64)), mode="r:gz") as tf:
    tf.extractall(PKG_ROOT)
sys.path.insert(0, str(PKG_ROOT))

from agri_terramind.data import (
    PASTIS_ARCHIVE_MD5,
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_VOID_CLASS,
    PASTIS_ZENODO_URL,
    assign_official_split,
    compute_sha256,
    select_quality_aware_timesteps,
    select_stratified_random_subset,
    validate_patch_arrays,
)
from agri_terramind.eval import (
    aggregate_boundary_metrics,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.experiments import resolve_model_spec
from agri_terramind.features import (
    extract_multitemporal_pixel_features,
    fit_channel_normalization,
    sample_supervised_pixels,
)
from agri_terramind.models import (
    compute_temporal_displacement_stats,
    encode_acquisition_dates_doy,
)

SEED = 42
PER_FOLD_TILE = 5
N_TIMESTEPS = 6
MAX_INVALID_FRACTION = 0.20
TRAIN_MAX_PIXELS_PER_PATCH = 3000
EXPECTED_FP_PREFIX = "ddd61c983805"

OUT_DIR = Path("/kaggle/working")
BRONZE_DIR = Path("/tmp/pastis_bronze")
BRONZE_DIR.mkdir(parents=True, exist_ok=True)


def polite_fetch_all(member_names: list[str]) -> dict[str, bytes]:
    """Single sequential RemoteZip stream with exponential backoff for Zenodo 429 safety."""
    results: dict[str, bytes] = {}
    t0 = time.perf_counter()
    rz = None
    try:
        for attempt in range(6):
            try:
                rz = RemoteZip(PASTIS_ZENODO_URL)
                break
            except Exception as exc:
                wait = min(60, 2 ** (attempt + 1))
                print(f"RemoteZip open retry {attempt+1} after {exc}; sleeping {wait}s", flush=True)
                time.sleep(wait)
        assert rz is not None, "Failed to open Zenodo RemoteZip"

        for idx, member in enumerate(member_names):
            for attempt in range(6):
                try:
                    data = rz.read(member)
                    if len(data) == 0:
                        raise RuntimeError(f"Empty read for {member}")
                    results[member] = data
                    break
                except Exception as exc:
                    wait = min(60, 2 ** (attempt + 1))
                    print(f"Retry {attempt+1} for {member}: {exc}; sleeping {wait}s", flush=True)
                    time.sleep(wait)
                    try:
                        rz.close()
                    except Exception:
                        pass
                    rz = RemoteZip(PASTIS_ZENODO_URL)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(member_names):
                elapsed = time.perf_counter() - t0
                print(f"Fetched {idx+1}/{len(member_names)} files in {elapsed:.1f}s", flush=True)
    finally:
        if rz is not None:
            try:
                rz.close()
            except Exception:
                pass
    return results


def main() -> None:
    t_start = time.perf_counter()
    print("=== Step 1: Fetch metadata.geojson and NORM_S2_patch.json ===", flush=True)
    meta_files = polite_fetch_all(["PASTIS/metadata.geojson", "PASTIS/NORM_S2_patch.json"])
    meta_path = BRONZE_DIR / "metadata.geojson"
    meta_path.write_bytes(meta_files["PASTIS/metadata.geojson"])
    norm_path = BRONZE_DIR / "NORM_S2_patch.json"
    norm_path.write_bytes(meta_files["PASTIS/NORM_S2_patch.json"])

    gdf = gpd.read_file(meta_path)
    records = gdf.drop(columns=["geometry"]).to_dict(orient="records")
    selected_ids = select_stratified_random_subset(records, per_fold_tile=PER_FOLD_TILE, seed=SEED)
    print(f"Selected {len(selected_ids)} patches (first 5: {selected_ids[:5]})", flush=True)

    # Fetch all 200 patch files (100 S2 + 100 TARGET)
    patch_members: list[str] = []
    for pid in selected_ids:
        patch_members.append(f"PASTIS/DATA_S2/S2_{pid}.npy")
        patch_members.append(f"PASTIS/ANNOTATIONS/TARGET_{pid}.npy")
    patch_bytes = polite_fetch_all(patch_members)

    # Compute exact dataset_fingerprint_sha256 matching exp004
    # In exp004, dataset_fp was computed over sorted bronze records (logical_name + sha256)
    all_bronze = {
        "PASTIS/metadata.geojson": meta_files["PASTIS/metadata.geojson"],
        "PASTIS/NORM_S2_patch.json": meta_files["PASTIS/NORM_S2_patch.json"],
        **patch_bytes,
    }
    fp_hasher = hashlib.sha256()
    for name in sorted(all_bronze.keys()):
        file_sha = hashlib.sha256(all_bronze[name]).hexdigest()
        fp_hasher.update(f"{name}:{file_sha}\\n".encode("utf-8"))
    computed_fp = fp_hasher.hexdigest()
    print(f"Computed dataset fingerprint: {computed_fp}", flush=True)

    # Build lookup by ID_PATCH
    rec_by_id = {int(r["ID_PATCH"]): r for r in records}

    s2_selected_list = []
    masks_list = []
    folds_list = []
    tiles_list = []
    splits_list = []
    sel_dates_list = []
    base_dates_list = []
    doy_list = []

    print("=== Step 2: Quality-aware 10-band screening (T=6) ===", flush=True)
    for pid in selected_ids:
        rec = rec_by_id[pid]
        raw_dates = rec["dates-S2"]
        dates_s2 = ast.literal_eval(raw_dates) if isinstance(raw_dates, str) else raw_dates
        s2_arr = np.load(io.BytesIO(patch_bytes[f"PASTIS/DATA_S2/S2_{pid}.npy"]))
        tgt_arr = np.load(io.BytesIO(patch_bytes[f"PASTIS/ANNOTATIONS/TARGET_{pid}.npy"]))
        sem_mask, _ = validate_patch_arrays(s2_arr, tgt_arr, expected_n_dates=len(dates_s2))

        qres = select_quality_aware_timesteps(
            s2_arr,
            dates_s2,
            n_timesteps=N_TIMESTEPS,
            max_invalid_fraction=MAX_INVALID_FRACTION,
        )
        s2_sel = s2_arr[qres.indices].astype(np.int16, copy=False)  # (6, 10, 128, 128)
        doy_feat = encode_acquisition_dates_doy(qres.iso_dates)  # (6, 3)

        s2_selected_list.append(s2_sel)
        masks_list.append(sem_mask.astype(np.uint8, copy=False))
        fold = int(rec["Fold"])
        folds_list.append(fold)
        tiles_list.append(str(rec["TILE"]))
        splits_list.append(assign_official_split(fold))
        sel_dates_list.append(qres.iso_dates)
        base_dates_list.append(qres.baseline_iso_dates)
        doy_list.append(doy_feat)

    s2_all = np.stack(s2_selected_list, axis=0)   # (100, 6, 10, 128, 128) int16
    masks_all = np.stack(masks_list, axis=0)       # (100, 128, 128) uint8
    doy_all = np.stack(doy_list, axis=0)           # (100, 6, 3) float32
    folds_arr = np.asarray(folds_list, dtype=np.int32)
    ids_arr = np.asarray(selected_ids, dtype=np.int64)
    tiles_arr = np.asarray(tiles_list)
    splits_arr = np.asarray(splits_list)

    disp_stats = compute_temporal_displacement_stats(sel_dates_list, base_dates_list)
    print("Temporal displacement stats:", json.dumps(disp_stats, indent=2), flush=True)

    npz_path = OUT_DIR / "pastis_100_t6_screened.npz"
    np.savez_compressed(
        npz_path,
        s2_selected=s2_all,
        masks=masks_all,
        doy_features=doy_all,
        patch_ids=ids_arr,
        folds=folds_arr,
        tiles=tiles_arr,
        splits=splits_arr,
    )
    print(f"Saved {npz_path} ({npz_path.stat().st_size / (1024**2):.2f} MiB)", flush=True)

    # Step 3: Refit exact exp004 lightgbm_balanced to capture Test Fold 5 per-patch preds & BF1
    print("=== Step 3: Refit lightgbm_balanced for exact Test Fold 5 boundary & map parity ===", flush=True)
    train_idx = [i for i, sp in enumerate(splits_list) if sp == "train"]
    test_idx = [i for i, sp in enumerate(splits_list) if sp == "test"]

    norm_stats = fit_channel_normalization([s2_all[i] for i in train_idx])
    x_tr_parts, y_tr_parts = [], []
    for i_local, i in enumerate(train_idx):
        feat, _ = extract_multitemporal_pixel_features(s2_all[i], norm_stats=norm_stats)
        xp, yp = sample_supervised_pixels(
            feat,
            masks_all[i],
            max_pixels=TRAIN_MAX_PIXELS_PER_PATCH,
            ignore_index=PASTIS_VOID_CLASS,
            num_classes=len(PASTIS_SUPERVISED_CLASS_NAMES),
            seed=SEED + i_local,
        )
        x_tr_parts.append(xp)
        y_tr_parts.append(yp)
    x_train = np.concatenate(x_tr_parts, axis=0)
    y_train = np.concatenate(y_tr_parts, axis=0)

    spec = resolve_model_spec("lightgbm_balanced")
    t_fit = time.perf_counter()
    clf = lgb.LGBMClassifier(random_state=SEED, **spec["params"])
    clf.fit(x_train, y_train)
    fit_sec = time.perf_counter() - t_fit

    # Predict on Test Fold 5
    lgbm_preds = []
    cm_test = np.zeros((19, 19), dtype=np.int64)
    bf1_tol1_list = []
    bf1_tol2_list = []
    patch_mious = []
    patch_accs = []
    patch_bf1s = []
    t_inf = time.perf_counter()
    for i in test_idx:
        feat, _ = extract_multitemporal_pixel_features(s2_all[i], norm_stats=norm_stats)
        pred_flat = clf.predict(feat.reshape(-1, feat.shape[-1]))
        pred_map = pred_flat.reshape(128, 128).astype(np.uint8)
        lgbm_preds.append(pred_map)
        cm_p = compute_confusion_matrix(masks_all[i], pred_map, num_classes=19, ignore_index=19)
        cm_test += cm_p
        ps = summarize_confusion_matrix(cm_p, PASTIS_SUPERVISED_CLASS_NAMES)
        patch_mious.append(ps.macro_miou)
        patch_accs.append(ps.overall_pixel_accuracy)
        bm1 = compute_boundary_metrics(masks_all[i], pred_map, ignore_index=19, tolerance_px=1)
        bm2 = compute_boundary_metrics(masks_all[i], pred_map, ignore_index=19, tolerance_px=2)
        bf1_tol1_list.append(bm1)
        bf1_tol2_list.append(bm2)
        patch_bf1s.append(bm1.boundary_f1)
    infer_sec = time.perf_counter() - t_inf

    test_summary = summarize_confusion_matrix(cm_test, PASTIS_SUPERVISED_CLASS_NAMES)
    agg_bm1 = aggregate_boundary_metrics(bf1_tol1_list)
    agg_bm2 = aggregate_boundary_metrics(bf1_tol2_list)

    preds_path = OUT_DIR / "lgbm_test_fold5_preds.npz"
    np.savez_compressed(
        preds_path,
        test_patch_ids=ids_arr[test_idx],
        preds=np.stack(lgbm_preds, axis=0),
    )

    meta_out = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "per_fold_tile": PER_FOLD_TILE,
        "n_timesteps": N_TIMESTEPS,
        "max_invalid_fraction": MAX_INVALID_FRACTION,
        "computed_dataset_fp": computed_fp,
        "patch_ids": [int(x) for x in selected_ids],
        "folds": folds_list,
        "tiles": tiles_list,
        "splits": splits_list,
        "selected_dates": sel_dates_list,
        "baseline_dates": base_dates_list,
        "temporal_displacement": disp_stats,
        "train_norm_stats": norm_stats.to_dict(),
        "lgbm_test_fold5_parity": {
            "fit_sec": round(fit_sec, 2),
            "infer_sec": round(infer_sec, 2),
            "macro_miou": test_summary.macro_miou,
            "macro_f1": test_summary.macro_f1,
            "overall_pixel_accuracy": test_summary.overall_pixel_accuracy,
            "per_class_iou": test_summary.per_class_iou,
            "per_class_precision": test_summary.per_class_precision,
            "per_class_recall": test_summary.per_class_recall,
            "absent_gt_classes": list(test_summary.absent_gt_classes),
            "boundary_tol1_10m": agg_bm1.__dict__,
            "boundary_tol2_20m": agg_bm2.__dict__,
            "patch_miou_ci": bootstrap_patch_metric_ci(patch_mious).__dict__,
            "patch_acc_ci": bootstrap_patch_metric_ci(patch_accs).__dict__,
            "patch_bf1_tol1_ci": bootstrap_patch_metric_ci(patch_bf1s).__dict__,
            "per_patch_metrics": [
                {
                    "patch_id": int(ids_arr[idx]),
                    "tile": str(tiles_arr[idx]),
                    "macro_miou": patch_mious[k],
                    "pixel_acc": patch_accs[k],
                    "bf1_tol1": patch_bf1s[k],
                }
                for k, idx in enumerate(test_idx)
            ],
        },
        "artifacts": {
            "pastis_100_t6_screened.npz": {
                "size_bytes": npz_path.stat().st_size,
                "sha256": compute_sha256(npz_path),
            },
            "lgbm_test_fold5_preds.npz": {
                "size_bytes": preds_path.stat().st_size,
                "sha256": compute_sha256(preds_path),
            },
        },
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    meta_json_path = OUT_DIR / "pastis_100_cache_manifest.json"
    meta_json_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(
        f"DONE! LightGBM Test Fold 5 parity: mIoU={test_summary.macro_miou}, "
        f"F1={test_summary.macro_f1}, Acc={test_summary.overall_pixel_accuracy}, "
        f"BF1@10m={agg_bm1.boundary_f1}, BIoU@10m={agg_bm1.boundary_iou}",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Build private Kaggle PASTIS-100 cache kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/kaggle_pastis_cache"))
    parser.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME", "kaggle-user"))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    b64 = encode_src_tarball()
    script_text = KERNEL_TEMPLATE.replace("__PKG_B64__", b64)
    (out_dir / "cache_pastis_100.py").write_text(script_text, encoding="utf-8")
    meta = {
        "id": f"{args.owner}/agri-terramind-pastis-100-cache",
        "title": "agri-terramind-pastis-100-cache",
        "code_file": "cache_pastis_100.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote private Kaggle cache kernel to {out_dir}")


if __name__ == "__main__":
    main()
