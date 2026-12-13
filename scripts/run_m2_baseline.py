"""Remote M2 Attempt 1 pipeline with persistent atomic stage checkpointing & resume.

Executes on Google Colab Free Tier CPU (reusing cached 202-file PASTIS Bronze layer;
zero GCP credit usage, zero heavy local compute).

Key engineering features:
  - Persistent, atomic checkpoints after every computational stage (StageCheckpointManager).
  - Immediate serialization (joblib) of every trained model and its evaluation metrics.
  - Stage-level execution manifest (stage_manifest.json) with completion status,
    config + code + dataset SHA-256 fingerprints, and artifact checksums.
  - Safe resume skipping verified completed stages; automatic invalidation on code/data/config
    changes and recovery from interrupted/corrupted checkpoints.
  - Canonical validation-winner dispatch (resolve_model_spec) so ablation, Test Fold 5, and
    4-fold LORO always execute the actual validation winner (never hardcoded).
"""

from __future__ import annotations

import ast
import gc
import io
import json
import os
import platform
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import lightgbm as lgb
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import psutil
from remotezip import RemoteZip
from sklearn.ensemble import RandomForestClassifier

matplotlib.use("Agg")

# Allow importing agri_terramind from uploaded repo src/
REPO_SRC = Path("/content/repo/src")
if REPO_SRC.exists() and str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from agri_terramind.data import (  # noqa: E402
    PASTIS_ARCHIVE_MD5,
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_CLASS_NAMES,
    PASTIS_DOI,
    PASTIS_LICENSE,
    PASTIS_NATIVE_CRS,
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_TILE_UTM_CRS,
    PASTIS_VOID_CLASS,
    PASTIS_ZENODO_URL,
    aggregate_train_norm_s2_patch,
    assess_pixel_quality,
    assign_loro_split,
    assign_official_split,
    compute_sha256,
    select_quality_aware_timesteps,
    select_stratified_random_subset,
    validate_patch_arrays,
    verify_or_recover_bronze_files,
)
from agri_terramind.eval import (  # noqa: E402
    ProjectedBBox,
    audit_split_leakage,
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.experiments import (  # noqa: E402
    StageCheckpointManager,
    compute_stage_fingerprint,
    resolve_model_spec,
    select_validation_winner,
)
from agri_terramind.features import (  # noqa: E402
    SPECTRAL_INDEX_NAMES,
    ChannelNormalizationStats,
    extract_multitemporal_pixel_features,
    fit_channel_normalization,
    sample_supervised_pixels,
)

# Experiment configuration
SEED = 42
PER_FOLD_TILE = 5  # 5 folds x 4 tiles x 5 = 100 patches (1.64M pixels; 5x M1 subset)
N_TIMESTEPS = 6
MAX_INVALID_FRACTION = 0.20
TRAIN_MAX_PIXELS_PER_PATCH = 3000  # ~180k train pixels across 60 train patches
LORO_MAX_PIXELS_PER_PATCH = 2400   # ~180k train pixels across 75 LORO train patches
NUM_SUPERVISED_CLASSES = len(PASTIS_SUPERVISED_CLASS_NAMES)  # 19 (0..18; 19=Void excluded)
CANDIDATE_NAMES = ("random_forest_balanced", "lightgbm_standard", "lightgbm_balanced")

LAKE_ROOT = Path("/content/pastis_m2_lake")
BRONZE_DIR = LAKE_ROOT / "bronze"
CKPT_DIR = Path("/content/m2_checkpoints")
OUTPUT_DIR = Path("/content/m2_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BRONZE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

CODE_PATHS_CLOUD = [REPO_SRC / "agri_terramind" / "data" / "cloud_screening.py"]
CODE_PATHS_FEAT = [
    REPO_SRC / "agri_terramind" / "features" / "spectral.py",
    REPO_SRC / "agri_terramind" / "experiments" / "checkpoint.py",
]

PASTIS_COLORS = [
    "#2b2b2b", "#7fc97f", "#e6ab02", "#ffff33", "#d95f02",
    "#f781bf", "#a6d854", "#ff7f00", "#984ea3", "#a65628",
    "#b3de69", "#fdb462", "#e41a1c", "#bc80bd", "#66c2a5",
    "#377eb8", "#1b9e77", "#ccebc5", "#fb8072", "#d9d9d9",
]


def _ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _rgb_stretch(frame_10_h_w: np.ndarray) -> np.ndarray:
    rgb = np.stack([frame_10_h_w[2], frame_10_h_w[1], frame_10_h_w[0]], axis=-1).astype(np.float32)
    rgb = np.clip((rgb / 10000.0) / 0.30, 0.0, 1.0)
    return rgb


def _build_model_from_spec(model_name: str, seed: int = SEED) -> Any:
    """Instantiate the exact model family & hyperparameters resolved by ``resolve_model_spec``."""
    spec = resolve_model_spec(model_name)
    params = dict(spec["params"])
    params["random_state"] = seed
    if spec["family"] == "random_forest":
        return RandomForestClassifier(**params)
    if spec["family"] == "lightgbm":
        params["num_class"] = NUM_SUPERVISED_CLASSES
        return lgb.LGBMClassifier(**params)
    raise ValueError(f"Unsupported model family: {spec['family']}")


def _dump_joblib_bytes(obj: Any) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.getvalue()


def _dump_npz_bytes(**arrays: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _evaluate_model_on_patches(
    model: Any,
    patch_ids: list[int],
    selected_s2: dict[int, np.ndarray],
    masks: dict[int, np.ndarray],
    norm_stats: ChannelNormalizationStats,
    store_preds: bool = False,
) -> tuple[dict[str, Any], np.ndarray, float, dict[int, np.ndarray]]:
    t0 = time.perf_counter()
    cm = np.zeros((NUM_SUPERVISED_CLASSES, NUM_SUPERVISED_CLASSES), dtype=np.int64)
    preds_map: dict[int, np.ndarray] = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        for pid in patch_ids:
            feat_hw_f, _ = extract_multitemporal_pixel_features(
                selected_s2[pid], norm_stats=norm_stats
            )
            h, w, f = feat_hw_f.shape
            x_flat = feat_hw_f.reshape(h * w, f)
            y_pred = model.predict(x_flat).reshape(h, w).astype(np.int64)
            y_true = masks[pid].astype(np.int64)
            cm += compute_confusion_matrix(
                y_true,
                y_pred,
                num_classes=NUM_SUPERVISED_CLASSES,
                ignore_index=PASTIS_VOID_CLASS,
            )
            if store_preds:
                preds_map[pid] = y_pred.astype(np.uint8)

    elapsed = round(time.perf_counter() - t0, 3)
    summary = summarize_confusion_matrix(cm, PASTIS_SUPERVISED_CLASS_NAMES)
    metrics_dict = {
        "overall_pixel_accuracy": summary.overall_pixel_accuracy,
        "macro_miou": summary.macro_miou,
        "macro_f1": summary.macro_f1,
        "total_valid_pixels": summary.total_valid_pixels,
        "per_class_iou": summary.per_class_iou,
        "per_class_f1": summary.per_class_f1,
        "inference_sec": elapsed,
    }
    return metrics_dict, cm, elapsed, preds_map


def _build_training_matrix(
    patch_ids: list[int],
    selected_s2: dict[int, np.ndarray],
    masks: dict[int, np.ndarray],
    norm_stats: ChannelNormalizationStats,
    max_pixels_per_patch: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    feat_names: list[str] = []
    for i, pid in enumerate(patch_ids):
        feat_hw_f, feat_names = extract_multitemporal_pixel_features(
            selected_s2[pid], norm_stats=norm_stats
        )
        x_p, y_p = sample_supervised_pixels(
            feat_hw_f,
            masks[pid],
            max_pixels=max_pixels_per_patch,
            ignore_index=PASTIS_VOID_CLASS,
            num_classes=NUM_SUPERVISED_CLASSES,
            seed=seed + i,
        )
        xs.append(x_p)
        ys.append(y_p)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), feat_names


def _parse_dates(raw: Any) -> dict[str, int]:
    if isinstance(raw, dict):
        return {str(k): int(v) for k, v in raw.items()}
    if isinstance(raw, str):
        return {str(k): int(v) for k, v in ast.literal_eval(raw).items()}
    raise TypeError(f"Unsupported dates-S2 type: {type(raw)}")


def main() -> None:
    run_t0 = time.perf_counter()
    ckpt = StageCheckpointManager(CKPT_DIR)
    print(f"[M2] Starting checkpointed M2 pipeline at {datetime.now(UTC).isoformat()}")
    print(
        f"[M2] Host={platform.node()} CPU={os.cpu_count()} RAM_RSS={_ram_mb()} MiB "
        f"recovered_corrupt_manifest={ckpt.recovered_corrupt_manifest}"
    )

    # ------------------------------------------------------------------
    # STAGE 1: Bronze Verification + Native-CRS Spatial Leakage Audit
    # ------------------------------------------------------------------
    t_s1 = time.perf_counter()
    manifest_path = BRONZE_DIR / "bronze_manifest.json"
    prev_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    rz: RemoteZip | None = None

    def fetch_member(logical_name: str) -> bytes:
        nonlocal rz
        if rz is None:
            rz = RemoteZip(PASTIS_ZENODO_URL)
        for attempt in range(6):
            try:
                return rz.read(logical_name)
            except Exception as exc:
                if attempt == 5:
                    raise
                wait_s = min(60, 2 ** (attempt + 1))
                print(f"[M2]   Retry {attempt + 1}/5 for {logical_name} after {wait_s}s ({exc})")
                time.sleep(wait_s)
        raise RuntimeError(f"Unreachable retry exit for {logical_name}")

    meta_pairs = [
        ("PASTIS/metadata.geojson", BRONZE_DIR / "metadata.geojson"),
        ("PASTIS/NORM_S2_patch.json", BRONZE_DIR / "NORM_S2_patch.json"),
    ]
    meta_recs, dl_m, reuse_m, recov_m = verify_or_recover_bronze_files(
        LAKE_ROOT, meta_pairs, fetch_member, previous_manifest=prev_manifest
    )
    gdf_all = gpd.read_file(BRONZE_DIR / "metadata.geojson")
    assert str(gdf_all.crs) == PASTIS_NATIVE_CRS, f"Unexpected CRS: {gdf_all.crs}"
    norm_s2_json = json.loads((BRONZE_DIR / "NORM_S2_patch.json").read_text())

    records = [
        {
            "ID_PATCH": int(row["ID_PATCH"]),
            "Fold": int(row["Fold"]),
            "TILE": str(row["TILE"]),
            "Parcel_Cover": float(row.get("Parcel_Cover", 0.0)),
        }
        for _, row in gdf_all.iterrows()
    ]
    selected_ids = select_stratified_random_subset(
        records, per_fold_tile=PER_FOLD_TILE, seed=SEED
    )
    patch_pairs: list[tuple[str, Path]] = []
    for pid in selected_ids:
        patch_pairs.append((f"PASTIS/DATA_S2/S2_{pid}.npy", BRONZE_DIR / "DATA_S2" / f"S2_{pid}.npy"))
        patch_pairs.append(
            (f"PASTIS/ANNOTATIONS/TARGET_{pid}.npy", BRONZE_DIR / "ANNOTATIONS" / f"TARGET_{pid}.npy")
        )

    patch_recs, dl_p, reuse_p, recov_p = verify_or_recover_bronze_files(
        LAKE_ROOT, patch_pairs, fetch_member, previous_manifest=prev_manifest
    )
    if rz is not None:
        rz.close()

    all_recs = meta_recs + patch_recs
    bronze_total_mb = round(sum(r["size_bytes"] for r in all_recs) / (1024 * 1024), 2)
    manifest_path.write_text(json.dumps({"files": all_recs}, indent=2))
    dataset_fp = compute_sha256(manifest_path)
    ingestion_sec = round(time.perf_counter() - t_s1, 2)
    print(
        f"[M2] Stage 1 Bronze: {len(all_recs)} files ({bronze_total_mb} MiB), "
        f"dl={dl_m + dl_p}, reused={reuse_m + reuse_p}, recov={recov_m + recov_p} "
        f"in {ingestion_sec}s | dataset_fp={dataset_fp[:12]}"
    )

    gdf_sub = gdf_all[gdf_all["ID_PATCH"].isin(selected_ids)].copy()
    gdf_sub["split"] = gdf_sub["Fold"].astype(int).map(assign_official_split)

    fp_s1 = compute_stage_fingerprint(
        "stage_01_audit",
        {"per_fold_tile": PER_FOLD_TILE, "seed": SEED},
        dataset_fp,
    )
    if ckpt.is_stage_valid("stage_01_audit", fp_s1):
        print("[M2] Stage 1 audit: RESUMED from verified checkpoint")
        s1_data = json.loads((CKPT_DIR / "stage_01_audit" / "audit.json").read_text())
    else:
        ckpt.mark_stage_started("stage_01_audit", fp_s1, dataset_fp)
        t0 = time.perf_counter()

        def _to_bboxes(df: gpd.GeoDataFrame) -> list[ProjectedBBox]:
            return [
                ProjectedBBox(
                    chip_id=str(int(r["ID_PATCH"])),
                    crs=PASTIS_NATIVE_CRS,
                    xmin=float(r.geometry.bounds[0]),
                    ymin=float(r.geometry.bounds[1]),
                    xmax=float(r.geometry.bounds[2]),
                    ymax=float(r.geometry.bounds[3]),
                )
                for _, r in df.iterrows()
            ]

        tr_b = _to_bboxes(gdf_sub[gdf_sub["split"] == "train"])
        va_b = _to_bboxes(gdf_sub[gdf_sub["split"] == "val"])
        te_b = _to_bboxes(gdf_sub[gdf_sub["split"] == "test"])
        audit_tv = audit_split_leakage(tr_b, va_b)
        audit_tt = audit_split_leakage(tr_b, te_b)
        audit_vt = audit_split_leakage(va_b, te_b)

        loro_audits: dict[str, dict[str, Any]] = {}
        for tile in sorted(PASTIS_TILE_UTM_CRS):
            rep = audit_split_leakage(
                _to_bboxes(gdf_sub[gdf_sub["TILE"] != tile]),
                _to_bboxes(gdf_sub[gdf_sub["TILE"] == tile]),
            )
            loro_audits[tile] = {
                "duplicate_ids": rep.duplicate_chip_ids,
                "strict_bbox_overlaps": rep.strict_bbox_overlaps,
                "min_centroid_distance_m": rep.min_centroid_distance_m,
            }

        s1_data = {
            "bronze_total_mb": bronze_total_mb,
            "ingestion_sec": ingestion_sec,
            "spatial_leakage_audit_epsg2154": {
                "train_vs_val": {
                    "duplicate_ids": audit_tv.duplicate_chip_ids,
                    "strict_bbox_overlaps": audit_tv.strict_bbox_overlaps,
                    "min_centroid_distance_m": audit_tv.min_centroid_distance_m,
                },
                "train_vs_test": {
                    "duplicate_ids": audit_tt.duplicate_chip_ids,
                    "strict_bbox_overlaps": audit_tt.strict_bbox_overlaps,
                    "min_centroid_distance_m": audit_tt.min_centroid_distance_m,
                },
                "val_vs_test": {
                    "duplicate_ids": audit_vt.duplicate_chip_ids,
                    "strict_bbox_overlaps": audit_vt.strict_bbox_overlaps,
                    "min_centroid_distance_m": audit_vt.min_centroid_distance_m,
                },
                "loro_regions": loro_audits,
            },
        }
        art = ckpt.write_json_artifact("stage_01_audit/audit.json", s1_data)
        ckpt.commit_stage("stage_01_audit", fp_s1, dataset_fp, [art], time.perf_counter() - t0)
        print("[M2] Stage 1 audit: COMMITTED")

    # ------------------------------------------------------------------
    # STAGE 2: Cloud/Shadow Screening + Array Validation + Class Audit
    # ------------------------------------------------------------------
    fp_s2 = compute_stage_fingerprint(
        "stage_02_cloud_screening",
        {"n_timesteps": N_TIMESTEPS, "max_invalid_fraction": MAX_INVALID_FRACTION},
        dataset_fp,
        code_paths=CODE_PATHS_CLOUD,
    )
    if ckpt.is_stage_valid("stage_02_cloud_screening", fp_s2):
        print("[M2] Stage 2 cloud screening: RESUMED from verified checkpoint")
        s2_meta = json.loads((CKPT_DIR / "stage_02_cloud_screening" / "summary.json").read_text())
        npz_sel = np.load(CKPT_DIR / "stage_02_cloud_screening" / "selected_s2.npz")
        npz_base = np.load(CKPT_DIR / "stage_02_cloud_screening" / "baseline_s2.npz")
        npz_msk = np.load(CKPT_DIR / "stage_02_cloud_screening" / "masks.npz")
        selected_s2 = {int(k): npz_sel[k] for k in npz_sel.files}
        baseline_s2 = {int(k): npz_base[k] for k in npz_base.files}
        masks_cache = {int(k): npz_msk[k] for k in npz_msk.files}
        patch_meta = {int(k): v for k, v in s2_meta["patch_meta"].items()}
        cloud_summary = s2_meta["cloud_summary"]
        class_counts_split = {
            k: np.asarray(v, dtype=np.int64) for k, v in s2_meta["class_counts_split"].items()
        }
        class_counts_tile = {
            k: np.asarray(v, dtype=np.int64) for k, v in s2_meta["class_counts_tile"].items()
        }
        s2_global_min = int(s2_meta["s2_global_min"])
        s2_global_max = int(s2_meta["s2_global_max"])
        b_inv = np.asarray(s2_meta["baseline_invalid_list"], dtype=np.float64)
        s_inv = np.asarray(s2_meta["selected_invalid_list"], dtype=np.float64)
        best_vis_meta = s2_meta["best_visual_meta"]
        vis_npz = np.load(CKPT_DIR / "stage_02_cloud_screening" / "visual_arrays.npz")
    else:
        ckpt.mark_stage_started("stage_02_cloud_screening", fp_s2, dataset_fp)
        t0 = time.perf_counter()
        patch_meta = {}
        selected_s2 = {}
        baseline_s2 = {}
        masks_cache = {}
        class_counts_split = {
            s: np.zeros(len(PASTIS_CLASS_NAMES), dtype=np.int64) for s in ("train", "val", "test")
        }
        class_counts_tile = {
            t: np.zeros(len(PASTIS_CLASS_NAMES), dtype=np.int64) for t in sorted(PASTIS_TILE_UTM_CRS)
        }
        baseline_invalid_list: list[float] = []
        selected_invalid_list: list[float] = []
        baseline_cloud_list: list[float] = []
        selected_cloud_list: list[float] = []
        baseline_shadow_list: list[float] = []
        selected_shadow_list: list[float] = []
        baseline_snow_list: list[float] = []
        selected_snow_list: list[float] = []
        baseline_nodata_list: list[float] = []
        selected_nodata_list: list[float] = []
        per_tile_quality: dict[str, dict[str, list[float]]] = {
            t: {"before": [], "after": []} for t in sorted(PASTIS_TILE_UTM_CRS)
        }
        frames_replaced = 0
        total_warnings = 0
        s2_global_min = 10**9
        s2_global_max = -(10**9)
        date_shift_days: list[int] = []
        best_visual_by_tile: dict[str, dict[str, Any]] = {}

        for _, row in gdf_sub.iterrows():
            pid = int(row["ID_PATCH"])
            fold = int(row["Fold"])
            tile = str(row["TILE"])
            split = str(row["split"])
            dates_s2 = _parse_dates(row["dates-S2"])

            s2_arr = np.load(BRONZE_DIR / "DATA_S2" / f"S2_{pid}.npy")
            tgt_arr = np.load(BRONZE_DIR / "ANNOTATIONS" / f"TARGET_{pid}.npy")
            sem_mask, arr_stats = validate_patch_arrays(
                s2_arr, tgt_arr, expected_n_dates=len(dates_s2)
            )
            s2_global_min = min(s2_global_min, int(arr_stats["s2_min"]))
            s2_global_max = max(s2_global_max, int(arr_stats["s2_max"]))

            counts = np.bincount(sem_mask.ravel(), minlength=len(PASTIS_CLASS_NAMES))
            class_counts_split[split] += counts
            class_counts_tile[tile] += counts

            qres = select_quality_aware_timesteps(
                s2_arr,
                dates_s2,
                n_timesteps=N_TIMESTEPS,
                max_invalid_fraction=MAX_INVALID_FRACTION,
            )
            total_warnings += len(qres.quality_warnings)

            selected_s2[pid] = s2_arr[qres.indices].copy()
            baseline_s2[pid] = s2_arr[qres.baseline_indices].copy()
            masks_cache[pid] = sem_mask.copy()
            patch_meta[pid] = {
                "fold": fold,
                "tile": tile,
                "split": split,
                "n_dates_total": len(dates_s2),
                "selected_dates": qres.iso_dates,
                "baseline_dates": qres.baseline_iso_dates,
            }

            for bq, sq in zip(qres.baseline_qualities, qres.selected_qualities, strict=True):
                baseline_invalid_list.append(bq.invalid_fraction)
                selected_invalid_list.append(sq.invalid_fraction)
                baseline_cloud_list.append(bq.cloud_fraction)
                selected_cloud_list.append(sq.cloud_fraction)
                baseline_shadow_list.append(bq.shadow_fraction)
                selected_shadow_list.append(sq.shadow_fraction)
                baseline_snow_list.append(bq.snow_fraction)
                selected_snow_list.append(sq.snow_fraction)
                baseline_nodata_list.append(bq.nodata_fraction)
                selected_nodata_list.append(sq.nodata_fraction)
                per_tile_quality[tile]["before"].append(bq.invalid_fraction)
                per_tile_quality[tile]["after"].append(sq.invalid_fraction)
                if bq.orig_index != sq.orig_index:
                    frames_replaced += 1
                    d1 = datetime.strptime(bq.iso_date, "%Y-%m-%d")
                    d2 = datetime.strptime(sq.iso_date, "%Y-%m-%d")
                    date_shift_days.append(abs((d2 - d1).days))

                improvement = bq.invalid_fraction - sq.invalid_fraction
                prev_best = best_visual_by_tile.get(tile)
                if improvement > 0.25 and (
                    prev_best is None or improvement > prev_best["improvement"]
                ):
                    full_masks = assess_pixel_quality(s2_arr)
                    best_visual_by_tile[tile] = {
                        "pid": pid,
                        "tile": tile,
                        "improvement": improvement,
                        "before_date": bq.iso_date,
                        "after_date": sq.iso_date,
                        "before_q": {
                            "cloud_fraction": bq.cloud_fraction,
                            "shadow_fraction": bq.shadow_fraction,
                            "snow_fraction": bq.snow_fraction,
                            "nodata_fraction": bq.nodata_fraction,
                            "invalid_fraction": bq.invalid_fraction,
                        },
                        "after_q": {
                            "cloud_fraction": sq.cloud_fraction,
                            "shadow_fraction": sq.shadow_fraction,
                            "snow_fraction": sq.snow_fraction,
                            "nodata_fraction": sq.nodata_fraction,
                            "invalid_fraction": sq.invalid_fraction,
                        },
                        "before_rgb": _rgb_stretch(s2_arr[bq.orig_index]),
                        "after_rgb": _rgb_stretch(s2_arr[sq.orig_index]),
                        "before_cloud": full_masks["cloud_mask"][bq.orig_index].copy(),
                        "before_shadow": full_masks["shadow_mask"][bq.orig_index].copy(),
                        "before_snow": full_masks["snow_mask"][bq.orig_index].copy(),
                        "after_cloud": full_masks["cloud_mask"][sq.orig_index].copy(),
                        "after_shadow": full_masks["shadow_mask"][sq.orig_index].copy(),
                        "after_snow": full_masks["snow_mask"][sq.orig_index].copy(),
                    }

        cs_sec = round(time.perf_counter() - t0, 2)
        b_inv = np.asarray(baseline_invalid_list, dtype=np.float64)
        s_inv = np.asarray(selected_invalid_list, dtype=np.float64)
        cloud_summary = {
            "n_patches": len(selected_ids),
            "n_timesteps_per_patch": N_TIMESTEPS,
            "total_selected_frames": len(selected_invalid_list),
            "frames_replaced_count": frames_replaced,
            "frames_replaced_pct": round(100.0 * frames_replaced / len(selected_invalid_list), 2),
            "mean_abs_date_shift_days_when_replaced": round(
                float(np.mean(date_shift_days)) if date_shift_days else 0.0, 2
            ),
            "quality_warnings_windows": total_warnings,
            "before_chronological": {
                "mean_invalid_fraction": round(float(b_inv.mean()), 4),
                "median_invalid_fraction": round(float(np.median(b_inv)), 4),
                "mean_cloud_fraction": round(float(np.mean(baseline_cloud_list)), 4),
                "mean_shadow_fraction": round(float(np.mean(baseline_shadow_list)), 4),
                "mean_snow_fraction": round(float(np.mean(baseline_snow_list)), 4),
                "mean_nodata_fraction": round(float(np.mean(baseline_nodata_list)), 4),
                "frames_gt_20pct_invalid": int((b_inv > 0.20).sum()),
                "frames_gt_20pct_invalid_pct": round(100.0 * float((b_inv > 0.20).mean()), 2),
                "frames_gt_50pct_invalid": int((b_inv > 0.50).sum()),
                "frames_gt_50pct_invalid_pct": round(100.0 * float((b_inv > 0.50).mean()), 2),
            },
            "after_quality_aware": {
                "mean_invalid_fraction": round(float(s_inv.mean()), 4),
                "median_invalid_fraction": round(float(np.median(s_inv)), 4),
                "mean_cloud_fraction": round(float(np.mean(selected_cloud_list)), 4),
                "mean_shadow_fraction": round(float(np.mean(selected_shadow_list)), 4),
                "mean_snow_fraction": round(float(np.mean(selected_snow_list)), 4),
                "mean_nodata_fraction": round(float(np.mean(selected_nodata_list)), 4),
                "frames_gt_20pct_invalid": int((s_inv > 0.20).sum()),
                "frames_gt_20pct_invalid_pct": round(100.0 * float((s_inv > 0.20).mean()), 2),
                "frames_gt_50pct_invalid": int((s_inv > 0.50).sum()),
                "frames_gt_50pct_invalid_pct": round(100.0 * float((s_inv > 0.50).mean()), 2),
            },
            "per_region_mean_invalid": {
                t: {
                    "before": round(float(np.mean(v["before"])), 4),
                    "after": round(float(np.mean(v["after"])), 4),
                }
                for t, v in per_tile_quality.items()
            },
            "elapsed_sec": cs_sec,
        }

        vis_arrays: dict[str, np.ndarray] = {}
        best_vis_meta: dict[str, Any] = {}
        for t, v in best_visual_by_tile.items():
            best_vis_meta[t] = {
                "pid": v["pid"],
                "tile": v["tile"],
                "before_date": v["before_date"],
                "after_date": v["after_date"],
                "before_q": v["before_q"],
                "after_q": v["after_q"],
            }
            for arr_k in (
                "before_rgb", "after_rgb", "before_cloud", "before_shadow",
                "before_snow", "after_cloud", "after_shadow", "after_snow",
            ):
                vis_arrays[f"{t}_{arr_k}"] = v[arr_k]

        a1 = ckpt.write_json_artifact(
            "stage_02_cloud_screening/summary.json",
            {
                "cloud_summary": cloud_summary,
                "patch_meta": {str(k): v for k, v in patch_meta.items()},
                "class_counts_split": {k: v.tolist() for k, v in class_counts_split.items()},
                "class_counts_tile": {k: v.tolist() for k, v in class_counts_tile.items()},
                "s2_global_min": s2_global_min,
                "s2_global_max": s2_global_max,
                "baseline_invalid_list": baseline_invalid_list,
                "selected_invalid_list": selected_invalid_list,
                "best_visual_meta": best_vis_meta,
            },
        )
        a2 = ckpt.write_bytes_artifact(
            "stage_02_cloud_screening/selected_s2.npz",
            _dump_npz_bytes(**{str(k): v for k, v in selected_s2.items()}),
        )
        a3 = ckpt.write_bytes_artifact(
            "stage_02_cloud_screening/baseline_s2.npz",
            _dump_npz_bytes(**{str(k): v for k, v in baseline_s2.items()}),
        )
        a4 = ckpt.write_bytes_artifact(
            "stage_02_cloud_screening/masks.npz",
            _dump_npz_bytes(**{str(k): v for k, v in masks_cache.items()}),
        )
        a5 = ckpt.write_bytes_artifact(
            "stage_02_cloud_screening/visual_arrays.npz",
            _dump_npz_bytes(**vis_arrays),
        )
        ckpt.commit_stage(
            "stage_02_cloud_screening",
            fp_s2,
            dataset_fp,
            [a1, a2, a3, a4, a5],
            cs_sec,
            summary={
                "before_mean_invalid": cloud_summary["before_chronological"]["mean_invalid_fraction"],
                "after_mean_invalid": cloud_summary["after_quality_aware"]["mean_invalid_fraction"],
            },
        )
        vis_npz = np.load(a5)
        print(
            f"[M2] Stage 2 cloud screening COMMITTED ({cs_sec}s): mean invalid "
            f"{cloud_summary['before_chronological']['mean_invalid_fraction']:.4f} -> "
            f"{cloud_summary['after_quality_aware']['mean_invalid_fraction']:.4f}"
        )

    # ------------------------------------------------------------------
    # Train-only normalization & Official split indices
    # ------------------------------------------------------------------
    train_pids = sorted([pid for pid, m in patch_meta.items() if m["split"] == "train"])
    val_pids = sorted([pid for pid, m in patch_meta.items() if m["split"] == "val"])
    test_pids = sorted([pid for pid, m in patch_meta.items() if m["split"] == "test"])

    official_norm_agg = aggregate_train_norm_s2_patch(norm_s2_json, train_folds=(1, 2, 3))
    train_norm_stats = fit_channel_normalization([selected_s2[pid] for pid in train_pids])
    baseline_train_norm_stats = fit_channel_normalization([baseline_s2[pid] for pid in train_pids])

    # Build official training matrix once (only if any candidate stage needs it)
    x_train: np.ndarray | None = None
    y_train: np.ndarray | None = None
    _, feature_names = extract_multitemporal_pixel_features(
        selected_s2[train_pids[0]], norm_stats=train_norm_stats
    )

    # ------------------------------------------------------------------
    # STAGES 3, 4, 5: Individual Checkpointed Model Candidates on Val Fold 4
    # ------------------------------------------------------------------
    val_candidates: dict[str, dict[str, Any]] = {}
    for idx, cand_name in enumerate(CANDIDATE_NAMES, start=3):
        stage_name = f"stage_0{idx}_{cand_name}"
        spec = resolve_model_spec(cand_name)
        fp_c = compute_stage_fingerprint(
            stage_name,
            {
                "model_name": cand_name,
                "spec": spec,
                "seed": SEED,
                "train_max_pixels": TRAIN_MAX_PIXELS_PER_PATCH,
                "s2_fp": fp_s2,
            },
            dataset_fp,
            code_paths=CODE_PATHS_FEAT,
        )
        if ckpt.is_stage_valid(stage_name, fp_c):
            print(f"[M2] {stage_name}: RESUMED from verified checkpoint")
            val_candidates[cand_name] = json.loads(
                (CKPT_DIR / stage_name / "metrics.json").read_text()
            )
            continue

        if x_train is None or y_train is None:
            print("[M2] Building official training matrix (Fold 1-3, Void=19 excluded)...")
            x_train, y_train, feature_names = _build_training_matrix(
                train_pids,
                selected_s2,
                masks_cache,
                train_norm_stats,
                max_pixels_per_patch=TRAIN_MAX_PIXELS_PER_PATCH,
                seed=SEED,
            )
            assert PASTIS_VOID_CLASS not in y_train
            print(
                f"[M2] Training matrix: X={x_train.shape} ({x_train.nbytes / 1e6:.1f} MB), "
                f"classes={len(np.unique(y_train))}, RAM={_ram_mb()} MiB"
            )

        ckpt.mark_stage_started(stage_name, fp_c, dataset_fp)
        print(f"[M2] Training {stage_name}...")
        t0 = time.perf_counter()
        model = _build_model_from_spec(cand_name, seed=SEED)
        model.fit(x_train, y_train)
        train_sec = round(time.perf_counter() - t0, 2)

        val_metrics, _, _, _ = _evaluate_model_on_patches(
            model, val_pids, selected_s2, masks_cache, train_norm_stats
        )
        model_bytes = _dump_joblib_bytes(model)
        cand_record = {
            "model_name": cand_name,
            "model_spec": spec,
            "train_sec": train_sec,
            "model_size_mb": round(len(model_bytes) / (1024 * 1024), 2),
            "ram_rss_mb": _ram_mb(),
            "val_metrics": val_metrics,
        }
        a_mod = ckpt.write_bytes_artifact(f"{stage_name}/model.joblib", model_bytes)
        a_met = ckpt.write_json_artifact(f"{stage_name}/metrics.json", cand_record)
        ckpt.commit_stage(
            stage_name,
            fp_c,
            dataset_fp,
            [a_mod, a_met],
            time.perf_counter() - t0,
            summary={
                "val_miou": val_metrics["macro_miou"],
                "val_f1": val_metrics["macro_f1"],
                "val_acc": val_metrics["overall_pixel_accuracy"],
            },
        )
        val_candidates[cand_name] = cand_record
        print(
            f"[M2]   {cand_name} COMMITTED: Val mIoU={val_metrics['macro_miou']:.4f}, "
            f"F1={val_metrics['macro_f1']:.4f}, Acc={val_metrics['overall_pixel_accuracy']:.4f}, "
            f"train={train_sec}s, infer={val_metrics['inference_sec']}s, "
            f"size={cand_record['model_size_mb']} MB"
        )
        del model, model_bytes
        gc.collect()

    del x_train, y_train
    gc.collect()

    # Canonical winner selection strictly on Validation Fold 4
    winner_name = select_validation_winner(val_candidates)
    winner_idx = CANDIDATE_NAMES.index(winner_name) + 3
    winner_stage = f"stage_0{winner_idx}_{winner_name}"
    winner_spec = resolve_model_spec(winner_name)
    print(f"[M2] Selected validation winner on Fold 4: {winner_name} (family={winner_spec['family']})")

    # ------------------------------------------------------------------
    # STAGE 6: Controlled Cloud-Screening Ablation (Val Fold 4) + Single Test Eval (Fold 5)
    # ------------------------------------------------------------------
    fp_s6 = compute_stage_fingerprint(
        "stage_06_ablation_and_test",
        {
            "winner_name": winner_name,
            "winner_spec": winner_spec,
            "seed": SEED,
            "s2_fp": fp_s2,
        },
        dataset_fp,
        code_paths=CODE_PATHS_FEAT,
    )
    if ckpt.is_stage_valid("stage_06_ablation_and_test", fp_s6):
        print("[M2] Stage 6 ablation & Test Fold 5: RESUMED from verified checkpoint")
        s6_data = json.loads((CKPT_DIR / "stage_06_ablation_and_test" / "results.json").read_text())
        ablation_val_metrics = s6_data["ablation_val_metrics"]
        test_metrics = s6_data["test_metrics"]
        top_20_features = s6_data["top_20_features"]
        test_cm = np.load(CKPT_DIR / "stage_06_ablation_and_test" / "test_cm.npy")
        tp_npz = np.load(CKPT_DIR / "stage_06_ablation_and_test" / "test_preds.npz")
        test_preds = {int(k): tp_npz[k] for k in tp_npz.files}
    else:
        ckpt.mark_stage_started("stage_06_ablation_and_test", fp_s6, dataset_fp)
        t0 = time.perf_counter()

        # 6a. Cloud-screening ablation using the ACTUAL winning model family/spec
        print(f"[M2] Running Val Fold 4 cloud-screening ablation using {winner_name}...")
        x_tr_b, y_tr_b, _ = _build_training_matrix(
            train_pids,
            baseline_s2,
            masks_cache,
            baseline_train_norm_stats,
            max_pixels_per_patch=TRAIN_MAX_PIXELS_PER_PATCH,
            seed=SEED,
        )
        ablation_model = _build_model_from_spec(winner_name, seed=SEED)
        ablation_model.fit(x_tr_b, y_tr_b)
        ablation_val_metrics, _, _, _ = _evaluate_model_on_patches(
            ablation_model, val_pids, baseline_s2, masks_cache, baseline_train_norm_stats
        )
        print(
            f"[M2]   Ablation Val (chronological T=6, {winner_name}): "
            f"mIoU={ablation_val_metrics['macro_miou']:.4f}, F1={ablation_val_metrics['macro_f1']:.4f}, "
            f"Acc={ablation_val_metrics['overall_pixel_accuracy']:.4f}"
        )
        del x_tr_b, y_tr_b, ablation_model
        gc.collect()

        # 6b. Evaluate serialized frozen winner ONCE on Official Held-Out Test (Fold 5)
        winner_model = joblib.load(CKPT_DIR / winner_stage / "model.joblib")
        test_metrics, test_cm, _, test_preds = _evaluate_model_on_patches(
            winner_model, test_pids, selected_s2, masks_cache, train_norm_stats, store_preds=True
        )
        if hasattr(winner_model, "booster_"):
            raw_imp = winner_model.booster_.feature_importance(importance_type="gain")
        else:
            raw_imp = winner_model.feature_importances_
        imp_pairs = sorted(
            zip(feature_names, [float(v) for v in raw_imp], strict=True),
            key=lambda x: -x[1],
        )
        top_20_features = [{"feature": k, "importance": round(v, 4)} for k, v in imp_pairs[:20]]
        del winner_model
        gc.collect()

        a_res = ckpt.write_json_artifact(
            "stage_06_ablation_and_test/results.json",
            {
                "winner_name": winner_name,
                "ablation_val_metrics": ablation_val_metrics,
                "test_metrics": test_metrics,
                "top_20_features": top_20_features,
            },
        )
        buf_cm = io.BytesIO()
        np.save(buf_cm, test_cm)
        a_cm = ckpt.write_bytes_artifact("stage_06_ablation_and_test/test_cm.npy", buf_cm.getvalue())
        a_pr = ckpt.write_bytes_artifact(
            "stage_06_ablation_and_test/test_preds.npz",
            _dump_npz_bytes(**{str(k): v for k, v in test_preds.items()}),
        )
        ckpt.commit_stage(
            "stage_06_ablation_and_test",
            fp_s6,
            dataset_fp,
            [a_res, a_cm, a_pr],
            time.perf_counter() - t0,
            summary={
                "test_miou": test_metrics["macro_miou"],
                "test_f1": test_metrics["macro_f1"],
                "test_acc": test_metrics["overall_pixel_accuracy"],
            },
        )
        print(
            f"[M2]   OFFICIAL TEST (Fold 5, {winner_name}) COMMITTED: "
            f"mIoU={test_metrics['macro_miou']:.4f}, F1={test_metrics['macro_f1']:.4f}, "
            f"Acc={test_metrics['overall_pixel_accuracy']:.4f}"
        )

    del baseline_s2
    gc.collect()

    # ------------------------------------------------------------------
    # STAGE 7: 4 Independent Checkpointed Leave-One-Region-Out (LORO) Folds
    # ------------------------------------------------------------------
    loro_results: dict[str, Any] = {}
    loro_agg_cm = np.zeros((NUM_SUPERVISED_CLASSES, NUM_SUPERVISED_CLASSES), dtype=np.int64)

    for held_out_tile in sorted(PASTIS_TILE_UTM_CRS):
        stage_name = f"stage_07_loro_{held_out_tile}"
        fp_l = compute_stage_fingerprint(
            stage_name,
            {
                "held_out_tile": held_out_tile,
                "winner_name": winner_name,
                "winner_spec": winner_spec,
                "loro_max_pixels": LORO_MAX_PIXELS_PER_PATCH,
                "seed": SEED,
                "s2_fp": fp_s2,
            },
            dataset_fp,
            code_paths=CODE_PATHS_FEAT,
        )
        if ckpt.is_stage_valid(stage_name, fp_l):
            print(f"[M2] {stage_name}: RESUMED from verified checkpoint")
            loro_results[held_out_tile] = json.loads(
                (CKPT_DIR / stage_name / "metrics.json").read_text()
            )
            loro_agg_cm += np.load(CKPT_DIR / stage_name / "cm.npy")
            continue

        ckpt.mark_stage_started(stage_name, fp_l, dataset_fp)
        t0 = time.perf_counter()
        loro_train_pids = sorted(
            [
                pid
                for pid, m in patch_meta.items()
                if assign_loro_split(m["tile"], held_out_tile) == "train"
            ]
        )
        loro_test_pids = sorted(
            [
                pid
                for pid, m in patch_meta.items()
                if assign_loro_split(m["tile"], held_out_tile) == "test"
            ]
        )
        loro_norm = fit_channel_normalization([selected_s2[pid] for pid in loro_train_pids])
        x_tr_l, y_tr_l, _ = _build_training_matrix(
            loro_train_pids,
            selected_s2,
            masks_cache,
            loro_norm,
            max_pixels_per_patch=LORO_MAX_PIXELS_PER_PATCH,
            seed=SEED,
        )
        loro_model = _build_model_from_spec(winner_name, seed=SEED)
        loro_model.fit(x_tr_l, y_tr_l)
        loro_train_sec = round(time.perf_counter() - t0, 2)

        l_metrics, l_cm, _, _ = _evaluate_model_on_patches(
            loro_model, loro_test_pids, selected_s2, masks_cache, loro_norm
        )
        loro_agg_cm += l_cm
        rec = {
            "held_out_tile": held_out_tile,
            "model_name": winner_name,
            "train_patches": len(loro_train_pids),
            "test_patches": len(loro_test_pids),
            "train_pixels": int(len(y_tr_l)),
            "train_sec": loro_train_sec,
            "metrics": l_metrics,
        }
        a_mod = ckpt.write_bytes_artifact(f"{stage_name}/model.joblib", _dump_joblib_bytes(loro_model))
        a_met = ckpt.write_json_artifact(f"{stage_name}/metrics.json", rec)
        buf_cm = io.BytesIO()
        np.save(buf_cm, l_cm)
        a_cm = ckpt.write_bytes_artifact(f"{stage_name}/cm.npy", buf_cm.getvalue())
        ckpt.commit_stage(
            stage_name,
            fp_l,
            dataset_fp,
            [a_mod, a_met, a_cm],
            time.perf_counter() - t0,
            summary={
                "loro_miou": l_metrics["macro_miou"],
                "loro_f1": l_metrics["macro_f1"],
                "loro_acc": l_metrics["overall_pixel_accuracy"],
            },
        )
        loro_results[held_out_tile] = rec
        print(
            f"[M2]   {stage_name} ({winner_name}) COMMITTED: mIoU={l_metrics['macro_miou']:.4f}, "
            f"F1={l_metrics['macro_f1']:.4f}, Acc={l_metrics['overall_pixel_accuracy']:.4f} "
            f"(train={loro_train_sec}s)"
        )
        del x_tr_l, y_tr_l, loro_model
        gc.collect()

    loro_agg_summary = summarize_confusion_matrix(loro_agg_cm, PASTIS_SUPERVISED_CLASS_NAMES)
    loro_mious = [v["metrics"]["macro_miou"] for v in loro_results.values()]
    loro_f1s = [v["metrics"]["macro_f1"] for v in loro_results.values()]
    loro_accs = [v["metrics"]["overall_pixel_accuracy"] for v in loro_results.values()]
    loro_aggregate = {
        "aggregate_overall_pixel_accuracy": loro_agg_summary.overall_pixel_accuracy,
        "aggregate_macro_miou": loro_agg_summary.macro_miou,
        "aggregate_macro_f1": loro_agg_summary.macro_f1,
        "aggregate_per_class_iou": loro_agg_summary.per_class_iou,
        "aggregate_per_class_f1": loro_agg_summary.per_class_f1,
        "region_mean_miou": round(float(np.mean(loro_mious)), 4),
        "region_std_miou": round(float(np.std(loro_mious)), 4),
        "region_mean_f1": round(float(np.mean(loro_f1s)), 4),
        "region_mean_accuracy": round(float(np.mean(loro_accs)), 4),
    }
    print(
        f"[M2] LORO Aggregate: mIoU={loro_aggregate['aggregate_macro_miou']:.4f} "
        f"(region mean={loro_aggregate['region_mean_miou']:.4f} +/- {loro_aggregate['region_std_miou']:.4f}), "
        f"F1={loro_aggregate['aggregate_macro_f1']:.4f}, "
        f"Acc={loro_aggregate['aggregate_overall_pixel_accuracy']:.4f}"
    )

    # ------------------------------------------------------------------
    # STAGE 8: Publication-Quality Figures & Final Results JSON
    # ------------------------------------------------------------------
    print("[M2] Stage 8: Generating scientific visualizations...")
    tiles_sorted = sorted(PASTIS_TILE_UTM_CRS)

    # Figure 1: Cloud screening Before vs After
    tiles_with_vis = [t for t in tiles_sorted if t in best_vis_meta]
    if tiles_with_vis:
        fig, axes = plt.subplots(len(tiles_with_vis), 4, figsize=(16, 3.8 * len(tiles_with_vis)))
        if len(tiles_with_vis) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, tile in enumerate(tiles_with_vis):
            vm = best_vis_meta[tile]
            bq = vm["before_q"]
            sq = vm["after_q"]

            def _overlay(rgb: np.ndarray, cld: np.ndarray, shd: np.ndarray, snw: np.ndarray) -> np.ndarray:
                out = rgb.copy()
                out[cld] = 0.35 * out[cld] + 0.65 * np.array([1.0, 0.2, 0.2], dtype=np.float32)
                out[shd] = 0.35 * out[shd] + 0.65 * np.array([0.2, 0.4, 1.0], dtype=np.float32)
                out[snw] = 0.35 * out[snw] + 0.65 * np.array([0.0, 0.9, 0.9], dtype=np.float32)
                return np.clip(out, 0.0, 1.0)

            b_rgb = vis_npz[f"{tile}_before_rgb"]
            a_rgb = vis_npz[f"{tile}_after_rgb"]
            axes[r_idx, 0].imshow(b_rgb)
            axes[r_idx, 0].set_title(
                f"BEFORE (Quantile)\n{tile} | Patch {vm['pid']} | {vm['before_date']}", fontsize=9
            )
            axes[r_idx, 1].imshow(
                _overlay(
                    b_rgb,
                    vis_npz[f"{tile}_before_cloud"],
                    vis_npz[f"{tile}_before_shadow"],
                    vis_npz[f"{tile}_before_snow"],
                )
            )
            axes[r_idx, 1].set_title(
                f"Detected Quality Mask\nCloud={bq['cloud_fraction']:.0%} "
                f"Shd={bq['shadow_fraction']:.0%} Inv={bq['invalid_fraction']:.0%}",
                fontsize=9,
            )
            axes[r_idx, 2].imshow(a_rgb)
            axes[r_idx, 2].set_title(
                f"AFTER (Quality-Aware)\n{tile} | Patch {vm['pid']} | {vm['after_date']}", fontsize=9
            )
            axes[r_idx, 3].imshow(
                _overlay(
                    a_rgb,
                    vis_npz[f"{tile}_after_cloud"],
                    vis_npz[f"{tile}_after_shadow"],
                    vis_npz[f"{tile}_after_snow"],
                )
            )
            axes[r_idx, 3].set_title(
                f"After Quality Mask\nCloud={sq['cloud_fraction']:.0%} "
                f"Shd={sq['shadow_fraction']:.0%} Inv={sq['invalid_fraction']:.0%}",
                fontsize=9,
            )
            for c_idx in range(4):
                axes[r_idx, c_idx].axis("off")

        fig.suptitle(
            "PASTIS 10-Band Sentinel-2 Observation Quality Screening: Before vs. After "
            "(Red=Cloud, Blue=Shadow, Cyan=Snow)",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(OUTPUT_DIR / "cloud_screening_before_after.png", dpi=150)
        plt.close(fig)

    # Figure 2: Cloud Screening Quantitative Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bins = np.linspace(0.0, 1.0, 21)
    ax1.hist(b_inv * 100.0, bins=bins * 100.0, alpha=0.55, label="Before: Chronological Quantile", color="#d95f02")
    ax1.hist(s_inv * 100.0, bins=bins * 100.0, alpha=0.70, label="After: Quality-Aware Selection", color="#1b9e77")
    ax1.axvline(20.0, color="#444444", linestyle="--", linewidth=1.2, label="20% Quality Threshold")
    ax1.set_xlabel("Invalid (Cloud + Shadow + Snow + Nodata) Pixel Fraction (%)")
    ax1.set_ylabel(f"Number of Selected Acquisitions (Total = {len(s_inv):,})")
    ax1.set_title("Selected Acquisition Contamination Distribution")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    x_pos = np.arange(len(tiles_sorted))
    before_means = [cloud_summary["per_region_mean_invalid"][t]["before"] * 100.0 for t in tiles_sorted]
    after_means = [cloud_summary["per_region_mean_invalid"][t]["after"] * 100.0 for t in tiles_sorted]
    ax2.bar(x_pos - 0.18, before_means, width=0.35, label="Before (Quantile)", color="#d95f02")
    ax2.bar(x_pos + 0.18, after_means, width=0.35, label="After (Quality-Aware)", color="#1b9e77")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tiles_sorted)
    ax2.set_ylim(0.0, max(before_means) + 6.0)
    ax2.set_ylabel("Mean Invalid Pixel Fraction (%)")
    ax2.set_title("Mean Invalid Fraction by French Sentinel-2 Region")
    ax2.legend(loc="upper center", ncol=2, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    for i, (bv, av) in enumerate(zip(before_means, after_means, strict=True)):
        ax2.text(i - 0.18, bv + 0.5, f"{bv:.1f}%", ha="center", va="bottom", fontsize=8)
        ax2.text(i + 0.18, av + 0.5, f"{av:.1f}%", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cloud_screening_summary.png", dpi=150)
    plt.close(fig)

    # Figure 3: Class Imbalance Audit
    total_counts = class_counts_split["train"] + class_counts_split["val"] + class_counts_split["test"]
    total_px = float(total_counts.sum())
    pct_all = 100.0 * total_counts / total_px

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.2, 1.0]})
    y_idx = np.arange(len(PASTIS_CLASS_NAMES))
    bar_colors = ["#999999" if i == PASTIS_VOID_CLASS else "#2b8cbe" for i in range(len(PASTIS_CLASS_NAMES))]
    ax1.barh(y_idx, pct_all, color=bar_colors)
    ax1.set_xscale("log")
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels([f"{i}: {n}" for i, n in enumerate(PASTIS_CLASS_NAMES)], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel(f"Pixel Prevalence (% of {total_px / 1e6:.2f}M pixels, log scale)")
    ax1.set_title(f"PASTIS {len(selected_ids)}-Patch Class Imbalance (Void=19 Excluded from Training/Eval)")
    ax1.grid(axis="x", alpha=0.25)
    for i, v in enumerate(pct_all):
        ax1.text(max(v, 0.005) * 1.12, i, f"{v:.2f}%", va="center", fontsize=7.5)

    reg_mat = np.zeros((NUM_SUPERVISED_CLASSES, len(tiles_sorted)), dtype=np.float64)
    for c_i, tile in enumerate(tiles_sorted):
        non_void_sum = float(class_counts_tile[tile][:NUM_SUPERVISED_CLASSES].sum())
        reg_mat[:, c_i] = 100.0 * class_counts_tile[tile][:NUM_SUPERVISED_CLASSES] / max(1.0, non_void_sum)
    im = ax2.imshow(reg_mat, aspect="auto", cmap="YlGnBu")
    ax2.set_xticks(np.arange(len(tiles_sorted)))
    ax2.set_xticklabels(tiles_sorted)
    ax2.set_yticks(np.arange(NUM_SUPERVISED_CLASSES))
    ax2.set_yticklabels(PASTIS_SUPERVISED_CLASS_NAMES, fontsize=7.5)
    ax2.set_title("Regional Non-Void Class Share (%)")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="% of non-void pixels")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_imbalance_audit.png", dpi=150)
    plt.close(fig)

    # Figure 4: Confusion Matrices (Official Test vs LORO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.2))
    for ax, cm_arr, title in [
        (ax1, test_cm, f"Official Held-Out Test (Fold 5) — {winner_name}\nmIoU={test_metrics['macro_miou']:.4f}, Acc={test_metrics['overall_pixel_accuracy']:.4f}"),
        (ax2, loro_agg_cm, f"Aggregate 4-Fold LORO (Unseen Regions) — {winner_name}\nmIoU={loro_aggregate['aggregate_macro_miou']:.4f}, Acc={loro_aggregate['aggregate_overall_pixel_accuracy']:.4f}"),
    ]:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm_arr.astype(np.float64), np.maximum(row_sums, 1.0))
        im = ax.imshow(norm_cm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_xticks(np.arange(NUM_SUPERVISED_CLASSES))
        ax.set_yticks(np.arange(NUM_SUPERVISED_CLASSES))
        short_labels = [f"{i}:{n[:10]}" for i, n in enumerate(PASTIS_SUPERVISED_CLASS_NAMES)]
        ax.set_xticklabels(short_labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(short_labels, fontsize=7)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Reference Class")
        ax.set_title(title, fontsize=10, fontweight="bold")
        for r in range(NUM_SUPERVISED_CLASSES):
            val = norm_cm[r, r]
            if row_sums[r, 0] > 0:
                ax.text(r, r, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="white" if val > 0.5 else "black")
    fig.colorbar(im, ax=[ax1, ax2], fraction=0.025, pad=0.02, label="Row-Normalized Recall")
    plt.savefig(OUTPUT_DIR / "confusion_matrices_test_vs_loro.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Crop Prediction Maps on 4 Held-Out Test Fold 5 Patches
    cmap_pastis = mcolors.ListedColormap(PASTIS_COLORS)
    norm_pastis = mcolors.BoundaryNorm(np.arange(len(PASTIS_COLORS) + 1) - 0.5, len(PASTIS_COLORS))
    rep_test_pids = [
        max([pid for pid in test_pids if patch_meta[pid]["tile"] == tile], key=lambda p: len(np.unique(masks_cache[p])))
        for tile in tiles_sorted
    ]
    fig, axes = plt.subplots(len(rep_test_pids), 4, figsize=(16, 3.8 * len(rep_test_pids)))
    for r_idx, pid in enumerate(rep_test_pids):
        tile = patch_meta[pid]["tile"]
        rgb_peak = _rgb_stretch(selected_s2[pid][3])
        gt = masks_cache[pid]
        pred = test_preds[pid].copy()
        valid = gt != PASTIS_VOID_CLASS
        pred_masked = np.where(valid, pred, PASTIS_VOID_CLASS)
        err_map = np.zeros((128, 128, 3), dtype=np.float32)
        err_map[~valid] = [0.85, 0.85, 0.85]
        err_map[valid & (pred == gt)] = [0.20, 0.72, 0.35]
        err_map[valid & (pred != gt)] = [0.88, 0.22, 0.22]
        p_acc = float((pred[valid] == gt[valid]).mean()) if valid.any() else 0.0

        axes[r_idx, 0].imshow(rgb_peak)
        axes[r_idx, 0].set_title(f"Observed S2 RGB ({tile})\nTest Patch {pid} | {patch_meta[pid]['selected_dates'][3]}", fontsize=9)
        axes[r_idx, 1].imshow(gt, cmap=cmap_pastis, norm=norm_pastis)
        axes[r_idx, 1].set_title("Reference Crop Labels\n(Gray = Void Class 19)", fontsize=9)
        axes[r_idx, 2].imshow(pred_masked, cmap=cmap_pastis, norm=norm_pastis)
        axes[r_idx, 2].set_title(f"AI-Estimated ({winner_name})\n(Void Masked)", fontsize=9)
        axes[r_idx, 3].imshow(err_map)
        axes[r_idx, 3].set_title(f"Spatial Error Map\nPixel Acc = {p_acc:.1%} (Green=OK, Red=Err)", fontsize=9)
        for c_idx in range(4):
            axes[r_idx, c_idx].axis("off")

    fig.suptitle(
        "Official Held-Out Test (Fold 5) Crop Mapping — Observed RGB, Reference, AI-Estimated & Error",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUTPUT_DIR / "crop_prediction_maps_test.png", dpi=150)
    plt.close(fig)

    # Figure 6: Top-15 Feature Importance & Official vs LORO Generalization Gap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    top15 = top_20_features[:15]
    ax1.barh(np.arange(len(top15)), [d["importance"] for d in top15], color="#2b8cbe")
    ax1.set_yticks(np.arange(len(top15)))
    ax1.set_yticklabels([d["feature"] for d in top15], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Feature Importance")
    ax1.set_title(f"Top-15 Multitemporal Spectral Features ({winner_name})")
    ax1.grid(axis="x", alpha=0.25)

    eval_labels = ["Val\n(Fold 4)", "Test\n(Fold 5)", "LORO\nt30uxv", "LORO\nt31tfj", "LORO\nt31tfm", "LORO\nt32ulu", "LORO\nAgg"]
    miou_vals = [
        val_candidates[winner_name]["val_metrics"]["macro_miou"],
        test_metrics["macro_miou"],
        loro_results["t30uxv"]["metrics"]["macro_miou"],
        loro_results["t31tfj"]["metrics"]["macro_miou"],
        loro_results["t31tfm"]["metrics"]["macro_miou"],
        loro_results["t32ulu"]["metrics"]["macro_miou"],
        loro_aggregate["aggregate_macro_miou"],
    ]
    f1_vals = [
        val_candidates[winner_name]["val_metrics"]["macro_f1"],
        test_metrics["macro_f1"],
        loro_results["t30uxv"]["metrics"]["macro_f1"],
        loro_results["t31tfj"]["metrics"]["macro_f1"],
        loro_results["t31tfm"]["metrics"]["macro_f1"],
        loro_results["t32ulu"]["metrics"]["macro_f1"],
        loro_aggregate["aggregate_macro_f1"],
    ]
    x_e = np.arange(len(eval_labels))
    ax2.bar(x_e - 0.18, miou_vals, width=0.35, label="Macro mIoU", color="#1b9e77")
    ax2.bar(x_e + 0.18, f1_vals, width=0.35, label="Macro F1", color="#7570b3")
    ax2.set_xticks(x_e)
    ax2.set_xticklabels(eval_labels, fontsize=8.5)
    ax2.set_ylim(0.0, max(max(miou_vals), max(f1_vals)) + 0.15)
    ax2.set_ylabel("Score")
    ax2.set_title("Official In-Region Splits vs. Unseen-Region (LORO) Generalization")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    for i, (mv, fv) in enumerate(zip(miou_vals, f1_vals, strict=True)):
        ax2.text(i - 0.18, mv + 0.01, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(i + 0.18, fv + 0.01, f"{fv:.2f}", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance_and_generalization.png", dpi=150)
    plt.close(fig)

    total_elapsed = round(time.perf_counter() - run_t0, 2)
    results = {
        "experiment_id": "exp004-m2-cloud-screening-ml-baseline",
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 2),
            "peak_rss_mb": _ram_mb(),
            "lightgbm_version": lgb.__version__,
            "numpy_version": np.__version__,
        },
        "dataset": {
            "name": "PASTIS",
            "doi": PASTIS_DOI,
            "license": PASTIS_LICENSE,
            "archive_md5": PASTIS_ARCHIVE_MD5,
            "native_crs": PASTIS_NATIVE_CRS,
            "dataset_fingerprint_sha256": dataset_fp,
            "sampling_method": f"stratified_random_per_fold_tile={PER_FOLD_TILE}_seed={SEED}",
            "n_patches": len(selected_ids),
            "splits": {"train": len(train_pids), "val": len(val_pids), "test": len(test_pids)},
            "bronze_total_mb": bronze_total_mb,
            "ingestion_sec": ingestion_sec,
            "s2_band_order": list(PASTIS_BAND_NAMES_TERRAMIND),
            "spectral_indices": list(SPECTRAL_INDEX_NAMES),
            "s2_dn_min": s2_global_min,
            "s2_dn_max": s2_global_max,
            "void_class_index": PASTIS_VOID_CLASS,
            "void_excluded_from_train_and_eval": True,
            "class_distribution_pct": {
                name: round(float(pct_all[i]), 4) for i, name in enumerate(PASTIS_CLASS_NAMES)
            },
            "train_only_norm_fitted_reflectance": train_norm_stats.to_dict(),
            "official_norm_s2_patch_train_folds_dn": official_norm_agg,
        },
        "spatial_leakage_audit_epsg2154": s1_data["spatial_leakage_audit_epsg2154"],
        "cloud_screening": cloud_summary,
        "model_selection_val_fold4": {
            "n_features": len(feature_names),
            "train_sampled_pixels": int(len(train_pids) * TRAIN_MAX_PIXELS_PER_PATCH),
            "candidates": val_candidates,
            "selected_winner": winner_name,
            "selected_winner_spec": winner_spec,
            "cloud_screening_ablation_val_fold4": {
                "winner_model_used": winner_name,
                "chronological_quantile_t6": ablation_val_metrics,
                "quality_aware_t6": val_candidates[winner_name]["val_metrics"],
            },
        },
        "official_test_fold5": {
            "model": winner_name,
            "metrics": test_metrics,
            "confusion_matrix_counts": test_cm.tolist(),
            "top_20_features": top_20_features,
        },
        "loro_evaluation": {
            "model": winner_name,
            "per_region": loro_results,
            "aggregate": loro_aggregate,
            "aggregate_confusion_matrix_counts": loro_agg_cm.tolist(),
        },
        "checkpoint_manifest_path": str(CKPT_DIR / "stage_manifest.json"),
        "total_runtime_sec": total_elapsed,
    }

    (OUTPUT_DIR / "m2_baseline_results.json").write_text(json.dumps(results, indent=2))
    (OUTPUT_DIR / "stage_manifest.json").write_text(ckpt.manifest_path.read_text())
    print(f"[M2] ALL STAGES COMPLETE in {total_elapsed}s. Outputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
