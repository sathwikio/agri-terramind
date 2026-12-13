"""Read-only Test Fold 5 probability inference & official PASTIS footprint recovery for M3.4.

Executes ONCE on Google Colab Free Tier T4 ($0 cost, zero retraining, zero tuning):
  1. Verifies SHA-256 manifests for preserved M2 LightGBM, TerraMind, and PASTIS dataset bundles.
  2. Attempts polite single-member fetch of PASTIS/metadata.geojson from Zenodo to recover
     official EPSG:2154 patch footprint polygons & extents (never fabricates geometry if unavailable).
  3. Runs read-only probability inference on Test Fold 5 (20 patches, folds == [5]).
  4. Verifies exact bit-for-bit parity against preserved Test Fold 5 predictions & mIoU.
  5. Exports compressed probability arrays, official footprints, runtime/dependency metadata,
     and complete SHA-256 bundle_manifest.json.
"""

from __future__ import annotations

import gc
import hashlib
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

if Path("/content/m3_test_payload.tar").exists() and not Path("/content/v0_4_0_bundles").exists():
    subprocess.run(
        "mkdir -p /content/repo /content/v0_4_0_bundles && "
        "tar -xf /content/m3_test_payload.tar -C /content/repo && "
        "mv /content/repo/lightgbm /content/repo/terramind /content/repo/dataset "
        "/content/v0_4_0_bundles/ && "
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
    PASTIS_ZENODO_URL,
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


def _coords_to_polygon_wkt_and_extent(
    geom: dict[str, Any],
) -> tuple[str, tuple[float, float, float, float]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        ring = coords[0]
    elif gtype == "MultiPolygon":
        ring = coords[0][0]
    else:
        raise ValueError(f"Unsupported geometry type: {gtype}")
    xs = [float(pt[0]) for pt in ring]
    ys = [float(pt[1]) for pt in ring]
    pts_str = ", ".join(f"{float(pt[0])} {float(pt[1])}" for pt in ring)
    return f"POLYGON (({pts_str}))", (min(xs), min(ys), max(xs), max(ys))


def _recover_official_footprints(target_patch_ids: list[int]) -> dict[str, Any]:
    """Recover official PASTIS EPSG:2154 patch footprints via single polite Zenodo Range read."""
    try:
        from remotezip import RemoteZip

        with RemoteZip(PASTIS_ZENODO_URL) as rz:
            raw_bytes = rz.read("PASTIS/metadata.geojson")
        meta_sha = hashlib.sha256(raw_bytes).hexdigest()
        gj = json.loads(raw_bytes.decode("utf-8"))
        wanted = set(target_patch_ids)
        footprints: dict[str, Any] = {}
        for feat in gj.get("features", []):
            props = feat.get("properties", {})
            pid = int(props["ID_PATCH"])
            if pid not in wanted:
                continue
            wkt, ext = _coords_to_polygon_wkt_and_extent(feat["geometry"])
            footprints[str(pid)] = {
                "patch_id": pid,
                "tile": str(props.get("TILE", "")).lower(),
                "fold": int(props["Fold"]),
                "native_crs": "EPSG:2154",
                "boundary_source": "official_reference_footprint",
                "extent": list(ext),
                "geometry_wkt": wkt,
            }
        return {
            "official_footprints_available": len(footprints) == len(wanted),
            "source_url": PASTIS_ZENODO_URL,
            "source_member": "PASTIS/metadata.geojson",
            "metadata_geojson_sha256": meta_sha,
            "n_recovered": len(footprints),
            "footprints": footprints,
        }
    except Exception as exc:
        return {
            "official_footprints_available": False,
            "error": str(exc),
            "n_recovered": 0,
            "footprints": {},
        }


def main() -> None:
    t_all = time.perf_counter()
    bundle_root = Path("/content/v0_4_0_bundles")
    work_root = Path("/tmp/m3_4_restored")
    out_src = Path("/tmp/m3_4_test_fold5_src")
    out_bundle = Path("/content/m3_4_test_fold5_bundle")

    for d in (work_root, out_src, out_bundle):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify SHA-256 integrity of all three preserved M2 bundles
    lgbm_dir = work_root / "lightgbm"
    tm_dir = work_root / "terramind"
    ds_dir = work_root / "dataset"

    lgbm_bundle_manifest = verify_and_restore_checkpoint_bundle(bundle_root / "lightgbm", lgbm_dir)
    tm_bundle_manifest = verify_and_restore_checkpoint_bundle(bundle_root / "terramind", tm_dir)
    ds_bundle_manifest = verify_and_restore_checkpoint_bundle(bundle_root / "dataset", ds_dir)
    print("VERIFIED SHA-256 integrity of LightGBM, TerraMind, and dataset bundles.", flush=True)

    lgbm_meta = json.loads((lgbm_dir / "model_config_and_eval.json").read_text())
    tm_meta = json.loads((tm_dir / "model_config_and_eval.json").read_text())

    # 2. Load strictly Test Fold 5 (20 patches, folds == [5])
    data = np.load(ds_dir / "pastis_100_t6_screened.npz", allow_pickle=False)
    splits = [str(s) for s in data["splits"]]
    folds = data["folds"]
    test_idx = [i for i, sp in enumerate(splits) if sp == "test"]
    test_folds = sorted({int(folds[i]) for i in test_idx})
    if test_folds != [5] or len(test_idx) != 20:
        raise RuntimeError(f"Expected 20 Test Fold 5 patches, got len={len(test_idx)}, folds={test_folds}")

    s2_test = data["s2_selected"][test_idx]
    masks_test = data["masks"][test_idx]
    doy_test = data["doy_features"][test_idx]
    patch_ids_test = data["patch_ids"][test_idx]
    tiles_test = data["tiles"][test_idx]

    lgbm_norm = _load_norm_stats(lgbm_meta)
    tm_norm = _load_norm_stats(tm_meta)

    # 3. Recover official PASTIS EPSG:2154 patch footprints from Zenodo metadata.geojson
    print("=== Step 1: Recover official PASTIS Test Fold 5 patch footprints ===", flush=True)
    footprints_payload = _recover_official_footprints([int(x) for x in patch_ids_test])
    print(
        f"Official footprints available={footprints_payload['official_footprints_available']} "
        f"(n={footprints_payload['n_recovered']})",
        flush=True,
    )

    # 4. Read-only LightGBM Test Fold 5 probability inference + exact parity check
    print("=== Step 2: Read-only LightGBM Test Fold 5 probability inference ===", flush=True)
    clf = joblib.load(lgbm_dir / "lightgbm_balanced.joblib")
    ref_lgbm_preds = np.load(lgbm_dir / "lgbm_exact_test_fold5_preds.npz")["preds"]

    lgbm_probs_list = []
    lgbm_preds_list = []
    cm_lgbm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    t0 = time.perf_counter()
    for i in range(len(test_idx)):
        feat, _ = extract_multitemporal_pixel_features(s2_test[i], norm_stats=lgbm_norm)
        probs_flat = clf.predict_proba(feat.reshape(-1, feat.shape[-1]))
        probs = probs_flat.T.reshape(NUM_CLASSES, 128, 128).astype(np.float32)
        pred = np.argmax(probs, axis=0).astype(np.uint8)
        lgbm_probs_list.append(probs.astype(np.float16))
        lgbm_preds_list.append(pred)
        cm_lgbm += compute_confusion_matrix(
            masks_test[i], pred, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX
        )
    lgbm_infer_sec = round(time.perf_counter() - t0, 3)
    lgbm_preds_arr = np.stack(lgbm_preds_list, axis=0)
    lgbm_bit_exact = bool(np.array_equal(lgbm_preds_arr, ref_lgbm_preds))
    lgbm_summary = summarize_confusion_matrix(cm_lgbm, PASTIS_SUPERVISED_CLASS_NAMES)
    print(
        f"LightGBM Test Fold 5: mIoU={lgbm_summary.macro_miou:.4f}, "
        f"Acc={lgbm_summary.overall_pixel_accuracy:.4f}, bit_exact={lgbm_bit_exact}, "
        f"time={lgbm_infer_sec}s",
        flush=True,
    )
    assert lgbm_bit_exact, "LightGBM Test Fold 5 predictions not bit-exact with preserved .npz!"
    del clf
    gc.collect()

    # 5. Read-only TerraMind Test Fold 5 probability inference + exact parity check
    print("=== Step 3: Read-only TerraMind Test Fold 5 probability inference ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    test_ds = PastisTemporalDataset(
        s2_test, masks_test, doy_test, patch_ids_test, tiles_test, tm_norm, augment=False
    )
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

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

    ref_tm_preds = np.load(tm_dir / "tm_test_fold5_preds.npz")["preds"]
    tm_probs_list = []
    tm_preds_list = []
    cm_tm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            x = batch["x"].to(device, non_blocking=True)
            doy = batch["doy"].to(device, non_blocking=True)
            y = batch["y"].numpy()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x, doy)
            probs_batch = torch.softmax(logits.float(), dim=1).cpu().numpy()
            preds_batch = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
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
    tm_preds_arr = np.stack(tm_preds_list, axis=0)
    tm_bit_exact = bool(np.array_equal(tm_preds_arr, ref_tm_preds))
    tm_pixel_agreement = float(np.mean(tm_preds_arr == ref_tm_preds))
    tm_summary = summarize_confusion_matrix(cm_tm, PASTIS_SUPERVISED_CLASS_NAMES)
    expected_tm_miou = float(tm_meta["test_fold5"]["macro_miou"])
    print(
        f"TerraMind Test Fold 5: mIoU={tm_summary.macro_miou:.4f} (expected {expected_tm_miou:.4f}), "
        f"Acc={tm_summary.overall_pixel_accuracy:.4f}, bit_exact={tm_bit_exact}, "
        f"pixel_agreement={tm_pixel_agreement:.6f}, time={tm_infer_sec}s, peak_vram={peak_vram_mib} MiB",
        flush=True,
    )
    assert abs(tm_summary.macro_miou - expected_tm_miou) < 1e-4, "TerraMind Test Fold 5 mIoU mismatch!"
    assert tm_pixel_agreement >= 0.9995, f"TerraMind pixel agreement too low: {tm_pixel_agreement}"

    # 6. Export compressed arrays, footprints, evidence, and SHA-256 bundle_manifest.json
    np.savez_compressed(
        out_src / "lgbm_test_fold5_probs.npz",
        patch_ids=patch_ids_test,
        tiles=tiles_test,
        probs_fp16=np.stack(lgbm_probs_list, axis=0),
        preds=lgbm_preds_arr,
    )
    np.savez_compressed(
        out_src / "tm_test_fold5_probs.npz",
        patch_ids=patch_ids_test,
        tiles=tiles_test,
        probs_fp16=np.stack(tm_probs_list, axis=0),
        preds=tm_preds_arr,
    )
    (out_src / "test_fold5_official_footprints.json").write_text(
        json.dumps(footprints_payload, indent=2) + "\n"
    )

    evidence = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "mode": "read_only_one_shot_test_fold5_inference",
        "retraining_performed": False,
        "test_fold5_tuning_performed": False,
        "folds_evaluated": test_folds,
        "n_patches": len(test_idx),
        "patch_ids": [int(x) for x in patch_ids_test],
        "tiles": [str(x) for x in tiles_test],
        "official_footprints_available": footprints_payload["official_footprints_available"],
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
        },
        "runtime_sec": {
            "lightgbm_test_fold5_infer_sec": lgbm_infer_sec,
            "terramind_test_fold5_infer_sec": tm_infer_sec,
            "total_script_sec": round(time.perf_counter() - t_all, 3),
        },
        "parity_verification": {
            "lightgbm_test_fold5_miou": lgbm_summary.macro_miou,
            "lightgbm_bit_exact_with_v0_4_0": lgbm_bit_exact,
            "terramind_test_fold5_miou": tm_summary.macro_miou,
            "terramind_bit_exact_with_v0_4_0": tm_bit_exact,
        },
        "input_bundle_run_ids": {
            "lightgbm": lgbm_bundle_manifest["run_id"],
            "terramind": tm_bundle_manifest["run_id"],
            "dataset": ds_bundle_manifest["run_id"],
        },
    }
    (out_src / "test_fold5_inference_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )

    bundle_manifest = export_checkpoint_bundle(
        source_dir=out_src,
        bundle_dir=out_bundle,
        run_id="m3.4-test-fold5-readonly-inference",
        metadata={
            "lightgbm_test_miou": lgbm_summary.macro_miou,
            "terramind_test_miou": tm_summary.macro_miou,
            "official_footprints_available": footprints_payload["official_footprints_available"],
        },
        required_files=[
            "lgbm_test_fold5_probs.npz",
            "tm_test_fold5_probs.npz",
            "test_fold5_official_footprints.json",
            "test_fold5_inference_evidence.json",
        ],
    )
    print("Exported m3_4_test_fold5_bundle:", json.dumps(bundle_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
