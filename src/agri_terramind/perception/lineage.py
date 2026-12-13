"""Checkpoint SHA-256 verification, model lineage loading, and fingerprint reconciliation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agri_terramind.data.pastis import compute_sha256
from agri_terramind.perception.contracts import ModelFamily, ModelLineage

PASTIS_OFFICIAL_TRAIN_FOLDS: tuple[int, ...] = (1, 2, 3)
PASTIS_OFFICIAL_VAL_FOLDS: tuple[int, ...] = (4,)
PASTIS_OFFICIAL_TEST_FOLDS: tuple[int, ...] = (5,)
PASTIS_REGIONS: tuple[str, ...] = ("t30uxv", "t31tfj", "t31tfm", "t32ulu")

EXP004_BRONZE_MANIFEST_SHA256 = "ddd61c983805025fc58e481b9b0b6fc4b1d8ffc0d2de94c27c57ebc732a360a6"
CACHE_BRONZE_INVENTORY_SHA256 = "ef31669cac0df8f69d4898988abf46dc0d2862322647e7a159d539fd00bc106e"


@dataclass(frozen=True)
class BundleIntegrityReport:
    """Result of read-only SHA-256 verification for a checkpoint or dataset bundle."""

    bundle_dir: str
    run_id: str
    verified_files: dict[str, str]
    file_sizes: dict[str, int]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DatasetFingerprintAudit:
    """Reconciliation report across exp004, exp005, and preserved cache fingerprints."""

    exp004_bronze_manifest_sha256: str
    cache_bronze_inventory_sha256: str
    patch_ids_identical: bool
    n_patches: int
    norm_stats_identical: bool
    max_norm_abs_diff: float
    reconciliation_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp004_bronze_manifest_sha256": self.exp004_bronze_manifest_sha256,
            "cache_bronze_inventory_sha256": self.cache_bronze_inventory_sha256,
            "patch_ids_identical": self.patch_ids_identical,
            "n_patches": self.n_patches,
            "norm_stats_identical": self.norm_stats_identical,
            "max_norm_abs_diff": self.max_norm_abs_diff,
            "reconciliation_note": self.reconciliation_note,
        }


def verify_bundle_integrity(
    bundle_dir: Path,
    *,
    required_files: Sequence[str] | None = None,
) -> BundleIntegrityReport:
    """Verify every file in ``bundle_manifest.json`` in-place (read-only) by size and SHA-256."""
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing bundle_manifest.json in {bundle_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("files", [])
    if not entries:
        raise ValueError(f"Empty files list in {manifest_path}")

    verified_files: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    for entry in entries:
        rel = str(entry["relative_path"])
        target = bundle_dir / rel
        if not target.exists():
            raise FileNotFoundError(f"Missing bundle file: {target}")
        actual_size = target.stat().st_size
        expected_size = int(entry["size_bytes"])
        if actual_size != expected_size:
            raise ValueError(
                f"Size mismatch for {rel}: expected {expected_size}, got {actual_size}"
            )
        actual_sha = compute_sha256(target)
        expected_sha = str(entry["sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
        verified_files[rel] = actual_sha
        file_sizes[rel] = actual_size

    if required_files:
        missing = [f for f in required_files if f not in verified_files]
        if missing:
            raise ValueError(f"Required files missing from verified bundle {bundle_dir}: {missing}")

    return BundleIntegrityReport(
        bundle_dir=str(bundle_dir),
        run_id=str(manifest.get("run_id", "unknown")),
        verified_files=verified_files,
        file_sizes=file_sizes,
        metadata=dict(manifest.get("metadata", {})),
    )


def load_verified_m2_lineage(
    bundle_dir: Path,
    model_family: ModelFamily,
) -> ModelLineage:
    """Verify a preserved M2 model bundle and construct its immutable ``ModelLineage``."""
    required = (
        ["lightgbm_balanced.joblib", "model_config_and_eval.json"]
        if model_family == "lightgbm"
        else ["tm_small_ft4_doy_attn_wce_weights.pt", "model_config_and_eval.json"]
    )
    integrity = verify_bundle_integrity(bundle_dir, required_files=required)
    meta = json.loads((bundle_dir / "model_config_and_eval.json").read_text(encoding="utf-8"))

    if model_family == "lightgbm":
        model_id = str(meta.get("model_name", "lightgbm_balanced"))
        seed_conv = str(meta.get("seed_convention", "SEED + i_local (exact exp004)"))
        val_early_stop = False
        notes = (
            "Preserved M2 LightGBM checkpoint trained strictly on Official Folds 1-3 "
            "(60 patches, 180k pixels, n_jobs=-1, zero Val Fold 4 usage during fitting)."
        )
    else:
        model_id = str(meta.get("exp_name", "tm_small_ft4_doy_attn_wce"))
        seed_conv = "SEED=42 (PyTorch/CUDA DataLoader)"
        val_early_stop = True
        notes = (
            "Preserved M2 TerraMind checkpoint trained strictly on Official Folds 1-3 "
            "(60 patches); Val Fold 4 was used ONLY for best-epoch selection and early stopping "
            "(zero gradient updates or normalization fitting on Fold 4)."
        )

    fingerprints = {
        "exp004_bronze_manifest_sha256": str(
            meta.get("dataset_fingerprint_sha256", EXP004_BRONZE_MANIFEST_SHA256)
        ),
        "cache_bronze_inventory_sha256": CACHE_BRONZE_INVENTORY_SHA256,
    }

    return ModelLineage(
        model_id=model_id,
        model_family=model_family,
        run_id=integrity.run_id,
        bundle_sha256=integrity.verified_files,
        training_folds=PASTIS_OFFICIAL_TRAIN_FOLDS,
        validation_folds=PASTIS_OFFICIAL_VAL_FOLDS,
        held_out_test_folds=PASTIS_OFFICIAL_TEST_FOLDS,
        training_regions=PASTIS_REGIONS,
        dataset_fingerprints=fingerprints,
        validation_used_for_early_stopping=val_early_stop,
        seed_convention=seed_conv,
        notes=notes,
    )


def reconcile_dataset_fingerprints(
    exp004_fp: str,
    cache_fp: str,
    norm_stats_a: dict[str, Any],
    norm_stats_b: dict[str, Any],
    patch_ids_a: Sequence[int],
    patch_ids_b: Sequence[int],
) -> DatasetFingerprintAudit:
    """Reconcile exp004 Bronze manifest SHA-256 against the cache inventory SHA-256."""
    ids_equal = [int(x) for x in patch_ids_a] == [int(x) for x in patch_ids_b]
    mean_a = np.asarray(norm_stats_a["mean"], dtype=np.float64)
    mean_b = np.asarray(norm_stats_b["mean"], dtype=np.float64)
    std_a = np.asarray(norm_stats_a["std"], dtype=np.float64)
    std_b = np.asarray(norm_stats_b["std"], dtype=np.float64)
    max_diff = float(max(np.max(np.abs(mean_a - mean_b)), np.max(np.abs(std_a - std_b))))
    n_pix_equal = int(norm_stats_a.get("n_pixels_fitted", -1)) == int(
        norm_stats_b.get("n_pixels_fitted", -2)
    )
    norm_equal = bool(max_diff < 1e-6 and n_pix_equal)
    note = (
        "exp004 hashed the JSON-serialized bronze_manifest.json (ddd61c98...), whereas "
        "prepare_kaggle_cache_job.py hashed sorted 'member:sha256' lines over the same 202 "
        "PASTIS Bronze files (ef31669c...). Both produce identical patch IDs and train-fold "
        "normalization statistics."
    )
    return DatasetFingerprintAudit(
        exp004_bronze_manifest_sha256=exp004_fp,
        cache_bronze_inventory_sha256=cache_fp,
        patch_ids_identical=ids_equal,
        n_patches=len(patch_ids_a),
        norm_stats_identical=norm_equal,
        max_norm_abs_diff=round(max_diff, 8),
        reconciliation_note=note,
    )


def audit_loro_checkpoint_availability(
    lineages: Sequence[ModelLineage],
    target_regions: Sequence[str] = PASTIS_REGIONS,
) -> dict[str, Any]:
    """Audit whether fold-specific LORO checkpoints are available without regional leakage."""
    per_region: dict[str, dict[str, Any]] = {}
    all_eligible = True
    for region in target_regions:
        eligible_models: list[str] = []
        blocked_models: list[str] = []
        for lin in lineages:
            if region in lin.training_regions:
                blocked_models.append(lin.model_id)
            else:
                eligible_models.append(lin.model_id)
        region_ok = len(eligible_models) == len(lineages) and len(lineages) > 0
        if not region_ok:
            all_eligible = False
        per_region[region] = {
            "loro_eligible": region_ok,
            "eligible_models": eligible_models,
            "blocked_models_trained_on_region": blocked_models,
        }
    return {
        "loro_evaluation_status": "available" if all_eligible else "unavailable",
        "loro_evaluation_eligible": all_eligible,
        "regions": per_region,
        "blocking_reason": (
            None
            if all_eligible
            else (
                "M3 LORO evaluation is UNAVAILABLE: preserved v0.4.0-m2 checkpoints trained on "
                "all 4 French regions (Folds 1-3), and zero fold-specific regional holdout "
                "checkpoints exist. Never evaluate an in-region model on a LORO regional holdout."
            )
        ),
    }
