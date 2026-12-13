"""Calibration, predictive uncertainty, and validation-derived capability profiles for System 1."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES, PASTIS_VOID_CLASS
from agri_terramind.eval.boundary import (
    BootstrapCI,
    aggregate_boundary_metrics,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
)
from agri_terramind.eval.metrics import (
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.perception.contracts import ModelLineage, System1InferenceOutput


@dataclass(frozen=True)
class CalibrationBin:
    """Single reliability-diagram bin for empirical calibration."""

    bin_lower: float
    bin_upper: float
    count: int
    mean_confidence: float
    empirical_accuracy: float
    abs_gap: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_lower": self.bin_lower,
            "bin_upper": self.bin_upper,
            "count": self.count,
            "mean_confidence": self.mean_confidence,
            "empirical_accuracy": self.empirical_accuracy,
            "abs_gap": self.abs_gap,
        }


@dataclass(frozen=True)
class EmpiricalCalibrationMetrics:
    """Empirical probability calibration (zero-sample inputs marked unavailable, not 0.0)."""

    ece: float | None
    mce: float | None
    brier_score: float | None
    n_valid_pixels: int
    n_bins: int
    bins: tuple[CalibrationBin, ...]
    is_available: bool = True
    unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_available": self.is_available,
            "unavailable_reason": self.unavailable_reason,
            "ece": self.ece,
            "mce": self.mce,
            "brier_score": self.brier_score,
            "n_valid_pixels": self.n_valid_pixels,
            "n_bins": self.n_bins,
            "bins": [b.to_dict() for b in self.bins],
        }


@dataclass(frozen=True)
class PredictiveUncertaintySummary:
    """Summary of per-pixel predictive uncertainty (entropy & margin, no GT required)."""

    mean_max_probability: float
    mean_normalized_entropy: float
    p95_normalized_entropy: float
    mean_top2_margin: float
    low_margin_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_max_probability": self.mean_max_probability,
            "mean_normalized_entropy": self.mean_normalized_entropy,
            "p95_normalized_entropy": self.p95_normalized_entropy,
            "mean_top2_margin": self.mean_top2_margin,
            "low_margin_fraction": self.low_margin_fraction,
        }


@dataclass(frozen=True)
class ModelCapabilityProfile:
    """Validation-derived capability profile separating pooled mIoU, patch CIs & calibration."""

    model_id: str
    model_family: str
    source_split: str
    eligible_folds: tuple[int, ...]
    verified_record_folds: tuple[int, ...]
    lineage: ModelLineage
    class_names: tuple[str, ...]
    macro_miou: float  # Pooled pixel-level confusion-matrix macro mIoU
    macro_f1: float  # Pooled pixel-level confusion-matrix macro F1
    overall_pixel_accuracy: float  # Pooled pixel-level accuracy
    per_class_iou: dict[str, float | None]
    per_class_f1: dict[str, float | None]
    per_class_precision: dict[str, float | None]
    per_class_recall: dict[str, float | None]
    boundary_tol1_10m: dict[str, Any]
    empirical_calibration: EmpiricalCalibrationMetrics
    predictive_uncertainty: PredictiveUncertaintySummary
    aggregate_metric_cis: dict[str, dict[str, Any]]
    n_patches: int
    total_valid_pixels: int

    def profile_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_family": self.model_family,
            "source_split": self.source_split,
            "eligible_folds": list(self.eligible_folds),
            "verified_record_folds": list(self.verified_record_folds),
            "lineage": self.lineage.to_dict(),
            "class_names": list(self.class_names),
            "pooled_pixel_metrics": {
                "pooled_macro_miou": self.macro_miou,
                "pooled_macro_f1": self.macro_f1,
                "pooled_overall_pixel_accuracy": self.overall_pixel_accuracy,
            },
            "macro_miou": self.macro_miou,
            "macro_f1": self.macro_f1,
            "overall_pixel_accuracy": self.overall_pixel_accuracy,
            "per_class_iou": dict(self.per_class_iou),
            "per_class_f1": dict(self.per_class_f1),
            "per_class_precision": dict(self.per_class_precision),
            "per_class_recall": dict(self.per_class_recall),
            "boundary_tol1_10m": dict(self.boundary_tol1_10m),
            "empirical_calibration": self.empirical_calibration.to_dict(),
            "predictive_uncertainty": self.predictive_uncertainty.to_dict(),
            "patch_level_bootstrap_cis": dict(self.aggregate_metric_cis),
            "metric_definition_note": (
                "pooled_macro_miou is computed from the single pixel-level confusion matrix "
                "pooled across all patches; mean_patch_miou_ci is the mean and 95% bootstrap CI "
                "of per-patch macro mIoUs (different denominator per patch because not all 19 "
                "classes appear in every patch)."
            ),
            "n_patches": self.n_patches,
            "total_valid_pixels": self.total_valid_pixels,
        }


def compute_empirical_calibration(
    probabilities: NDArray[np.floating],
    y_true: NDArray[np.integer],
    *,
    ignore_index: int = PASTIS_VOID_CLASS,
    n_bins: int = 10,
) -> EmpiricalCalibrationMetrics:
    """Compute ECE, MCE, and multi-class Brier score over valid (non-Void) pixels.

    Returns ``is_available=False`` with ``None`` metrics if zero valid pixels exist
    (never reports 0.0 as evidence of perfect calibration).
    """
    if probabilities.ndim == 3:
        probs = probabilities[None, ...]
        targets = y_true[None, ...]
    elif probabilities.ndim == 4:
        probs = probabilities
        targets = y_true
    else:
        raise ValueError(f"Expected 3D or 4D probabilities, got {probabilities.shape}")

    n, c, h, w = probs.shape
    if targets.shape != (n, h, w):
        raise ValueError(f"Target shape {targets.shape} != {(n, h, w)}")

    valid = (targets != ignore_index) & (targets >= 0) & (targets < c)
    n_valid = int(np.count_nonzero(valid))
    if n_valid == 0:
        return EmpiricalCalibrationMetrics(
            ece=None,
            mce=None,
            brier_score=None,
            n_valid_pixels=0,
            n_bins=n_bins,
            bins=(),
            is_available=False,
            unavailable_reason="zero_valid_pixels_after_ignore_mask",
        )

    p_valid = np.moveaxis(probs, 1, -1)[valid].astype(np.float64, copy=False)
    t_valid = targets[valid].astype(np.int64, copy=False)

    preds = np.argmax(p_valid, axis=1)
    confs = np.max(p_valid, axis=1)
    correct = (preds == t_valid).astype(np.float64)

    sum_sq = np.sum(p_valid * p_valid, axis=1)
    p_true = p_valid[np.arange(n_valid), t_valid]
    brier = float(np.mean(sum_sq - 2.0 * p_true + 1.0))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])
        if b == n_bins - 1:
            in_bin = (confs >= lo) & (confs <= hi)
        else:
            in_bin = (confs >= lo) & (confs < hi)
        cnt = int(np.count_nonzero(in_bin))
        if cnt == 0:
            bins.append(
                CalibrationBin(
                    bin_lower=round(lo, 4),
                    bin_upper=round(hi, 4),
                    count=0,
                    mean_confidence=0.0,
                    empirical_accuracy=0.0,
                    abs_gap=0.0,
                )
            )
            continue
        m_conf = float(np.mean(confs[in_bin]))
        m_acc = float(np.mean(correct[in_bin]))
        gap = abs(m_acc - m_conf)
        ece += (cnt / n_valid) * gap
        mce = max(mce, gap)
        bins.append(
            CalibrationBin(
                bin_lower=round(lo, 4),
                bin_upper=round(hi, 4),
                count=cnt,
                mean_confidence=round(m_conf, 4),
                empirical_accuracy=round(m_acc, 4),
                abs_gap=round(gap, 4),
            )
        )

    return EmpiricalCalibrationMetrics(
        ece=round(ece, 4),
        mce=round(mce, 4),
        brier_score=round(brier, 4),
        n_valid_pixels=n_valid,
        n_bins=n_bins,
        bins=tuple(bins),
        is_available=True,
        unavailable_reason=None,
    )


def summarize_predictive_uncertainty(
    outputs: Sequence[System1InferenceOutput],
    *,
    low_margin_threshold: float = 0.15,
) -> PredictiveUncertaintySummary:
    """Summarize raw model probability & predictive uncertainty across patches (GT-free)."""
    if not outputs:
        raise ValueError("outputs must not be empty")
    max_probs = np.concatenate([o.max_probability_map().ravel() for o in outputs])
    entropies = np.concatenate([o.normalized_entropy_map().ravel() for o in outputs])
    margins = np.concatenate([o.top2_margin_map().ravel() for o in outputs])
    return PredictiveUncertaintySummary(
        mean_max_probability=round(float(np.mean(max_probs)), 4),
        mean_normalized_entropy=round(float(np.mean(entropies)), 4),
        p95_normalized_entropy=round(float(np.percentile(entropies, 95)), 4),
        mean_top2_margin=round(float(np.mean(margins)), 4),
        low_margin_fraction=round(float(np.mean(margins < low_margin_threshold)), 4),
    )


def build_validation_capability_profile(
    outputs: Sequence[System1InferenceOutput],
    masks: Sequence[NDArray[np.integer]],
    *,
    source_split: str = "val",
    eligible_folds: Sequence[int] = (4,),
    class_names: Sequence[str] = PASTIS_SUPERVISED_CLASS_NAMES,
    ignore_index: int = PASTIS_VOID_CLASS,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ModelCapabilityProfile:
    """Build a validation-derived capability profile verifying actual per-record fold & lineage."""
    if source_split.lower() == "test":
        raise ValueError(
            "Forbidden: capability profiles for routing must NEVER be built from held-out test."
        )
    if not outputs or len(outputs) != len(masks):
        raise ValueError("outputs and masks must be non-empty and equal length")

    allowed_folds = {int(f) for f in eligible_folds}
    if not allowed_folds:
        raise ValueError("eligible_folds must not be empty")

    lineage = outputs[0].lineage
    expected_classes = tuple(class_names)
    for fold in allowed_folds:
        lineage.assert_eligible_for_fold(fold, allow_test=False)

    observed_folds: set[int] = set()
    for out in outputs:
        lineage.assert_matches_lineage(out.lineage)
        if out.class_names != expected_classes:
            raise ValueError(
                f"Class ordering mismatch on patch {out.spatial.patch_id}: "
                f"output class_names != expected class_names"
            )
        if out.spatial.fold is None:
            raise ValueError(
                f"Per-record spatial.fold is required to verify validation isolation "
                f"(patch_id={out.spatial.patch_id})"
            )
        rec_fold = int(out.spatial.fold)
        out.lineage.assert_eligible_for_fold(rec_fold, allow_test=False)
        if rec_fold not in allowed_folds:
            raise ValueError(
                f"Record fold {rec_fold} on patch {out.spatial.patch_id} is outside "
                f"eligible_folds={sorted(allowed_folds)}"
            )
        observed_folds.add(rec_fold)

    num_classes = len(expected_classes)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    bm1_list = []
    patch_mious: list[float] = []
    patch_accs: list[float] = []
    patch_bf1s: list[float] = []

    probs_stack = np.stack([o.probabilities for o in outputs], axis=0)
    masks_stack = np.stack([np.asarray(m, dtype=np.int64) for m in masks], axis=0)

    for out, mask in zip(outputs, masks, strict=True):
        cm_p = compute_confusion_matrix(
            mask, out.predicted_class, num_classes=num_classes, ignore_index=ignore_index
        )
        cm += cm_p
        ps = summarize_confusion_matrix(cm_p, expected_classes)
        bm1 = compute_boundary_metrics(
            mask, out.predicted_class, ignore_index=ignore_index, tolerance_px=1
        )
        bm1_list.append(bm1)
        patch_mious.append(ps.macro_miou)
        patch_accs.append(ps.overall_pixel_accuracy)
        patch_bf1s.append(bm1.boundary_f1)

    summary = summarize_confusion_matrix(cm, expected_classes)
    agg_bm1 = aggregate_boundary_metrics(bm1_list)
    b1_dict = {
        "boundary_precision": agg_bm1.boundary_precision,
        "boundary_recall": agg_bm1.boundary_recall,
        "boundary_f1": agg_bm1.boundary_f1,
        "boundary_iou": agg_bm1.boundary_iou,
        "boundary_density_ratio": agg_bm1.boundary_density_ratio,
        "gt_boundary_pixels": agg_bm1.gt_boundary_pixels,
        "pred_boundary_pixels": agg_bm1.pred_boundary_pixels,
        "tolerance_px": agg_bm1.tolerance_px,
    }

    calib = compute_empirical_calibration(
        probs_stack, masks_stack, ignore_index=ignore_index, n_bins=10
    )
    unc = summarize_predictive_uncertainty(outputs)

    def _ci_dict(ci: BootstrapCI) -> dict[str, Any]:
        return {
            "mean": ci.mean,
            "std": ci.std,
            "median": ci.median,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
            "n_samples": ci.n_samples,
            "ci_level": ci.ci_level,
        }

    cis = {
        "mean_patch_miou_ci": _ci_dict(
            bootstrap_patch_metric_ci(patch_mious, n_bootstrap=n_bootstrap, seed=seed)
        ),
        "mean_patch_acc_ci": _ci_dict(
            bootstrap_patch_metric_ci(patch_accs, n_bootstrap=n_bootstrap, seed=seed)
        ),
        "mean_patch_bf1_tol1_ci": _ci_dict(
            bootstrap_patch_metric_ci(patch_bf1s, n_bootstrap=n_bootstrap, seed=seed)
        ),
    }

    return ModelCapabilityProfile(
        model_id=lineage.model_id,
        model_family=lineage.model_family,
        source_split=source_split,
        eligible_folds=tuple(sorted(allowed_folds)),
        verified_record_folds=tuple(sorted(observed_folds)),
        lineage=lineage,
        class_names=expected_classes,
        macro_miou=summary.macro_miou,
        macro_f1=summary.macro_f1,
        overall_pixel_accuracy=summary.overall_pixel_accuracy,
        per_class_iou=summary.per_class_iou,
        per_class_f1=summary.per_class_f1 or {},
        per_class_precision=summary.per_class_precision or {},
        per_class_recall=summary.per_class_recall or {},
        boundary_tol1_10m=b1_dict,
        empirical_calibration=calib,
        predictive_uncertainty=unc,
        aggregate_metric_cis=cis,
        n_patches=len(outputs),
        total_valid_pixels=summary.total_valid_pixels,
    )
