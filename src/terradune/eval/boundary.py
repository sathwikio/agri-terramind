"""Crop parcel boundary accuracy and patch-level bootstrap uncertainty metrics.

Implements pure-NumPy Boundary F1 (BF1; Csurka et al., 2013) and Boundary IoU
(Cheng et al., 2021) for semantic crop segmentation maps, strictly masking out
boundaries adjacent to ``ignore_index`` (PASTIS Void class 19) so invalid pixels
never distort parcel-edge scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BoundaryMetrics:
    """Boundary precision, recall, F1 (BF1), and Boundary IoU at a given pixel tolerance."""

    boundary_precision: float
    boundary_recall: float
    boundary_f1: float
    boundary_iou: float
    gt_boundary_pixels: int
    pred_boundary_pixels: int
    matched_gt_pixels: int
    matched_pred_pixels: int
    tolerance_px: int

    @property
    def boundary_density_ratio(self) -> float | None:
        """Ratio of predicted to ground-truth boundary pixels (>1 indicates salt-and-pepper)."""
        if self.gt_boundary_pixels == 0:
            return None
        return round(float(self.pred_boundary_pixels) / float(self.gt_boundary_pixels), 4)


@dataclass(frozen=True)
class BootstrapCI:
    """Non-parametric bootstrap confidence interval across patch-level metric values."""

    mean: float
    std: float
    median: float
    ci_low: float
    ci_high: float
    min_val: float
    max_val: float
    n_samples: int
    ci_level: float


def extract_class_boundaries(
    mask: NDArray[np.integer],
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Extract 4-connected class-transition boundary pixels from a 2D label map ``(H, W)``.

    A pixel is marked as a boundary pixel if at least one of its 4-connected neighbors
    has a different class label AND both the pixel and that neighbor are valid (not
    ``ignore_index``). This prevents Void-class edges from being counted as crop parcel
    boundaries.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D label mask (H, W), got shape {mask.shape}")
    h, w = mask.shape
    if valid_mask is None:
        valid = np.ones((h, w), dtype=np.bool_)
    else:
        if valid_mask.shape != (h, w):
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} does not match mask shape {(h, w)}"
            )
        valid = valid_mask.astype(np.bool_, copy=False)

    boundaries = np.zeros((h, w), dtype=np.bool_)
    if h > 1:
        diff_v = (mask[1:, :] != mask[:-1, :]) & valid[1:, :] & valid[:-1, :]
        boundaries[1:, :] |= diff_v
        boundaries[:-1, :] |= diff_v
    if w > 1:
        diff_h = (mask[:, 1:] != mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
        boundaries[:, 1:] |= diff_h
        boundaries[:, :-1] |= diff_h
    return boundaries


def binary_dilate_disk(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    """Pure-NumPy Euclidean disk dilation of a 2D boolean mask with integer ``radius >= 0``."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D boolean mask, got shape {mask.shape}")
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    if radius == 0 or not mask.any():
        return mask.copy()

    h, w = mask.shape
    padded = np.pad(mask, pad_width=radius, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=np.bool_)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= r2:
                y0 = radius + dy
                x0 = radius + dx
                out |= padded[y0 : y0 + h, x0 : x0 + w]
    return out


def compute_boundary_metrics(
    y_true: NDArray[np.integer],
    y_pred: NDArray[np.integer],
    ignore_index: int = 19,
    tolerance_px: int = 1,
) -> BoundaryMetrics:
    """Compute Boundary F1 (BF1) and Boundary IoU for a single ``(H, W)`` patch.

    Boundary matching uses a Euclidean disk tolerance of ``tolerance_px`` pixels
    (``1 px = 10 m`` at Sentinel-2 resolution):
      - ``boundary_precision`` = fraction of predicted boundary pixels within ``tolerance_px``
        of a ground-truth boundary pixel.
      - ``boundary_recall`` = fraction of ground-truth boundary pixels within ``tolerance_px``
        of a predicted boundary pixel.
      - ``boundary_f1`` = harmonic mean of boundary precision and recall.
      - ``boundary_iou`` = ``|B_gt ∩ Dilate(B_pred)| / |B_gt ∪ B_pred_unmatched|``
        using symmetric dilated matching: ``(matched_gt + matched_pred) / (2 * (|B_gt| + |B_pred|)
        - matched_gt - matched_pred)`` — equivalently, for exact ``tolerance_px=0`` it reduces
        to standard ``|B_gt ∩ B_pred| / |B_gt ∪ B_pred|``.
    """
    if y_true.shape != y_pred.shape or y_true.ndim != 2:
        raise ValueError(
            f"Expected matching 2D masks (H, W), got y_true={y_true.shape}, y_pred={y_pred.shape}"
        )
    if tolerance_px < 0:
        raise ValueError(f"tolerance_px must be >= 0, got {tolerance_px}")

    valid = y_true != ignore_index
    gt_b = extract_class_boundaries(y_true, valid_mask=valid)
    pred_b = extract_class_boundaries(y_pred, valid_mask=valid)

    gt_count = int(gt_b.sum())
    pred_count = int(pred_b.sum())

    if gt_count == 0 and pred_count == 0:
        return BoundaryMetrics(
            boundary_precision=1.0,
            boundary_recall=1.0,
            boundary_f1=1.0,
            boundary_iou=1.0,
            gt_boundary_pixels=0,
            pred_boundary_pixels=0,
            matched_gt_pixels=0,
            matched_pred_pixels=0,
            tolerance_px=tolerance_px,
        )

    gt_dil = binary_dilate_disk(gt_b, tolerance_px)
    pred_dil = binary_dilate_disk(pred_b, tolerance_px)

    matched_pred = int((pred_b & gt_dil).sum())
    matched_gt = int((gt_b & pred_dil).sum())

    precision = float(matched_pred / pred_count) if pred_count > 0 else 0.0
    recall = float(matched_gt / gt_count) if gt_count > 0 else 0.0
    bf1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    # Symmetric tolerance-aware Boundary IoU (equals exact IoU when tolerance_px == 0)
    inter_sym = 0.5 * (matched_gt + matched_pred)
    union_sym = float(gt_count + pred_count) - inter_sym
    biou = float(inter_sym / union_sym) if union_sym > 0.0 else 0.0

    return BoundaryMetrics(
        boundary_precision=round(precision, 4),
        boundary_recall=round(recall, 4),
        boundary_f1=round(bf1, 4),
        boundary_iou=round(biou, 4),
        gt_boundary_pixels=gt_count,
        pred_boundary_pixels=pred_count,
        matched_gt_pixels=matched_gt,
        matched_pred_pixels=matched_pred,
        tolerance_px=tolerance_px,
    )


def aggregate_boundary_metrics(
    patch_metrics: Sequence[BoundaryMetrics],
) -> BoundaryMetrics:
    """Micro-aggregate boundary counts across multiple patches into dataset-level BF1/BIoU."""
    if not patch_metrics:
        raise ValueError("patch_metrics must not be empty")
    tol = patch_metrics[0].tolerance_px
    for pm in patch_metrics:
        if pm.tolerance_px != tol:
            raise ValueError("All BoundaryMetrics in aggregation must share the same tolerance_px")

    gt_count = sum(pm.gt_boundary_pixels for pm in patch_metrics)
    pred_count = sum(pm.pred_boundary_pixels for pm in patch_metrics)
    matched_gt = sum(pm.matched_gt_pixels for pm in patch_metrics)
    matched_pred = sum(pm.matched_pred_pixels for pm in patch_metrics)

    if gt_count == 0 and pred_count == 0:
        return BoundaryMetrics(1.0, 1.0, 1.0, 1.0, 0, 0, 0, 0, tol)

    precision = float(matched_pred / pred_count) if pred_count > 0 else 0.0
    recall = float(matched_gt / gt_count) if gt_count > 0 else 0.0
    bf1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    inter_sym = 0.5 * (matched_gt + matched_pred)
    union_sym = float(gt_count + pred_count) - inter_sym
    biou = float(inter_sym / union_sym) if union_sym > 0.0 else 0.0

    return BoundaryMetrics(
        boundary_precision=round(precision, 4),
        boundary_recall=round(recall, 4),
        boundary_f1=round(bf1, 4),
        boundary_iou=round(biou, 4),
        gt_boundary_pixels=gt_count,
        pred_boundary_pixels=pred_count,
        matched_gt_pixels=matched_gt,
        matched_pred_pixels=matched_pred,
        tolerance_px=tol,
    )


def bootstrap_patch_metric_ci(
    values: Sequence[float],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute non-parametric percentile bootstrap CI over patch-level metric values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D sequence of floats")
    if not np.isfinite(arr).all():
        raise ValueError("values must contain only finite numbers")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be >= 10")
    if not (0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be in (0, 1)")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - ci_level)
    ci_low, ci_high = np.quantile(boot_means, [alpha, 1.0 - alpha])

    return BootstrapCI(
        mean=round(float(arr.mean()), 4),
        std=round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4),
        median=round(float(np.median(arr)), 4),
        ci_low=round(float(ci_low), 4),
        ci_high=round(float(ci_high), 4),
        min_val=round(float(np.min(arr)), 4),
        max_val=round(float(np.max(arr)), 4),
        n_samples=int(arr.size),
        ci_level=ci_level,
    )
