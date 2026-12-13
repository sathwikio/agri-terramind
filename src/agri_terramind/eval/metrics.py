"""Pixel-level segmentation evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SegmentationSummary:
    """Summary metrics derived from a pixel-level confusion matrix."""

    overall_pixel_accuracy: float
    macro_miou: float
    per_class_iou: dict[str, float | None]
    total_valid_pixels: int


def compute_confusion_matrix(
    y_true: NDArray[np.integer],
    y_pred: NDArray[np.integer],
    num_classes: int,
    ignore_index: int = -1,
) -> NDArray[np.int64]:
    """Accumulate a ``(num_classes, num_classes)`` confusion matrix.

    Rows correspond to reference classes and columns to predicted classes.
    Pixels where ``y_true == ignore_index`` or outside ``[0, num_classes)`` are ignored.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape} vs y_pred={y_pred.shape}")
    valid = (y_true != ignore_index) & (y_true >= 0) & (y_true < num_classes)
    t = y_true[valid].astype(np.int64, copy=False)
    p = y_pred[valid].astype(np.int64, copy=False)
    flat = t * num_classes + p
    counts = np.bincount(flat, minlength=num_classes * num_classes)
    return counts.reshape((num_classes, num_classes)).astype(np.int64)


def summarize_confusion_matrix(
    conf_mat: NDArray[np.integer],
    class_names: Sequence[str],
) -> SegmentationSummary:
    """Compute overall pixel accuracy, macro mIoU, and per-class IoU."""
    n = len(class_names)
    if conf_mat.shape != (n, n):
        raise ValueError(f"Expected confusion matrix of shape ({n}, {n}), got {conf_mat.shape}")

    mat = conf_mat.astype(np.float64, copy=False)
    tp = np.diag(mat)
    fp = mat.sum(axis=0) - tp
    fn = mat.sum(axis=1) - tp
    denom = tp + fp + fn

    per_class: dict[str, float | None] = {}
    valid_ious: list[float] = []
    for idx, name in enumerate(class_names):
        if denom[idx] > 0:
            val = float(tp[idx] / denom[idx])
            per_class[name] = round(val, 4)
            valid_ious.append(val)
        else:
            per_class[name] = None

    total_pixels = int(conf_mat.sum())
    overall_acc = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0
    macro_miou = float(np.mean(valid_ious)) if valid_ious else 0.0

    return SegmentationSummary(
        overall_pixel_accuracy=round(overall_acc, 4),
        macro_miou=round(macro_miou, 4),
        per_class_iou=per_class,
        total_valid_pixels=total_pixels,
    )
