"""Unit tests for crop boundary metrics, bootstrap CIs, and extended confusion-matrix stats."""

from __future__ import annotations

import numpy as np
import pytest

from agri_terramind.eval import (
    aggregate_boundary_metrics,
    binary_dilate_disk,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
    compute_confusion_matrix,
    extract_class_boundaries,
    summarize_confusion_matrix,
)


def test_extract_class_boundaries_excludes_void_edges() -> None:
    mask = np.zeros((6, 6), dtype=np.int64)
    mask[:, 3:] = 2  # vertical parcel boundary between col 2 and col 3
    mask[0:2, :] = 19  # void band at top

    valid = mask != 19
    b = extract_class_boundaries(mask, valid_mask=valid)

    # Top void rows and their neighbors must not have void-induced horizontal boundary
    assert not b[0:2, :].any()
    assert not b[2, 0]  # row 2 col 0 borders void above, not another crop
    # Vertical crop boundary exists on rows 2..5 at cols 2 and 3
    assert b[2:, 2].all()
    assert b[2:, 3].all()


def test_boundary_metrics_perfect_and_shifted() -> None:
    y_true = np.zeros((16, 16), dtype=np.int64)
    y_true[:, 8:] = 1

    # Identical prediction -> perfect BF1 and BIoU
    perfect = compute_boundary_metrics(y_true, y_true.copy(), ignore_index=19, tolerance_px=1)
    assert perfect.boundary_precision == 1.0
    assert perfect.boundary_recall == 1.0
    assert perfect.boundary_f1 == 1.0
    assert perfect.boundary_iou == 1.0

    # Shifted by 1 pixel -> tolerance=0 fails partially, tolerance=1 matches perfectly
    y_shift = np.zeros((16, 16), dtype=np.int64)
    y_shift[:, 9:] = 1
    strict = compute_boundary_metrics(y_true, y_shift, ignore_index=19, tolerance_px=0)
    tol1 = compute_boundary_metrics(y_true, y_shift, ignore_index=19, tolerance_px=1)
    assert strict.boundary_f1 < 1.0
    assert tol1.boundary_f1 == 1.0
    assert tol1.boundary_iou == 1.0


def test_boundary_metrics_aggregation_and_dilation() -> None:
    single = np.zeros((5, 5), dtype=np.bool_)
    single[2, 2] = True
    dil = binary_dilate_disk(single, radius=1)
    # 4-connected plus center = 5 pixels for Euclidean disk radius 1
    assert int(dil.sum()) == 5

    y1 = np.zeros((10, 10), dtype=np.int64)
    y1[:, 5:] = 1
    y2 = np.zeros((10, 10), dtype=np.int64)
    y2[5:, :] = 2
    p2 = np.zeros((10, 10), dtype=np.int64)  # misses boundary completely

    m1 = compute_boundary_metrics(y1, y1, ignore_index=19, tolerance_px=1)
    m2 = compute_boundary_metrics(y2, p2, ignore_index=19, tolerance_px=1)
    agg = aggregate_boundary_metrics([m1, m2])
    assert agg.gt_boundary_pixels == m1.gt_boundary_pixels + m2.gt_boundary_pixels
    assert agg.pred_boundary_pixels == m1.pred_boundary_pixels
    assert agg.boundary_precision == 1.0
    assert agg.boundary_recall == pytest.approx(0.5, abs=1e-4)
    assert agg.boundary_density_ratio == pytest.approx(0.5, abs=1e-4)


def test_bootstrap_patch_metric_ci_deterministic() -> None:
    vals = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    ci1 = bootstrap_patch_metric_ci(vals, n_bootstrap=500, ci_level=0.95, seed=42)
    ci2 = bootstrap_patch_metric_ci(vals, n_bootstrap=500, ci_level=0.95, seed=42)
    assert ci1 == ci2
    assert ci1.ci_low <= ci1.mean <= ci1.ci_high
    assert ci1.n_samples == 6


def test_summarize_confusion_matrix_precision_recall_and_absent_classes() -> None:
    y_true = np.array([0, 0, 1, 1, 19], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 0], dtype=np.int64)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3, ignore_index=19)
    summary = summarize_confusion_matrix(cm, ["bg", "wheat", "absent_crop"])

    assert summary.total_valid_pixels == 4
    assert summary.per_class_precision is not None
    assert summary.per_class_recall is not None
    assert summary.per_class_precision["bg"] == 1.0
    assert summary.per_class_recall["bg"] == 0.5
    assert summary.per_class_precision["wheat"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary.per_class_recall["wheat"] == 1.0
    assert summary.per_class_iou["absent_crop"] is None
    assert summary.per_class_precision["absent_crop"] is None
    assert summary.per_class_recall["absent_crop"] is None
    assert summary.absent_gt_classes == ("absent_crop",)
    assert summary.absent_total_classes == ("absent_crop",)
