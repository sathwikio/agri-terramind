"""Unit tests for pixel-level segmentation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agri_terramind.eval import compute_confusion_matrix, summarize_confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_confusion_matrix_ignores_negative_and_out_of_range() -> None:
    y_true = np.array([[0, 1, -1], [2, 1, 99]], dtype=np.int64)
    y_pred = np.array([[0, 2, 0], [2, 1, 1]], dtype=np.int64)

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3, ignore_index=-1)
    assert cm.sum() == 4
    assert cm[0, 0] == 1
    assert cm[1, 1] == 1
    assert cm[1, 2] == 1
    assert cm[2, 2] == 1

    summary = summarize_confusion_matrix(cm, ["A", "B", "C"])
    assert summary.total_valid_pixels == 4
    assert summary.overall_pixel_accuracy == 0.75
    assert summary.per_class_iou == {"A": 1.0, "B": 0.5, "C": 0.5}
    assert summary.macro_miou == round((1.0 + 0.5 + 0.5) / 3.0, 4)


def test_confusion_matrix_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_confusion_matrix(np.zeros((2, 2), dtype=int), np.zeros((2, 3), dtype=int), 2)


def test_reproduces_exp002_recorded_metrics() -> None:
    res_path = (
        REPO_ROOT / "experiments" / "exp002-multitemporal-crop-baseline" / "training_results.json"
    )
    data = json.loads(res_path.read_text())
    cm = np.array(data["evaluation_summary"]["confusion_matrix_counts"], dtype=np.int64)
    class_names = list(data["evaluation_summary"]["per_class_iou"].keys())

    summary = summarize_confusion_matrix(cm, class_names)
    assert summary.macro_miou == data["evaluation_summary"]["macro_miou"]
    assert summary.overall_pixel_accuracy == data["evaluation_summary"]["overall_pixel_accuracy"]
    assert summary.per_class_iou == data["evaluation_summary"]["per_class_iou"]


def test_macro_f1_and_pastis_void_exclusion() -> None:
    # Class 19 (Void) must be excluded when ignore_index=19 and num_classes=19
    y_true = np.array([[0, 1, 19], [1, 2, 19]], dtype=np.int64)
    y_pred = np.array([[0, 1, 0], [2, 2, 1]], dtype=np.int64)

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3, ignore_index=19)
    assert cm.sum() == 4
    summary = summarize_confusion_matrix(cm, ["Bg", "Wheat", "Corn"])
    assert summary.overall_pixel_accuracy == 0.75
    # F1: Bg=1.0, Wheat=2*1/(2+0+1)=2/3, Corn=2*1/(2+1+0)=2/3 -> macro F1 = (1 + 2/3 + 2/3)/3 = 7/9
    assert summary.per_class_f1 == {"Bg": 1.0, "Wheat": 0.6667, "Corn": 0.6667}
    assert summary.macro_f1 == round((1.0 + 2.0 / 3.0 + 2.0 / 3.0) / 3.0, 4)
