"""Evaluation metrics and spatial/temporal leakage auditing utilities."""

from agri_terramind.eval.leakage import (
    LeakageReport,
    ProjectedBBox,
    audit_split_leakage,
)
from agri_terramind.eval.metrics import (
    SegmentationSummary,
    compute_confusion_matrix,
    summarize_confusion_matrix,
)

__all__ = [
    "LeakageReport",
    "ProjectedBBox",
    "SegmentationSummary",
    "audit_split_leakage",
    "compute_confusion_matrix",
    "summarize_confusion_matrix",
]
