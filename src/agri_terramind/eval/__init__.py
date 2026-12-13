"""Evaluation metrics and spatial/temporal leakage auditing utilities."""

from agri_terramind.eval.boundary import (
    BootstrapCI,
    BoundaryMetrics,
    aggregate_boundary_metrics,
    binary_dilate_disk,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
    extract_class_boundaries,
)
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
    "BootstrapCI",
    "BoundaryMetrics",
    "LeakageReport",
    "ProjectedBBox",
    "SegmentationSummary",
    "aggregate_boundary_metrics",
    "audit_split_leakage",
    "binary_dilate_disk",
    "bootstrap_patch_metric_ci",
    "compute_boundary_metrics",
    "compute_confusion_matrix",
    "extract_class_boundaries",
    "summarize_confusion_matrix",
]
