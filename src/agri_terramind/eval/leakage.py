"""Spatial and identifier leakage checks in native projected CRS."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectedBBox:
    """Axis-aligned chip footprint in a native projected CRS (units in meters)."""

    chip_id: str
    crs: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.xmin + self.xmax) * 0.5, (self.ymin + self.ymax) * 0.5)


@dataclass(frozen=True)
class LeakageReport:
    """Exact duplicate and projected-CRS spatial proximity audit between two splits."""

    duplicate_chip_ids: int
    strict_bbox_overlaps: int
    touching_or_overlapping_bboxes: int
    min_centroid_distance_m: float | None
    mixed_crs_pairs_skipped: int


def audit_split_leakage(
    split_a: Sequence[ProjectedBBox],
    split_b: Sequence[ProjectedBBox],
) -> LeakageReport:
    """Compare two dataset splits for exact ID duplicates and native-CRS spatial overlap.

    Strict overlap requires positive intersection area (``min(xmax) > max(xmin)`` and
    ``min(ymax) > max(ymin)``) so adjacent grid chips sharing only an edge are counted
    separately from overlapping footprints.
    """
    ids_a = {box.chip_id for box in split_a}
    ids_b = {box.chip_id for box in split_b}
    duplicates = len(ids_a & ids_b)

    strict_overlaps = 0
    touching_or_overlapping = 0
    mixed_crs = 0
    min_dist = float("inf")

    for a in split_a:
        ax, ay = a.centroid
        for b in split_b:
            if a.crs != b.crs:
                mixed_crs += 1
                continue
            if (a.xmin < b.xmax and a.xmax > b.xmin) and (a.ymin < b.ymax and a.ymax > b.ymin):
                strict_overlaps += 1
                touching_or_overlapping += 1
            elif (a.xmin <= b.xmax and a.xmax >= b.xmin) and (
                a.ymin <= b.ymax and a.ymax >= b.ymin
            ):
                touching_or_overlapping += 1
            bx, by = b.centroid
            dist = float(np.hypot(ax - bx, ay - by))
            if dist < min_dist:
                min_dist = dist

    return LeakageReport(
        duplicate_chip_ids=duplicates,
        strict_bbox_overlaps=strict_overlaps,
        touching_or_overlapping_bboxes=touching_or_overlapping,
        min_centroid_distance_m=round(min_dist, 2) if min_dist < float("inf") else None,
        mixed_crs_pairs_skipped=mixed_crs,
    )
