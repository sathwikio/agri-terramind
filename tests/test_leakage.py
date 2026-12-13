"""Unit tests for native projected-CRS spatial leakage auditing."""

from __future__ import annotations

from agri_terramind.eval import ProjectedBBox, audit_split_leakage


def test_adjacent_grid_chips_not_strictly_overlapping() -> None:
    # Two adjacent 6720m x 6720m chips in EPSG:5070 sharing an exact vertical edge
    train = [ProjectedBBox("chip_001", "EPSG:5070", 0.0, 0.0, 6720.0, 6720.0)]
    val = [ProjectedBBox("chip_002", "EPSG:5070", 6720.0, 0.0, 13440.0, 6720.0)]

    report = audit_split_leakage(train, val)
    assert report.duplicate_chip_ids == 0
    assert report.strict_bbox_overlaps == 0
    assert report.touching_or_overlapping_bboxes == 1
    assert report.min_centroid_distance_m == 6720.0
    assert report.mixed_crs_pairs_skipped == 0


def test_overlapping_and_duplicate_chips_detected() -> None:
    train = [
        ProjectedBBox("chip_001", "EPSG:5070", 0.0, 0.0, 6720.0, 6720.0),
        ProjectedBBox("chip_002", "EPSG:5070", 20000.0, 0.0, 26720.0, 6720.0),
    ]
    val = [
        ProjectedBBox("chip_001", "EPSG:5070", 1000.0, 1000.0, 7720.0, 7720.0),
    ]

    report = audit_split_leakage(train, val)
    assert report.duplicate_chip_ids == 1
    assert report.strict_bbox_overlaps == 1
    assert report.touching_or_overlapping_bboxes == 1
    assert report.min_centroid_distance_m is not None
    assert report.min_centroid_distance_m < 1500.0
