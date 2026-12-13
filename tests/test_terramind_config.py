"""Unit tests for TerraMind config, class weighting, DOY encoding, and checkpoint sync."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agri_terramind.features.spectral import ChannelNormalizationStats
from agri_terramind.models import (
    TerraMindExperimentConfig,
    compute_class_weights,
    compute_temporal_displacement_stats,
    encode_acquisition_dates_doy,
    export_checkpoint_bundle,
    prepare_terramind_s2_tensor,
    verify_and_restore_checkpoint_bundle,
)


def test_terramind_config_serialization() -> None:
    cfg = TerraMindExperimentConfig(
        name="tm_tiny_frozen_wce",
        backbone_name="terramind_v1_tiny",
        freeze_backbone=True,
    )
    d = cfg.to_dict()
    assert d["backbone_name"] == "terramind_v1_tiny"
    assert len(d["backbone_bands"]["S2L2A"]) == 10
    assert d["ignore_index"] == 19
    assert d["num_classes"] == 19


def test_compute_class_weights_excludes_void_and_absent_classes() -> None:
    mask = np.zeros((20, 20), dtype=np.int64)
    mask[:2, :5] = 1  # rare class (10 px)
    mask[2:4, :] = 19  # void (40 px) -> must be ignored
    # class 2 has 0 pixels -> must get 0.0 weight (not inf/nan)

    w_none = compute_class_weights([mask], num_classes=4, ignore_index=19, mode="none")
    assert np.allclose(w_none, 1.0)

    w_sqrt = compute_class_weights([mask], num_classes=4, ignore_index=19, mode="sqrt_inv")
    assert w_sqrt.shape == (4,)
    assert np.isfinite(w_sqrt).all()
    assert w_sqrt[1] > w_sqrt[0]  # rare class gets higher weight than dominant class
    assert w_sqrt[2] == 0.0
    assert w_sqrt[3] == 0.0
    assert np.isclose(w_sqrt[:2].mean(), 1.0, atol=1e-5)

    w_log = compute_class_weights([mask], num_classes=4, ignore_index=19, mode="log_inv")
    assert w_log[1] > w_log[0]
    assert w_log[2] == 0.0


def test_prepare_terramind_s2_tensor_read_only_and_layouts() -> None:
    raw = np.full((6, 10, 8, 8), 2000, dtype=np.int16)
    raw_copy = raw.copy()
    stats = ChannelNormalizationStats(
        mean=tuple([0.1] * 10),
        std=tuple([0.05] * 10),
        n_pixels_fitted=100,
        reflectance_scale=10000.0,
    )
    cthw = prepare_terramind_s2_tensor(raw, stats, layout="CTHW")
    tchw = prepare_terramind_s2_tensor(raw, stats, layout="TCHW")
    assert cthw.shape == (10, 6, 8, 8)
    assert tchw.shape == (6, 10, 8, 8)
    assert np.allclose(cthw, 2.0, atol=1e-5)  # (0.2 - 0.1) / 0.05 = 2.0
    assert np.array_equal(raw, raw_copy)  # strictly read-only


def test_encode_acquisition_dates_doy_cyclic_continuity() -> None:
    enc = encode_acquisition_dates_doy(["2018-12-31", "2019-01-01", "2019-07-02"])
    assert enc.shape == (3, 3)
    # Dec 31 and Jan 1 should be nearly identical on the unit circle
    dist_wrap = np.linalg.norm(enc[0, :2] - enc[1, :2])
    dist_summer = np.linalg.norm(enc[1, :2] - enc[2, :2])
    assert dist_wrap < 0.05
    assert dist_summer > 1.8
    # Season progress increases monotonically
    assert enc[0, 2] < enc[1, 2] < enc[2, 2]


def test_compute_temporal_displacement_stats() -> None:
    sel = [["2018-10-02", "2019-03-10"], ["2019-01-15", "2019-06-01"]]
    base = [["2018-12-01", "2019-03-10"], ["2019-01-05", "2019-06-01"]]
    stats = compute_temporal_displacement_stats(sel, base)
    assert stats["total_frames"] == 4
    assert stats["replaced_frames"] == 2
    assert stats["max_abs_shift_days"] == 60
    assert stats["frames_shift_gt_30d"] == 1
    assert stats["frames_shift_gt_45d"] == 1


def test_checkpoint_bundle_export_verify_and_corruption_detection(tmp_path: Path) -> None:
    src = tmp_path / "vm_run"
    bundle = tmp_path / "off_vm_bundle"
    restored = tmp_path / "fresh_vm"
    src.mkdir()
    (src / "model.pt").write_bytes(b"fake-weights-12345")
    (src / "state.json").write_text('{"epoch": 5, "best_val_miou": 0.41}', encoding="utf-8")

    manifest = export_checkpoint_bundle(
        source_dir=src,
        bundle_dir=bundle,
        run_id="exp005_smoke",
        metadata={"epoch": 5, "backbone": "terramind_v1_tiny"},
        required_files=["model.pt", "state.json"],
    )
    assert manifest["run_id"] == "exp005_smoke"
    assert len(manifest["files"]) == 2

    restored_manifest = verify_and_restore_checkpoint_bundle(bundle, restored)
    assert restored_manifest["run_id"] == "exp005_smoke"
    assert (restored / "model.pt").read_bytes() == b"fake-weights-12345"

    # Tamper with bundle file -> must fail SHA-256 verification
    (bundle / "model.pt").write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_and_restore_checkpoint_bundle(bundle, tmp_path / "fresh_vm_2")
