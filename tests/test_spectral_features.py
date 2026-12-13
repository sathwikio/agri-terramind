"""Automated tests for spectral indices, train-only normalization, and multitemporal features."""

from __future__ import annotations

import numpy as np
import pytest

from agri_terramind.data import (
    PASTIS_SUPERVISED_CLASS_NAMES,
    PASTIS_VOID_CLASS,
    aggregate_train_norm_s2_patch,
    assign_loro_split,
    select_stratified_random_subset,
)
from agri_terramind.features import (
    SPECTRAL_INDEX_NAMES,
    apply_channel_normalization,
    compute_spectral_indices,
    extract_multitemporal_pixel_features,
    fit_channel_normalization,
    sample_supervised_pixels,
    scale_s2_reflectance,
)


def _make_sample_s2(t: int = 6, h: int = 8, w: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(200, 4500, size=(t, 10, h, w), dtype=np.int16)


def test_spectral_indices_physical_values_and_no_nans() -> None:
    # Construct known vegetation pixel: B02=0.05, B03=0.08, B04=0.05, B05=0.10, B08=0.45,
    # B11=0.15, B12=0.07
    refl = np.zeros((1, 10, 2, 2), dtype=np.float32)
    refl[0, 0] = 0.05  # B02
    refl[0, 1] = 0.08  # B03
    refl[0, 2] = 0.05  # B04
    refl[0, 3] = 0.10  # B05
    refl[0, 6] = 0.45  # B08
    refl[0, 8] = 0.15  # B11
    refl[0, 9] = 0.07  # B12

    # Also test all-zero pixel at (1, 1) to verify zero-division safety
    refl[0, :, 1, 1] = 0.0

    idx = compute_spectral_indices(refl)
    assert idx.shape == (1, len(SPECTRAL_INDEX_NAMES), 2, 2)
    assert np.isfinite(idx).all()

    # Expected NDVI at (0, 0) = (0.45 - 0.05) / (0.45 + 0.05) = 0.80
    assert np.isclose(idx[0, 0, 0, 0], 0.80, atol=1e-4)
    # Expected NDMI at (0, 0) = (0.45 - 0.15) / (0.45 + 0.15) = 0.50
    assert np.isclose(idx[0, 2, 0, 0], 0.50, atol=1e-4)
    # Expected NDRE1 at (0, 0) = (0.45 - 0.10) / (0.45 + 0.10) = 0.6364
    assert np.isclose(idx[0, 4, 0, 0], 0.35 / 0.55, atol=1e-4)
    # All-zero pixel must yield finite 0.0
    assert idx[0, 0, 1, 1] == 0.0


def test_train_only_normalization_and_feature_extraction() -> None:
    train_a = _make_sample_s2(t=6, h=8, w=8, seed=1)
    train_b = _make_sample_s2(t=6, h=8, w=8, seed=2)
    raw_copy = train_a.copy()

    stats = fit_channel_normalization([train_a, train_b])
    assert len(stats.mean) == 10
    assert len(stats.std) == 10
    assert stats.n_pixels_fitted == 2 * 6 * 8 * 8
    assert all(s > 0 for s in stats.std)
    assert "mean" in stats.to_dict()

    # Standardized training set should have ~0 mean and ~1 std per channel
    stacked = np.concatenate([scale_s2_reflectance(train_a), scale_s2_reflectance(train_b)], axis=0)
    normed = apply_channel_normalization(stacked, stats)
    assert np.allclose(normed.mean(axis=(0, 2, 3)), 0.0, atol=1e-4)
    assert np.allclose(normed.std(axis=(0, 2, 3)), 1.0, atol=1e-4)

    feat_hw_f, feat_names = extract_multitemporal_pixel_features(train_a, norm_stats=stats)
    # Original input never mutated
    assert np.array_equal(train_a, raw_copy)
    # T=6 -> 60 bands + 42 indices + 20 temporal stats + 2 peak positions = 124 features
    assert feat_hw_f.shape == (8, 8, 124)
    assert len(feat_names) == 124
    assert np.isfinite(feat_hw_f).all()


def test_sample_supervised_pixels_strictly_excludes_void() -> None:
    feat = np.ones((8, 8, 10), dtype=np.float32)
    mask = np.full((8, 8), PASTIS_VOID_CLASS, dtype=np.uint8)
    mask[:4, :4] = 2  # 16 valid pixels of Soft winter wheat
    mask[4:, :4] = 0  # 16 valid pixels of Background

    x_all, y_all = sample_supervised_pixels(feat, mask, ignore_index=PASTIS_VOID_CLASS)
    assert x_all.shape == (32, 10)
    assert PASTIS_VOID_CLASS not in y_all
    assert set(y_all.tolist()) == {0, 2}

    x_sub, y_sub = sample_supervised_pixels(
        feat, mask, max_pixels=10, ignore_index=PASTIS_VOID_CLASS, seed=7
    )
    assert x_sub.shape == (10, 10)
    assert PASTIS_VOID_CLASS not in y_sub


def test_loro_random_subset_and_norm_aggregation() -> None:
    assert len(PASTIS_SUPERVISED_CLASS_NAMES) == 19
    assert assign_loro_split("t30uxv", "t30uxv") == "test"
    assert assign_loro_split("t31tfm", "t30uxv") == "train"
    with pytest.raises(ValueError, match="Unknown PASTIS tile"):
        assign_loro_split("bad_tile", "t30uxv")

    records = [
        {"Fold": f, "TILE": t, "ID_PATCH": f * 1000 + idx}
        for f in (1, 2, 3, 4, 5)
        for t in ("t30uxv", "t31tfm")
        for idx in range(5)
    ]
    sel1 = select_stratified_random_subset(records, per_fold_tile=2, seed=42)
    sel2 = select_stratified_random_subset(records, per_fold_tile=2, seed=42)
    assert sel1 == sel2
    assert len(sel1) == 5 * 2 * 2

    norm_json = {
        "Fold_1": {"mean": [1000.0] * 10, "std": [200.0] * 10},
        "Fold_2": {"mean": [1200.0] * 10, "std": [200.0] * 10},
        "Fold_3": {"mean": [1400.0] * 10, "std": [200.0] * 10},
        "Fold_4": {"mean": [9999.0] * 10, "std": [999.0] * 10},  # Val: must NOT be used!
    }
    agg = aggregate_train_norm_s2_patch(norm_json, train_folds=(1, 2, 3))
    assert np.allclose(agg["mean"], 1200.0)
    # Pooled variance = 200^2 + ((200^2 + 0 + 200^2)/3) = 40000 + 26666.67 -> std = 258.1989
    assert np.allclose(agg["std"], np.sqrt(40000.0 + 80000.0 / 3.0), atol=1e-3)
