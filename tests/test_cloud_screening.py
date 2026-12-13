"""Automated tests for 10-band PASTIS Sentinel-2 cloud, shadow, and snow screening."""

from __future__ import annotations

import numpy as np
import pytest

from agri_terramind.data import (
    assess_pixel_quality,
    score_timesteps,
    select_quality_aware_timesteps,
)


def _make_clear_vegetation_frame(h: int = 16, w: int = 16) -> np.ndarray:
    """Create a realistic clear-sky vegetated Sentinel-2 L2A frame (DN = refl * 10000)."""
    frame = np.zeros((10, h, w), dtype=np.int16)
    frame[0] = 400   # B02 Blue  (0.04)
    frame[1] = 700   # B03 Green (0.07)
    frame[2] = 500   # B04 Red   (0.05)
    frame[3] = 1100  # B05 RE1   (0.11)
    frame[4] = 2600  # B06 RE2   (0.26)
    frame[5] = 3200  # B07 RE3   (0.32)
    frame[6] = 3800  # B08 NIR   (0.38)
    frame[7] = 3600  # B8A NIRn  (0.36)
    frame[8] = 1800  # B11 SWIR1 (0.18)
    frame[9] = 900   # B12 SWIR2 (0.09)
    return frame


def test_assess_pixel_quality_detects_cloud_shadow_snow_nodata_and_preserves_input() -> None:
    # Build 6-date time series of clear vegetation
    s2 = np.stack([_make_clear_vegetation_frame(16, 16) for _ in range(6)], axis=0)

    # Frame 1: opaque thick cloud in top-left quadrant (bright white + warm SWIR1)
    s2[1, 0, :8, :8] = 4500  # B02
    s2[1, 1, :8, :8] = 4600  # B03
    s2[1, 2, :8, :8] = 4400  # B04
    s2[1, 6, :8, :8] = 4700  # B08
    s2[1, 8, :8, :8] = 2800  # B11

    # Frame 2: transient cloud shadow in bottom-right quadrant (dark relative to clear median)
    s2[2, :, 8:, 8:] = 300
    s2[2, 6, 8:, 8:] = 400   # B08 drops from 0.38 to 0.04 (< 0.55 * 0.38)
    s2[2, 8, 8:, 8:] = 350   # B11 drops from 0.18 to 0.035 (< 0.65 * 0.18)

    # Frame 3: snow in top-right quadrant (high NDSI, bright green/NIR, dark SWIR1)
    s2[3, 0, :8, 8:] = 5000
    s2[3, 1, :8, 8:] = 5200  # B03 = 0.52
    s2[3, 2, :8, 8:] = 5000
    s2[3, 6, :8, 8:] = 4200  # B08 = 0.42
    s2[3, 8, :8, 8:] = 500   # B11 = 0.05 -> NDSI = 0.47/0.57 = 0.82

    # Frame 4: nodata (all zeros) in bottom-left quadrant
    s2[4, :, 8:, :8] = 0

    # Permanent dark water patch across ALL 6 dates at (12:16, 0:4) should NOT be cloud shadow
    s2[:, 0, 12:16, 0:4] = 300
    s2[:, 1, 12:16, 0:4] = 350
    s2[:, 2, 12:16, 0:4] = 250
    s2[:, 6, 12:16, 0:4] = 200   # B08 = 0.02 permanently
    s2[:, 8, 12:16, 0:4] = 150   # B11 = 0.015 permanently

    s2_orig = s2.copy()
    masks = assess_pixel_quality(s2)

    # Original array must be untouched
    assert np.array_equal(s2, s2_orig)

    # Frame 0 & 5: completely clear (including permanent water!)
    assert masks["invalid_mask"][0].sum() == 0
    assert masks["invalid_mask"][5].sum() == 0

    # Frame 1: top-left quadrant flagged as cloud
    assert masks["cloud_mask"][1, :8, :8].all()
    assert not masks["cloud_mask"][1, 8:, 8:].any()

    # Frame 2: bottom-right quadrant flagged as cloud shadow; permanent water NOT flagged
    assert masks["shadow_mask"][2, 8:, 8:].all()
    assert not masks["shadow_mask"][2, 12:16, 0:4].any()

    # Frame 3: top-right quadrant flagged as snow
    assert masks["snow_mask"][3, :8, 8:].all()

    # Frame 4: bottom-left non-water pixels flagged as nodata
    assert masks["nodata_mask"][4, 8:12, :8].all()


def test_quality_aware_selection_replaces_cloudy_quantile_frame() -> None:
    # 12 dates; baseline 3-timestep quantiles pick indices [2, 6, 9]
    s2 = np.stack([_make_clear_vegetation_frame(8, 8) for _ in range(12)], axis=0)
    dates = [20181001 + i * 100 for i in range(3)] + [20190101 + i * 100 for i in range(9)]

    # Make baseline target frame index 6 completely cloudy
    s2[6, 0] = 5000
    s2[6, 1] = 5100
    s2[6, 2] = 4900
    s2[6, 6] = 5000
    s2[6, 8] = 3000

    res = select_quality_aware_timesteps(s2, dates, n_timesteps=3, max_invalid_fraction=0.20)
    assert len(res.indices) == 3
    assert res.iso_dates == sorted(res.iso_dates)
    assert len(set(res.indices)) == 3
    # Baseline picked cloudy frame 6; quality-aware must replace it with a clear neighbor
    assert 6 in res.baseline_indices
    assert 6 not in res.indices
    assert all(q.invalid_fraction == 0.0 for q in res.selected_qualities)
    assert any(q.invalid_fraction == 1.0 for q in res.baseline_qualities)
    assert res.quality_warnings == []


def test_quality_aware_selection_max_date_prevents_future_leakage() -> None:
    s2 = np.stack([_make_clear_vegetation_frame(8, 8) for _ in range(6)], axis=0)
    dates = {
        "0": 20181015,
        "1": 20181201,
        "2": 20190215,
        "3": 20190420,
        "4": 20190710,
        "5": 20190901,
    }
    res = select_quality_aware_timesteps(s2, dates, n_timesteps=3, max_date="2019-03-01")
    assert all(d <= "2019-03-01" for d in res.iso_dates)
    assert len(res.all_qualities) == 3

    # Also test all-cloudy window emits warning rather than crashing AND no RuntimeWarning
    s2_cloudy = s2.copy()
    s2_cloudy[:, 0] = 5000
    s2_cloudy[:, 1] = 5000
    s2_cloudy[:, 2] = 5000
    s2_cloudy[:, 6] = 5000
    s2_cloudy[:, 8] = 3000
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_warn = select_quality_aware_timesteps(s2_cloudy, dates, n_timesteps=2)
    assert len(res_warn.quality_warnings) == 2
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_partial_band_negative_10000_nodata_and_small_negative_tolerance() -> None:
    s2 = np.stack([_make_clear_vegetation_frame(8, 8) for _ in range(3)], axis=0)
    # Single-band Sen2Cor -10000 nodata fill on top-left pixel of frame 0 must be flagged
    s2[0, 3, 0, 0] = -10000
    # Minor Sen2Cor atmospheric over-correction (-150 DN = -0.015 refl) must NOT be nodata
    s2[0, 0, 1, 1] = -150

    masks = assess_pixel_quality(s2)
    assert masks["nodata_mask"][0, 0, 0]
    assert masks["invalid_mask"][0, 0, 0]
    assert not masks["nodata_mask"][0, 1, 1]


def test_cloud_screening_validation_errors() -> None:
    bad_shape = np.zeros((3, 4, 8, 8), dtype=np.int16)
    with pytest.raises(ValueError, match="Expected S2 array"):
        assess_pixel_quality(bad_shape)

    good = np.stack([_make_clear_vegetation_frame(4, 4) for _ in range(3)], axis=0)
    with pytest.raises(ValueError, match="reflectance_scale"):
        assess_pixel_quality(good, reflectance_scale=0.0)
    with pytest.raises(ValueError, match="dates_s2 length"):
        score_timesteps(good, [20190101, 20190201])
    with pytest.raises(ValueError, match="n_timesteps"):
        select_quality_aware_timesteps(good, [20190101, 20190201, 20190301], n_timesteps=0)
    with pytest.raises(ValueError, match="Only 3 dates"):
        select_quality_aware_timesteps(good, [20190101, 20190201, 20190301], n_timesteps=4)
