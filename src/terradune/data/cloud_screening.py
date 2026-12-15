"""Cloud, cloud-shadow, and snow/nodata screening for 10-band PASTIS Sentinel-2 L2A time series.

PASTIS provides 10 Sentinel-2 L2A surface reflectance bands (B02, B03, B04, B05, B06, B07,
B08, B8A, B11, B12; scaled by 10,000, pre-PB04.00) and does NOT include Sen2Cor SCL masks,
B01 (Coastal Aerosol), B09 (Water Vapor), B10 (Cirrus 1375nm), or solar/view geometry angles.

Consequently, cloud detectors requiring B01/B09/B10 (e.g., ``s2cloudless``) are not directly
applicable without fabricating missing bands. This module implements a transparent, physically
grounded 10-band spectral + multi-temporal quality screening method that:
  1. Preserves original satellite arrays untouched (strictly read-only).
  2. Flags nodata/invalid pixels, snow/ice (NDSI), thick clouds, bright haze/thin clouds,
     and transient cloud shadows (combining spectral darkness with multi-temporal NIR/SWIR
     drop relative to each pixel's own clear-sky baseline to suppress permanent dark surfaces).
  3. Supports quality-aware phenological timestep selection with strict ``max_date`` temporal
     guarding (the multi-temporal shadow baseline is computed ONLY on dates <= ``max_date``).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Band indices in official PASTIS 10-band Sentinel-2 L2A order
_IDX_B02 = 0  # BLUE (490 nm)
_IDX_B03 = 1  # GREEN (560 nm)
_IDX_B04 = 2  # RED (665 nm)
_IDX_B08 = 6  # NIR_BROAD (842 nm)
_IDX_B11 = 8  # SWIR_1 (1610 nm)


@dataclass(frozen=True)
class TimestepQuality:
    """Observation quality summary for a single Sentinel-2 acquisition."""

    orig_index: int
    yyyymmdd: int
    iso_date: str
    cloud_fraction: float
    shadow_fraction: float
    snow_fraction: float
    nodata_fraction: float
    invalid_fraction: float
    clear_fraction: float


@dataclass(frozen=True)
class QualitySelectionResult:
    """Comparison of quality-aware vs. chronological quantile timestep selection."""

    indices: list[int]
    iso_dates: list[str]
    selected_qualities: list[TimestepQuality]
    baseline_indices: list[int]
    baseline_iso_dates: list[str]
    baseline_qualities: list[TimestepQuality]
    all_qualities: list[TimestepQuality]
    quality_warnings: list[str]


def _format_iso_date(yyyymmdd: int) -> str:
    s = f"{yyyymmdd:08d}"
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"


def _normalize_date_pairs(
    dates_s2: Mapping[str, int] | Sequence[int],
    n_frames: int,
    max_date: str | None = None,
) -> list[tuple[int, int]]:
    """Return chronologically sorted ``(orig_index, yyyymmdd)`` pairs <= ``max_date``."""
    max_yyyymmdd = int(max_date.replace("-", "")) if max_date is not None else None
    pairs: list[tuple[int, int]] = []
    if isinstance(dates_s2, Mapping):
        for k, v in dates_s2.items():
            idx = int(k)
            iv = int(v)
            if idx < 0 or idx >= n_frames:
                raise ValueError(f"Date index {idx} out of bounds for {n_frames} frames")
            if max_yyyymmdd is None or iv <= max_yyyymmdd:
                pairs.append((idx, iv))
    else:
        if len(dates_s2) != n_frames:
            raise ValueError(
                f"dates_s2 length {len(dates_s2)} does not match S2 temporal length {n_frames}"
            )
        for idx, v in enumerate(dates_s2):
            iv = int(v)
            if max_yyyymmdd is None or iv <= max_yyyymmdd:
                pairs.append((idx, iv))

    pairs.sort(key=lambda x: (x[1], x[0]))
    return pairs


def assess_pixel_quality(
    s2_arr: NDArray[np.number],
    reflectance_scale: float = 10000.0,
    *,
    band_index: Mapping[str, int] | None = None,
    radiometric_offset: float = 0.0,
) -> dict[str, NDArray[np.bool_]]:
    """Compute per-pixel cloud, shadow, snow, and nodata masks for ``(T, C, H, W)`` S2 data.

    Original ``s2_arr`` is never mutated. All masks have boolean shape ``(T, H, W)``.
    When ``band_index`` is omitted, assumes 10-band Sentinel-2 L2A order (B02..B12).
    """
    if s2_arr.ndim != 4 or (band_index is None and s2_arr.shape[1] != 10):
        raise ValueError(f"Expected S2 array of shape (T, 10, H, W), got {s2_arr.shape}")
    if reflectance_scale <= 0.0:
        raise ValueError("reflectance_scale must be > 0")

    if band_index is None:
        i_b02, i_b03, i_b04, i_b08, i_b11 = _IDX_B02, _IDX_B03, _IDX_B04, _IDX_B08, _IDX_B11
    else:
        required = ("BLUE", "GREEN", "RED", "NIR_BROAD", "SWIR_1")
        for name in required:
            if name not in band_index:
                raise KeyError(f"band_index is missing required band {name!r}")
            idx = band_index[name]
            if idx < 0 or idx >= s2_arr.shape[1]:
                raise ValueError(
                    f"Band {name!r} index {idx} out of range for C={s2_arr.shape[1]}"
                )
        i_b02 = band_index["BLUE"]
        i_b03 = band_index["GREEN"]
        i_b04 = band_index["RED"]
        i_b08 = band_index["NIR_BROAD"]
        i_b11 = band_index["SWIR_1"]

    refl = (
        s2_arr.astype(np.float32, copy=True) + np.float32(radiometric_offset)
    ) / np.float32(reflectance_scale)
    eps = np.float32(1e-6)

    # 1. Nodata / invalid pixels:
    #    - all bands <= 0 (zero-fill / missing swath)
    #    - any band <= -0.10 * reflectance_scale (e.g., Sen2Cor -10000 partial-band nodata fill,
    #      while tolerating minor atmospheric over-correction in [-0.05, 0.0])
    #    - any non-finite value
    nodata_fill_threshold = -0.10 * reflectance_scale
    nodata_mask = (
        np.all(s2_arr <= 0, axis=1)
        | np.any(s2_arr <= nodata_fill_threshold, axis=1)
        | np.any(~np.isfinite(refl), axis=1)
    )

    b02 = np.nan_to_num(refl[:, i_b02], nan=0.0, posinf=0.0, neginf=0.0)
    b03 = np.nan_to_num(refl[:, i_b03], nan=0.0, posinf=0.0, neginf=0.0)
    b04 = np.nan_to_num(refl[:, i_b04], nan=0.0, posinf=0.0, neginf=0.0)
    b08 = np.nan_to_num(refl[:, i_b08], nan=0.0, posinf=0.0, neginf=0.0)
    b11 = np.nan_to_num(refl[:, i_b11], nan=0.0, posinf=0.0, neginf=0.0)

    rgb_mean = (b02 + b03 + b04) / np.float32(3.0)
    rgb_max = np.maximum(np.maximum(b02, b03), b04)
    rgb_min = np.minimum(np.minimum(b02, b03), b04)
    achromaticity = (rgb_max - rgb_min) / (rgb_mean + eps)

    ndvi = (b08 - b04) / (b08 + b04 + eps)
    ndsi = (b03 - b11) / (b03 + b11 + eps)

    # 2. Snow / ice (high NDSI, bright visible/NIR, dark SWIR1)
    snow_mask = (~nodata_mask) & (ndsi > 0.40) & (b03 > 0.20) & (b08 > 0.15) & (b11 < 0.12)

    # 3. Thick opaque clouds (bright visible + blue, achromatic, warm SWIR1, low NDVI)
    thick_cloud = (
        (~nodata_mask)
        & (~snow_mask)
        & (b02 >= 0.18)
        & (rgb_mean >= 0.22)
        & (b11 >= 0.12)
        & (ndvi < 0.25)
        & (achromaticity < 0.40)
    )

    # 4. Bright haze / semi-transparent clouds (elevated blue-to-red ratio, low NDVI, SWIR1)
    thin_cloud = (
        (~nodata_mask)
        & (~snow_mask)
        & (~thick_cloud)
        & (b02 >= 0.15)
        & ((b02 / (b04 + eps)) >= 0.85)
        & (b11 >= 0.10)
        & (ndvi < 0.25)
    )

    cloud_mask = thick_cloud | thin_cloud

    # 5. Cloud shadows (spectral darkness + multi-temporal drop vs pixel clear-sky median)
    # Using each pixel's own temporal median suppresses permanent dark surfaces (water, forest).
    non_bright_invalid = ~(nodata_mask | snow_mask | cloud_mask)
    b08_for_med = np.where(non_bright_invalid, b08, np.nan)
    b11_for_med = np.where(non_bright_invalid, b11, np.nan)

    # Compute per-pixel temporal median over clear-candidate dates; fall back to overall median
    # if a pixel has no clear-candidate dates across the entire time series.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med_b08 = np.nanmedian(b08_for_med, axis=0)
        med_b11 = np.nanmedian(b11_for_med, axis=0)
    fallback_b08 = np.median(b08, axis=0)
    fallback_b11 = np.median(b11, axis=0)
    med_b08 = np.where(np.isfinite(med_b08), med_b08, fallback_b08)
    med_b11 = np.where(np.isfinite(med_b11), med_b11, fallback_b11)

    shadow_mask = (
        non_bright_invalid
        & (b08 < 0.18)
        & (b11 < 0.14)
        & (rgb_mean < 0.08)
        & (med_b08[None, :, :] > 0.12)
        & (b08 < np.float32(0.55) * med_b08[None, :, :])
        & (b11 < np.float32(0.65) * med_b11[None, :, :])
    )

    invalid_mask = nodata_mask | snow_mask | cloud_mask | shadow_mask
    clear_mask = ~invalid_mask

    return {
        "nodata_mask": nodata_mask.astype(np.bool_, copy=False),
        "snow_mask": snow_mask.astype(np.bool_, copy=False),
        "cloud_mask": cloud_mask.astype(np.bool_, copy=False),
        "shadow_mask": shadow_mask.astype(np.bool_, copy=False),
        "invalid_mask": invalid_mask.astype(np.bool_, copy=False),
        "clear_mask": clear_mask.astype(np.bool_, copy=False),
    }


def score_timesteps(
    s2_arr: NDArray[np.number],
    dates_s2: Mapping[str, int] | Sequence[int],
    max_date: str | None = None,
    reflectance_scale: float = 10000.0,
) -> list[TimestepQuality]:
    """Score all valid acquisitions <= ``max_date`` in chronological order.

    Crucially, ``assess_pixel_quality`` is run ONLY on the subset of frames ``<= max_date``
    so multi-temporal shadow baselines never leak future observations.
    """
    pairs = _normalize_date_pairs(dates_s2, n_frames=s2_arr.shape[0], max_date=max_date)
    if not pairs:
        return []

    ordered_indices = [orig_idx for orig_idx, _ in pairs]
    sub_arr = s2_arr[ordered_indices]
    masks = assess_pixel_quality(sub_arr, reflectance_scale=reflectance_scale)

    results: list[TimestepQuality] = []
    for pos, (orig_idx, yyyymmdd) in enumerate(pairs):
        cloud_f = float(masks["cloud_mask"][pos].mean())
        shadow_f = float(masks["shadow_mask"][pos].mean())
        snow_f = float(masks["snow_mask"][pos].mean())
        nodata_f = float(masks["nodata_mask"][pos].mean())
        invalid_f = float(masks["invalid_mask"][pos].mean())
        clear_f = float(masks["clear_mask"][pos].mean())
        results.append(
            TimestepQuality(
                orig_index=orig_idx,
                yyyymmdd=yyyymmdd,
                iso_date=_format_iso_date(yyyymmdd),
                cloud_fraction=round(cloud_f, 4),
                shadow_fraction=round(shadow_f, 4),
                snow_fraction=round(snow_f, 4),
                nodata_fraction=round(nodata_f, 4),
                invalid_fraction=round(invalid_f, 4),
                clear_fraction=round(clear_f, 4),
            )
        )
    return results


def select_quality_aware_timesteps(
    s2_arr: NDArray[np.number],
    dates_s2: Mapping[str, int] | Sequence[int],
    n_timesteps: int = 6,
    max_date: str | None = None,
    max_invalid_fraction: float = 0.20,
    proximity_weight: float = 0.05,
    reflectance_scale: float = 10000.0,
) -> QualitySelectionResult:
    """Select ``n_timesteps`` phenologically distributed, quality-screened observations.

    Partitions the chronologically sorted valid acquisitions (``<= max_date``) into
    ``n_timesteps`` contiguous non-overlapping phenological windows centered on the same
    target quantiles used by ``select_phenological_timesteps``. Within each window, chooses
    the acquisition minimizing ``invalid_fraction + proximity_weight * normalized_distance``,
    preferring acquisitions with ``invalid_fraction <= max_invalid_fraction``.

    Original ``s2_arr`` is never modified, and target labels are never consulted.
    """
    if n_timesteps < 1:
        raise ValueError("n_timesteps must be >= 1")
    if not (0.0 <= max_invalid_fraction <= 1.0):
        raise ValueError("max_invalid_fraction must be in [0.0, 1.0]")

    qualities = score_timesteps(
        s2_arr,
        dates_s2,
        max_date=max_date,
        reflectance_scale=reflectance_scale,
    )
    total = len(qualities)
    if total < n_timesteps:
        raise ValueError(
            f"Only {total} dates available (max_date={max_date}), cannot select {n_timesteps}"
        )

    # Exact baseline chronological quantile positions matching select_phenological_timesteps
    if n_timesteps == 1:
        target_positions = [total // 2]
    else:
        target_positions = [
            round((0.15 + 0.70 * i / (n_timesteps - 1)) * (total - 1))
            for i in range(n_timesteps)
        ]

    # Build contiguous non-overlapping phenological windows covering [0, total)
    # Midpoints between adjacent target positions guarantee chronological ordering & uniqueness.
    boundaries = [0]
    for i in range(n_timesteps - 1):
        mid = (target_positions[i] + target_positions[i + 1] + 1) // 2
        # Guarantee each window has at least 1 element
        min_bound = i + 1
        max_bound = total - (n_timesteps - 1 - i)
        boundaries.append(max(min_bound, min(mid, max_bound)))
    boundaries.append(total)

    selected_qualities: list[TimestepQuality] = []
    warnings: list[str] = []

    for w_idx in range(n_timesteps):
        start = boundaries[w_idx]
        end = boundaries[w_idx + 1]
        target_pos = target_positions[w_idx]
        span = max(1, end - start - 1)

        candidates = list(range(start, end))
        clear_candidates = [
            pos for pos in candidates if qualities[pos].invalid_fraction <= max_invalid_fraction
        ]
        pool = clear_candidates if clear_candidates else candidates
        if not clear_candidates:
            best_inv = min(qualities[pos].invalid_fraction for pos in candidates)
            warnings.append(
                f"Window {w_idx} ({qualities[start].iso_date}..{qualities[end - 1].iso_date}): "
                f"no acquisition <= {max_invalid_fraction:.0%} invalid "
                f"(best available: {best_inv:.1%})"
            )

        best_pos = min(
            pool,
            key=lambda pos: (
                qualities[pos].invalid_fraction
                + proximity_weight * (abs(pos - target_pos) / float(span)),
                abs(pos - target_pos),
                pos,
            ),
        )
        selected_qualities.append(qualities[best_pos])

    baseline_qualities = [qualities[pos] for pos in target_positions]

    return QualitySelectionResult(
        indices=[q.orig_index for q in selected_qualities],
        iso_dates=[q.iso_date for q in selected_qualities],
        selected_qualities=selected_qualities,
        baseline_indices=[q.orig_index for q in baseline_qualities],
        baseline_iso_dates=[q.iso_date for q in baseline_qualities],
        baseline_qualities=baseline_qualities,
        all_qualities=qualities,
        quality_warnings=warnings,
    )
