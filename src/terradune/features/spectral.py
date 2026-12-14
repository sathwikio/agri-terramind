"""Pure-NumPy spectral indices, train-only normalization, and multitemporal pixel features.

Designed for 10-band PASTIS Sentinel-2 L2A imagery (B02, B03, B04, B05, B06, B07, B08,
B8A, B11, B12; reflectance * 10,000, pre-PB04.00). Never mutates raw input observations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from terradune.data.pastis import PASTIS_BAND_NAMES_TERRAMIND

PASTIS_BAND_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(PASTIS_BAND_NAMES_TERRAMIND)
}

SPECTRAL_INDEX_NAMES: tuple[str, ...] = (
    "NDVI",   # Normalized Difference Vegetation Index: (B08 - B04) / (B08 + B04)
    "NDWI",   # McFeeters Normalized Difference Water Index: (B03 - B08) / (B03 + B08)
    "NDMI",   # Gao Normalized Difference Moisture Index: (B08 - B11) / (B08 + B11)
    "EVI",    # Enhanced Vegetation Index: 2.5 * (B08 - B04) / (B08 + 6*B04 - 7.5*B02 + 1)
    "NDRE1",  # Red-Edge Normalized Difference Vegetation Index: (B08 - B05) / (B08 + B05)
    "NBR",    # Normalized Burn Ratio / Crop Residue: (B08 - B12) / (B08 + B12)
    "BSI",    # Bare Soil Index: ((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))
)

CORE_TEMPORAL_SUMMARY_INDICES: tuple[str, ...] = ("NDVI", "NDMI", "NDRE1", "BSI")
PEAK_TIMING_INDICES: tuple[str, ...] = ("NDVI", "NDRE1")


@dataclass(frozen=True)
class ChannelNormalizationStats:
    """Per-band mean and standard deviation fitted strictly on training-split observations."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    n_pixels_fitted: int
    reflectance_scale: float = 10000.0

    def to_dict(self) -> dict[str, object]:
        return {
            "mean": [round(v, 6) for v in self.mean],
            "std": [round(v, 6) for v in self.std],
            "n_pixels_fitted": self.n_pixels_fitted,
            "reflectance_scale": self.reflectance_scale,
        }


def scale_s2_reflectance(
    s2_arr: NDArray[np.number],
    reflectance_scale: float = 10000.0,
    clip_min: float = 0.0,
    clip_max: float = 1.5,
    *,
    radiometric_offset: float = 0.0,
    expected_bands: int | None = 10,
) -> NDArray[np.float32]:
    """Convert raw Sentinel-2 L2A DN to clipped float32 surface reflectance.

    Supports Sentinel-2 PB04.00 radiometric offsets (e.g., ``radiometric_offset=-1000.0``)
    and arbitrary band counts when ``expected_bands=None``. Never mutates ``s2_arr``.
    """
    if s2_arr.ndim != 4 or (expected_bands is not None and s2_arr.shape[1] != expected_bands):
        raise ValueError(
            f"Expected S2 array of shape (T, {expected_bands or 'C'}, H, W), got {s2_arr.shape}"
        )
    if reflectance_scale <= 0.0:
        raise ValueError("reflectance_scale must be > 0")
    refl = (
        s2_arr.astype(np.float32, copy=True) + np.float32(radiometric_offset)
    ) / np.float32(reflectance_scale)
    np.clip(refl, clip_min, clip_max, out=refl)
    return refl


def compute_spectral_indices(
    s2_refl: NDArray[np.floating],
    eps: float = 1e-6,
    *,
    band_index: Mapping[str, int] | None = None,
) -> NDArray[np.float32]:
    """Compute 7 established vegetation, moisture, and bare-soil indices from reflectance.

    Parameters
    ----------
    s2_refl:
        Float reflectance array of shape ``(T, C, H, W)`` in ``[0, ~1.5]``.
    band_index:
        Optional mapping from canonical band names (``BLUE``, ``GREEN``, ``RED``,
        ``RED_EDGE_1``, ``NIR_BROAD``, ``SWIR_1``, ``SWIR_2``) to channel indices.
        Defaults to ``PASTIS_BAND_INDEX`` (10-band Sentinel-2 L2A order).

    Returns
    -------
    NDArray[np.float32]
        Array of shape ``(T, 7, H, W)`` ordered according to ``SPECTRAL_INDEX_NAMES``.
    """
    if s2_refl.ndim != 4:
        raise ValueError(f"Expected reflectance shape (T, C, H, W), got {s2_refl.shape}")
    bidx = PASTIS_BAND_INDEX if band_index is None else band_index
    if band_index is None and s2_refl.shape[1] != 10:
        raise ValueError(f"Expected reflectance shape (T, 10, H, W), got {s2_refl.shape}")

    required = ("BLUE", "GREEN", "RED", "RED_EDGE_1", "NIR_BROAD", "SWIR_1", "SWIR_2")
    for name in required:
        if name not in bidx:
            raise KeyError(f"band_index is missing required band {name!r}")
        idx = bidx[name]
        if idx < 0 or idx >= s2_refl.shape[1]:
            raise ValueError(
                f"Band {name!r} index {idx} out of range for C={s2_refl.shape[1]}"
            )

    e = np.float32(eps)
    b02 = s2_refl[:, bidx["BLUE"]].astype(np.float32, copy=False)
    b03 = s2_refl[:, bidx["GREEN"]].astype(np.float32, copy=False)
    b04 = s2_refl[:, bidx["RED"]].astype(np.float32, copy=False)
    b05 = s2_refl[:, bidx["RED_EDGE_1"]].astype(np.float32, copy=False)
    b08 = s2_refl[:, bidx["NIR_BROAD"]].astype(np.float32, copy=False)
    b11 = s2_refl[:, bidx["SWIR_1"]].astype(np.float32, copy=False)
    b12 = s2_refl[:, bidx["SWIR_2"]].astype(np.float32, copy=False)

    ndvi = np.clip((b08 - b04) / (b08 + b04 + e), -1.0, 1.0)
    ndwi = np.clip((b03 - b08) / (b03 + b08 + e), -1.0, 1.0)
    ndmi = np.clip((b08 - b11) / (b08 + b11 + e), -1.0, 1.0)

    evi_denom = b08 + np.float32(6.0) * b04 - np.float32(7.5) * b02 + np.float32(1.0)
    # Guard against near-zero denominators on extreme non-vegetated pixels
    safe_evi_denom = np.where(np.abs(evi_denom) < e, np.where(evi_denom >= 0, e, -e), evi_denom)
    evi = np.clip(np.float32(2.5) * (b08 - b04) / safe_evi_denom, -2.0, 2.0)

    ndre1 = np.clip((b08 - b05) / (b08 + b05 + e), -1.0, 1.0)
    nbr = np.clip((b08 - b12) / (b08 + b12 + e), -1.0, 1.0)

    bsi_num = (b11 + b04) - (b08 + b02)
    bsi_den = (b11 + b04) + (b08 + b02) + e
    bsi = np.clip(bsi_num / bsi_den, -1.0, 1.0)

    return np.stack([ndvi, ndwi, ndmi, evi, ndre1, nbr, bsi], axis=1).astype(np.float32)


def fit_channel_normalization(
    train_s2_arrays: Sequence[NDArray[np.number]],
    reflectance_scale: float = 10000.0,
) -> ChannelNormalizationStats:
    """Fit per-band mean and std strictly from training-split ``(T, 10, H, W)`` arrays.

    Uses float64 sum and sum-of-squares accumulation for numerical stability across millions
    of pixels. Never pass validation or test arrays into this function.
    """
    if not train_s2_arrays:
        raise ValueError("train_s2_arrays must contain at least one training patch")

    sum_c = np.zeros(10, dtype=np.float64)
    sq_sum_c = np.zeros(10, dtype=np.float64)
    total_pixels = 0

    for arr in train_s2_arrays:
        refl = scale_s2_reflectance(arr, reflectance_scale=reflectance_scale)
        t, c, h, w = refl.shape
        flat = refl.transpose(1, 0, 2, 3).reshape(c, -1).astype(np.float64, copy=False)
        sum_c += flat.sum(axis=1)
        sq_sum_c += np.square(flat).sum(axis=1)
        total_pixels += t * h * w

    if total_pixels == 0:
        raise ValueError("No pixels found in train_s2_arrays")

    mean = sum_c / float(total_pixels)
    var = np.maximum(sq_sum_c / float(total_pixels) - np.square(mean), 1e-12)
    std = np.sqrt(var)

    return ChannelNormalizationStats(
        mean=tuple(float(v) for v in mean),
        std=tuple(float(v) for v in std),
        n_pixels_fitted=int(total_pixels),
        reflectance_scale=reflectance_scale,
    )


def apply_channel_normalization(
    s2_refl: NDArray[np.floating],
    stats: ChannelNormalizationStats,
) -> NDArray[np.float32]:
    """Standardize ``(T, 10, H, W)`` reflectance using training-fitted channel statistics."""
    if s2_refl.ndim != 4 or s2_refl.shape[1] != 10:
        raise ValueError(f"Expected reflectance shape (T, 10, H, W), got {s2_refl.shape}")
    mean = np.asarray(stats.mean, dtype=np.float32).reshape(1, 10, 1, 1)
    std = np.asarray(stats.std, dtype=np.float32).reshape(1, 10, 1, 1)
    return ((s2_refl.astype(np.float32, copy=False) - mean) / std).astype(np.float32)


def extract_multitemporal_pixel_features(
    s2_selected: NDArray[np.number],
    norm_stats: ChannelNormalizationStats | None = None,
    reflectance_scale: float = 10000.0,
) -> tuple[NDArray[np.float32], list[str]]:
    """Build pixel-level multitemporal feature tensor ``(H, W, F)`` and feature names.

    Features per pixel (for ``T`` quality-selected timesteps):
      - ``10 * T`` standardized (or reflectance-scaled) Sentinel-2 bands
      - ``7 * T`` established vegetation/moisture/soil indices
      - ``20`` temporal summary stats (min, max, mean, std, amplitude) for NDVI, NDMI, NDRE1, BSI
      - ``2`` normalized phenological peak timing features (argmax / (T - 1)) for NDVI, NDRE1

    For ``T = 6``, this yields ``60 + 42 + 20 + 2 = 124`` float32 features per pixel.
    Original ``s2_selected`` is never mutated.
    """
    refl = scale_s2_reflectance(s2_selected, reflectance_scale=reflectance_scale)
    t_steps, _, h, w = refl.shape

    bands_feat = apply_channel_normalization(refl, norm_stats) if norm_stats is not None else refl
    indices_feat = compute_spectral_indices(refl)

    feature_planes: list[NDArray[np.float32]] = []
    feature_names: list[str] = []

    # 1. Per-timestep 10 spectral bands
    for t in range(t_steps):
        for b_idx, b_name in enumerate(PASTIS_BAND_NAMES_TERRAMIND):
            feature_planes.append(bands_feat[t, b_idx])
            feature_names.append(f"t{t}_{b_name}")

    # 2. Per-timestep 7 spectral indices
    for t in range(t_steps):
        for i_idx, i_name in enumerate(SPECTRAL_INDEX_NAMES):
            feature_planes.append(indices_feat[t, i_idx])
            feature_names.append(f"t{t}_{i_name}")

    # 3. Temporal phenological summary statistics across T
    idx_lookup = {name: i for i, name in enumerate(SPECTRAL_INDEX_NAMES)}
    for i_name in CORE_TEMPORAL_SUMMARY_INDICES:
        series = indices_feat[:, idx_lookup[i_name], :, :]  # (T, H, W)
        s_min = series.min(axis=0)
        s_max = series.max(axis=0)
        s_mean = series.mean(axis=0)
        s_std = series.std(axis=0)
        s_amp = s_max - s_min
        feature_planes.extend([s_min, s_max, s_mean, s_std, s_amp])
        feature_names.extend(
            [
                f"{i_name}_min",
                f"{i_name}_max",
                f"{i_name}_mean",
                f"{i_name}_std",
                f"{i_name}_amp",
            ]
        )

    # 4. Normalized phenological peak timing in [0, 1]
    denom = float(max(1, t_steps - 1))
    for i_name in PEAK_TIMING_INDICES:
        series = indices_feat[:, idx_lookup[i_name], :, :]
        peak_pos = np.argmax(series, axis=0).astype(np.float32) / np.float32(denom)
        feature_planes.append(peak_pos)
        feature_names.append(f"{i_name}_peak_pos")

    # Stack to (H, W, F)
    feat_hw_f = np.stack(feature_planes, axis=-1).astype(np.float32, copy=False)
    assert feat_hw_f.shape == (h, w, len(feature_names))
    return feat_hw_f, feature_names


def sample_supervised_pixels(
    features_hw_f: NDArray[np.float32],
    sem_mask: NDArray[np.integer],
    max_pixels: int | None = None,
    ignore_index: int = 19,
    num_classes: int = 19,
    seed: int = 42,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Extract valid supervised ``(X, y)`` pixel rows, strictly excluding ``ignore_index``.

    Pixels with ``sem_mask == ignore_index`` (PASTIS Void label = 19) or outside
    ``[0, num_classes)`` are always excluded.
    """
    if features_hw_f.ndim != 3:
        raise ValueError(f"Expected features shape (H, W, F), got {features_hw_f.shape}")
    if sem_mask.shape != features_hw_f.shape[:2]:
        raise ValueError(
            f"Spatial shape mismatch: features={features_hw_f.shape[:2]} vs mask={sem_mask.shape}"
        )

    valid = (sem_mask != ignore_index) & (sem_mask >= 0) & (sem_mask < num_classes)
    x_valid = features_hw_f[valid]
    y_valid = sem_mask[valid].astype(np.int64, copy=False)

    if max_pixels is not None and len(y_valid) > max_pixels:
        if max_pixels < 1:
            raise ValueError("max_pixels must be >= 1 when specified")
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(y_valid), size=max_pixels, replace=False)
        chosen.sort()
        return x_valid[chosen], y_valid[chosen]

    return x_valid, y_valid
