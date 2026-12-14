"""Bronze-Silver-Gold geospatial data engineering helpers for PASTIS (Europe / France).

Pure-Python and NumPy logic lives here so local unit, integration, and failure-path
tests run without heavy GDAL/rasterio dependencies; remote execution scripts import
rasterio, geopandas, pystac, rio-cogeo, and remotezip on the remote compute backend.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

PASTIS_DOI = "10.5281/zenodo.5012942"
PASTIS_LICENSE = "CC-BY-4.0"
PASTIS_ZENODO_URL = "https://zenodo.org/records/5012942/files/PASTIS.zip?download=1"
PASTIS_ARCHIVE_MD5 = "cfc441bf18137ff0bbf4fad58828fb98"
PASTIS_NATIVE_CRS = "EPSG:2154"

# Official PASTIS Sentinel-2 L2A 10-band order (B02..B12, omitting B01 Coastal Aerosol
# and B09 Water Vapor). Values are bottom-of-atmosphere reflectance * 10,000 acquired
# in 2018-2019 (pre-Sentinel-2 Processing Baseline 04.00; no +1000 DN offset).
# TerraMind compatibility:
#   - Encoder backbones (terramind_v1_{tiny,small,base}): directly supported via
#     backbone_bands={"S2L2A": list(PASTIS_BAND_NAMES_TERRAMIND)}.
#   - Generative 12-band S2L2A models (terramind_v1_*_generate): NOT drop-in compatible
#     without adapting for missing COASTAL_AEROSOL (B01) and WATER_VAPOR (B09).
PASTIS_BAND_NAMES_TERRAMIND: tuple[str, ...] = (
    "BLUE",        # B02 (10m, 490nm)
    "GREEN",       # B03 (10m, 560nm)
    "RED",         # B04 (10m, 665nm)
    "RED_EDGE_1",  # B05 (20m -> 10m, 705nm)
    "RED_EDGE_2",  # B06 (20m -> 10m, 740nm)
    "RED_EDGE_3",  # B07 (20m -> 10m, 783nm)
    "NIR_BROAD",   # B08 (10m, 842nm)
    "NIR_NARROW",  # B8A (20m -> 10m, 865nm)
    "SWIR_1",      # B11 (20m -> 10m, 1610nm)
    "SWIR_2",      # B12 (20m -> 10m, 2190nm)
)

PASTIS_SCALING_NOTE = (
    "Sentinel-2 L2A surface reflectance * 10000 (int16/uint16, 2018-2019 pre-PB04.00, "
    "no +1000 offset). Compatible with TerraMind encoder backbones via backbone_bands; "
    "not drop-in compatible with 12-band generative S2L2A without B01/B09 adaptation."
)

# Official PASTIS 19 semantic classes (0=Background, 1..18=Crops, 19=Void)
PASTIS_CLASS_NAMES: tuple[str, ...] = (
    "Background",
    "Meadow",
    "Soft winter wheat",
    "Corn",
    "Winter barley",
    "Winter rapeseed",
    "Spring barley",
    "Sunflower",
    "Grapevine",
    "Beet",
    "Winter triticale",
    "Winter durum wheat",
    "Fruits, vegetables, flowers",
    "Potatoes",
    "Leguminous fodder",
    "Soybeans",
    "Orchard",
    "Mixed cereal",
    "Sorghum",
    "Void label",
)

PASTIS_VOID_CLASS: int = 19
PASTIS_SUPERVISED_CLASS_NAMES: tuple[str, ...] = PASTIS_CLASS_NAMES[:PASTIS_VOID_CLASS]

# Official Sentinel-2 MGRS tile -> native UTM EPSG code
PASTIS_TILE_UTM_CRS: dict[str, str] = {
    "t30uxv": "EPSG:32630",
    "t31tfm": "EPSG:32631",
    "t31tfj": "EPSG:32631",
    "t32ulu": "EPSG:32632",
}


def build_pastis_provenance() -> Any:
    """Return explicit verified DatasetProvenance for the French PASTIS 2018-2019 dataset."""
    from terradune.contracts import PASTIS_M2_BENCHMARK_ID, DatasetProvenance

    return DatasetProvenance(
        dataset_id="pastis_france_2018_2019",
        version="1.0",
        source_uri=PASTIS_ZENODO_URL,
        license=PASTIS_LICENSE,
        doi=PASTIS_DOI,
        native_crs=PASTIS_NATIVE_CRS,
        region="France (4 Sentinel-2 tiles: t30uxv, t31tfj, t31tfm, t32ulu)",
        verified_benchmark_id=PASTIS_M2_BENCHMARK_ID,
    )


def build_pastis_taxonomy() -> Any:
    """Return explicit CropTaxonomy for the 19 supervised PASTIS classes + Void=19."""
    from terradune.contracts import CropTaxonomy

    return CropTaxonomy(
        taxonomy_id="pastis_19_french_crops",
        class_names=PASTIS_SUPERVISED_CLASS_NAMES,
        void_class_id=PASTIS_VOID_CLASS,
        abstained_class_id=255,
    )


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 checksum for a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically write bytes to ``path`` via a sibling temp file to prevent truncation."""
    if len(payload) == 0:
        raise ValueError(f"Refusing to write empty payload to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def verify_or_recover_bronze_files(
    lake_root: Path,
    required_pairs: Sequence[tuple[str, Path]],
    fetcher: Callable[[str], bytes],
    previous_manifest: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Ensure all Bronze files exist, are non-empty, and match recorded SHA-256 checksums.

    If a cached file is missing, empty, or fails SHA-256 verification against
    ``previous_manifest``, it is atomically re-fetched via ``fetcher``.

    Returns ``(bronze_file_records, downloaded_new, reused_valid, recovered_corrupt)``.
    """
    expected_hashes: dict[str, str] = {}
    if previous_manifest and isinstance(previous_manifest.get("files"), list):
        for entry in previous_manifest["files"]:
            if isinstance(entry, Mapping) and "logical_name" in entry and "sha256" in entry:
                expected_hashes[str(entry["logical_name"])] = str(entry["sha256"])

    records: list[dict[str, Any]] = []
    downloaded_new = 0
    reused_valid = 0
    recovered_corrupt = 0

    for logical_name, local_path in required_pairs:
        needs_fetch = False
        was_corrupt = False

        if not local_path.exists():
            needs_fetch = True
        elif local_path.stat().st_size == 0:
            needs_fetch = True
            was_corrupt = True
        else:
            actual_sha = compute_sha256(local_path)
            exp_sha = expected_hashes.get(logical_name)
            if exp_sha is not None and actual_sha != exp_sha:
                needs_fetch = True
                was_corrupt = True

        if needs_fetch:
            payload = fetcher(logical_name)
            atomic_write_bytes(local_path, payload)
            actual_sha = compute_sha256(local_path)
            if was_corrupt:
                recovered_corrupt += 1
            else:
                downloaded_new += 1
        else:
            actual_sha = compute_sha256(local_path)
            reused_valid += 1

        records.append(
            {
                "logical_name": logical_name,
                "relative_path": str(local_path.relative_to(lake_root)),
                "size_bytes": local_path.stat().st_size,
                "sha256": actual_sha,
            }
        )

    return records, downloaded_new, reused_valid, recovered_corrupt


def validate_patch_arrays(
    s2_arr: np.ndarray,
    target_arr: np.ndarray,
    expected_n_dates: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate PASTIS S2 time-series and TARGET arrays, returning semantic mask and stats."""
    if s2_arr.ndim != 4 or s2_arr.shape[1:] != (10, 128, 128):
        raise ValueError(f"Expected S2 shape (T, 10, 128, 128), got {s2_arr.shape}")
    if s2_arr.shape[0] != expected_n_dates:
        raise ValueError(
            f"S2 temporal length {s2_arr.shape[0]} != metadata date count {expected_n_dates}"
        )
    if not np.isfinite(s2_arr).all():
        raise ValueError("S2 array contains NaN or Inf values")

    sem_mask = target_arr[0] if target_arr.ndim == 3 else target_arr
    if sem_mask.shape != (128, 128):
        raise ValueError(f"Expected semantic mask shape (128, 128), got {sem_mask.shape}")
    if not np.isfinite(sem_mask).all():
        raise ValueError("Target mask contains NaN or Inf values")

    min_lbl = int(sem_mask.min())
    max_lbl = int(sem_mask.max())
    if min_lbl < 0 or max_lbl >= len(PASTIS_CLASS_NAMES):
        raise ValueError(
            f"Semantic labels out of range [0, {len(PASTIS_CLASS_NAMES) - 1}]: "
            f"[{min_lbl}, {max_lbl}]"
        )

    stats = {
        "s2_shape": list(s2_arr.shape),
        "s2_dtype": str(s2_arr.dtype),
        "target_shape": list(target_arr.shape),
        "target_dtype": str(target_arr.dtype),
        "s2_min": int(s2_arr.min()),
        "s2_max": int(s2_arr.max()),
        "unique_classes": [int(v) for v in np.unique(sem_mask)],
    }
    return sem_mask.astype(np.uint8, copy=False), stats


def validate_north_up_utm_bounds(
    bounds: tuple[float, float, float, float],
    width: int = 128,
    height: int = 128,
    expected_res_m: float = 10.0,
    tol_m: float = 0.05,
) -> tuple[float, float, list[float]]:
    """Verify north-up UTM bounds match expected pixel spacing and return STAC proj:transform."""
    xmin, ymin, xmax, ymax = bounds
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid bounds (non-positive extent): {bounds}")
    res_x = (xmax - xmin) / float(width)
    res_y = (ymax - ymin) / float(height)
    if abs(res_x - expected_res_m) > tol_m or abs(res_y - expected_res_m) > tol_m:
        raise ValueError(
            f"Pixel resolution ({res_x:.4f}m, {res_y:.4f}m) deviates from "
            f"expected {expected_res_m}m +/- {tol_m}m"
        )
    # Standard GDAL/STAC 6-element north-up affine transform: [a, b, c, d, e, f]
    proj_transform = [round(res_x, 6), 0.0, round(xmin, 6), 0.0, round(-res_y, 6), round(ymax, 6)]
    return round(res_x, 4), round(res_y, 4), proj_transform


def assign_official_split(fold: int) -> str:
    """Map PASTIS official 5-fold index (1..5) to spatially disjoint train/val/test."""
    if fold in (1, 2, 3):
        return "train"
    if fold == 4:
        return "val"
    if fold == 5:
        return "test"
    raise ValueError(f"Invalid PASTIS fold {fold}; expected integer in 1..5")


def select_stratified_subset(
    records: Sequence[Mapping[str, Any]],
    per_fold_tile: int = 1,
) -> list[int]:
    """Deterministically select patch IDs stratified across every (Fold, TILE) cell.

    Within each ``(Fold, TILE)`` stratum, patches are sorted by ``(-Parcel_Cover, ID_PATCH)``
    so agricultural parcel density is well represented while remaining 100% deterministic.
    Note: Selecting highest ``Parcel_Cover`` biases the bounded subset toward denser
    agricultural patches rather than random population averages.
    """
    if per_fold_tile < 1:
        raise ValueError("per_fold_tile must be >= 1")

    buckets: dict[tuple[int, str], list[tuple[float, int]]] = {}
    for rec in records:
        fold = int(rec["Fold"])
        tile = str(rec["TILE"])
        patch_id = int(rec["ID_PATCH"])
        cover = float(rec.get("Parcel_Cover", 0.0))
        buckets.setdefault((fold, tile), []).append((cover, patch_id))

    selected: list[int] = []
    for key in sorted(buckets.keys()):
        candidates = sorted(buckets[key], key=lambda x: (-x[0], x[1]))
        for _, pid in candidates[:per_fold_tile]:
            selected.append(pid)
    return selected


def select_phenological_timesteps(
    dates_s2: Mapping[str, int] | Sequence[int],
    n_timesteps: int = 3,
    max_date: str | None = None,
) -> tuple[list[int], list[str]]:
    """Select ``n_timesteps`` evenly spaced chronological observations from a patch time series.

    Selection uses acquisition dates only (never target labels). For in-season forecasting,
    pass ``max_date`` (``YYYY-MM-DD``) to exclude future observations after the cutoff.
    """
    if n_timesteps < 1:
        raise ValueError("n_timesteps must be >= 1")

    max_yyyymmdd = int(max_date.replace("-", "")) if max_date is not None else None

    pairs: list[tuple[int, int]] = []
    if isinstance(dates_s2, Mapping):
        for k, v in dates_s2.items():
            iv = int(v)
            if max_yyyymmdd is None or iv <= max_yyyymmdd:
                pairs.append((int(k), iv))
    else:
        for idx, v in enumerate(dates_s2):
            iv = int(v)
            if max_yyyymmdd is None or iv <= max_yyyymmdd:
                pairs.append((idx, iv))

    if len(pairs) < n_timesteps:
        raise ValueError(
            f"Only {len(pairs)} dates available (max_date={max_date}), cannot select {n_timesteps}"
        )

    pairs.sort(key=lambda x: (x[1], x[0]))
    total = len(pairs)
    if n_timesteps == 1:
        chosen_pos = [total // 2]
    else:
        chosen_pos = [
            round((0.15 + 0.70 * i / (n_timesteps - 1)) * (total - 1))
            for i in range(n_timesteps)
        ]

    indices: list[int] = []
    iso_dates: list[str] = []
    for pos in chosen_pos:
        orig_idx, yyyymmdd = pairs[pos]
        s = f"{yyyymmdd:08d}"
        indices.append(orig_idx)
        iso_dates.append(f"{s[0:4]}-{s[4:6]}-{s[6:8]}")
    return indices, iso_dates


def assign_loro_split(tile: str, held_out_tile: str) -> str:
    """Assign Leave-One-Region-Out (LORO) split for a PASTIS Sentinel-2 MGRS tile."""
    valid_tiles = sorted(PASTIS_TILE_UTM_CRS)
    if tile not in PASTIS_TILE_UTM_CRS:
        raise ValueError(f"Unknown PASTIS tile {tile!r}; expected one of {valid_tiles}")
    if held_out_tile not in PASTIS_TILE_UTM_CRS:
        raise ValueError(f"Unknown held_out_tile {held_out_tile!r}; expected one of {valid_tiles}")
    return "test" if tile == held_out_tile else "train"


def select_stratified_random_subset(
    records: Sequence[Mapping[str, Any]],
    per_fold_tile: int = 10,
    seed: int = 42,
) -> list[int]:
    """Deterministically sample ``per_fold_tile`` random patches per ``(Fold, TILE)`` stratum.

    Unlike ``select_stratified_subset`` (which sorts by ``-Parcel_Cover`` for M1 smoke tests),
    this samples uniformly at random within each ``(Fold, TILE)`` cell to avoid parcel-density
    selection bias while preserving exact fold and regional balance.
    """
    if per_fold_tile < 1:
        raise ValueError("per_fold_tile must be >= 1")

    buckets: dict[tuple[int, str], list[int]] = {}
    for rec in records:
        fold = int(rec["Fold"])
        tile = str(rec["TILE"])
        patch_id = int(rec["ID_PATCH"])
        buckets.setdefault((fold, tile), []).append(patch_id)

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for key in sorted(buckets.keys()):
        candidates = sorted(buckets[key])
        k = min(per_fold_tile, len(candidates))
        chosen_idx = rng.choice(len(candidates), size=k, replace=False)
        for idx in sorted(int(i) for i in chosen_idx):
            selected.append(candidates[idx])
    return selected


def aggregate_train_norm_s2_patch(
    norm_data: Mapping[str, Any],
    train_folds: Sequence[int] = (1, 2, 3),
) -> dict[str, list[float]]:
    """Aggregate official ``NORM_S2_patch.json`` statistics strictly over ``train_folds``.

    Never reads validation or test folds. Raises ``ValueError`` if any requested fold is
    missing or does not contain 10-band ``mean`` and ``std`` vectors.
    """
    if not train_folds:
        raise ValueError("train_folds must not be empty")

    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    for fold in train_folds:
        key = f"Fold_{fold}"
        if key not in norm_data:
            raise ValueError(f"Missing fold key {key!r} in NORM_S2_patch.json")
        entry = norm_data[key]
        m = np.asarray(entry["mean"], dtype=np.float64)
        s = np.asarray(entry["std"], dtype=np.float64)
        if m.shape != (10,) or s.shape != (10,):
            raise ValueError(f"Expected 10-band stats in {key}, got mean={m.shape}, std={s.shape}")
        means.append(m)
        stds.append(s)

    # Equal-weight pooled mean & pooled std across requested training folds
    mean_arr = np.stack(means, axis=0)
    std_arr = np.stack(stds, axis=0)
    pooled_mean = mean_arr.mean(axis=0)
    pooled_var = (np.square(std_arr) + np.square(mean_arr - pooled_mean[None, :])).mean(axis=0)
    pooled_std = np.sqrt(np.maximum(pooled_var, 1e-12))
    return {
        "mean": [round(float(v), 6) for v in pooled_mean],
        "std": [round(float(v), 6) for v in pooled_std],
    }
