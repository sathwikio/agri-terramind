"""Bronze-Silver-Gold geospatial data engineering helpers for PASTIS (Europe / France).

Pure-Python and NumPy logic lives here so local unit tests run without heavy
GDAL/rasterio dependencies; remote execution scripts import rasterio, geopandas,
pystac, rio-cogeo, and remotezip on the remote compute backend.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PASTIS_DOI = "10.5281/zenodo.5012942"
PASTIS_LICENSE = "CC-BY-4.0"
PASTIS_ZENODO_URL = "https://zenodo.org/records/5012942/files/PASTIS.zip?download=1"
PASTIS_ARCHIVE_MD5 = "cfc441bf18137ff0bbf4fad58828fb98"
PASTIS_NATIVE_CRS = "EPSG:2154"

# Official PASTIS Sentinel-2 L2A 10-band order mapped to TerraMind S2L2A band names
PASTIS_BAND_NAMES_TERRAMIND: tuple[str, ...] = (
    "BLUE",        # B02 (10m)
    "GREEN",       # B03 (10m)
    "RED",         # B04 (10m)
    "RED_EDGE_1",  # B05 (20m -> 10m)
    "RED_EDGE_2",  # B06 (20m -> 10m)
    "RED_EDGE_3",  # B07 (20m -> 10m)
    "NIR_BROAD",   # B08 (10m)
    "NIR_NARROW",  # B8A (20m -> 10m)
    "SWIR_1",      # B11 (20m -> 10m)
    "SWIR_2",      # B12 (20m -> 10m)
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

# Official Sentinel-2 MGRS tile -> native UTM EPSG code
PASTIS_TILE_UTM_CRS: dict[str, str] = {
    "t30uxv": "EPSG:32630",
    "t31tfm": "EPSG:32631",
    "t31tfj": "EPSG:32631",
    "t32ulu": "EPSG:32632",
}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 checksum for a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def assign_official_split(fold: int) -> str:
    """Map PASTIS official 5-fold index (1..5) to spatially independent train/val/test."""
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
) -> tuple[list[int], list[str]]:
    """Select ``n_timesteps`` evenly spaced chronological observations from a patch time series.

    Returns ``(indices, iso_dates)`` sorted chronologically by acquisition date.
    """
    if n_timesteps < 1:
        raise ValueError("n_timesteps must be >= 1")

    pairs: list[tuple[int, int]] = []
    if isinstance(dates_s2, Mapping):
        for k, v in dates_s2.items():
            pairs.append((int(k), int(v)))
    else:
        for idx, v in enumerate(dates_s2):
            pairs.append((idx, int(v)))

    if len(pairs) < n_timesteps:
        raise ValueError(f"Only {len(pairs)} dates available, cannot select {n_timesteps}")

    pairs.sort(key=lambda x: (x[1], x[0]))
    total = len(pairs)
    if n_timesteps == 1:
        chosen_pos = [total // 2]
    else:
        # Pick interior-anchored phenological quantiles (e.g., 15%, 50%, 85% of season)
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
