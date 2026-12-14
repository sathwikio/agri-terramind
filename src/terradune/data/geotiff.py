"""Optional GeoTIFF/COG reader returning validated ``SatelliteObservationCube`` objects.

Requires the ``[geo]`` optional dependency group (``pip install 'terradune[geo]'``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from terradune._optional import require_optional_module

if TYPE_CHECKING:
    from terradune.contracts import (
        BandSchema,
        DatasetProvenance,
        SatelliteObservationCube,
    )


def load_geotiff_observation_cube(
    paths: Sequence[Path | str],
    *,
    acquisition_dates: Sequence[str],
    band_schema: BandSchema,
    patch_id: int,
    tile: str,
    fold: int | None = None,
    max_date: str | None = None,
    dataset: DatasetProvenance | None = None,
    date_provenance: str = "geotiff_user_supplied",
) -> SatelliteObservationCube:
    """Load a time series of co-registered GeoTIFF/COG files into a ``SatelliteObservationCube``.

    Parameters
    ----------
    paths:
        Ordered sequence of GeoTIFF paths matching ``acquisition_dates``.
    acquisition_dates:
        ISO-8601 dates (``YYYY-MM-DD``) for each raster in ``paths``.
    band_schema:
        Expected band ordering and radiometric scaling contract.
    patch_id:
        Integer spatial unit identifier.
    tile:
        Region or tile identifier.
    """
    if not paths:
        raise ValueError("paths must contain at least one GeoTIFF file")
    if len(paths) != len(acquisition_dates):
        raise ValueError(
            f"Length mismatch: {len(paths)} paths vs {len(acquisition_dates)} acquisition_dates"
        )

    rasterio = require_optional_module(
        "rasterio",
        extra="geo",
        feature="GeoTIFF/COG ingestion (load_geotiff_observation_cube)",
    )

    frames: list[np.ndarray] = []
    ref_crs: str | None = None
    ref_shape: tuple[int, int] | None = None
    ref_transform: tuple[float, float, float, float, float, float] | None = None
    ref_extent: tuple[float, float, float, float] | None = None
    ref_res: float | None = None
    ref_epsg: int | None = None

    for idx, raw_path in enumerate(paths):
        p = Path(raw_path)
        with rasterio.open(p) as src:
            crs_str = src.crs.to_string() if src.crs is not None else ""
            if not crs_str:
                raise ValueError(f"GeoTIFF {p} has no CRS metadata")
            epsg_val = src.crs.to_epsg() if hasattr(src.crs, "to_epsg") else None
            shape_hw = (int(src.height), int(src.width))
            t = src.transform
            affine = (float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f))
            b = src.bounds
            extent = (float(b.left), float(b.bottom), float(b.right), float(b.top))
            res_x = abs(float(t.a))
            arr = src.read()  # (C, H, W)

        if arr.shape[0] != band_schema.num_bands:
            raise ValueError(
                f"GeoTIFF {p} has {arr.shape[0]} bands, expected {band_schema.num_bands} "
                f"for BandSchema(sensor={band_schema.sensor!r})"
            )
        if idx == 0:
            ref_crs = crs_str
            ref_shape = shape_hw
            ref_transform = affine
            ref_extent = extent
            ref_res = res_x if res_x > 0 else 10.0
            ref_epsg = int(epsg_val) if isinstance(epsg_val, int) and epsg_val > 0 else None
        else:
            if crs_str != ref_crs:
                raise ValueError(f"CRS mismatch in {p}: {crs_str!r} != {ref_crs!r}")
            if shape_hw != ref_shape:
                raise ValueError(f"Shape mismatch in {p}: {shape_hw} != {ref_shape}")
        frames.append(arr)

    from terradune.contracts import SatelliteObservationCube
    from terradune.perception.contracts import SpatialMetadata, TemporalMetadata

    assert ref_crs is not None and ref_shape is not None and ref_res is not None
    spatial = SpatialMetadata(
        patch_id=patch_id,
        tile=tile,
        native_crs=ref_crs,
        resolution_m=ref_res,
        shape_hw=ref_shape,
        utm_epsg=ref_epsg,
        affine_transform=ref_transform,
        extent=ref_extent,
        fold=fold,
    )
    temporal = TemporalMetadata(
        acquisition_dates=tuple(str(d) for d in acquisition_dates),
        max_date=max_date or str(max(acquisition_dates)),
        date_provenance=date_provenance,
    )
    return SatelliteObservationCube(
        data=np.stack(frames, axis=0),
        band_schema=band_schema,
        spatial=spatial,
        temporal=temporal,
        dataset=dataset,
    )
