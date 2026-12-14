"""Optional GeoTIFF/COG reader returning validated ``SatelliteObservationCube`` objects.

Requires the ``[geo]`` optional dependency group (``pip install 'terradune[geo]'``).
"""

from __future__ import annotations

import math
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

    The first raster establishes the grid. Inputs must use the same projected CRS
    and dimensions, with square, north-up pixels. Each corner may differ by at
    most one millionth of a pixel in either axis (absolute tolerance). Rotation,
    shear, flips, and angular coordinate units are unsupported. Reproject or
    resample explicitly before ingestion when needed.

    Files are read in band order without applying scales or offsets. Populated
    band descriptions must match the schema (ignoring case and surrounding
    whitespace). With missing descriptions, the caller supplies band order.
    GDAL band masks and source nodata are mapped to the schema nodata value,
    or NaN if the schema has no sentinel. Affine and extent use native CRS
    units; resolution is expressed in metres.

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
    grid_tolerance = 0.0

    for idx, raw_path in enumerate(paths):
        p = Path(raw_path)
        with rasterio.open(p) as src:
            crs_str = src.crs.to_string() if src.crs is not None else ""
            if not crs_str:
                raise ValueError(f"GeoTIFF {p} has no CRS metadata")
            if not src.crs.is_projected:
                raise ValueError(f"GeoTIFF {p} requires a projected CRS with linear units")
            _, metres_per_unit = src.crs.linear_units_factor
            if not math.isfinite(metres_per_unit) or metres_per_unit <= 0:
                raise ValueError(f"GeoTIFF {p} has invalid CRS linear units")
            epsg_val = src.crs.to_epsg()
            shape_hw = (int(src.height), int(src.width))
            t = src.transform
            affine = (float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f))
            if (
                not all(math.isfinite(value) for value in affine)
                or t.a <= 0 or t.e >= 0 or t.b != 0 or t.d != 0
            ):
                raise ValueError(
                    f"GeoTIFF {p} requires a finite, north-up affine without rotation or shear"
                )
            if not math.isclose(t.a, -t.e, rel_tol=1e-9, abs_tol=0):
                raise ValueError(f"GeoTIFF {p} requires square pixels in its native CRS")
            bounds = src.bounds
            extent = (float(bounds.left), float(bounds.bottom), float(bounds.right),
                      float(bounds.top))
            if not all(math.isfinite(value) for value in extent):
                raise ValueError(f"GeoTIFF {p} has non-finite spatial extent")
            resolution_m = t.a * metres_per_unit
            if not math.isfinite(resolution_m) or resolution_m <= 0:
                raise ValueError(f"GeoTIFF {p} has invalid resolution in metres")
            if src.count != band_schema.num_bands:
                raise ValueError(
                    f"GeoTIFF {p} has {src.count} bands, expected {band_schema.num_bands} "
                    f"for BandSchema(sensor={band_schema.sensor!r})"
                )
            for band, (description, expected) in enumerate(
                zip(src.descriptions, band_schema.band_names, strict=True), start=1
            ):
                if description and description.strip().casefold() != expected.strip().casefold():
                    raise ValueError(
                        f"GeoTIFF {p} band {band} is labelled {description!r}; "
                        f"expected {expected!r}. Reorder or relabel bands before ingestion."
                    )

            if idx == 0:
                ref_crs = crs_str
                ref_shape = shape_hw
                ref_transform = affine
                ref_extent = extent
                ref_res = resolution_m
                grid_tolerance = t.a * 1e-6
                if epsg_val is not None and (
                    32601 <= epsg_val <= 32660 or 32701 <= epsg_val <= 32760
                ):
                    ref_epsg = epsg_val
            else:
                if crs_str != ref_crs:
                    raise ValueError(f"CRS mismatch in {p}: {crs_str!r} != {ref_crs!r}")
                if shape_hw != ref_shape:
                    raise ValueError(f"Shape mismatch in {p}: {shape_hw} != {ref_shape}")
                assert ref_transform is not None and ref_extent is not None
                height, width = shape_hw
                if (
                    abs(t.a - ref_transform[0]) * width > grid_tolerance
                    or abs(t.e - ref_transform[4]) * height > grid_tolerance
                ):
                    raise ValueError(
                        f"Pixel resolution mismatch in {p}; align to the first raster's grid"
                    )
                if any(
                    abs(value - expected) > grid_tolerance
                    for value, expected in zip(extent, ref_extent, strict=True)
                ):
                    raise ValueError(
                        f"Affine origin or extent mismatch in {p}; "
                        "align to the first raster's grid"
                    )

            raster = src.read(masked=True)
            mask = np.ma.getmaskarray(raster) | ~np.isfinite(raster.data)
            for band, nodata in enumerate(src.nodatavals):
                if nodata is not None:
                    mask[band] |= raster.data[band] == nodata
            arr = raster.data
            if mask.any():
                nodata = band_schema.nodata_value
                arr = arr.astype(np.float64)
                arr[mask] = np.nan if nodata is None else nodata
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
