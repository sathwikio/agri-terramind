"""Regression checks for scientific input validation."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from terradune import BandSchema, DatasetProvenance, load_geotiff_observation_cube, project_to_wgs84
from terradune.data import build_pastis_provenance
from terradune.reasoning.uncertainty import _has_verified_pastis_provenance


def test_benchmark_identifier_is_not_evidence() -> None:
    reference = build_pastis_provenance()
    assertion = DatasetProvenance(
        dataset_id=reference.dataset_id,
        verified_benchmark_id=reference.verified_benchmark_id,
        native_crs="EPSG:2154",
    )
    assert not _has_verified_pastis_provenance("t32ulu", "EPSG:2154", assertion)
    assert not _has_verified_pastis_provenance("t32ulu", "EPSG:32614", reference)
    assert not _has_verified_pastis_provenance("t32ulu", "EPSG:2154", replace(reference, doi=None))
    assert _has_verified_pastis_provenance("t32ulu", "EPSG:2154", reference)


@pytest.mark.parametrize("coordinate", [float("nan"), float("inf"), "100"])
def test_project_rejects_non_finite_or_non_numeric_coordinates(coordinate: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        project_to_wgs84("EPSG:32614", coordinate, 4_500_000)


@pytest.mark.parametrize(
    ("crs", "x", "y"),
    [("", 0, 0), ("EPSG:4326", 181, 0), ("EPSG:32614", 0, 0),
     ("EPSG:32714", 500_000, 1)],
)
def test_project_rejects_invalid_crs_or_out_of_range_coordinates(
    crs: str, x: float, y: float
) -> None:
    with pytest.raises(ValueError):
        project_to_wgs84(crs, x, y)


def test_unknown_crs_without_geo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyproj", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported CRS"):
        project_to_wgs84("EPSG:987654", 0, 0)


def test_utm_accuracy_against_pyproj() -> None:
    pyproj = pytest.importorskip("pyproj")
    geod = pyproj.Geod(ellps="WGS84")
    maximum_error = 0.0
    for epsg, longitudes, latitudes in [
        (32601, (-179.8, -177, -174.2), (0.12345678, 45.12345678, 83.12345678)),
        (32614, (-101.8, -99, -96.2), (0.12345678, 45.12345678, 83.12345678)),
        (32660, (174.2, 177, 179.8), (0.12345678, 45.12345678, 83.12345678)),
        (32722, (-53.8, -51, -48.2), (-79.12345678, -35.12345678, -0.12345678)),
        (32756, (150.2, 153, 155.8), (-79.12345678, -35.12345678, -0.12345678)),
    ]:
        forward = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
        for longitude in longitudes:
            for latitude in latitudes:
                x, y = forward.transform(longitude, latitude)
                result_lat, result_lon = project_to_wgs84(f"EPSG:{epsg}", x, y)
                _, _, error = geod.inv(longitude, latitude, result_lon, result_lat)
                maximum_error = max(error, maximum_error)
    print(f"Maximum UTM reference error across 45 points: {maximum_error:.6f} m")
    assert maximum_error < 0.10
    assert project_to_wgs84("EPSG:3857", 111319.490793, 0) == (0.0, 1.0)
    with pytest.raises(ValueError, match="Invalid coordinates"):
        project_to_wgs84("EPSG:3035", 1e30, 1e30)


@pytest.mark.parametrize(
    ("transform", "error"),
    [
        ((10, 0, 500010, 0, -10, 4500000), "Affine origin or extent"),
        ((11, 0, 500000, 0, -11, 4500000), "Pixel resolution mismatch"),
        ((10, 1, 500000, 1, -10, 4500000), "north-up affine"),
        ((-10, 0, 500000, 0, -10, 4500000), "north-up affine"),
        ((10, 0, 500000, 0, -20, 4500000), "square pixels"),
    ],
)
def test_real_geotiff_rejects_incompatible_grid(
    tmp_path: Path, transform: tuple[float, ...], error: str
) -> None:
    rasterio = pytest.importorskip("rasterio")
    first, second = tmp_path / "first.tif", tmp_path / "second.tif"
    reference = (10, 0, 500000, 0, -10, 4500000)
    for path, coefficients in [(first, reference), (second, transform)]:
        with rasterio.open(
            path, "w", driver="GTiff", width=4, height=3, count=1,
            dtype="uint16", crs="EPSG:32614", transform=rasterio.Affine(*coefficients),
        ) as raster:
            raster.write(np.ones((1, 3, 4), dtype=np.uint16))
    with pytest.raises(ValueError, match=error):
        load_geotiff_observation_cube(
            [first, second], acquisition_dates=["2025-05-01", "2025-05-02"],
            band_schema=BandSchema("synthetic", ("RED",)), patch_id=1, tile="local",
        )


def test_real_geotiff_band_masks_and_projected_units(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    path = tmp_path / "feet.tif"
    data = np.array([[[100, 999], [100, 100]], [[200, 200], [200, 200]]], dtype=np.uint16)
    with rasterio.open(
        path, "w", driver="GTiff", width=2, height=2, count=2, nodata=999,
        dtype="uint16", crs="EPSG:2263",
        transform=rasterio.transform.from_origin(1_000_000, 200_000, 10, 10),
    ) as raster:
        raster.write(data)
        raster.write_mask(np.array([[255, 255], [0, 255]], dtype=np.uint8))
        raster.set_band_description(1, " red ")
        raster.set_band_description(2, "NIR")
    options = dict(acquisition_dates=["2025-05-01"], patch_id=1, tile="local")
    schema = BandSchema("synthetic", ("RED", "NIR"))
    cube = load_geotiff_observation_cube([path], band_schema=schema, **options)
    assert cube.spatial.resolution_m == pytest.approx(3.048006096)
    assert cube.spatial.utm_epsg is None
    assert cube.data[0, 0, 0, 1] == -10000
    assert np.all(cube.data[0, :, 1, 0] == -10000)
    assert cube.data[0, 1, 0, 1] == 200
    with pytest.raises(ValueError, match="band 1.*expected 'NIR'"):
        load_geotiff_observation_cube(
            [path], band_schema=replace(schema, band_names=("NIR", "RED")), **options
        )
    nan_cube = load_geotiff_observation_cube(
        [path], band_schema=replace(schema, nodata_value=None), **options
    )
    assert np.isnan(nan_cube.data[0, 0, 0, 1])


def test_geographic_raster_requires_explicit_projection(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    path = tmp_path / "degrees.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=2, height=2, count=1, dtype="uint16",
        crs="EPSG:4326", transform=rasterio.transform.from_origin(-99, 40, 0.01, 0.01),
    ) as raster:
        raster.write(np.ones((1, 2, 2), dtype=np.uint16))
    with pytest.raises(ValueError, match="projected CRS"):
        load_geotiff_observation_cube(
            [path], band_schema=BandSchema("synthetic", ("RED",)),
            acquisition_dates=["2025-05-01"], patch_id=1, tile="local",
        )
