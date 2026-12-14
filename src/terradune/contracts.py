"""Reusable, dataset-independent scientific input and provenance contracts.

These immutable dataclasses define explicit contracts for:
- Dataset identity and verified benchmark provenance (``DatasetProvenance``)
- Sensor band ordering and radiometric scaling (``BandSchema``, ``SENTINEL2_10BAND_SCHEMA``)
- Crop classification taxonomies (``CropTaxonomy``)
- Multitemporal satellite observation cubes (``SatelliteObservationCube``)
- Semantic crop label masks (``CropLabelMask``)
- Generic region-independent weather time series (``WeatherTimeSeries``)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from terradune.perception.contracts import SpatialMetadata, TemporalMetadata

if TYPE_CHECKING:
    from terradune.simulation.contracts import WeatherCacheBundle, WeatherRecord

PASTIS_M2_BENCHMARK_ID = "pastis_france_2018_2019_m2"


@dataclass(frozen=True)
class DatasetProvenance:
    """Explicit identity and provenance metadata for an agricultural Earth observation dataset.

    Historical experiment benchmarks (such as TerraDune's French PASTIS M2 LORO results)
    are NEVER inferred from geographic coordinates or CRS alone; they require an explicit
    ``verified_benchmark_id`` match on ``DatasetProvenance``.
    """

    dataset_id: str
    version: str | None = None
    source_uri: str | None = None
    license: str | None = None
    doi: str | None = None
    native_crs: str | None = None
    region: str | None = None
    verified_benchmark_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError(f"dataset_id must be a non-empty string, got {self.dataset_id!r}")
        if self.native_crs is not None and not self.native_crs.strip():
            raise ValueError("native_crs must be non-empty when provided")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "source_uri": self.source_uri,
            "license": self.license,
            "doi": self.doi,
            "native_crs": self.native_crs,
            "region": self.region,
            "verified_benchmark_id": self.verified_benchmark_id,
        }


@dataclass(frozen=True)
class BandSchema:
    """Configurable spectral band layout and radiometric scaling contract."""

    sensor: str
    band_names: tuple[str, ...]
    scale_factor: float = 10000.0
    radiometric_offset: float = 0.0
    nodata_value: float | None = -10000.0

    def __post_init__(self) -> None:
        if not isinstance(self.sensor, str) or not self.sensor.strip():
            raise ValueError(f"sensor must be a non-empty string, got {self.sensor!r}")
        if not self.band_names:
            raise ValueError("band_names must not be empty")
        if len(set(self.band_names)) != len(self.band_names):
            raise ValueError("band_names must be unique")
        if not math.isfinite(self.scale_factor) or self.scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be finite and > 0, got {self.scale_factor}")
        if not math.isfinite(self.radiometric_offset):
            raise ValueError(
                f"radiometric_offset must be finite, got {self.radiometric_offset}"
            )

    @property
    def num_bands(self) -> int:
        return len(self.band_names)

    def band_index(self) -> dict[str, int]:
        """Return mapping from canonical band name to channel index."""
        return {name: idx for idx, name in enumerate(self.band_names)}

    def resolve_indices(self, required_bands: Sequence[str]) -> dict[str, int]:
        """Resolve channel indices for required bands, raising KeyError if any are missing."""
        idx_map = self.band_index()
        missing = [b for b in required_bands if b not in idx_map]
        if missing:
            raise KeyError(
                f"BandSchema(sensor={self.sensor!r}) is missing required bands: {missing}"
            )
        return {b: idx_map[b] for b in required_bands}


SENTINEL2_10BAND_SCHEMA = BandSchema(
    sensor="S2L2A_10BAND",
    band_names=(
        "BLUE",
        "GREEN",
        "RED",
        "RED_EDGE_1",
        "RED_EDGE_2",
        "RED_EDGE_3",
        "NIR_BROAD",
        "NIR_NARROW",
        "SWIR_1",
        "SWIR_2",
    ),
    scale_factor=10000.0,
    radiometric_offset=0.0,
    nodata_value=-10000.0,
)


@dataclass(frozen=True)
class CropTaxonomy:
    """Explicit crop classification label schema independent of any single region or dataset."""

    taxonomy_id: str
    class_names: tuple[str, ...]
    void_class_id: int | None = None
    abstained_class_id: int = 255

    def __post_init__(self) -> None:
        if not isinstance(self.taxonomy_id, str) or not self.taxonomy_id.strip():
            raise ValueError(f"taxonomy_id must be a non-empty string, got {self.taxonomy_id!r}")
        if not self.class_names:
            raise ValueError("class_names must not be empty")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be unique")
        n = len(self.class_names)
        if self.void_class_id is not None and 0 <= self.void_class_id < n:
            raise ValueError(
                f"void_class_id ({self.void_class_id}) must not overlap supervised class "
                f"indices 0..{n - 1}"
            )
        if 0 <= self.abstained_class_id < n:
            raise ValueError(
                f"abstained_class_id ({self.abstained_class_id}) must not overlap supervised "
                f"class indices 0..{n - 1}"
            )
        if self.void_class_id is not None and self.abstained_class_id == self.void_class_id:
            raise ValueError("abstained_class_id must not equal void_class_id")

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def label_for(self, class_id: int) -> str:
        """Return human-readable label for a class ID, void ID, or abstained sentinel."""
        if class_id == self.abstained_class_id:
            return "Abstained"
        if self.void_class_id is not None and class_id == self.void_class_id:
            return "Void"
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        raise ValueError(f"Class ID {class_id} out of range for taxonomy {self.taxonomy_id!r}")


@dataclass(frozen=True)
class SatelliteObservationCube:
    """Validated multitemporal satellite observation cube ``(T, C, H, W)``."""

    data: NDArray[np.number]
    band_schema: BandSchema
    spatial: SpatialMetadata
    temporal: TemporalMetadata
    dataset: DatasetProvenance | None = None

    def __post_init__(self) -> None:
        if self.data.ndim != 4:
            raise ValueError(
                f"SatelliteObservationCube.data must be 4D (T, C, H, W), got {self.data.shape}"
            )
        t, c, h, w = self.data.shape
        if t != len(self.temporal.acquisition_dates):
            raise ValueError(
                f"Temporal length mismatch: data T={t} != "
                f"len(acquisition_dates)={len(self.temporal.acquisition_dates)}"
            )
        if c != self.band_schema.num_bands:
            raise ValueError(
                f"Band count mismatch: data C={c} != "
                f"band_schema.num_bands={self.band_schema.num_bands}"
            )
        if (h, w) != self.spatial.shape_hw:
            raise ValueError(
                f"Spatial shape mismatch: data (H, W)={(h, w)} != "
                f"spatial.shape_hw={self.spatial.shape_hw}"
            )


@dataclass(frozen=True)
class CropLabelMask:
    """Validated 2D semantic crop label mask ``(H, W)`` paired with taxonomy and spatial grid."""

    labels: NDArray[np.integer]
    taxonomy: CropTaxonomy
    spatial: SpatialMetadata
    dataset: DatasetProvenance | None = None

    def __post_init__(self) -> None:
        if self.labels.ndim != 2:
            raise ValueError(f"CropLabelMask.labels must be 2D (H, W), got {self.labels.shape}")
        if self.labels.shape != self.spatial.shape_hw:
            raise ValueError(
                f"Label shape {self.labels.shape} != spatial.shape_hw {self.spatial.shape_hw}"
            )
        valid_ids = set(range(self.taxonomy.num_classes))
        if self.taxonomy.void_class_id is not None:
            valid_ids.add(self.taxonomy.void_class_id)
        observed_ids = {int(v) for v in np.unique(self.labels)}
        unknown = sorted(observed_ids - valid_ids)
        if unknown:
            raise ValueError(
                f"Label mask contains class IDs {unknown} not in taxonomy "
                f"{self.taxonomy.taxonomy_id!r}"
            )


@dataclass(frozen=True)
class WeatherTimeSeries:
    """Region-independent daily weather forcing time series keyed by generic ``unit_id``."""

    unit_id: str
    latitude: float
    longitude: float
    elevation_m: float
    source_name: str
    spatial_resolution_deg: float
    units: Mapping[str, str]
    records: tuple[WeatherRecord, ...]
    dataset: DatasetProvenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.unit_id, str) or not self.unit_id.strip():
            raise ValueError(f"unit_id must be a non-empty string, got {self.unit_id!r}")
        if not (-90.0 <= self.latitude <= 90.0) or not math.isfinite(self.latitude):
            raise ValueError(f"latitude must be in [-90, 90], got {self.latitude}")
        if not (-180.0 <= self.longitude <= 180.0) or not math.isfinite(self.longitude):
            raise ValueError(f"longitude must be in [-180, 180], got {self.longitude}")
        if not self.records:
            raise ValueError("WeatherTimeSeries.records must not be empty")

    def to_weather_cache_bundle(
        self,
        *,
        patch_id: int = 0,
        tile: str | None = None,
        retrieved_utc: str = "1970-01-01T00:00:00+00:00",
        variable_spatial_resolutions: Mapping[str, str] | None = None,
    ) -> WeatherCacheBundle:
        """Convert to a ``WeatherCacheBundle`` compatible with ``run_wofost_scenario``."""
        from terradune.simulation.contracts import WeatherCacheBundle

        days = [r.day for r in self.records]
        return WeatherCacheBundle(
            patch_id=patch_id,
            tile=tile or self.unit_id,
            latitude=self.latitude,
            longitude=self.longitude,
            elevation_m=self.elevation_m,
            source_name=self.source_name,
            spatial_resolution_deg=self.spatial_resolution_deg,
            variable_spatial_resolutions=dict(variable_spatial_resolutions or {}),
            units=dict(self.units),
            start_date=days[0],
            end_date=days[-1],
            retrieved_utc=retrieved_utc,
            records=self.records,
        )
