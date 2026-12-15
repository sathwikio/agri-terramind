"""Model-independent segmentation adapters, tabular pixel adapter, and extension registries.

Extracts reusable, framework-agnostic inference and registry abstractions without coupling
TerraDune's core package to PyTorch, TerraTorch, LightGBM, or scikit-learn.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from terradune.contracts import (
    CropTaxonomy,
    DatasetProvenance,
    SatelliteObservationCube,
)
from terradune.data.pastis import build_pastis_provenance
from terradune.features.spectral import (
    ChannelNormalizationStats,
    extract_multitemporal_pixel_features,
)
from terradune.perception.contracts import ModelLineage, System1InferenceOutput


@runtime_checkable
class ProbabilityEstimator(Protocol):
    """Minimal protocol satisfied by scikit-learn / LightGBM / custom tabular classifiers."""

    def predict_proba(self, x: NDArray[np.float32]) -> NDArray[np.floating]:
        """Return class probabilities of shape ``(N_pixels, N_fitted_classes)``."""
        ...


@runtime_checkable
class SegmentationModelAdapter(Protocol):
    """Model-independent contract mapping a validated observation cube to System 1 output."""

    @property
    def model_id(self) -> str: ...

    @property
    def model_family(self) -> str: ...

    @property
    def taxonomy(self) -> CropTaxonomy: ...

    @property
    def lineage(self) -> ModelLineage: ...

    def predict_cube(self, cube: SatelliteObservationCube) -> System1InferenceOutput:
        """Run inference on ``cube`` and return a validated ``System1InferenceOutput``."""
        ...


class CallableSegmentationAdapter:
    """Wrap any user callable ``(SatelliteObservationCube) -> [C, H, W]`` into a validated adapter.

    Works with PyTorch/TerraTorch, ONNX Runtime, JAX, or custom inference functions without
    adding framework dependencies to TerraDune's core runtime.
    """

    def __init__(
        self,
        *,
        model_id: str,
        model_family: str,
        taxonomy: CropTaxonomy,
        lineage: ModelLineage,
        predict_fn: Callable[[SatelliteObservationCube], NDArray[np.floating]],
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not model_family.strip():
            raise ValueError("model_family must be a non-empty string")
        self._model_id = model_id
        self._model_family = model_family
        self._taxonomy = taxonomy
        self._lineage = lineage
        self._predict_fn = predict_fn

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_family(self) -> str:
        return self._model_family

    @property
    def taxonomy(self) -> CropTaxonomy:
        return self._taxonomy

    @property
    def lineage(self) -> ModelLineage:
        return self._lineage

    def predict_cube(self, cube: SatelliteObservationCube) -> System1InferenceOutput:
        probs = np.asarray(self._predict_fn(cube), dtype=np.float32)
        expected = (self._taxonomy.num_classes, *cube.spatial.shape_hw)
        if probs.shape != expected:
            raise ValueError(
                f"Adapter {self._model_id!r} returned probabilities of shape {probs.shape}, "
                f"expected {expected}"
            )
        pred_cls = np.argmax(probs, axis=0).astype(np.uint8)
        return System1InferenceOutput(
            model_id=self._model_id,
            model_family=self._model_family,
            spatial=cube.spatial,
            temporal=cube.temporal,
            lineage=self._lineage,
            probabilities=probs,
            predicted_class=pred_cls,
            class_names=self._taxonomy.class_names,
            provenance_layer="ai_estimated",
        )


class TabularPixelModelAdapter:
    """Reusable pixel-wise tabular segmentation adapter (LightGBM / RandomForest / sklearn).

    Extracts multitemporal pixel features via ``extract_multitemporal_pixel_features``,
    runs ``estimator.predict_proba(X)``, aligns estimator ``classes_`` to the full
    ``CropTaxonomy`` channel layout, and returns a validated ``System1InferenceOutput``.
    """

    def __init__(
        self,
        *,
        model_id: str,
        estimator: ProbabilityEstimator,
        norm_stats: ChannelNormalizationStats,
        taxonomy: CropTaxonomy,
        lineage: ModelLineage,
        model_family: str = "lightgbm",
        batch_size: int = 32768,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self._model_id = model_id
        self._model_family = model_family
        self._estimator = estimator
        self._norm_stats = norm_stats
        self._taxonomy = taxonomy
        self._lineage = lineage
        self._batch_size = batch_size

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_family(self) -> str:
        return self._model_family

    @property
    def taxonomy(self) -> CropTaxonomy:
        return self._taxonomy

    @property
    def lineage(self) -> ModelLineage:
        return self._lineage

    def predict_cube(self, cube: SatelliteObservationCube) -> System1InferenceOutput:
        feats_hwf, _ = extract_multitemporal_pixel_features(
            cube.data,
            norm_stats=self._norm_stats,
            reflectance_scale=cube.band_schema.scale_factor,
        )
        h, w = cube.spatial.shape_hw
        feats = feats_hwf.reshape(h * w, -1)
        n_pixels = feats.shape[0]
        num_classes = self._taxonomy.num_classes

        fitted_classes_raw = getattr(self._estimator, "classes_", None)
        if fitted_classes_raw is None:
            fitted_classes = list(range(num_classes))
        else:
            fitted_classes = [int(c) for c in fitted_classes_raw]

        full_probs = np.zeros((n_pixels, num_classes), dtype=np.float32)
        for start in range(0, n_pixels, self._batch_size):
            end = min(start + self._batch_size, n_pixels)
            chunk_p = np.asarray(self._estimator.predict_proba(feats[start:end]), dtype=np.float32)
            if chunk_p.ndim != 2 or chunk_p.shape[1] != len(fitted_classes):
                raise ValueError(
                    f"Estimator returned shape {chunk_p.shape}, expected "
                    f"({end - start}, {len(fitted_classes)})"
                )
            for col_idx, cls_id in enumerate(fitted_classes):
                if 0 <= cls_id < num_classes:
                    full_probs[start:end, cls_id] = chunk_p[:, col_idx]

        probs_chw = full_probs.T.reshape(num_classes, h, w)
        pred_cls = np.argmax(probs_chw, axis=0).astype(np.uint8)
        return System1InferenceOutput(
            model_id=self._model_id,
            model_family=self._model_family,
            spatial=cube.spatial,
            temporal=cube.temporal,
            lineage=self._lineage,
            probabilities=probs_chw,
            predicted_class=pred_cls,
            class_names=self._taxonomy.class_names,
            provenance_layer="ai_estimated",
        )


# ---------------------------------------------------------------------------
# Lightweight extension registries for model adapters and dataset provenances
# ---------------------------------------------------------------------------

_MODEL_ADAPTER_REGISTRY: dict[str, Callable[..., SegmentationModelAdapter]] = {}
_DATASET_PROVENANCE_REGISTRY: dict[str, DatasetProvenance] = {
    "pastis_france_2018_2019": build_pastis_provenance(),
}


def register_model_adapter(
    name: str,
    factory: Callable[..., SegmentationModelAdapter],
) -> None:
    """Register a reusable model adapter factory under ``name``."""
    key = name.strip()
    if not key:
        raise ValueError("Adapter name must be a non-empty string")
    _MODEL_ADAPTER_REGISTRY[key] = factory


def get_model_adapter(name: str) -> Callable[..., SegmentationModelAdapter]:
    """Retrieve a registered model adapter factory by ``name``."""
    key = name.strip()
    if key not in _MODEL_ADAPTER_REGISTRY:
        raise KeyError(
            f"Unknown model adapter {name!r}. Registered adapters: "
            f"{sorted(_MODEL_ADAPTER_REGISTRY)}"
        )
    return _MODEL_ADAPTER_REGISTRY[key]


def list_model_adapters() -> tuple[str, ...]:
    """Return sorted names of registered model adapters."""
    return tuple(sorted(_MODEL_ADAPTER_REGISTRY))


def register_dataset_provenance(provenance: DatasetProvenance) -> None:
    """Register a ``DatasetProvenance`` under its ``dataset_id``."""
    _DATASET_PROVENANCE_REGISTRY[provenance.dataset_id] = provenance


def get_dataset_provenance(dataset_id: str) -> DatasetProvenance:
    """Retrieve a registered ``DatasetProvenance`` by ``dataset_id``."""
    if dataset_id not in _DATASET_PROVENANCE_REGISTRY:
        raise KeyError(
            f"Unknown dataset_id {dataset_id!r}. Registered datasets: "
            f"{sorted(_DATASET_PROVENANCE_REGISTRY)}"
        )
    return _DATASET_PROVENANCE_REGISTRY[dataset_id]


def list_dataset_provenances() -> tuple[str, ...]:
    """Return sorted IDs of registered dataset provenances."""
    return tuple(sorted(_DATASET_PROVENANCE_REGISTRY))


def build_adapter_summary(adapter: SegmentationModelAdapter) -> dict[str, Any]:
    """Return a JSON-serializable metadata summary for a ``SegmentationModelAdapter``."""
    return {
        "model_id": adapter.model_id,
        "model_family": adapter.model_family,
        "taxonomy_id": adapter.taxonomy.taxonomy_id,
        "num_classes": adapter.taxonomy.num_classes,
        "run_id": adapter.lineage.run_id,
    }
