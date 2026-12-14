"""Unified System 1 inference contracts, lineage records, and spatial/temporal metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from terradune.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES

ProvenanceLayer = Literal["observed", "ai_estimated", "simulated"]
ModelFamily = Literal["lightgbm", "terramind"]


@dataclass(frozen=True)
class SpatialMetadata:
    """Spatial reference metadata for a raster patch or parcel prediction."""

    patch_id: int
    tile: str
    native_crs: str = "EPSG:2154"
    resolution_m: float = 10.0
    shape_hw: tuple[int, int] = (128, 128)
    utm_epsg: int | None = None
    affine_transform: tuple[float, float, float, float, float, float] | None = None
    extent: tuple[float, float, float, float] | None = None  # (minx, miny, maxx, maxy)
    fold: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.patch_id, bool) or not isinstance(self.patch_id, int):
            raise TypeError(f"patch_id must be an int, got {type(self.patch_id).__name__}")
        if not isinstance(self.tile, str) or not self.tile.strip():
            raise ValueError(f"tile must be a non-empty string, got {self.tile!r}")
        if not isinstance(self.native_crs, str) or not self.native_crs.strip():
            raise ValueError(f"native_crs must be a non-empty CRS string, got {self.native_crs!r}")
        crs_norm = self.native_crs.strip().upper()
        if crs_norm.startswith("EPSG:"):
            epsg_suffix = crs_norm.split(":", 1)[1]
            if not epsg_suffix.isdigit() or int(epsg_suffix) <= 0:
                raise ValueError(
                    f"Invalid EPSG code in native_crs={self.native_crs!r}; "
                    f"expected format 'EPSG:<positive_int>'"
                )
        if self.utm_epsg is not None:
            if isinstance(self.utm_epsg, bool) or not isinstance(self.utm_epsg, int):
                raise TypeError(
                    f"utm_epsg must be an integer EPSG code (e.g., 32614) or None, "
                    f"got {type(self.utm_epsg).__name__} ({self.utm_epsg!r})"
                )
            if self.utm_epsg <= 0:
                raise ValueError(f"utm_epsg must be a positive EPSG integer, got {self.utm_epsg}")
        if self.fold is not None and (
            isinstance(self.fold, bool) or not isinstance(self.fold, int)
        ):
            raise TypeError(f"fold must be an int or None, got {type(self.fold).__name__}")
        if self.resolution_m <= 0.0 or not math.isfinite(self.resolution_m):
            raise ValueError(f"resolution_m must be finite and positive, got {self.resolution_m}")
        if self.shape_hw[0] <= 0 or self.shape_hw[1] <= 0:
            raise ValueError(f"shape_hw must be positive, got {self.shape_hw}")
        if self.affine_transform is not None:
            if len(self.affine_transform) != 6 or not all(
                math.isfinite(v) for v in self.affine_transform
            ):
                raise ValueError(
                    "affine_transform must be a 6-tuple of finite floats (a, b, c, d, e, f)"
                )
        if self.extent is not None:
            if len(self.extent) != 4 or not all(math.isfinite(v) for v in self.extent):
                raise ValueError(
                    "extent must be a 4-tuple of finite floats (minx, miny, maxx, maxy)"
                )
            minx, miny, maxx, maxy = self.extent
            if minx >= maxx or miny >= maxy:
                raise ValueError(f"Invalid extent (min >= max): {self.extent}")

    def assert_spatial_compatible(self, other: SpatialMetadata) -> None:
        """Raise ValueError if spatial grid, CRS, transform, extent, or fold mismatch."""
        if self.patch_id != other.patch_id:
            raise ValueError(f"Spatial patch_id mismatch: {self.patch_id} != {other.patch_id}")
        if self.tile != other.tile:
            raise ValueError(f"Spatial tile mismatch: {self.tile} != {other.tile}")
        if self.native_crs != other.native_crs:
            raise ValueError(f"Spatial CRS mismatch: {self.native_crs} != {other.native_crs}")
        if self.utm_epsg != other.utm_epsg:
            raise ValueError(f"Spatial UTM EPSG mismatch: {self.utm_epsg} != {other.utm_epsg}")
        if not math.isclose(self.resolution_m, other.resolution_m, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Spatial resolution mismatch: {self.resolution_m} != {other.resolution_m}"
            )
        if self.shape_hw != other.shape_hw:
            raise ValueError(f"Spatial shape_hw mismatch: {self.shape_hw} != {other.shape_hw}")
        if self.fold != other.fold:
            raise ValueError(f"Spatial fold mismatch: {self.fold} != {other.fold}")
        if (self.affine_transform is None) != (other.affine_transform is None):
            raise ValueError("Spatial affine_transform presence mismatch between outputs")
        if self.affine_transform is not None and other.affine_transform is not None:
            if not all(
                math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
                for a, b in zip(self.affine_transform, other.affine_transform, strict=True)
            ):
                raise ValueError(
                    f"Spatial affine_transform mismatch: "
                    f"{self.affine_transform} != {other.affine_transform}"
                )
        if (self.extent is None) != (other.extent is None):
            raise ValueError("Spatial extent presence mismatch between outputs")
        if self.extent is not None and other.extent is not None:
            if not all(
                math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
                for a, b in zip(self.extent, other.extent, strict=True)
            ):
                raise ValueError(f"Spatial extent mismatch: {self.extent} != {other.extent}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "tile": self.tile,
            "native_crs": self.native_crs,
            "resolution_m": self.resolution_m,
            "shape_hw": list(self.shape_hw),
            "utm_epsg": self.utm_epsg,
            "affine_transform": (
                list(self.affine_transform) if self.affine_transform is not None else None
            ),
            "extent": list(self.extent) if self.extent is not None else None,
            "fold": self.fold,
        }


@dataclass(frozen=True)
class TemporalMetadata:
    """Temporal observation metadata with causal max_date and provenance enforcement."""

    acquisition_dates: tuple[str, ...]
    max_date: str | None = None
    max_displacement_days: int | None = None
    date_provenance: str = "pastis_s2_quality_screened"

    def __post_init__(self) -> None:
        if not self.acquisition_dates:
            raise ValueError("acquisition_dates must not be empty")
        if not self.date_provenance or not self.date_provenance.strip():
            raise ValueError("date_provenance must be a non-empty string")
        if list(self.acquisition_dates) != sorted(self.acquisition_dates):
            raise ValueError("acquisition_dates must be strictly non-decreasing (ISO YYYY-MM-DD)")
        if self.max_date is not None:
            future = [d for d in self.acquisition_dates if d > self.max_date]
            if future:
                raise ValueError(
                    f"Future acquisition date leakage detected: {future} > max_date={self.max_date}"
                )

    def assert_temporal_compatible(self, other: TemporalMetadata) -> None:
        """Raise ValueError if acquisition dates, cutoff, displacement, or provenance mismatch."""
        if self.acquisition_dates != other.acquisition_dates:
            raise ValueError(
                f"Temporal acquisition_dates mismatch: "
                f"{self.acquisition_dates} != {other.acquisition_dates}"
            )
        if self.max_date != other.max_date:
            raise ValueError(
                f"Temporal observation cutoff (max_date) mismatch: "
                f"{self.max_date} != {other.max_date}"
            )
        if self.max_displacement_days != other.max_displacement_days:
            raise ValueError(
                f"Temporal max_displacement_days mismatch: "
                f"{self.max_displacement_days} != {other.max_displacement_days}"
            )
        if self.date_provenance != other.date_provenance:
            raise ValueError(
                f"Temporal date_provenance mismatch: "
                f"{self.date_provenance} != {other.date_provenance}"
            )

    @property
    def n_timesteps(self) -> int:
        return len(self.acquisition_dates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "acquisition_dates": list(self.acquisition_dates),
            "n_timesteps": self.n_timesteps,
            "max_date": self.max_date,
            "max_displacement_days": self.max_displacement_days,
            "date_provenance": self.date_provenance,
        }


@dataclass(frozen=True)
class ModelLineage:
    """Immutable provenance and training-fold lineage for a System 1 checkpoint."""

    model_id: str
    model_family: ModelFamily
    run_id: str
    bundle_sha256: dict[str, str]
    training_folds: tuple[int, ...]
    validation_folds: tuple[int, ...]
    held_out_test_folds: tuple[int, ...]
    training_regions: tuple[str, ...]
    dataset_fingerprints: dict[str, str]
    validation_used_for_early_stopping: bool
    seed_convention: str
    notes: str = ""

    def assert_eligible_for_fold(self, fold: int, *, allow_test: bool = False) -> None:
        """Raise ValueError if evaluating on ``fold`` would cause data leakage."""
        if fold in self.training_folds:
            raise ValueError(
                f"Leakage blocked: model '{self.model_id}' trained on fold {fold} "
                f"(training_folds={self.training_folds})."
            )
        if not allow_test and fold in self.held_out_test_folds:
            raise ValueError(
                f"Test fold guard blocked: fold {fold} is in held_out_test_folds "
                f"{self.held_out_test_folds} for model '{self.model_id}'."
            )

    def assert_eligible_for_loro_region(self, region: str) -> None:
        """Raise ValueError if model trained on ``region`` (blocks invalid LORO eval)."""
        if region in self.training_regions:
            raise ValueError(
                f"LORO leakage blocked: model '{self.model_id}' trained on region '{region}' "
                f"(training_regions={self.training_regions}). Fold-specific LORO ckpts required."
            )

    def assert_matches_lineage(self, other: ModelLineage) -> None:
        """Verify model identity, checkpoint SHA-256 map, training folds, and dataset lineage."""
        if self.model_id != other.model_id or self.model_family != other.model_family:
            raise ValueError(
                f"Model identity mismatch: ({self.model_id}, {self.model_family}) != "
                f"({other.model_id}, {other.model_family})"
            )
        if self.run_id != other.run_id:
            raise ValueError(f"Checkpoint run_id mismatch: {self.run_id} != {other.run_id}")
        if self.bundle_sha256 != other.bundle_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for '{self.model_id}': "
                f"{self.bundle_sha256} != {other.bundle_sha256}"
            )
        if self.dataset_fingerprints != other.dataset_fingerprints:
            raise ValueError(
                f"Dataset lineage mismatch for '{self.model_id}': "
                f"{self.dataset_fingerprints} != {other.dataset_fingerprints}"
            )
        if (
            self.training_folds != other.training_folds
            or self.training_regions != other.training_regions
        ):
            raise ValueError(
                f"Training split lineage mismatch for '{self.model_id}': "
                f"folds {self.training_folds}/{other.training_folds}, "
                f"regions {self.training_regions}/{other.training_regions}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_family": self.model_family,
            "run_id": self.run_id,
            "bundle_sha256": dict(self.bundle_sha256),
            "training_folds": list(self.training_folds),
            "validation_folds": list(self.validation_folds),
            "held_out_test_folds": list(self.held_out_test_folds),
            "training_regions": list(self.training_regions),
            "dataset_fingerprints": dict(self.dataset_fingerprints),
            "validation_used_for_early_stopping": self.validation_used_for_early_stopping,
            "seed_convention": self.seed_convention,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class System1InferenceOutput:
    """Unified AI-Estimated prediction output from any System 1 perception model."""

    model_id: str
    model_family: ModelFamily
    lineage: ModelLineage
    spatial: SpatialMetadata
    temporal: TemporalMetadata
    probabilities: NDArray[np.float32]  # [C, H, W], valid probability simplex
    predicted_class: NDArray[np.uint8]  # [H, W], argmax class index in [0, C-1]
    class_names: tuple[str, ...] = PASTIS_SUPERVISED_CLASS_NAMES
    infer_ms: float = 0.0
    provenance_layer: Literal["ai_estimated"] = "ai_estimated"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provenance_layer != "ai_estimated":
            raise ValueError(
                "System1InferenceOutput must strictly have provenance_layer='ai_estimated'"
            )
        if self.model_id != self.lineage.model_id or self.model_family != self.lineage.model_family:
            raise ValueError(
                f"Output model ({self.model_id}, {self.model_family}) does not match "
                f"lineage ({self.lineage.model_id}, {self.lineage.model_family})"
            )
        if self.probabilities.ndim != 3:
            raise ValueError(
                f"Expected probabilities shape [C, H, W], got {self.probabilities.shape}"
            )
        c, h, w = self.probabilities.shape
        if len(self.class_names) != c or len(set(self.class_names)) != c:
            raise ValueError(
                f"class_names must have {c} unique entries, got {len(self.class_names)}"
            )
        if (h, w) != self.spatial.shape_hw:
            raise ValueError(
                f"Spatial shape mismatch: probs {(h, w)} != metadata {self.spatial.shape_hw}"
            )
        if self.predicted_class.shape != (h, w):
            raise ValueError(f"predicted_class shape {self.predicted_class.shape} != {(h, w)}")
        if not np.all(np.isfinite(self.probabilities)):
            raise ValueError("probabilities contain non-finite values")
        if float(np.min(self.probabilities)) < -1e-4:
            raise ValueError("probabilities contain negative entries")
        prob_sums = self.probabilities.sum(axis=0)
        if not np.allclose(prob_sums, 1.0, atol=5e-3):
            raise ValueError(
                f"probabilities do not sum to 1 (min={float(np.min(prob_sums)):.4f}, "
                f"max={float(np.max(prob_sums)):.4f})"
            )
        if int(np.max(self.predicted_class)) >= c:
            raise ValueError(f"predicted_class contains index >= num_classes ({c})")

    @property
    def num_classes(self) -> int:
        return int(self.probabilities.shape[0])

    def max_probability_map(self) -> NDArray[np.float32]:
        """Per-pixel maximum class probability p_max in [0, 1]."""
        return np.max(self.probabilities, axis=0).astype(np.float32)

    def normalized_entropy_map(self) -> NDArray[np.float32]:
        """Per-pixel normalized Shannon entropy H(p)/log(C) in [0, 1]."""
        eps = 1e-12
        p = np.clip(self.probabilities.astype(np.float64), eps, 1.0)
        entropy = -np.sum(p * np.log(p), axis=0)
        norm = float(np.log(max(2, self.num_classes)))
        return np.clip(entropy / norm, 0.0, 1.0).astype(np.float32)

    def top2_margin_map(self) -> NDArray[np.float32]:
        """Per-pixel margin between top-1 and top-2 probabilities in [0, 1]."""
        part = np.partition(self.probabilities, -2, axis=0)
        top1 = part[-1]
        top2 = part[-2]
        return np.clip(top1 - top2, 0.0, 1.0).astype(np.float32)


class System1ModelAdapter(Protocol):
    """Protocol implemented by unified LightGBM and TerraMind inference adapters."""

    @property
    def lineage(self) -> ModelLineage: ...

    def predict_patch(
        self,
        patch_id: int,
        spatial: SpatialMetadata,
        temporal: TemporalMetadata,
    ) -> System1InferenceOutput: ...


class PrecomputedSystem1Adapter:
    """Adapter serving SHA-256-verified cached probability maps under the unified contract."""

    def __init__(
        self,
        lineage: ModelLineage,
        patch_ids: NDArray[np.integer],
        probs_by_idx: NDArray[np.floating],
        preds_by_idx: NDArray[np.integer] | None = None,
        class_names: tuple[str, ...] = PASTIS_SUPERVISED_CLASS_NAMES,
        infer_ms_per_patch: float = 0.0,
    ) -> None:
        self._lineage = lineage
        self._infer_ms = float(infer_ms_per_patch)
        self._index_by_pid = {int(pid): idx for idx, pid in enumerate(patch_ids)}
        self._probs = probs_by_idx
        self._preds = preds_by_idx
        self._class_names = class_names

    @property
    def lineage(self) -> ModelLineage:
        return self._lineage

    def predict_patch(
        self,
        patch_id: int,
        spatial: SpatialMetadata,
        temporal: TemporalMetadata,
    ) -> System1InferenceOutput:
        if patch_id not in self._index_by_pid:
            raise KeyError(
                f"patch_id={patch_id} not found in cached bundle for '{self._lineage.model_id}'"
            )
        idx = self._index_by_pid[patch_id]
        raw_probs = np.clip(self._probs[idx].astype(np.float32), 0.0, 1.0)
        denom = np.maximum(raw_probs.sum(axis=0, keepdims=True), 1e-12)
        probs = (raw_probs / denom).astype(np.float32)
        if self._preds is not None:
            pred = self._preds[idx].astype(np.uint8)
        else:
            pred = np.argmax(probs, axis=0).astype(np.uint8)
        return System1InferenceOutput(
            model_id=self._lineage.model_id,
            model_family=self._lineage.model_family,
            lineage=self._lineage,
            spatial=spatial,
            temporal=temporal,
            probabilities=probs,
            predicted_class=pred,
            class_names=self._class_names,
            infer_ms=self._infer_ms,
        )
