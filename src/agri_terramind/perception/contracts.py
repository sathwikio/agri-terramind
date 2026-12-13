"""Unified System 1 inference contracts, lineage records, and spatial/temporal metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "tile": self.tile,
            "native_crs": self.native_crs,
            "resolution_m": self.resolution_m,
            "shape_hw": list(self.shape_hw),
            "utm_epsg": self.utm_epsg,
        }


@dataclass(frozen=True)
class TemporalMetadata:
    """Temporal observation metadata with causal max_date enforcement."""

    acquisition_dates: tuple[str, ...]
    max_date: str | None = None
    max_displacement_days: int | None = None

    def __post_init__(self) -> None:
        if not self.acquisition_dates:
            raise ValueError("acquisition_dates must not be empty")
        if list(self.acquisition_dates) != sorted(self.acquisition_dates):
            raise ValueError("acquisition_dates must be strictly non-decreasing (ISO YYYY-MM-DD)")
        if self.max_date is not None:
            future = [d for d in self.acquisition_dates if d > self.max_date]
            if future:
                raise ValueError(
                    f"Future acquisition date leakage detected: {future} > max_date={self.max_date}"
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
    infer_ms: float = 0.0
    provenance_layer: Literal["ai_estimated"] = "ai_estimated"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provenance_layer != "ai_estimated":
            raise ValueError(
                "System1InferenceOutput must strictly have provenance_layer='ai_estimated'"
            )
        if self.probabilities.ndim != 3:
            raise ValueError(
                f"Expected probabilities shape [C, H, W], got {self.probabilities.shape}"
            )
        c, h, w = self.probabilities.shape
        if (h, w) != self.spatial.shape_hw:
            raise ValueError(
                f"Spatial shape mismatch: probs {(h, w)} != metadata {self.spatial.shape_hw}"
            )
        if self.predicted_class.shape != (h, w):
            raise ValueError(
                f"predicted_class shape {self.predicted_class.shape} != {(h, w)}"
            )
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
            raise ValueError(
                f"predicted_class contains index >= num_classes ({c})"
            )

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
        infer_ms_per_patch: float = 0.0,
    ) -> None:
        self._lineage = lineage
        self._infer_ms = float(infer_ms_per_patch)
        self._index_by_pid = {int(pid): idx for idx, pid in enumerate(patch_ids)}
        self._probs = probs_by_idx
        self._preds = preds_by_idx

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
            infer_ms=self._infer_ms,
        )
