"""Typed ingestion contracts, stable evidence IDs, and layer guards for spatiotemporal memory."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from agri_terramind.perception.contracts import ModelLineage, SpatialMetadata
from agri_terramind.perception.router import ABSTAINED_CLASS_ID, RoutedPredictionRecord

MemoryProvenanceLayer = Literal["observed", "observed_derived", "ai_estimated", "simulated"]
SpatialUnitType = Literal["patch", "parcel"]
BoundarySource = Literal[
    "official_reference_footprint",
    "reference_parcel_annotation",
    "ai_inferred_geometry",
    "synthetic_test_geometry",
]

VALID_PROVENANCE_LAYERS: tuple[str, ...] = (
    "observed",
    "observed_derived",
    "ai_estimated",
    "simulated",
)
VALID_BOUNDARY_SOURCES: tuple[str, ...] = (
    "official_reference_footprint",
    "reference_parcel_annotation",
    "ai_inferred_geometry",
    "synthetic_test_geometry",
)


def compute_evidence_id(prefix: str, canonical_payload: dict[str, Any]) -> str:
    """Compute a deterministic, content-addressed evidence identifier."""
    if not prefix or not prefix.strip():
        raise ValueError("Evidence ID prefix must be non-empty")
    raw = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return f"{prefix}_{digest}"


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a JSON-serializable record payload."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_iso_date(value: str, field_name: str) -> None:
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise ValueError(f"{field_name} must be ISO YYYY-MM-DD, got '{value}'")


def _validate_iso_timestamp_or_date(value: str, field_name: str) -> str:
    """Validate ISO YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS... and return YYYY-MM-DD prefix."""
    if len(value) < 10 or value[4] != "-" or value[7] != "-":
        raise ValueError(f"{field_name} must start with ISO YYYY-MM-DD, got '{value}'")
    return value[:10]


def _validate_unit_interval(value: float, field_name: str) -> None:
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{field_name} must be finite and in [0, 1], got {value}")


@dataclass(frozen=True)
class ArtifactReference:
    """Immutable SHA-256 reference to an external raster/bundle artifact (no per-pixel DB bloat)."""

    artifact_id: str
    provenance_layer: MemoryProvenanceLayer
    artifact_type: str
    relative_path: str
    sha256: str
    size_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provenance_layer not in VALID_PROVENANCE_LAYERS:
            raise ValueError(f"Invalid provenance_layer: {self.provenance_layer}")
        if len(self.sha256) != 64:
            raise ValueError(f"Artifact sha256 must be 64 hex chars, got len={len(self.sha256)}")
        if self.size_bytes < 0:
            raise ValueError(f"size_bytes must be >= 0, got {self.size_bytes}")
        if not self.relative_path or self.relative_path.startswith("/"):
            raise ValueError(
                f"relative_path must be a non-empty relative path, got '{self.relative_path}'"
            )

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "provenance_layer": self.provenance_layer,
            "artifact_type": self.artifact_type,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class SpatialUnitRecord:
    """Stable patch or parcel spatial reference unit with explicit boundary provenance."""

    unit_id: str
    unit_type: SpatialUnitType
    spatial: SpatialMetadata
    geometry_wkt: str
    boundary_source: BoundarySource
    parcel_id: str | None = None

    def __post_init__(self) -> None:
        if self.unit_type not in ("patch", "parcel"):
            raise ValueError(f"Invalid unit_type: {self.unit_type}")
        if self.unit_type == "parcel" and not self.parcel_id:
            raise ValueError("parcel_id is required when unit_type='parcel'")
        if self.boundary_source not in VALID_BOUNDARY_SOURCES:
            raise ValueError(f"Invalid boundary_source: {self.boundary_source}")
        if not self.geometry_wkt or not self.geometry_wkt.strip():
            raise ValueError("geometry_wkt must be non-empty")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "unit_type": self.unit_type,
            "parcel_id": self.parcel_id,
            "spatial": self.spatial.to_dict(),
            "geometry_wkt": self.geometry_wkt,
            "boundary_source": self.boundary_source,
        }


@dataclass(frozen=True)
class ModelLineageReference:
    """Immutable reference to a verified System 1 model lineage and optional routing config."""

    lineage_id: str
    lineage: ModelLineage
    routing_config_sha256: str | None = None
    routing_config: dict[str, Any] | None = None

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "lineage_id": self.lineage_id,
            "lineage": self.lineage.to_dict(),
            "routing_config_sha256": self.routing_config_sha256,
            "routing_config": self.routing_config,
        }


@dataclass(frozen=True)
class ObservedMeasurementRecord:
    """Raw observed satellite measurement summary (strictly provenance_layer='observed')."""

    observation_id: str
    unit_id: str
    acquisition_date: str
    observation_cutoff_date: str
    date_provenance: str
    band_summary_stats: dict[str, dict[str, float]]
    invalid_pixel_fraction: float
    cloud_fraction: float = 0.0
    shadow_fraction: float = 0.0
    displacement_days: int = 0
    artifact_id: str | None = None
    available_at: str | None = None
    provenance_layer: Literal["observed"] = "observed"

    def __post_init__(self) -> None:
        if self.provenance_layer != "observed":
            raise ValueError("ObservedMeasurementRecord must have provenance_layer='observed'")
        _validate_iso_date(self.acquisition_date, "acquisition_date")
        _validate_iso_date(self.observation_cutoff_date, "observation_cutoff_date")
        if self.acquisition_date > self.observation_cutoff_date:
            raise ValueError(
                f"Future observation leakage: acquisition_date={self.acquisition_date} "
                f"> observation_cutoff_date={self.observation_cutoff_date}"
            )
        if self.available_at is not None:
            avail_day = _validate_iso_timestamp_or_date(self.available_at, "available_at")
            if avail_day < self.acquisition_date:
                raise ValueError(
                    f"Temporal inconsistency: available_at={self.available_at} "
                    f"precedes acquisition_date={self.acquisition_date}"
                )
        if not self.date_provenance or not self.date_provenance.strip():
            raise ValueError("date_provenance must be non-empty")
        if not self.band_summary_stats:
            raise ValueError("band_summary_stats must not be empty")
        _validate_unit_interval(self.invalid_pixel_fraction, "invalid_pixel_fraction")
        _validate_unit_interval(self.cloud_fraction, "cloud_fraction")
        _validate_unit_interval(self.shadow_fraction, "shadow_fraction")
        if self.displacement_days < 0:
            raise ValueError(f"displacement_days must be >= 0, got {self.displacement_days}")

    @property
    def effective_available_at(self) -> str:
        return self.available_at or self.observation_cutoff_date

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "unit_id": self.unit_id,
            "provenance_layer": self.provenance_layer,
            "acquisition_date": self.acquisition_date,
            "observation_cutoff_date": self.observation_cutoff_date,
            "available_at": self.effective_available_at,
            "displacement_days": self.displacement_days,
            "date_provenance": self.date_provenance,
            "band_summary_stats": self.band_summary_stats,
            "invalid_pixel_fraction": round(self.invalid_pixel_fraction, 6),
            "cloud_fraction": round(self.cloud_fraction, 6),
            "shadow_fraction": round(self.shadow_fraction, 6),
            "artifact_id": self.artifact_id,
        }


@dataclass(frozen=True)
class DerivedSpectralFeatureRecord:
    """Derived spectral indices separated from raw observations with full transform lineage."""

    derived_id: str
    source_observation_id: str
    unit_id: str
    acquisition_date: str
    observation_cutoff_date: str
    transform_name: str
    transform_version: str
    transform_params: dict[str, Any]
    index_summary_stats: dict[str, dict[str, float]]
    artifact_id: str | None = None
    generated_at: str | None = None
    available_at: str | None = None
    provenance_layer: Literal["observed_derived"] = "observed_derived"

    def __post_init__(self) -> None:
        if self.provenance_layer != "observed_derived":
            raise ValueError(
                "DerivedSpectralFeatureRecord must have provenance_layer='observed_derived'"
            )
        _validate_iso_date(self.acquisition_date, "acquisition_date")
        _validate_iso_date(self.observation_cutoff_date, "observation_cutoff_date")
        if self.acquisition_date > self.observation_cutoff_date:
            raise ValueError(
                f"Future derived feature leakage: acquisition_date={self.acquisition_date} "
                f"> observation_cutoff_date={self.observation_cutoff_date}"
            )
        if self.generated_at is not None:
            _validate_iso_timestamp_or_date(self.generated_at, "generated_at")
        if self.available_at is not None:
            avail_day = _validate_iso_timestamp_or_date(self.available_at, "available_at")
            if avail_day < self.acquisition_date:
                raise ValueError(
                    f"Temporal inconsistency: available_at={self.available_at} "
                    f"< acquisition_date={self.acquisition_date}"
                )
        if not self.transform_name or not self.transform_version:
            raise ValueError("transform_name and transform_version must be non-empty")
        if not self.index_summary_stats:
            raise ValueError("index_summary_stats must not be empty")

    @property
    def effective_generated_at(self) -> str:
        return self.generated_at or self.observation_cutoff_date

    @property
    def effective_available_at(self) -> str:
        return self.available_at or self.effective_generated_at

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "derived_id": self.derived_id,
            "source_observation_id": self.source_observation_id,
            "unit_id": self.unit_id,
            "provenance_layer": self.provenance_layer,
            "acquisition_date": self.acquisition_date,
            "observation_cutoff_date": self.observation_cutoff_date,
            "generated_at": self.effective_generated_at,
            "available_at": self.effective_available_at,
            "transform_name": self.transform_name,
            "transform_version": self.transform_version,
            "transform_params": self.transform_params,
            "index_summary_stats": self.index_summary_stats,
            "artifact_id": self.artifact_id,
        }


@dataclass(frozen=True)
class AIEstimatedPredictionRecord:
    """System 1 AI-Estimated summary record preserving ABSTAINED_CLASS_ID=255 and uncertainty."""

    prediction_id: str
    unit_id: str
    lineage_id: str
    acquisition_dates: tuple[str, ...]
    observation_cutoff_date: str
    date_provenance: str
    routing_strategy: str
    accepted_class_pixel_counts: dict[str, int]
    abstained_pixel_count: int
    abstention_rate: float
    agreement_rate: float
    disagreement_rate: float
    mean_js_divergence: float
    mean_predictive_entropy: float
    mean_max_probability: float
    rare_class_caution_fraction: float
    provenance: dict[str, Any]
    secondary_lineage_id: str | None = None
    artifact_id: str | None = None
    routing_config_sha256: str | None = None
    capability_profile_sha256s: dict[str, str] = field(default_factory=dict)
    generated_at: str | None = None
    available_at: str | None = None
    abstained_sentinel_id: Literal[255] = 255
    provenance_layer: Literal["ai_estimated"] = "ai_estimated"

    def __post_init__(self) -> None:
        if self.provenance_layer != "ai_estimated":
            raise ValueError(
                "AIEstimatedPredictionRecord must have provenance_layer='ai_estimated'"
            )
        if self.abstained_sentinel_id != ABSTAINED_CLASS_ID:
            raise ValueError(
                f"abstained_sentinel_id must equal ABSTAINED_CLASS_ID ({ABSTAINED_CLASS_ID}), "
                f"got {self.abstained_sentinel_id}"
            )
        if not self.acquisition_dates:
            raise ValueError("acquisition_dates must not be empty")
        if list(self.acquisition_dates) != sorted(self.acquisition_dates):
            raise ValueError("acquisition_dates must be strictly non-decreasing")
        _validate_iso_date(self.observation_cutoff_date, "observation_cutoff_date")
        for d in self.acquisition_dates:
            _validate_iso_date(d, "acquisition_date")
            if d > self.observation_cutoff_date:
                raise ValueError(
                    f"Future date leakage: {d} > cutoff {self.observation_cutoff_date}"
                )
        if self.generated_at is not None:
            gen_day = _validate_iso_timestamp_or_date(self.generated_at, "generated_at")
            if gen_day < self.observation_cutoff_date:
                raise ValueError(
                    f"Temporal inconsistency: generated_at={self.generated_at} "
                    f"precedes observation_cutoff_date={self.observation_cutoff_date}"
                )
        if self.available_at is not None:
            avail_day = _validate_iso_timestamp_or_date(self.available_at, "available_at")
            if avail_day < self.observation_cutoff_date:
                raise ValueError(
                    f"Temporal inconsistency: available_at={self.available_at} "
                    f"precedes observation_cutoff_date={self.observation_cutoff_date}"
                )
        if self.abstained_pixel_count < 0:
            raise ValueError("abstained_pixel_count must be >= 0")
        _validate_unit_interval(self.abstention_rate, "abstention_rate")
        _validate_unit_interval(self.agreement_rate, "agreement_rate")
        _validate_unit_interval(self.disagreement_rate, "disagreement_rate")
        _validate_unit_interval(self.mean_js_divergence, "mean_js_divergence")
        _validate_unit_interval(self.mean_predictive_entropy, "mean_predictive_entropy")
        _validate_unit_interval(self.mean_max_probability, "mean_max_probability")
        _validate_unit_interval(self.rare_class_caution_fraction, "rare_class_caution_fraction")
        # Routed multi-model predictions must retain both model lineages, profiles & routing config
        if self.routing_strategy in (
            "capability_weighted_prob",
            "uncertainty_gated_fusion",
            "class_specialist_switch",
        ):
            if not self.secondary_lineage_id:
                raise ValueError(
                    f"Routed strategy '{self.routing_strategy}' requires secondary_lineage_id"
                )
            if not self.routing_config_sha256 or len(self.routing_config_sha256) != 64:
                raise ValueError(
                    f"Routed strategy '{self.routing_strategy}' requires 64-char "
                    f"routing_config_sha256"
                )
            if (
                "lightgbm_profile_sha256" not in self.capability_profile_sha256s
                or "terramind_profile_sha256" not in self.capability_profile_sha256s
            ):
                raise ValueError(
                    f"Routed strategy '{self.routing_strategy}' requires both "
                    f"lightgbm_profile_sha256 and terramind_profile_sha256"
                )
        sentinel_key = str(ABSTAINED_CLASS_ID)
        if self.abstained_pixel_count > 0:
            if self.accepted_class_pixel_counts.get(sentinel_key) != self.abstained_pixel_count:
                raise ValueError(
                    f"Abstention mismatch: accepted_class_pixel_counts['{sentinel_key}'] must "
                    f"equal abstained_pixel_count ({self.abstained_pixel_count})"
                )

    @property
    def effective_generated_at(self) -> str:
        return self.generated_at or self.observation_cutoff_date

    @property
    def effective_available_at(self) -> str:
        return self.available_at or self.effective_generated_at

    @classmethod
    def from_routed_record(
        cls,
        routed: RoutedPredictionRecord,
        *,
        unit_id: str,
        primary_lineage_id: str,
        secondary_lineage_id: str,
        artifact_id: str | None = None,
        generated_at: str | None = None,
        available_at: str | None = None,
    ) -> AIEstimatedPredictionRecord:
        """Build an AI-Estimated memory record directly from a validated M3.1 routed record."""
        vals, cnts = np.unique(routed.accepted_class, return_counts=True)
        hist = {str(int(v)): int(c) for v, c in zip(vals, cnts, strict=True)}
        abstained_cnt = int(np.count_nonzero(routed.abstention_mask))
        cutoff = routed.temporal.max_date or routed.temporal.acquisition_dates[-1]
        strategy = str(routed.evidence_provenance["routing_strategy"])
        cfg_sha = str(routed.evidence_provenance["routing_config_sha256"])
        cap_profs = routed.evidence_provenance["capability_profiles"]
        cap_shas = {
            "lightgbm_profile_sha256": str(cap_profs["lightgbm_profile_sha256"]),
            "terramind_profile_sha256": str(cap_profs["terramind_profile_sha256"]),
        }
        pred_id = compute_evidence_id(
            "pred",
            {
                "unit_id": unit_id,
                "primary_lineage_id": primary_lineage_id,
                "secondary_lineage_id": secondary_lineage_id,
                "routing_strategy": strategy,
                "routing_config_sha256": cfg_sha,
                "acquisition_dates": list(routed.temporal.acquisition_dates),
                "observation_cutoff_date": cutoff,
            },
        )
        summary = routed.evidence_provenance["patch_summary"]
        return cls(
            prediction_id=pred_id,
            unit_id=unit_id,
            lineage_id=primary_lineage_id,
            secondary_lineage_id=secondary_lineage_id,
            artifact_id=artifact_id,
            routing_config_sha256=cfg_sha,
            capability_profile_sha256s=cap_shas,
            generated_at=generated_at,
            available_at=available_at,
            acquisition_dates=routed.temporal.acquisition_dates,
            observation_cutoff_date=cutoff,
            date_provenance=routed.temporal.date_provenance,
            routing_strategy=strategy,
            accepted_class_pixel_counts=hist,
            abstained_pixel_count=abstained_cnt,
            abstention_rate=float(summary["abstention_rate"]),
            agreement_rate=float(summary["agreement_rate"]),
            disagreement_rate=float(summary["disagreement_rate"]),
            mean_js_divergence=float(summary["mean_js_divergence"]),
            mean_predictive_entropy=float(summary["mean_predictive_entropy"]),
            mean_max_probability=float(summary["mean_max_probability"]),
            rare_class_caution_fraction=float(summary["rare_class_caution_fraction"]),
            provenance=routed.evidence_provenance,
        )

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "unit_id": self.unit_id,
            "lineage_id": self.lineage_id,
            "secondary_lineage_id": self.secondary_lineage_id,
            "artifact_id": self.artifact_id,
            "routing_config_sha256": self.routing_config_sha256,
            "capability_profile_sha256s": self.capability_profile_sha256s,
            "provenance_layer": self.provenance_layer,
            "abstained_sentinel_id": self.abstained_sentinel_id,
            "acquisition_dates": list(self.acquisition_dates),
            "observation_cutoff_date": self.observation_cutoff_date,
            "generated_at": self.effective_generated_at,
            "available_at": self.effective_available_at,
            "date_provenance": self.date_provenance,
            "routing_strategy": self.routing_strategy,
            "accepted_class_pixel_counts": self.accepted_class_pixel_counts,
            "abstained_pixel_count": self.abstained_pixel_count,
            "abstention_rate": round(self.abstention_rate, 6),
            "agreement_rate": round(self.agreement_rate, 6),
            "disagreement_rate": round(self.disagreement_rate, 6),
            "mean_js_divergence": round(self.mean_js_divergence, 6),
            "mean_predictive_entropy": round(self.mean_predictive_entropy, 6),
            "mean_max_probability": round(self.mean_max_probability, 6),
            "rare_class_caution_fraction": round(self.rare_class_caution_fraction, 6),
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class SimulatedOutputRecord:
    """Schema-ready physical simulation output contract for M4 (no simulator implemented in M3)."""

    simulation_id: str
    unit_id: str
    simulator_name: str
    simulator_version: str
    forcing_observation_cutoff_date: str
    parameter_set_sha256: str
    input_observed_ids: tuple[str, ...]
    input_ai_estimated_ids: tuple[str, ...]
    output_variables: dict[str, float]
    artifact_id: str | None = None
    generated_at: str | None = None
    available_at: str | None = None
    provenance_layer: Literal["simulated"] = "simulated"

    def __post_init__(self) -> None:
        if self.provenance_layer != "simulated":
            raise ValueError("SimulatedOutputRecord must have provenance_layer='simulated'")
        _validate_iso_date(
            self.forcing_observation_cutoff_date, "forcing_observation_cutoff_date"
        )
        if self.generated_at is not None:
            _validate_iso_timestamp_or_date(self.generated_at, "generated_at")
        if self.available_at is not None:
            avail_day = _validate_iso_timestamp_or_date(self.available_at, "available_at")
            if avail_day < self.forcing_observation_cutoff_date:
                raise ValueError(
                    f"Temporal inconsistency: available_at={self.available_at} "
                    f"< forcing_observation_cutoff_date={self.forcing_observation_cutoff_date}"
                )
        if not self.simulator_name or not self.simulator_version:
            raise ValueError("simulator_name and simulator_version must be non-empty")
        if len(self.parameter_set_sha256) != 64:
            raise ValueError("parameter_set_sha256 must be 64 hex chars")

    @property
    def effective_generated_at(self) -> str:
        return self.generated_at or self.forcing_observation_cutoff_date

    @property
    def effective_available_at(self) -> str:
        return self.available_at or self.effective_generated_at

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "unit_id": self.unit_id,
            "provenance_layer": self.provenance_layer,
            "simulator_name": self.simulator_name,
            "simulator_version": self.simulator_version,
            "forcing_observation_cutoff_date": self.forcing_observation_cutoff_date,
            "generated_at": self.effective_generated_at,
            "available_at": self.effective_available_at,
            "parameter_set_sha256": self.parameter_set_sha256,
            "input_observed_ids": list(self.input_observed_ids),
            "input_ai_estimated_ids": list(self.input_ai_estimated_ids),
            "output_variables": self.output_variables,
            "artifact_id": self.artifact_id,
        }
