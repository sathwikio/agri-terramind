"""Contracts for M3.3 deterministic System 2 agricultural evidence reasoning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

ClaimCategory = Literal[
    "observed_fact",
    "ai_estimate",
    "simulated_output",
    "derived_conclusion",
    "unsupported_hypothesis",
]
DecisionStatus = Literal["accepted_with_caveats", "abstained", "insufficient_evidence"]
UnsupportedDiagnosticDomain = Literal[
    "disease",
    "nutrient_deficiency",
    "drought_stress",
    "crop_yield",
    "field_boundary_inference",
]


@dataclass(frozen=True)
class EvidenceItem:
    """Immutable, stably cited evidence anchor retrieved from spatiotemporal memory."""

    evidence_id: str
    provenance_layer: str
    source_table: str
    timestamp: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "provenance_layer": self.provenance_layer,
            "source_table": self.source_table,
            "timestamp": self.timestamp,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class ReasoningClaim:
    """Single typed scientific claim with mandatory evidence citations or rejection reason."""

    claim_id: str
    category: ClaimCategory
    statement: str
    evidence_ids: tuple[str, ...]
    confidence_qualifier: str
    is_rejected: bool = False
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "category": self.category,
            "statement": self.statement,
            "evidence_ids": list(self.evidence_ids),
            "confidence_qualifier": self.confidence_qualifier,
            "is_rejected": self.is_rejected,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class UncertaintyAssessment:
    """Explicit separation of probability, calibration, uncertainty, abstention & LORO context."""

    decision_status: DecisionStatus
    abstention_rate: float | None
    agreement_rate: float | None
    disagreement_rate: float | None
    mean_js_divergence: float | None
    mean_predictive_entropy: float | None
    mean_max_probability: float | None
    calibration_note: str
    ci_misuse_guard_note: str
    rare_class_cautions: tuple[str, ...]
    cloud_warnings: tuple[str, ...]
    temporal_displacement_warnings: tuple[str, ...]
    geometry_warnings: tuple[str, ...]
    historical_m2_loro_context: dict[str, Any]
    regional_generalization_status: Literal["unevaluated_in_m3"] = "unevaluated_in_m3"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_status": self.decision_status,
            "abstention_rate": self.abstention_rate,
            "agreement_rate": self.agreement_rate,
            "disagreement_rate": self.disagreement_rate,
            "mean_js_divergence": self.mean_js_divergence,
            "mean_predictive_entropy": self.mean_predictive_entropy,
            "mean_max_probability": self.mean_max_probability,
            "calibration_note": self.calibration_note,
            "ci_misuse_guard_note": self.ci_misuse_guard_note,
            "rare_class_cautions": list(self.rare_class_cautions),
            "cloud_warnings": list(self.cloud_warnings),
            "temporal_displacement_warnings": list(self.temporal_displacement_warnings),
            "geometry_warnings": list(self.geometry_warnings),
            "regional_generalization_status": self.regional_generalization_status,
            "historical_m2_loro_context": dict(self.historical_m2_loro_context),
        }


@dataclass(frozen=True)
class EvidenceBundle:
    """Retrieved multi-layer evidence for a single spatial unit at a historical cutoff."""

    unit: dict[str, Any]
    as_of_date: str | None
    observed: tuple[dict[str, Any], ...]
    derived_spectral: tuple[dict[str, Any], ...]
    ai_estimated: tuple[dict[str, Any], ...]
    simulated: tuple[dict[str, Any], ...]
    evidence_items: dict[str, EvidenceItem]


@dataclass(frozen=True)
class ClaimValidationReport:
    """Audit result of claim-to-evidence traceability and provenance-layer purity."""

    is_valid: bool
    total_claims: int
    active_claims: int
    rejected_hypotheses: int
    citation_completeness: float
    claim_traceability: float
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_claims": self.total_claims,
            "active_claims": self.active_claims,
            "rejected_hypotheses": self.rejected_hypotheses,
            "citation_completeness": self.citation_completeness,
            "claim_traceability": self.claim_traceability,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class EvidenceDossier:
    """Deterministic, fully cited System 2 agricultural evidence dossier."""

    dossier_id: str
    unit_id: str
    tile: str
    as_of_date: str | None
    boundary_source: str
    decision_status: DecisionStatus
    uncertainty: UncertaintyAssessment
    claims: tuple[ReasoningClaim, ...]
    evidence_index: dict[str, EvidenceItem]
    validation: ClaimValidationReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "dossier_id": self.dossier_id,
            "unit_id": self.unit_id,
            "tile": self.tile,
            "as_of_date": self.as_of_date,
            "boundary_source": self.boundary_source,
            "decision_status": self.decision_status,
            "uncertainty": self.uncertainty.to_dict(),
            "claims": [c.to_dict() for c in self.claims],
            "evidence_index": {
                k: v.to_dict() for k, v in sorted(self.evidence_index.items())
            },
            "validation": self.validation.to_dict(),
        }

    def dossier_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


class ProviderNeutralLLMRenderer(Protocol):
    """Optional provider-neutral LLM rendering interface (not connected in M3.3)."""

    def render_narrative(self, dossier: EvidenceDossier) -> str: ...
