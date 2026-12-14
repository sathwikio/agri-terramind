"""M3.3 deterministic System 2 agricultural evidence reasoning engine."""

from terradune.reasoning.contracts import (
    ClaimCategory,
    ClaimValidationReport,
    DecisionStatus,
    EvidenceBundle,
    EvidenceDossier,
    EvidenceItem,
    ProviderNeutralLLMRenderer,
    ReasoningClaim,
    UncertaintyAssessment,
    UnsupportedDiagnosticDomain,
)
from terradune.reasoning.renderer import DeterministicDossierRenderer
from terradune.reasoning.retrieval import MemoryEvidenceRetriever
from terradune.reasoning.rules import (
    UNSUPPORTED_SPECTRAL_DIAGNOSES,
    DeterministicAgriculturalReasoner,
)
from terradune.reasoning.uncertainty import (
    HISTORICAL_M2_LORO_BY_TILE,
    UncertaintyThresholds,
    assess_uncertainty,
    build_pastis_m2_benchmark_context,
)
from terradune.reasoning.validator import validate_claims

__all__ = [
    "ClaimCategory",
    "ClaimValidationReport",
    "DecisionStatus",
    "DeterministicAgriculturalReasoner",
    "DeterministicDossierRenderer",
    "EvidenceBundle",
    "EvidenceDossier",
    "EvidenceItem",
    "HISTORICAL_M2_LORO_BY_TILE",
    "MemoryEvidenceRetriever",
    "ProviderNeutralLLMRenderer",
    "ReasoningClaim",
    "UNSUPPORTED_SPECTRAL_DIAGNOSES",
    "UncertaintyAssessment",
    "UncertaintyThresholds",
    "UnsupportedDiagnosticDomain",
    "assess_uncertainty",
    "build_pastis_m2_benchmark_context",
    "validate_claims",
]
