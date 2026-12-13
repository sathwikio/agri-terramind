"""Claim-to-evidence validation enforcing citation completeness and provenance purity."""

from __future__ import annotations

from collections.abc import Sequence

from agri_terramind.reasoning.contracts import (
    ClaimValidationReport,
    EvidenceItem,
    ReasoningClaim,
)

ALLOWED_LAYERS_BY_CATEGORY: dict[str, set[str]] = {
    "observed_fact": {"observed", "spatial_unit"},
    "ai_estimate": {"ai_estimated"},
    "simulated_output": {"simulated"},
    "derived_conclusion": {
        "observed",
        "observed_derived",
        "ai_estimated",
        "simulated",
        "spatial_unit",
    },
    "unsupported_hypothesis": {
        "observed",
        "observed_derived",
        "ai_estimated",
        "simulated",
        "spatial_unit",
    },
}


def validate_claims(
    claims: Sequence[ReasoningClaim],
    evidence_index: dict[str, EvidenceItem],
) -> ClaimValidationReport:
    """Validate that every active claim is fully cited, traceable, and provenance-pure."""
    violations: list[str] = []
    active_claims = 0
    cited_active_claims = 0
    total_citations = 0
    valid_citations = 0
    rejected_hypotheses = 0

    for claim in claims:
        if claim.category == "unsupported_hypothesis":
            if not claim.is_rejected or not claim.rejection_reason:
                violations.append(
                    f"Claim '{claim.claim_id}' is an unsupported_hypothesis but was not "
                    f"explicitly rejected with a rejection_reason."
                )
            else:
                rejected_hypotheses += 1
            for eid in claim.evidence_ids:
                total_citations += 1
                if eid in evidence_index:
                    valid_citations += 1
                else:
                    violations.append(
                        f"Claim '{claim.claim_id}' cites missing evidence_id '{eid}'."
                    )
            continue

        active_claims += 1
        if not claim.evidence_ids:
            violations.append(f"Active claim '{claim.claim_id}' has zero evidence citations.")
            continue
        cited_active_claims += 1

        allowed_layers = ALLOWED_LAYERS_BY_CATEGORY[claim.category]
        for eid in claim.evidence_ids:
            total_citations += 1
            item = evidence_index.get(eid)
            if item is None:
                violations.append(f"Claim '{claim.claim_id}' cites missing evidence_id '{eid}'.")
                continue
            if item.provenance_layer not in allowed_layers:
                violations.append(
                    f"Provenance contamination in claim '{claim.claim_id}' ({claim.category}): "
                    f"cited '{eid}' has layer '{item.provenance_layer}', "
                    f"allowed={sorted(allowed_layers)}."
                )
                continue
            valid_citations += 1

    citation_completeness = (
        round(cited_active_claims / active_claims, 4) if active_claims > 0 else 1.0
    )
    claim_traceability = (
        round(valid_citations / total_citations, 4) if total_citations > 0 else 1.0
    )
    return ClaimValidationReport(
        is_valid=len(violations) == 0,
        total_claims=len(claims),
        active_claims=active_claims,
        rejected_hypotheses=rejected_hypotheses,
        citation_completeness=citation_completeness,
        claim_traceability=claim_traceability,
        violations=tuple(violations),
    )
