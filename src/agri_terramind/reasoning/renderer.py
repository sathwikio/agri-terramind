"""Deterministic structured response generation independent of any LLM provider."""

from __future__ import annotations

from typing import Any

from agri_terramind.reasoning.contracts import EvidenceDossier, ProviderNeutralLLMRenderer


class DeterministicDossierRenderer:
    """Renders EvidenceDossier to structured JSON or Markdown without any LLM dependency."""

    def render_structured(self, dossier: EvidenceDossier) -> dict[str, Any]:
        return dossier.to_dict()

    def render_markdown(self, dossier: EvidenceDossier) -> str:
        lines = [
            f"# Agricultural Evidence Dossier: `{dossier.unit_id}`",
            f"- **Dossier ID:** `{dossier.dossier_id}` (`sha256={dossier.dossier_sha256()[:16]}`)",
            f"- **Region (Tile):** `{dossier.tile}` | **As-Of Cutoff:** `{dossier.as_of_date}`",
            f"- **Boundary Source:** `{dossier.boundary_source}`",
            f"- **Decision Status:** `{dossier.decision_status}`",
            (
                f"- **Regional Generalization (M3):** "
                f"`{dossier.uncertainty.regional_generalization_status}`"
            ),
            "",
            "## Claims & Evidence Citations",
        ]
        for claim in dossier.claims:
            status_tag = "REJECTED" if claim.is_rejected else "ACTIVE"
            cites = ", ".join(f"`{eid}`" for eid in claim.evidence_ids)
            lines.append(
                f"- **[{claim.category} | {status_tag}]** {claim.statement} "
                f"(Citations: {cites})"
            )
            if claim.rejection_reason:
                lines.append(f"  - *Rejection Reason:* {claim.rejection_reason}")

        u = dossier.uncertainty
        warnings = (
            list(u.geometry_warnings)
            + list(u.cloud_warnings)
            + list(u.temporal_displacement_warnings)
            + list(u.rare_class_cautions)
        )
        if warnings:
            lines.extend(["", "## Warnings & Reliability Cautions"])
            for w in warnings:
                lines.append(f"- {w}")

        has_sim = any(c.category == "simulated_output" for c in dossier.claims)
        lines.extend(
            [
                "",
                "## Statistical & Governance Guards",
                f"- {u.calibration_note}",
                f"- {u.ci_misuse_guard_note}",
            ]
        )
        if has_sim:
            lines.append(
                "- Simulated WOFOST 7.2 outputs are uncalibrated historical reconstructions under "
                "documented assumed parameters — NOT measured harvest yields, NOT validated "
                "forecasts, and scenario ranges are NOT probabilistic confidence intervals."
            )
        lines.append(
            f"- Validation: `is_valid={dossier.validation.is_valid}`, "
            f"`citation_completeness={dossier.validation.citation_completeness}`, "
            f"`claim_traceability={dossier.validation.claim_traceability}`"
        )
        return "\n".join(lines) + "\n"

    def render_with_optional_llm(
        self,
        dossier: EvidenceDossier,
        llm_renderer: ProviderNeutralLLMRenderer | None = None,
    ) -> str:
        """Render via deterministic template by default, or optional provider-neutral LLM hook."""
        if llm_renderer is None:
            return self.render_markdown(dossier)
        if not dossier.validation.is_valid:
            raise ValueError(
                "Refusing to pass an invalid dossier with provenance violations to an LLM renderer."
            )
        return llm_renderer.render_narrative(dossier)
