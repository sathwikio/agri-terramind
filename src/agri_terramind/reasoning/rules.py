"""Deterministic System 2 agricultural reasoning rules and unsupported-claim rejection."""

from __future__ import annotations

import json
from collections.abc import Sequence

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES
from agri_terramind.memory.contracts import compute_evidence_id
from agri_terramind.perception.router import ABSTAINED_CLASS_ID
from agri_terramind.reasoning.contracts import (
    EvidenceBundle,
    EvidenceDossier,
    ReasoningClaim,
    UnsupportedDiagnosticDomain,
)
from agri_terramind.reasoning.uncertainty import UncertaintyThresholds, assess_uncertainty
from agri_terramind.reasoning.validator import validate_claims

UNSUPPORTED_SPECTRAL_DIAGNOSES: dict[str, str] = {
    "disease": (
        "Cannot diagnose plant disease solely from 10-band Sentinel-2 spectral indices; "
        "requires field pathology/scouting or verified agronomic diagnostic evidence."
    ),
    "nutrient_deficiency": (
        "Cannot diagnose nutrient deficiency solely from satellite spectral indices; "
        "requires soil/tissue testing and management records."
    ),
    "drought_stress": (
        "Cannot diagnose drought stress solely from optical spectral indices without "
        "meteorological water-balance, soil moisture, or verified hydrological simulation evidence."
    ),
    "crop_yield": (
        "Cannot estimate or certify crop yield solely from spectral indices or crop-type maps; "
        "requires calibrated physical crop growth simulation (M4) or harvest measurements."
    ),
}


class DeterministicAgriculturalReasoner:
    """Deterministic, reproducible System 2 evidence reasoner independent of any LLM."""

    def __init__(self, thresholds: UncertaintyThresholds | None = None) -> None:
        self._thresholds = thresholds or UncertaintyThresholds()

    def reason(
        self,
        bundle: EvidenceBundle,
        *,
        hypotheses_to_evaluate: Sequence[tuple[UnsupportedDiagnosticDomain, str]] = (),
    ) -> EvidenceDossier:
        """Synthesize a fully cited, validated agricultural EvidenceDossier."""
        unit_id = str(bundle.unit["unit_id"])
        tile = str(bundle.unit["tile"])
        boundary_source = str(bundle.unit["boundary_source"])
        uncertainty = assess_uncertainty(bundle, thresholds=self._thresholds)

        claims: list[ReasoningClaim] = []

        # 1. Observed facts (strictly citing observed / spatial_unit evidence)
        if bundle.observed:
            obs_ids = tuple(str(o["observation_id"]) for o in bundle.observed)
            dates = [str(o["acquisition_date"]) for o in bundle.observed]
            max_inv = max(float(o["invalid_pixel_fraction"]) for o in bundle.observed)
            max_disp = max(int(o["displacement_days"]) for o in bundle.observed)
            claims.append(
                ReasoningClaim(
                    claim_id=compute_evidence_id("clm", {"unit": unit_id, "kind": "observed_s2"}),
                    category="observed_fact",
                    statement=(
                        f"{len(obs_ids)} quality-screened Sentinel-2 observations recorded for "
                        f"{unit_id} from {dates[0]} to {dates[-1]} "
                        f"(max invalid fraction={max_inv:.3f}, max temporal shift={max_disp}d)."
                    ),
                    evidence_ids=obs_ids,
                    confidence_qualifier="observed_measurement",
                )
            )
        else:
            claims.append(
                ReasoningClaim(
                    claim_id=compute_evidence_id("clm", {"unit": unit_id, "kind": "no_obs"}),
                    category="observed_fact",
                    statement=(
                        f"No observed satellite measurements are available for {unit_id} "
                        f"as of cutoff {bundle.as_of_date}."
                    ),
                    evidence_ids=(unit_id,),
                    confidence_qualifier="observed_absence",
                )
            )

        # 2. Derived spectral index trajectory (strictly separated from raw observed facts)
        if bundle.derived_spectral:
            drv_ids = tuple(str(d["derived_id"]) for d in bundle.derived_spectral)
            ndvi_vals = []
            for d in bundle.derived_spectral:
                stats = json.loads(str(d["index_summary_stats_json"]))
                if "NDVI" in stats and "mean" in stats["NDVI"]:
                    ndvi_vals.append((str(d["acquisition_date"]), float(stats["NDVI"]["mean"])))
            if ndvi_vals:
                peak_date, peak_ndvi = max(ndvi_vals, key=lambda x: x[1])
                min_date, min_ndvi = min(ndvi_vals, key=lambda x: x[1])
                claims.append(
                    ReasoningClaim(
                        claim_id=compute_evidence_id("clm", {"unit": unit_id, "kind": "ndvi_traj"}),
                        category="derived_conclusion",
                        statement=(
                            f"Derived NDVI mean across {len(ndvi_vals)} observations ranges from "
                            f"{min_ndvi:.3f} ({min_date}) to peak {peak_ndvi:.3f} ({peak_date}); "
                            f"spectral indices alone do not diagnose stress, disease, or yield."
                        ),
                        evidence_ids=drv_ids,
                        confidence_qualifier="derived_from_observed_reflectance",
                    )
                )

        # 3. AI-Estimated crop classification & model agreement (strictly citing ai_estimated)
        if bundle.ai_estimated:
            latest_ai = bundle.ai_estimated[-1]
            pred_id = str(latest_ai["prediction_id"])
            counts = json.loads(str(latest_ai["accepted_class_pixel_counts_json"]))
            accepted_pairs = sorted(
                [
                    (int(k), int(v))
                    for k, v in counts.items()
                    if int(k) != ABSTAINED_CLASS_ID and int(v) > 0
                ],
                key=lambda kv: (-kv[1], kv[0]),
            )
            total_acc = sum(v for _, v in accepted_pairs)
            abstained_cnt = int(latest_ai["abstained_pixel_count"])

            if uncertainty.decision_status == "abstained" or total_acc == 0:
                claims.append(
                    ReasoningClaim(
                        claim_id=compute_evidence_id(
                            "clm", {"unit": unit_id, "kind": "ai_abstain"}
                        ),
                        category="ai_estimate",
                        statement=(
                            f"System 1 routing ({latest_ai['routing_strategy']}) ABSTAINED on "
                            f"{unit_id} (abstention_rate={uncertainty.abstention_rate:.3f}, "
                            f"abstained_pixels={abstained_cnt}, agreement_rate="
                            f"{uncertainty.agreement_rate:.3f}, mean_jsd="
                            f"{uncertainty.mean_js_divergence:.3f})."
                        ),
                        evidence_ids=(pred_id,),
                        confidence_qualifier="abstained_high_uncertainty_or_disagreement",
                    )
                )
            else:
                top_parts = []
                for cid, cnt in accepted_pairs[:3]:
                    cname = (
                        PASTIS_SUPERVISED_CLASS_NAMES[cid]
                        if 0 <= cid < len(PASTIS_SUPERVISED_CLASS_NAMES)
                        else f"class_{cid}"
                    )
                    top_parts.append(f"{cname} ({100.0 * cnt / total_acc:.1f}% of accepted)")
                claims.append(
                    ReasoningClaim(
                        claim_id=compute_evidence_id("clm", {"unit": unit_id, "kind": "ai_crop"}),
                        category="ai_estimate",
                        statement=(
                            f"AI-Estimated accepted crop composition "
                            f"({latest_ai['routing_strategy']}, "
                            f"excluding {abstained_cnt} abstained pixels [sentinel=255]): "
                            f"{', '.join(top_parts)}. LightGBM/TerraMind agreement="
                            f"{uncertainty.agreement_rate:.3f}, mean JSD="
                            f"{uncertainty.mean_js_divergence:.3f}, mean entropy="
                            f"{uncertainty.mean_predictive_entropy:.3f}."
                        ),
                        evidence_ids=(pred_id,),
                        confidence_qualifier="ai_estimated_uncalibrated_without_field_verification",
                    )
                )

            # 4. Derived governance/decision conclusion
            claims.append(
                ReasoningClaim(
                    claim_id=compute_evidence_id("clm", {"unit": unit_id, "kind": "decision"}),
                    category="derived_conclusion",
                    statement=(
                        f"Decision status for {unit_id}: {uncertainty.decision_status}. "
                        f"M3 regional generalization is unevaluated (historical M2 LORO context "
                        f"for tile {tile} provided for caution only); boundary_source="
                        f"{boundary_source}."
                    ),
                    evidence_ids=(unit_id, pred_id),
                    confidence_qualifier=uncertainty.decision_status,
                )
            )
        else:
            claims.append(
                ReasoningClaim(
                    claim_id=compute_evidence_id("clm", {"unit": unit_id, "kind": "insufficient"}),
                    category="derived_conclusion",
                    statement=(
                        f"Insufficient evidence to issue a crop classification for {unit_id} "
                        f"as of {bundle.as_of_date} (missing AI-Estimated or Observed records)."
                    ),
                    evidence_ids=(unit_id,),
                    confidence_qualifier="insufficient_evidence",
                )
            )

        # 5. Evaluate and reject unsupported diagnostic hypotheses
        for idx, (domain, hypothesis_text) in enumerate(hypotheses_to_evaluate):
            if domain == "field_boundary_inference":
                if boundary_source in ("synthetic_test_geometry", "reference_parcel_annotation"):
                    reason = (
                        f"Cannot infer actual field boundaries from boundary_source="
                        f"'{boundary_source}'; only independently inferred deployment geometry "
                        f"or verified cadastral surveys support field-boundary claims."
                    )
                else:
                    reason = (
                        "Field boundary inference requires verified high-resolution boundary "
                        "delineation evidence beyond patch-level classification."
                    )
            else:
                reason = UNSUPPORTED_SPECTRAL_DIAGNOSES[domain]

            cite_ids: tuple[str, ...] = (
                (unit_id,)
                if domain == "field_boundary_inference"
                else tuple(str(d["derived_id"]) for d in bundle.derived_spectral[:1]) or (unit_id,)
            )
            claims.append(
                ReasoningClaim(
                    claim_id=compute_evidence_id(
                        "hyp", {"unit": unit_id, "domain": domain, "idx": idx}
                    ),
                    category="unsupported_hypothesis",
                    statement=hypothesis_text,
                    evidence_ids=cite_ids,
                    confidence_qualifier="rejected_unsupported",
                    is_rejected=True,
                    rejection_reason=reason,
                )
            )

        validation = validate_claims(claims, bundle.evidence_items)
        dossier_id = compute_evidence_id(
            "dos",
            {
                "unit_id": unit_id,
                "as_of_date": bundle.as_of_date,
                "claim_ids": [c.claim_id for c in claims],
            },
        )
        return EvidenceDossier(
            dossier_id=dossier_id,
            unit_id=unit_id,
            tile=tile,
            as_of_date=bundle.as_of_date,
            boundary_source=boundary_source,
            decision_status=uncertainty.decision_status,
            uncertainty=uncertainty,
            claims=tuple(claims),
            evidence_index=dict(bundle.evidence_items),
            validation=validation,
        )
