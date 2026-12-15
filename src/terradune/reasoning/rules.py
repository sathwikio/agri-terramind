"""Deterministic System 2 agricultural reasoning rules and unsupported-claim rejection."""

from __future__ import annotations

import json
from collections.abc import Sequence

from terradune.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES
from terradune.memory.contracts import compute_evidence_id
from terradune.perception.router import ABSTAINED_CLASS_ID
from terradune.reasoning.contracts import (
    EvidenceBundle,
    EvidenceDossier,
    ReasoningClaim,
    UnsupportedDiagnosticDomain,
)
from terradune.reasoning.uncertainty import UncertaintyThresholds, assess_uncertainty
from terradune.reasoning.validator import validate_claims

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
        "Cannot certify measured harvest yield or validated yield forecasts from optical spectral "
        "indices, crop-type maps, or uncalibrated historical WOFOST reconstructions; field "
        "harvest measurements and site-calibrated parameters are required."
    ),
}


def _extract_sim_scenario_entry(row: dict[str, object]) -> dict[str, object]:
    """Extract normalized scenario metadata and output variables from a simulated_outputs row."""
    meta_raw = row.get("artifact_metadata_json")
    meta: dict[str, object] = json.loads(str(meta_raw)) if meta_raw else {}
    vars_raw = row.get("output_variables_json")
    out_vars: dict[str, float] = json.loads(str(vars_raw)) if vars_raw else {}
    sim_name = str(row["simulator_name"])
    mode = str(meta.get("mode") or ("potential" if "potential" in sim_name else "water_limited"))
    scenario_id = str(meta.get("scenario_id") or sim_name)
    return {
        "simulation_id": str(row["simulation_id"]),
        "scenario_id": scenario_id,
        "mode": mode,
        "simulator_name": sim_name,
        "simulator_version": str(row["simulator_version"]),
        "forcing_cutoff": str(row["forcing_observation_cutoff_date"]),
        "vars": out_vars,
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
                active_names = (
                    self._thresholds.taxonomy.class_names
                    if self._thresholds.taxonomy is not None
                    else (
                        self._thresholds.class_names
                        if self._thresholds.class_names is not None
                        else PASTIS_SUPERVISED_CLASS_NAMES
                    )
                )
                top_parts = []
                for cid, cnt in accepted_pairs[:3]:
                    cname = (
                        active_names[cid]
                        if 0 <= cid < len(active_names)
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

        # 5. Simulated physical crop-model evidence (strictly separated in simulated_output layer)
        if bundle.simulated:
            entries = sorted(
                (_extract_sim_scenario_entry(row) for row in bundle.simulated),
                key=lambda e: (str(e["scenario_id"]), str(e["simulation_id"])),
            )
            all_sim_ids = tuple(str(e["simulation_id"]) for e in entries)
            by_scenario = {str(e["scenario_id"]): e for e in entries}

            # 5a. Simulated crop development summary per scenario (category="simulated_output")
            for entry in entries:
                sid = str(entry["simulation_id"])
                sc_id = str(entry["scenario_id"])
                mode = str(entry["mode"])
                sv = entry["vars"]
                assert isinstance(sv, dict)
                twso = float(sv.get("final_twso_kg_ha", 0.0))
                tagp = float(sv.get("final_tagp_kg_ha", 0.0))
                max_lai = float(sv.get("max_lai", 0.0))
                peak_doy = int(sv.get("peak_lai_doy", 0.0))
                anth_doy = int(sv.get("anthesis_doy", 0.0))
                mat_doy = int(sv.get("maturity_doy", 0.0))
                dvs = float(sv.get("final_dvs", 0.0))
                if mode == "water_limited" and "mean_rootzone_sm" in sv:
                    sm_clause = (
                        f", mean/min rootzone SM={float(sv['mean_rootzone_sm']):.3f}/"
                        f"{float(sv.get('min_rootzone_sm', 0.0)):.3f}, "
                        f"water-balance residual="
                        f"{float(sv.get('independent_wb_residual_cm', 0.0)):.6f} cm"
                    )
                else:
                    sm_clause = " (potential mode: soil water balance disabled)"

                claims.append(
                    ReasoningClaim(
                        claim_id=compute_evidence_id(
                            "clm", {"unit": unit_id, "kind": "sim_dev", "scenario": sc_id}
                        ),
                        category="simulated_output",
                        statement=(
                            f"Simulated WOFOST 7.2 historical reconstruction '{sc_id}' ({mode}, "
                            f"cutoff={entry['forcing_cutoff']}): TWSO={twso:.1f} kg/ha, "
                            f"TAGP={tagp:.1f} kg/ha, max LAI={max_lai:.2f} (DOY {peak_doy}), "
                            f"anthesis DOY {anth_doy}, maturity DOY {mat_doy} (DVS={dvs:.2f})"
                            f"{sm_clause}. Uncalibrated simulation — NOT measured harvest yield "
                            f"or a validated forecast."
                        ),
                        evidence_ids=(sid,),
                        confidence_qualifier="simulated_uncalibrated_historical_reconstruction",
                    )
                )

            # 5b. Potential vs. water-limited scenario comparison
            pot_entry = by_scenario.get("potential_baseline") or next(
                (e for e in entries if e["mode"] == "potential"), None
            )
            wlp_entry = by_scenario.get("water_limited_reference") or next(
                (e for e in entries if e["mode"] == "water_limited"), None
            )
            if pot_entry is not None and wlp_entry is not None:
                pot_vars = pot_entry["vars"]
                wlp_vars = wlp_entry["vars"]
                assert isinstance(pot_vars, dict) and isinstance(wlp_vars, dict)
                pot_twso = float(pot_vars.get("final_twso_kg_ha", 0.0))
                wlp_twso = float(wlp_vars.get("final_twso_kg_ha", 0.0))
                delta_kg = wlp_twso - pot_twso
                delta_pct = (100.0 * delta_kg / pot_twso) if pot_twso > 0 else 0.0
                claims.append(
                    ReasoningClaim(
                        claim_id=compute_evidence_id(
                            "clm", {"unit": unit_id, "kind": "sim_pot_vs_wlp"}
                        ),
                        category="derived_conclusion",
                        statement=(
                            f"Simulated water-limited reference ('{wlp_entry['scenario_id']}', "
                            f"TWSO={wlp_twso:.1f} kg/ha) vs. potential baseline "
                            f"('{pot_entry['scenario_id']}', TWSO={pot_twso:.1f} kg/ha): "
                            f"water-limitation gap of {delta_kg:+.1f} kg/ha ({delta_pct:+.1f}%) "
                            f"under assumed EC3 medium-loam soil and gridded NASA POWER weather."
                        ),
                        evidence_ids=(
                            str(pot_entry["simulation_id"]),
                            str(wlp_entry["simulation_id"]),
                        ),
                        confidence_qualifier="simulated_scenario_comparison",
                    )
                )

            # 5c. Sowing-date and combined soil/WAV sensitivity comparisons
            if wlp_entry is not None:
                ref_vars = wlp_entry["vars"]
                assert isinstance(ref_vars, dict)
                ref_twso = float(ref_vars.get("final_twso_kg_ha", 0.0))
                ref_sid = str(wlp_entry["simulation_id"])

                sow_entry = by_scenario.get("sowing_date_sensitivity_late")
                soil_entry = by_scenario.get("soil_sensitivity_sandy_loam")
                sens_parts: list[str] = []
                sens_cites: list[str] = [ref_sid]
                if sow_entry is not None:
                    sv = sow_entry["vars"]
                    assert isinstance(sv, dict)
                    sow_twso = float(sv.get("final_twso_kg_ha", 0.0))
                    d_sow = sow_twso - ref_twso
                    pct_sow = (100.0 * d_sow / ref_twso) if ref_twso > 0 else 0.0
                    sens_parts.append(
                        f"sowing +15d ('{sow_entry['scenario_id']}'): {d_sow:+.1f} kg/ha "
                        f"({pct_sow:+.1f}%, maturity DOY {int(sv.get('maturity_doy', 0))})"
                    )
                    sens_cites.append(str(sow_entry["simulation_id"]))
                if soil_entry is not None:
                    sv = soil_entry["vars"]
                    assert isinstance(sv, dict)
                    soil_twso = float(sv.get("final_twso_kg_ha", 0.0))
                    d_soil = soil_twso - ref_twso
                    pct_soil = (100.0 * d_soil / ref_twso) if ref_twso > 0 else 0.0
                    sens_parts.append(
                        f"combined EC2 sandy-loam + RDMSOL=80cm + WAV=40cm "
                        f"('{soil_entry['scenario_id']}'): {d_soil:+.1f} kg/ha "
                        f"({pct_soil:+.1f}%, min SM={float(sv.get('min_rootzone_sm', 0.0)):.3f})"
                    )
                    sens_cites.append(str(soil_entry["simulation_id"]))

                if sens_parts:
                    twso_all: list[float] = []
                    for e in entries:
                        ev = e["vars"]
                        if isinstance(ev, dict):
                            twso_all.append(float(ev.get("final_twso_kg_ha", 0.0)))
                    claims.append(
                        ReasoningClaim(
                            claim_id=compute_evidence_id(
                                "clm", {"unit": unit_id, "kind": "sim_sensitivity"}
                            ),
                            category="derived_conclusion",
                            statement=(
                                f"Sensitivity relative to '{wlp_entry['scenario_id']}': "
                                f"{'; '.join(sens_parts)}. Across all {len(entries)} scenarios, "
                                f"simulated TWSO spans {min(twso_all):.1f}–{max(twso_all):.1f} "
                                f"kg/ha — a deterministic parameter-sensitivity range, NOT a "
                                f"probabilistic confidence interval."
                            ),
                            evidence_ids=tuple(sens_cites),
                            confidence_qualifier="simulated_deterministic_sensitivity_not_ci",
                        )
                    )

            # 5d. Explicit parameter assumptions & scientific limitations
            claims.append(
                ReasoningClaim(
                    claim_id=compute_evidence_id(
                        "clm", {"unit": unit_id, "kind": "sim_assumptions_limits"}
                    ),
                    category="derived_conclusion",
                    statement=(
                        f"Simulation assumptions and limitations for {unit_id}: crop identity "
                        f"relies on AI-estimated presence (not farmer declaration); weather is "
                        f"gridded NASA POWER (MERRA-2 0.5x0.625 deg, CERES 1.0x1.0 deg, not "
                        f"gauge); cultivar (Grain_maize_201), sowing dates, rainfed management, "
                        f"and EC3/EC2 soil hydraulics are assumed reference parameters; zero "
                        f"field-measured harvest yield or soil ground truth exists in PASTIS."
                    ),
                    evidence_ids=all_sim_ids,
                    confidence_qualifier="explicit_assumptions_and_limitations",
                )
            )

        # 6. Evaluate and reject unsupported diagnostic hypotheses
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
