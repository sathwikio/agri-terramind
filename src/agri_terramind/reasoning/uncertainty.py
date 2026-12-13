"""Uncertainty assessment, abstention gating, and historical M2 LORO contextual warnings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES
from agri_terramind.perception.router import ABSTAINED_CLASS_ID
from agri_terramind.reasoning.contracts import (
    DecisionStatus,
    EvidenceBundle,
    UncertaintyAssessment,
)

# Contextual historical evidence ONLY from M2 exp004 & exp005 (M3 LORO is unevaluated)
HISTORICAL_M2_LORO_BY_TILE: dict[str, dict[str, Any]] = {
    "t30uxv": {
        "exp004_lgbm_loro_miou": 0.2040,
        "exp005_terramind_loro_miou": 0.2056,
        "shift_severity": "moderate",
    },
    "t31tfj": {
        "exp004_lgbm_loro_miou": 0.1066,
        "exp005_terramind_loro_miou": 0.1008,
        "shift_severity": "severe_vineyard_orchard_shift",
    },
    "t31tfm": {
        "exp004_lgbm_loro_miou": 0.2524,
        "exp005_terramind_loro_miou": 0.2149,
        "shift_severity": "moderate",
    },
    "t32ulu": {
        "exp004_lgbm_loro_miou": 0.1902,
        "exp005_terramind_loro_miou": 0.2196,
        "shift_severity": "moderate",
    },
}


@dataclass(frozen=True)
class UncertaintyThresholds:
    """Deterministic thresholds for abstention, cloud, displacement, and rare-class warnings."""

    max_abstention_for_acceptance: float = 0.45
    cloud_warning_invalid_fraction: float = 0.10
    displacement_warning_days: int = 30
    displacement_severe_days: int = 45
    rare_class_names: tuple[str, ...] = (
        "Leguminous fodder",
        "Sorghum",
        "Mixed cereal",
        "Potatoes",
    )


def assess_uncertainty(
    bundle: EvidenceBundle,
    thresholds: UncertaintyThresholds | None = None,
) -> UncertaintyAssessment:
    """Evaluate uncertainty, abstention, data quality warnings, and regional shift context."""
    th = thresholds or UncertaintyThresholds()
    tile = str(bundle.unit["tile"])
    boundary_source = str(bundle.unit["boundary_source"])

    cloud_warnings: list[str] = []
    disp_warnings: list[str] = []
    geom_warnings: list[str] = []
    rare_cautions: list[str] = []

    if boundary_source == "synthetic_test_geometry":
        geom_warnings.append(
            "Spatial unit uses synthetic_test_geometry; real field boundaries must NOT be inferred."
        )
    elif boundary_source == "reference_parcel_annotation":
        geom_warnings.append(
            "Spatial unit uses reference_parcel_annotation; boundaries are dataset annotations, "
            "not independently inferred deployment boundaries."
        )

    for obs in bundle.observed:
        inv = float(obs["invalid_pixel_fraction"])
        cld = float(obs["cloud_fraction"])
        disp = int(obs["displacement_days"])
        dt = str(obs["acquisition_date"])
        if inv >= th.cloud_warning_invalid_fraction or cld >= th.cloud_warning_invalid_fraction:
            cloud_warnings.append(
                f"Observation {obs['observation_id']} ({dt}) has elevated invalid/cloud fraction "
                f"(invalid={inv:.3f}, cloud={cld:.3f})."
            )
        if disp >= th.displacement_severe_days:
            disp_warnings.append(
                f"Severe temporal displacement ({disp}d >= {th.displacement_severe_days}d) on "
                f"{obs['observation_id']} ({dt}); phenological phase misalignment risk."
            )
        elif disp >= th.displacement_warning_days:
            disp_warnings.append(
                f"Moderate temporal displacement ({disp}d >= {th.displacement_warning_days}d) on "
                f"{obs['observation_id']} ({dt})."
            )

    loro_ctx = {
        "status": "contextual_historical_m2_only",
        "m3_regional_generalization": "unevaluated_no_fold_specific_loro_checkpoints",
        "tile": tile,
        "tile_m2_loro_reference": HISTORICAL_M2_LORO_BY_TILE.get(tile, {"note": "unseen_tile"}),
        "aggregate_m2_loro_miou": {"exp004_lightgbm": 0.2167, "exp005_terramind": 0.2171},
    }

    cal_note = (
        "Raw model probabilities (mean_max_probability) are NOT calibrated certainty; empirical "
        "calibration (Val Fold 4 ECE=0.0633 for uncertainty_gated_fusion) is evaluated separately."
    )
    ci_note = (
        "Aggregate bootstrap confidence intervals characterize patch-set metric dispersion and "
        "must NOT be interpreted as individual pixel or parcel prediction confidence."
    )

    if not bundle.observed or not bundle.ai_estimated:
        return UncertaintyAssessment(
            decision_status="insufficient_evidence",
            abstention_rate=None,
            agreement_rate=None,
            disagreement_rate=None,
            mean_js_divergence=None,
            mean_predictive_entropy=None,
            mean_max_probability=None,
            calibration_note=cal_note,
            ci_misuse_guard_note=ci_note,
            rare_class_cautions=(),
            cloud_warnings=tuple(cloud_warnings),
            temporal_displacement_warnings=tuple(disp_warnings),
            geometry_warnings=tuple(geom_warnings),
            historical_m2_loro_context=loro_ctx,
        )

    # Use most recent AI-Estimated prediction up to as_of_date
    latest_ai = bundle.ai_estimated[-1]
    abs_rate = float(latest_ai["abstention_rate"])
    agr_rate = float(latest_ai["agreement_rate"])
    dis_rate = float(latest_ai["disagreement_rate"])
    jsd = float(latest_ai["mean_js_divergence"])
    ent = float(latest_ai["mean_predictive_entropy"])
    max_p = float(latest_ai["mean_max_probability"])

    counts = json.loads(str(latest_ai["accepted_class_pixel_counts_json"]))
    accepted_non_abstained = {
        int(k): int(v) for k, v in counts.items() if int(k) != ABSTAINED_CLASS_ID and int(v) > 0
    }
    total_accepted = sum(accepted_non_abstained.values())

    for cid, cnt in sorted(accepted_non_abstained.items()):
        if 0 <= cid < len(PASTIS_SUPERVISED_CLASS_NAMES):
            cname = PASTIS_SUPERVISED_CLASS_NAMES[cid]
            if cname in th.rare_class_names:
                rare_cautions.append(
                    f"Rare class '{cname}' predicted on {cnt} accepted pixels; low historical "
                    f"reliability on 60-patch M2 training subset."
                )

    status: DecisionStatus
    if total_accepted == 0 or abs_rate >= th.max_abstention_for_acceptance:
        status = "abstained"
    else:
        status = "accepted_with_caveats"

    return UncertaintyAssessment(
        decision_status=status,
        abstention_rate=round(abs_rate, 4),
        agreement_rate=round(agr_rate, 4),
        disagreement_rate=round(dis_rate, 4),
        mean_js_divergence=round(jsd, 4),
        mean_predictive_entropy=round(ent, 4),
        mean_max_probability=round(max_p, 4),
        calibration_note=cal_note,
        ci_misuse_guard_note=ci_note,
        rare_class_cautions=tuple(rare_cautions),
        cloud_warnings=tuple(cloud_warnings),
        temporal_displacement_warnings=tuple(disp_warnings),
        geometry_warnings=tuple(geom_warnings),
        historical_m2_loro_context=loro_ctx,
    )
