"""Deterministic inference-time System 1 routing, disagreement detection, and abstention."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from agri_terramind.data.pastis import PASTIS_SUPERVISED_CLASS_NAMES, PASTIS_VOID_CLASS
from agri_terramind.eval.boundary import (
    aggregate_boundary_metrics,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
)
from agri_terramind.eval.metrics import (
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from agri_terramind.perception.calibration import (
    ModelCapabilityProfile,
    compute_empirical_calibration,
)
from agri_terramind.perception.contracts import (
    SpatialMetadata,
    System1InferenceOutput,
    TemporalMetadata,
)

RoutingStrategy = Literal[
    "capability_weighted_prob",
    "uncertainty_gated_fusion",
    "class_specialist_switch",
]

MODEL_CODE_LIGHTGBM = 0
MODEL_CODE_TERRAMIND = 1
MODEL_CODE_WEIGHTED_FUSION = 2
MODEL_CODE_ABSTAINED = 3
ABSTAINED_CLASS_ID = 255  # Sentinel outside valid crop classes (0..18) and Void (19)


@dataclass(frozen=True)
class RoutingConfig:
    """Deterministic routing, disagreement, and abstention configuration (inference-time only)."""

    strategy: RoutingStrategy = "uncertainty_gated_fusion"
    capability_metric: Literal["f1", "iou", "precision"] = "f1"
    capability_floor: float = 0.05
    entropy_penalty_alpha: float = 0.5
    disagreement_jsd_threshold: float = 0.25
    abstention_entropy_threshold: float = 0.72
    abstention_min_prob_threshold: float = 0.35
    abstain_on_high_disagreement: bool = True
    rare_class_val_iou_floor: float = 0.05

    def __post_init__(self) -> None:
        if not (0.0 < self.capability_floor <= 1.0):
            raise ValueError("capability_floor must be in (0, 1]")
        if not (0.0 <= self.entropy_penalty_alpha <= 1.0):
            raise ValueError("entropy_penalty_alpha must be in [0, 1]")
        if not (0.0 <= self.disagreement_jsd_threshold <= 1.0):
            raise ValueError("disagreement_jsd_threshold must be in [0, 1]")
        if not (0.0 <= self.abstention_entropy_threshold <= 1.0):
            raise ValueError("abstention_entropy_threshold must be in [0, 1]")
        if not (0.0 <= self.abstention_min_prob_threshold <= 1.0):
            raise ValueError("abstention_min_prob_threshold must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "capability_metric": self.capability_metric,
            "capability_floor": self.capability_floor,
            "entropy_penalty_alpha": self.entropy_penalty_alpha,
            "disagreement_jsd_threshold": self.disagreement_jsd_threshold,
            "abstention_entropy_threshold": self.abstention_entropy_threshold,
            "abstention_min_prob_threshold": self.abstention_min_prob_threshold,
            "abstain_on_high_disagreement": self.abstain_on_high_disagreement,
            "rare_class_val_iou_floor": self.rare_class_val_iou_floor,
        }

    def config_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class RoutedPredictionRecord:
    """Structured System 1 routed output with explicit abstention sentinel & provenance.

    ``accepted_class`` (aliased as ``routed_class``) sets abstained pixels to
    ``ABSTAINED_CLASS_ID`` (255) so downstream consumers cannot treat abstained pixels as
    accepted crop classifications. ``raw_argmax_class`` is retained strictly for full-coverage
    diagnostic evaluation.
    """

    spatial: SpatialMetadata
    temporal: TemporalMetadata
    routed_probabilities: NDArray[np.float32]  # [C, H, W]
    accepted_class: NDArray[np.uint8]  # [H, W], 0..C-1 or ABSTAINED_CLASS_ID (255)
    raw_argmax_class: NDArray[np.uint8]  # [H, W], pre-abstention argmax (diagnostic only)
    selected_model_map: NDArray[np.uint8]  # 0=lgbm, 1=tm, 2=fusion, 3=abstained
    disagreement_mask: NDArray[np.bool_]  # lgbm_pred != tm_pred
    js_divergence_map: NDArray[np.float32]  # [H, W] in [0, 1] (log2)
    predictive_entropy_map: NDArray[np.float32]  # [H, W] in [0, 1]
    max_probability_map: NDArray[np.float32]  # [H, W] in [0, 1]
    abstention_mask: NDArray[np.bool_]  # [H, W]
    rare_class_caution_mask: NDArray[np.bool_]  # [H, W]
    evidence_provenance: dict[str, Any]
    provenance_layer: Literal["ai_estimated"] = "ai_estimated"

    def __post_init__(self) -> None:
        if not np.array_equal(self.accepted_class == ABSTAINED_CLASS_ID, self.abstention_mask):
            raise ValueError(
                "Abstention invariant violated: accepted_class==ABSTAINED_CLASS_ID must exactly "
                "match abstention_mask."
            )

    @property
    def routed_class(self) -> NDArray[np.uint8]:
        """Safe consumer accessor returning accepted_class (255 where abstained)."""
        return self.accepted_class

    def require_accepted_pixel(self, y: int, x: int) -> int:
        """Return accepted class ID at (y, x), or raise ValueError if pixel was abstained."""
        if bool(self.abstention_mask[y, x]):
            raise ValueError(
                f"Pixel ({y}, {x}) on patch {self.spatial.patch_id} is ABSTAINED "
                f"(sentinel={ABSTAINED_CLASS_ID}) and cannot be treated as an accepted class."
            )
        return int(self.accepted_class[y, x])

    @property
    def agreement_rate(self) -> float:
        return round(float(1.0 - np.mean(self.disagreement_mask)), 4)

    @property
    def abstention_rate(self) -> float:
        return round(float(np.mean(self.abstention_mask)), 4)

    @property
    def mean_js_divergence(self) -> float:
        return round(float(np.mean(self.js_divergence_map)), 4)

    @property
    def mean_predictive_entropy(self) -> float:
        return round(float(np.mean(self.predictive_entropy_map)), 4)


def compute_js_divergence_map(
    probs_a: NDArray[np.floating],
    probs_b: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Compute per-pixel Jensen-Shannon divergence JSD(p_a || p_b) in [0, 1] (base-2 log)."""
    if probs_a.shape != probs_b.shape or probs_a.ndim != 3:
        raise ValueError(
            f"Expected matching [C, H, W] arrays, got {probs_a.shape} vs {probs_b.shape}"
        )
    eps = 1e-12
    pa = np.clip(probs_a.astype(np.float64), eps, 1.0)
    pb = np.clip(probs_b.astype(np.float64), eps, 1.0)
    m = 0.5 * (pa + pb)
    kl_a = np.sum(pa * np.log2(pa / m), axis=0)
    kl_b = np.sum(pb * np.log2(pb / m), axis=0)
    jsd = 0.5 * (kl_a + kl_b)
    return np.clip(jsd, 0.0, 1.0).astype(np.float32)


class DeterministicSystem1Router:
    """Routes LightGBM and TerraMind predictions using inference-time signals and Val priors."""

    def __init__(
        self,
        lgbm_profile: ModelCapabilityProfile,
        tm_profile: ModelCapabilityProfile,
        config: RoutingConfig | None = None,
        class_names: Sequence[str] = PASTIS_SUPERVISED_CLASS_NAMES,
    ) -> None:
        if lgbm_profile.source_split.lower() == "test" or tm_profile.source_split.lower() == "test":
            raise ValueError("Router cannot be initialized with test-split capability profiles.")
        if lgbm_profile.model_family != "lightgbm":
            raise ValueError(f"Expected lightgbm profile, got {lgbm_profile.model_family}")
        if tm_profile.model_family != "terramind":
            raise ValueError(f"Expected terramind profile, got {tm_profile.model_family}")

        for prof in (lgbm_profile, tm_profile):
            if not prof.verified_record_folds:
                raise ValueError(f"Profile '{prof.model_id}' has no verified_record_folds")
            for fold in prof.verified_record_folds:
                prof.lineage.assert_eligible_for_fold(int(fold), allow_test=False)

        expected_classes = tuple(class_names)
        if (
            lgbm_profile.class_names != expected_classes
            or tm_profile.class_names != expected_classes
        ):
            raise ValueError("Capability profile class_names must match router class_names")
        if lgbm_profile.lineage.dataset_fingerprints != tm_profile.lineage.dataset_fingerprints:
            raise ValueError(
                "Capability profiles have mismatched dataset_fingerprints between models"
            )

        self.lgbm_profile = lgbm_profile
        self.tm_profile = tm_profile
        self.config = config or RoutingConfig()
        self.class_names = expected_classes

        self._lgbm_weights, self._tm_weights = self._derive_class_weights()
        self._rare_caution_indices = self._derive_rare_caution_indices()

    def _profile_class_scores(self, profile: ModelCapabilityProfile) -> dict[str, float | None]:
        metric = self.config.capability_metric
        if metric == "f1":
            return profile.per_class_f1
        if metric == "iou":
            return profile.per_class_iou
        return profile.per_class_precision

    def _derive_class_weights(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        lgbm_scores = self._profile_class_scores(self.lgbm_profile)
        tm_scores = self._profile_class_scores(self.tm_profile)
        floor = self.config.capability_floor
        w_l = np.zeros(len(self.class_names), dtype=np.float32)
        w_t = np.zeros(len(self.class_names), dtype=np.float32)
        for idx, name in enumerate(self.class_names):
            sl = max(floor, float(lgbm_scores.get(name) or 0.0))
            st = max(floor, float(tm_scores.get(name) or 0.0))
            tot = sl + st
            w_l[idx] = sl / tot
            w_t[idx] = st / tot
        return w_l, w_t

    def _derive_rare_caution_indices(self) -> tuple[int, ...]:
        floor = self.config.rare_class_val_iou_floor
        caution: list[int] = []
        for idx, name in enumerate(self.class_names):
            il = float(self.lgbm_profile.per_class_iou.get(name) or 0.0)
            it = float(self.tm_profile.per_class_iou.get(name) or 0.0)
            if il < floor and it < floor:
                caution.append(idx)
        return tuple(caution)

    @property
    def class_weight_table(self) -> dict[str, dict[str, float]]:
        return {
            name: {
                "lightgbm_weight": round(float(self._lgbm_weights[i]), 4),
                "terramind_weight": round(float(self._tm_weights[i]), 4),
            }
            for i, name in enumerate(self.class_names)
        }

    @property
    def rare_caution_class_names(self) -> tuple[str, ...]:
        return tuple(self.class_names[i] for i in self._rare_caution_indices)

    def route_patch(
        self,
        lgbm_output: System1InferenceOutput,
        tm_output: System1InferenceOutput,
    ) -> RoutedPredictionRecord:
        """Deterministically route a single patch enforcing full spatial/temporal/lineage parity."""
        if lgbm_output.model_family != "lightgbm" or tm_output.model_family != "terramind":
            raise ValueError("route_patch requires one lightgbm and one terramind output")

        # 1. Enforce exact lineage, checkpoint SHA-256, and dataset fingerprint alignment
        self.lgbm_profile.lineage.assert_matches_lineage(lgbm_output.lineage)
        self.tm_profile.lineage.assert_matches_lineage(tm_output.lineage)
        if lgbm_output.lineage.dataset_fingerprints != tm_output.lineage.dataset_fingerprints:
            raise ValueError("Input model dataset_fingerprints mismatch")

        # 2. Enforce exact spatial grid, CRS, transform, extent, fold, and class ordering alignment
        lgbm_output.spatial.assert_spatial_compatible(tm_output.spatial)
        if lgbm_output.class_names != self.class_names or tm_output.class_names != self.class_names:
            raise ValueError(
                "Class ordering mismatch between model outputs and router capability profiles"
            )

        # 3. Enforce exact temporal compatibility, acquisition-date provenance, and cutoffs
        lgbm_output.temporal.assert_temporal_compatible(tm_output.temporal)

        if lgbm_output.probabilities.shape != tm_output.probabilities.shape:
            raise ValueError("Probability shape mismatch between LightGBM and TerraMind")

        p_l = lgbm_output.probabilities.astype(np.float32)
        p_t = tm_output.probabilities.astype(np.float32)
        h_l = lgbm_output.normalized_entropy_map()
        h_t = tm_output.normalized_entropy_map()
        wl = self._lgbm_weights[:, None, None]
        wt = self._tm_weights[:, None, None]

        strategy = self.config.strategy
        if strategy == "capability_weighted_prob":
            raw = wl * p_l + wt * p_t
            routed_probs = raw / np.maximum(raw.sum(axis=0, keepdims=True), 1e-12)
            sel_map = np.full(p_l.shape[1:], MODEL_CODE_WEIGHTED_FUSION, dtype=np.uint8)
        elif strategy == "uncertainty_gated_fusion":
            alpha = self.config.entropy_penalty_alpha
            conf_l = np.clip(1.0 - alpha * h_l, 0.05, 1.0)[None, :, :]
            conf_t = np.clip(1.0 - alpha * h_t, 0.05, 1.0)[None, :, :]
            raw = wl * conf_l * p_l + wt * conf_t * p_t
            routed_probs = raw / np.maximum(raw.sum(axis=0, keepdims=True), 1e-12)
            sel_map = np.full(p_l.shape[1:], MODEL_CODE_WEIGHTED_FUSION, dtype=np.uint8)
        elif strategy == "class_specialist_switch":
            pred_l = lgbm_output.predicted_class
            pred_t = tm_output.predicted_class
            score_l = self._lgbm_weights[pred_l] * np.max(p_l, axis=0) * (1.0 - 0.5 * h_l)
            score_t = self._tm_weights[pred_t] * np.max(p_t, axis=0) * (1.0 - 0.5 * h_t)
            choose_tm = score_t > score_l
            routed_probs = np.where(choose_tm[None, :, :], p_t, p_l)
            sel_map = np.where(choose_tm, MODEL_CODE_TERRAMIND, MODEL_CODE_LIGHTGBM).astype(
                np.uint8
            )
        else:
            raise ValueError(f"Unknown routing strategy: {strategy}")

        routed_probs_f32: NDArray[np.float32] = routed_probs.astype(np.float32)
        raw_argmax = np.argmax(routed_probs_f32, axis=0).astype(np.uint8)
        max_prob = np.max(routed_probs_f32, axis=0).astype(np.float32)

        eps = 1e-12
        p_clip = np.clip(routed_probs_f32.astype(np.float64), eps, 1.0)
        routed_entropy = np.clip(
            -np.sum(p_clip * np.log(p_clip), axis=0) / float(np.log(max(2, p_l.shape[0]))),
            0.0,
            1.0,
        ).astype(np.float32)

        disagreement = lgbm_output.predicted_class != tm_output.predicted_class
        jsd_map = compute_js_divergence_map(p_l, p_t)

        abstention = (routed_entropy >= self.config.abstention_entropy_threshold) | (
            max_prob < self.config.abstention_min_prob_threshold
        )
        if self.config.abstain_on_high_disagreement:
            abstention = abstention | (
                disagreement & (jsd_map >= self.config.disagreement_jsd_threshold)
            )

        accepted = np.where(abstention, ABSTAINED_CLASS_ID, raw_argmax).astype(np.uint8)
        sel_map = np.where(abstention, MODEL_CODE_ABSTAINED, sel_map).astype(np.uint8)
        rare_mask = np.isin(raw_argmax, self._rare_caution_indices)

        provenance = {
            "provenance_layer": "ai_estimated",
            "routing_strategy": strategy,
            "routing_config_sha256": self.config.config_sha256(),
            "routing_config": self.config.to_dict(),
            "abstention_semantics": {
                "abstained_sentinel_id": ABSTAINED_CLASS_ID,
                "accepted_class_uses_sentinel": True,
                "raw_argmax_diagnostic_only": True,
            },
            "capability_profiles": {
                "lightgbm_profile_sha256": self.lgbm_profile.profile_sha256(),
                "terramind_profile_sha256": self.tm_profile.profile_sha256(),
                "source_split": self.lgbm_profile.source_split,
                "verified_record_folds": list(self.lgbm_profile.verified_record_folds),
            },
            "input_models": {
                "lightgbm": lgbm_output.lineage.to_dict(),
                "terramind": tm_output.lineage.to_dict(),
            },
            "spatial": lgbm_output.spatial.to_dict(),
            "temporal": lgbm_output.temporal.to_dict(),
            "patch_summary": {
                "agreement_rate": round(float(1.0 - np.mean(disagreement)), 4),
                "disagreement_rate": round(float(np.mean(disagreement)), 4),
                "abstention_rate": round(float(np.mean(abstention)), 4),
                "mean_js_divergence": round(float(np.mean(jsd_map)), 4),
                "mean_predictive_entropy": round(float(np.mean(routed_entropy)), 4),
                "mean_max_probability": round(float(np.mean(max_prob)), 4),
                "rare_class_caution_fraction": round(float(np.mean(rare_mask)), 4),
            },
        }

        return RoutedPredictionRecord(
            spatial=lgbm_output.spatial,
            temporal=lgbm_output.temporal,
            routed_probabilities=routed_probs_f32,
            accepted_class=accepted,
            raw_argmax_class=raw_argmax,
            selected_model_map=sel_map,
            disagreement_mask=disagreement,
            js_divergence_map=jsd_map,
            predictive_entropy_map=routed_entropy,
            max_probability_map=max_prob,
            abstention_mask=abstention,
            rare_class_caution_mask=rare_mask,
            evidence_provenance=provenance,
        )


def evaluate_routed_predictions(
    records: Sequence[RoutedPredictionRecord],
    masks: Sequence[NDArray[np.integer]],
    *,
    class_names: Sequence[str] = PASTIS_SUPERVISED_CLASS_NAMES,
    ignore_index: int = PASTIS_VOID_CLASS,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate routed predictions distinguishing pooled mIoU, patch-mean CIs, and abstention."""
    if not records or len(records) != len(masks):
        raise ValueError("records and masks must be non-empty and equal length")

    num_classes = len(class_names)
    cm_full = np.zeros((num_classes, num_classes), dtype=np.int64)
    cm_selective = np.zeros((num_classes, num_classes), dtype=np.int64)
    bm1_list = []
    patch_mious: list[float] = []
    patch_accs: list[float] = []
    patch_bf1s: list[float] = []

    total_valid = 0
    total_abstained_valid = 0
    total_disagreed_valid = 0
    correct_when_agreed = 0
    total_agreed_valid = 0
    correct_when_disagreed = 0

    for rec, mask in zip(records, masks, strict=True):
        m = np.asarray(mask, dtype=np.int64)
        valid = (m != ignore_index) & (m >= 0) & (m < num_classes)

        # Full-coverage diagnostic uses raw_argmax_class
        cm_p = compute_confusion_matrix(
            m, rec.raw_argmax_class, num_classes=num_classes, ignore_index=ignore_index
        )
        cm_full += cm_p
        ps = summarize_confusion_matrix(cm_p, class_names)
        bm1 = compute_boundary_metrics(
            m, rec.raw_argmax_class, ignore_index=ignore_index, tolerance_px=1
        )
        bm1_list.append(bm1)
        patch_mious.append(ps.macro_miou)
        patch_accs.append(ps.overall_pixel_accuracy)
        patch_bf1s.append(bm1.boundary_f1)

        # Selective (non-abstained) evaluation uses accepted_class (excluding ABSTAINED_CLASS_ID)
        sel_mask = np.where(rec.accepted_class == ABSTAINED_CLASS_ID, ignore_index, m)
        cm_selective += compute_confusion_matrix(
            sel_mask, rec.accepted_class, num_classes=num_classes, ignore_index=ignore_index
        )

        n_v = int(np.count_nonzero(valid))
        total_valid += n_v
        total_abstained_valid += int(np.count_nonzero(valid & rec.abstention_mask))
        dis_v = valid & rec.disagreement_mask
        agr_v = valid & (~rec.disagreement_mask)
        total_disagreed_valid += int(np.count_nonzero(dis_v))
        total_agreed_valid += int(np.count_nonzero(agr_v))
        correct_when_agreed += int(np.count_nonzero(agr_v & (rec.raw_argmax_class == m)))
        correct_when_disagreed += int(np.count_nonzero(dis_v & (rec.raw_argmax_class == m)))

    full_sum = summarize_confusion_matrix(cm_full, class_names)
    sel_sum = summarize_confusion_matrix(cm_selective, class_names)
    agg_bm1 = aggregate_boundary_metrics(bm1_list)

    probs_stack = np.stack([r.routed_probabilities for r in records], axis=0)
    masks_stack = np.stack([np.asarray(m, dtype=np.int64) for m in masks], axis=0)
    calib = compute_empirical_calibration(
        probs_stack, masks_stack, ignore_index=ignore_index, n_bins=10
    )

    coverage = 1.0 - (total_abstained_valid / max(1, total_valid))
    return {
        "full_coverage_diagnostic": {
            "pooled_macro_miou": full_sum.macro_miou,
            "pooled_macro_f1": full_sum.macro_f1,
            "pooled_overall_pixel_accuracy": full_sum.overall_pixel_accuracy,
            "per_class_iou": full_sum.per_class_iou,
            "per_class_f1": full_sum.per_class_f1,
            "boundary_tol1_10m": {
                "boundary_precision": agg_bm1.boundary_precision,
                "boundary_recall": agg_bm1.boundary_recall,
                "boundary_f1": agg_bm1.boundary_f1,
                "boundary_iou": agg_bm1.boundary_iou,
                "boundary_density_ratio": agg_bm1.boundary_density_ratio,
            },
            "empirical_calibration": calib.to_dict(),
            "patch_level_bootstrap_cis": {
                "mean_patch_miou_ci": bootstrap_patch_metric_ci(
                    patch_mious, n_bootstrap=n_bootstrap, seed=seed
                ).__dict__,
                "mean_patch_acc_ci": bootstrap_patch_metric_ci(
                    patch_accs, n_bootstrap=n_bootstrap, seed=seed
                ).__dict__,
                "mean_patch_bf1_tol1_ci": bootstrap_patch_metric_ci(
                    patch_bf1s, n_bootstrap=n_bootstrap, seed=seed
                ).__dict__,
            },
            "metric_definition_note": (
                "pooled_macro_miou is computed from the pooled pixel-level confusion matrix; "
                "mean_patch_miou_ci is the mean and 95% bootstrap CI across per-patch macro mIoUs."
            ),
        },
        "selective_accepted_only": {
            "abstained_sentinel_id": ABSTAINED_CLASS_ID,
            "coverage_fraction": round(coverage, 4),
            "abstention_fraction": round(1.0 - coverage, 4),
            "pooled_macro_miou": sel_sum.macro_miou,
            "pooled_macro_f1": sel_sum.macro_f1,
            "pooled_overall_pixel_accuracy": sel_sum.overall_pixel_accuracy,
            "total_retained_pixels": sel_sum.total_valid_pixels,
        },
        "disagreement_analysis": {
            "valid_pixel_agreement_rate": round(total_agreed_valid / max(1, total_valid), 4),
            "valid_pixel_disagreement_rate": round(total_disagreed_valid / max(1, total_valid), 4),
            "accuracy_when_models_agree": round(
                correct_when_agreed / max(1, total_agreed_valid), 4
            ),
            "accuracy_when_models_disagree": round(
                correct_when_disagreed / max(1, total_disagreed_valid), 4
            ),
            "mean_js_divergence": round(
                float(np.mean([r.mean_js_divergence for r in records])), 4
            ),
            "mean_predictive_entropy": round(
                float(np.mean([r.mean_predictive_entropy for r in records])), 4
            ),
        },
    }
