"""Unit and integration tests for M3.3 deterministic System 2 agricultural reasoning."""

from __future__ import annotations

from pathlib import Path

import pytest

from agri_terramind.memory import (
    AIEstimatedPredictionRecord,
    DerivedSpectralFeatureRecord,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
)
from agri_terramind.perception import ABSTAINED_CLASS_ID, ModelLineage, SpatialMetadata
from agri_terramind.reasoning import (
    DeterministicAgriculturalReasoner,
    DeterministicDossierRenderer,
    EvidenceDossier,
    MemoryEvidenceRetriever,
    ReasoningClaim,
    validate_claims,
)

SAMPLE_WKT = (
    "POLYGON ((500000 6000000, 501280 6000000, 501280 6001280, "
    "500000 6001280, 500000 6000000))"
)


def _lineage(family: str) -> ModelLineage:
    return ModelLineage(
        model_id="lightgbm_balanced" if family == "lightgbm" else "tm_small_ft4_doy_attn_wce",
        model_family="lightgbm" if family == "lightgbm" else "terramind",
        run_id=f"test-{family}",
        bundle_sha256={"weights": ("a" if family == "lightgbm" else "b") * 64},
        training_folds=(1, 2, 3),
        validation_folds=(4,),
        held_out_test_folds=(5,),
        training_regions=("t30uxv", "t31tfj", "t31tfm", "t32ulu"),
        dataset_fingerprints={"exp004": "d" * 64, "cache": "e" * 64},
        validation_used_for_early_stopping=(family == "terramind"),
        seed_convention="seed=42",
    )


def _seed_store(
    db_path: Path,
    *,
    boundary_source: str = "official_reference_footprint",
    abstention_rate: float = 0.15,
    abstained_pixels: int = 15,
    accepted_counts: dict[str, int] | None = None,
    invalid_frac: float = 0.01,
    disp_days: int = 10,
    include_ai: bool = True,
    include_obs: bool = True,
    tile: str = "t31tfm",
) -> SpatiotemporalMemoryStore:
    store = SpatiotemporalMemoryStore(db_path)
    store.register_model_lineage(ModelLineageReference("lin_l", _lineage("lightgbm")))
    store.register_model_lineage(ModelLineageReference("lin_t", _lineage("terramind")))
    store.register_spatial_unit(
        SpatialUnitRecord(
            unit_id="patch_101",
            unit_type="patch",
            spatial=SpatialMetadata(patch_id=101, tile=tile, fold=4, shape_hw=(10, 10)),
            geometry_wkt=SAMPLE_WKT,
            boundary_source=boundary_source,  # type: ignore[arg-type]
        )
    )
    if include_obs:
        store.ingest_observed(
            ObservedMeasurementRecord(
                observation_id="obs_1",
                unit_id="patch_101",
                acquisition_date="2019-04-15",
                observation_cutoff_date="2019-04-30",
                available_at="2019-04-30",
                date_provenance="pastis_s2_quality_screened",
                band_summary_stats={"B02": {"mean": 0.05, "std": 0.01}},
                invalid_pixel_fraction=invalid_frac,
                cloud_fraction=invalid_frac,
                displacement_days=disp_days,
            )
        )
        store.ingest_derived_spectral(
            DerivedSpectralFeatureRecord(
                derived_id="drv_1",
                source_observation_id="obs_1",
                unit_id="patch_101",
                acquisition_date="2019-04-15",
                observation_cutoff_date="2019-04-30",
                available_at="2019-04-30",
                transform_name="compute_spectral_indices",
                transform_version="0.1.0",
                transform_params={"reflectance_scale": 10000.0},
                index_summary_stats={"NDVI": {"mean": 0.68, "std": 0.07}},
            )
        )
    if include_ai:
        counts = accepted_counts or {"2": 60, "3": 25, str(ABSTAINED_CLASS_ID): abstained_pixels}
        store.ingest_ai_estimated(
            AIEstimatedPredictionRecord(
                prediction_id="pred_1",
                unit_id="patch_101",
                lineage_id="lin_l",
                secondary_lineage_id="lin_t",
                routing_config_sha256="9" * 64,
                capability_profile_sha256s={
                    "lightgbm_profile_sha256": "7" * 64,
                    "terramind_profile_sha256": "8" * 64,
                },
                acquisition_dates=("2019-04-15",),
                observation_cutoff_date="2019-05-01",
                available_at="2019-05-01",
                date_provenance="pastis_s2_quality_screened",
                routing_strategy="uncertainty_gated_fusion",
                accepted_class_pixel_counts=counts,
                abstained_pixel_count=abstained_pixels,
                abstention_rate=abstention_rate,
                agreement_rate=round(1.0 - abstention_rate, 4),
                disagreement_rate=abstention_rate,
                mean_js_divergence=0.12,
                mean_predictive_entropy=0.28,
                mean_max_probability=0.74,
                rare_class_caution_fraction=0.0,
                provenance={"routing_strategy": "uncertainty_gated_fusion"},
            )
        )
    return store


def test_supported_claims_unsupported_hypotheses_and_determinism(tmp_path: Path) -> None:
    with _seed_store(tmp_path / "m.duckdb") as store:
        retriever = MemoryEvidenceRetriever(store)
        bundle = retriever.retrieve_unit_evidence("patch_101", as_of_date="2019-06-01")
        reasoner = DeterministicAgriculturalReasoner()
        renderer = DeterministicDossierRenderer()

        hyps = (
            ("disease", "Leaf rust diagnosed from NDVI."),
            ("nutrient_deficiency", "Nitrogen deficiency diagnosed from red-edge."),
            ("drought_stress", "Drought stress diagnosed from NDWI."),
            ("crop_yield", "Yield certified at 8 t/ha."),
            ("field_boundary_inference", "Exact legal parcel boundary inferred."),
        )
        dos1 = reasoner.reason(bundle, hypotheses_to_evaluate=hyps)
        dos2 = reasoner.reason(bundle, hypotheses_to_evaluate=hyps)

        assert dos1.dossier_sha256() == dos2.dossier_sha256()
        assert dos1.decision_status == "accepted_with_caveats"
        assert dos1.validation.is_valid is True
        assert dos1.validation.citation_completeness == 1.0
        assert dos1.validation.claim_traceability == 1.0
        assert dos1.validation.rejected_hypotheses == 5
        assert dos1.uncertainty.regional_generalization_status == "unevaluated_in_m3"
        assert "NOT calibrated certainty" in dos1.uncertainty.calibration_note
        assert "NOT be interpreted" in dos1.uncertainty.ci_misuse_guard_note

        md = renderer.render_markdown(dos1)
        assert "Agricultural Evidence Dossier" in md
        assert "REJECTED" in md

        # Provider-neutral LLM hook works on valid dossier
        class _StubLLM:
            def render_narrative(self, dossier: EvidenceDossier) -> str:
                return f"stub:{dossier.dossier_id}"

        assert renderer.render_with_optional_llm(dos1, _StubLLM()) == f"stub:{dos1.dossier_id}"
        assert "Agricultural Evidence Dossier" in renderer.render_with_optional_llm(dos1, None)


def test_abstention_rare_class_cloud_displacement_and_missing_obs(tmp_path: Path) -> None:
    # High abstention + rare class + cloud + severe temporal displacement
    with _seed_store(
        tmp_path / "abstain.duckdb",
        abstention_rate=0.65,
        abstained_pixels=65,
        accepted_counts={"18": 35, str(ABSTAINED_CLASS_ID): 65},  # 18 = Sorghum (rare)
        invalid_frac=0.25,
        disp_days=50,
        tile="t31tfj",
    ) as store:
        retriever = MemoryEvidenceRetriever(store)
        bundles = retriever.retrieve_region_evidence("t31tfj", as_of_date="2019-06-01")
        assert len(bundles) == 1
        dos = DeterministicAgriculturalReasoner().reason(bundles[0])
        assert dos.decision_status == "abstained"
        assert len(dos.uncertainty.rare_class_cautions) == 1
        assert "Sorghum" in dos.uncertainty.rare_class_cautions[0]
        assert len(dos.uncertainty.cloud_warnings) == 1
        assert len(dos.uncertainty.temporal_displacement_warnings) == 1
        assert "Severe temporal displacement" in dos.uncertainty.temporal_displacement_warnings[0]

    # Missing observations -> insufficient_evidence
    with _seed_store(tmp_path / "no_obs.duckdb", include_obs=False, include_ai=False) as store:
        bundle = MemoryEvidenceRetriever(store).retrieve_unit_evidence(
            "patch_101", as_of_date="2019-06-01"
        )
        dos = DeterministicAgriculturalReasoner().reason(bundle)
        assert dos.decision_status == "insufficient_evidence"
        assert dos.validation.is_valid is True


def test_synthetic_geometry_guard_future_cutoff_and_provenance_contamination(
    tmp_path: Path,
) -> None:
    # Synthetic geometry excluded by default from retrieval
    with _seed_store(
        tmp_path / "synth.duckdb", boundary_source="synthetic_test_geometry"
    ) as store:
        retriever = MemoryEvidenceRetriever(store)
        with pytest.raises(KeyError, match="not found"):
            retriever.retrieve_unit_evidence("patch_101", include_synthetic_geometry=False)

        # Future as_of_date cutoff before 2019-05-01 hides AI prediction (cutoff 2019-05-01)
        bundle_early = retriever.retrieve_unit_evidence(
            "patch_101", as_of_date="2019-04-30", include_synthetic_geometry=True
        )
        assert len(bundle_early.observed) == 1
        assert len(bundle_early.ai_estimated) == 0
        dos_early = DeterministicAgriculturalReasoner().reason(bundle_early)
        assert dos_early.decision_status == "insufficient_evidence"
        assert any("synthetic_test_geometry" in w for w in dos_early.uncertainty.geometry_warnings)

        # Claim validator catches provenance contamination, missing citations & unrejected hyp
        bundle_full = retriever.retrieve_unit_evidence(
            "patch_101", as_of_date="2019-06-01", include_synthetic_geometry=True
        )
        bad_claims = (
            ReasoningClaim(
                claim_id="c1",
                category="observed_fact",
                statement="Contaminated fact citing AI output",
                evidence_ids=("pred_1",),  # Wrong provenance layer!
                confidence_qualifier="bad",
            ),
            ReasoningClaim(
                claim_id="c2",
                category="ai_estimate",
                statement="Uncited claim",
                evidence_ids=(),
                confidence_qualifier="bad",
            ),
            ReasoningClaim(
                claim_id="c3",
                category="unsupported_hypothesis",
                statement="Unrejected disease claim",
                evidence_ids=("obs_1",),
                confidence_qualifier="bad",
                is_rejected=False,
                rejection_reason=None,
            ),
        )
        val = validate_claims(bad_claims, bundle_full.evidence_items)
        assert val.is_valid is False
        assert len(val.violations) == 3
        assert any("Provenance contamination" in v for v in val.violations)
        assert any("zero evidence citations" in v for v in val.violations)
        assert any("not explicitly rejected" in v for v in val.violations)
