# ADR-0009: M3.3 Deterministic System 2 Agricultural Evidence Reasoning Engine

- **Status:** Accepted (M3.3 — `feat/m3-system2-reasoning`, staged for M3 integration)
- **Date:** 2026-12-13

## Context

With verified dual-model System 1 routing (M3.1, [ADR-0007](0007-m3-system1-routing-and-provenance.md)) and hardened DuckDB persistent spatiotemporal memory (M3.2, [ADR-0008](0008-m3-spatiotemporal-memory-duckdb.md)) merged into `feat/m3-integration`, M3.3 implements the **System 2 evidence-based agricultural reasoning engine**.

To uphold scientific integrity ([ADR-0003](0003-scientific-evaluation-and-leakage-gates.md)), System 2 reasoning must be deterministic, reproducible, offline-verifiable, completely independent of external LLM APIs, and immune to overclaiming (fabricating disease, nutrient deficiency, drought stress, crop yield, or legal field boundaries from optical satellite indices alone).

## Architectural Decisions (`src/agri_terramind/reasoning/`)

Separated into five focused modules (no unnecessary agent framework):
1. **Evidence Retrieval (`retrieval.py` — `MemoryEvidenceRetriever`):** Queries DuckDB memory by spatial unit (`unit_id`) or region (`tile`) with strict `as_of_date` cutoffs (enforcing `acquisition_date`, `observation_cutoff_date`, and `available_at`). Excludes `synthetic_test_geometry` by default (`include_synthetic_geometry=False`).
2. **Uncertainty Assessment (`uncertainty.py` — `assess_uncertainty`):** Computes `DecisionStatus` (`accepted_with_caveats`, `abstained`, `insufficient_evidence`) from abstention rate (`ABSTAINED_CLASS_ID = 255`), inter-model agreement/JSD/entropy, cloud contamination, temporal displacement (`>=30d` moderate, `>=45d` severe), rare-class reliability cautions (`Leguminous fodder`, `Sorghum`, `Mixed cereal`, `Potatoes`), geometry provenance warnings, and historical M2 LORO context (`regional_generalization_status = "unevaluated_in_m3"`). Explicitly guards against treating raw model probabilities as calibrated certainty or aggregate bootstrap CIs as individual prediction confidence.
3. **Deterministic Reasoning Rules (`rules.py` — `DeterministicAgriculturalReasoner`):** Synthesizes typed `ReasoningClaim` records strictly separated into `observed_fact`, `ai_estimate`, `derived_conclusion`, and `unsupported_hypothesis`. Explicitly rejects unsupported diagnostic hypotheses (`disease`, `nutrient_deficiency`, `drought_stress`, `crop_yield`, `field_boundary_inference` from synthetic/reference-annotation geometry).
4. **Claim-to-Evidence Validation (`validator.py` — `validate_claims`):** Audits every active claim for non-empty citations, resolvable stable evidence IDs, provenance-layer purity (e.g., blocking `observed_fact` claims from citing `ai_estimated` records), and mandatory rejection of `unsupported_hypothesis` claims.
5. **Structured Response Generation (`renderer.py` — `DeterministicDossierRenderer`):** Renders immutable `EvidenceDossier` objects to deterministic structured JSON and Markdown without any LLM dependency, while exposing a provider-neutral `ProviderNeutralLLMRenderer` Protocol (refusing invalid dossiers; zero external LLM connected in M3.3).

## Measured M3.3 Evaluation Results (`m3_3_reasoning_eval.json`)
Evaluated deterministically over 20 eligible Validation Fold 4 units (explicitly marked `synthetic_test_geometry` — contract & determinism validation, **not** empirical field-level agronomic validation):
- **Citation completeness:** `1.0000` (`100%`)
- **Claim traceability:** `1.0000` (`100%`)
- **Unsupported diagnostic hypothesis rejection:** `100 / 100` (`1.0000`)
- **Deterministic reproducibility:** Exact SHA-256 parity (`20 / 20` dossiers identical across repeated runs)
- **LLM API calls:** `0`; **Test Fold 5 accessed:** `False`

## Remaining Scientific Limitations
- M3 regional generalization remains **unevaluated** (`regional_generalization_status = "unevaluated_in_m3"`) due to absence of fold-specific LORO checkpoints; M2 LORO numbers are contextual warnings only.
- Validation Fold 4 evaluation uses `synthetic_test_geometry` patch polygons; real parcel-level reasoning requires ingesting official `metadata.geojson` parcel footprints.
- Physical crop-growth and hydrological diagnostics (yield, drought water balance) await M4 simulator coupling (`simulated_outputs`).
