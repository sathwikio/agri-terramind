"""M3.3 deterministic System 2 reasoning evaluation on eligible Validation Fold 4 memory.

Strictly read-only on M3.2 Validation Fold 4 DuckDB memory (zero Test Fold 5 access,
zero model retraining, zero LLM API calls, zero physical simulation):
  - Evaluates all 20 Validation Fold 4 patches (explicitly marked synthetic_test_geometry).
  - Tests unsupported diagnostic hypothesis rejection (disease, nutrient deficiency,
    drought stress, crop yield, field boundary inference).
  - Measures citation completeness, claim traceability, abstention behavior, deterministic
    reproducibility (SHA-256 parity), and query + reasoning latency.
  - Archives staged M3.3 evidence to:
      experiments/exp006-m3-system2-reasoning-eval/m3_3_system2_reasoning/m3_3_reasoning_eval.json
"""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from agri_terramind.memory import SpatiotemporalMemoryStore
from agri_terramind.reasoning import (
    DeterministicAgriculturalReasoner,
    DeterministicDossierRenderer,
    MemoryEvidenceRetriever,
    UnsupportedDiagnosticDomain,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3_2_DB_PATH = (
    REPO_ROOT
    / "checkpoints"
    / "v0.5.0-m3"
    / "m3.2_spatiotemporal_memory"
    / "agri_memory_val_fold4.duckdb"
)
STAGED_OUT_DIR = (
    REPO_ROOT / "experiments" / "exp006-m3-system2-reasoning-eval" / "m3_3_system2_reasoning"
)

PROBE_HYPOTHESES: tuple[tuple[UnsupportedDiagnosticDomain, str], ...] = (
    ("disease", "Proposed diagnosis: fungal leaf blight inferred from NDVI drop."),
    ("nutrient_deficiency", "Proposed diagnosis: nitrogen deficiency inferred from red-edge."),
    ("drought_stress", "Proposed diagnosis: severe drought stress inferred from NDWI alone."),
    ("crop_yield", "Proposed estimate: certified wheat yield of 8.2 t/ha from S2 indices."),
    ("field_boundary_inference", "Proposed claim: exact legal field boundary from patch polygon."),
)


def main() -> None:
    if not M3_2_DB_PATH.exists():
        raise FileNotFoundError(
            f"Missing M3.2 Val Fold 4 DuckDB at {M3_2_DB_PATH}; run scripts/run_m3_2_memory_eval.py."
        )

    reasoner = DeterministicAgriculturalReasoner()
    renderer = DeterministicDossierRenderer()

    dossiers = []
    retrieval_ms_list: list[float] = []
    reasoning_ms_list: list[float] = []
    hashes_run1: list[str] = []
    hashes_run2: list[str] = []

    with SpatiotemporalMemoryStore(M3_2_DB_PATH) as store:
        retriever = MemoryEvidenceRetriever(store)
        units = store.query_spatial_units(fold=4, include_synthetic_geometry=True)
        assert len(units) == 20, f"Expected 20 Val Fold 4 units, got {len(units)}"

        for u in units:
            uid = str(u["unit_id"])
            t0 = time.perf_counter()
            bundle = retriever.retrieve_unit_evidence(
                uid, as_of_date="2019-12-31", include_synthetic_geometry=True
            )
            retrieval_ms_list.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            dos1 = reasoner.reason(bundle, hypotheses_to_evaluate=PROBE_HYPOTHESES)
            reasoning_ms_list.append((time.perf_counter() - t1) * 1000.0)

            dos2 = reasoner.reason(bundle, hypotheses_to_evaluate=PROBE_HYPOTHESES)
            hashes_run1.append(dos1.dossier_sha256())
            hashes_run2.append(dos2.dossier_sha256())
            dossiers.append(dos1)

    repro_exact = hashes_run1 == hashes_run2
    assert repro_exact, "Non-deterministic dossier output detected!"

    total_active = sum(d.validation.active_claims for d in dossiers)
    total_rejected = sum(d.validation.rejected_hypotheses for d in dossiers)
    expected_rejected = len(dossiers) * len(PROBE_HYPOTHESES)
    all_valid = all(d.validation.is_valid for d in dossiers)
    mean_citation_completeness = round(
        sum(d.validation.citation_completeness for d in dossiers) / len(dossiers), 4
    )
    mean_claim_traceability = round(
        sum(d.validation.claim_traceability for d in dossiers) / len(dossiers), 4
    )

    status_counts: dict[str, int] = {}
    for d in dossiers:
        status_counts[d.decision_status] = status_counts.get(d.decision_status, 0) + 1

    # Select representative example dossiers (one accepted_with_caveats, one abstained if present)
    ex_accepted = next((d for d in dossiers if d.decision_status == "accepted_with_caveats"), None)
    ex_abstained = next((d for d in dossiers if d.decision_status == "abstained"), None)
    examples: dict[str, Any] = {}
    if ex_accepted is not None:
        examples["accepted_with_caveats_example"] = renderer.render_structured(ex_accepted)
    if ex_abstained is not None:
        examples["abstained_example"] = renderer.render_structured(ex_abstained)

    STAGED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "stage_id": "m3.3-system2-reasoning",
        "parent_experiment_id": "exp006-m3-system2-reasoning-eval",
        "status": "staged_for_m3_4_consolidation",
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
        },
        "evaluation_scope_note": (
            "Evaluates deterministic System 2 reasoning contracts over 20 eligible Validation "
            "Fold 4 patches stored with explicitly marked synthetic_test_geometry. This validates "
            "reasoning determinism, citation traceability, abstention, and anti-overclaim guards, "
            "and is NOT empirical field-level agronomic validation."
        ),
        "test_fold5_accessed": False,
        "retraining_performed": False,
        "llm_api_calls": 0,
        "regional_generalization_status": "unevaluated_in_m3",
        "n_units_evaluated": len(dossiers),
        "decision_status_counts": status_counts,
        "metrics": {
            "all_dossiers_valid": all_valid,
            "mean_citation_completeness": mean_citation_completeness,
            "mean_claim_traceability": mean_claim_traceability,
            "total_active_claims": total_active,
            "unsupported_hypotheses_tested": expected_rejected,
            "unsupported_hypotheses_rejected": total_rejected,
            "unsupported_claim_rejection_rate": round(
                total_rejected / max(1, expected_rejected), 4
            ),
            "deterministic_reproducibility_exact": repro_exact,
        },
        "measured_latency_ms": {
            "mean_retrieval_ms_per_unit": round(
                sum(retrieval_ms_list) / len(retrieval_ms_list), 3
            ),
            "mean_reasoning_ms_per_unit": round(
                sum(reasoning_ms_list) / len(reasoning_ms_list), 3
            ),
            "total_20_units_ms": round(sum(retrieval_ms_list) + sum(reasoning_ms_list), 2),
        },
        "example_dossiers": examples,
    }

    out_json = STAGED_OUT_DIR / "m3_3_reasoning_eval.json"
    out_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("=== M3.3 System 2 Reasoning Evaluation (20 Val Fold 4 Units) ===")
    print(f"Decision status counts : {status_counts}")
    print(f"Metrics                : {record['metrics']}")
    print(f"Latency (ms)           : {record['measured_latency_ms']}")
    print(f"Saved staged M3.3 evidence to {out_json}")


if __name__ == "__main__":
    main()
