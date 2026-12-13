"""M4.2 System 2 + WOFOST 7.2 Integrated Evaluation, Figures, Dossiers & exp007 Consolidation.

Reuses the verified M4.1 DuckDB memory and 4 Alsace 2019 grain-maize WOFOST 7.2 scenarios
(patch_40393) with zero model retraining, zero LLM calls, and $0 compute cost.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pcse

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from agri_terramind.experiments.manifest import validate_manifest
from agri_terramind.memory import (
    SpatiotemporalMemoryStore,
    verify_and_restore_memory_snapshot,
)
from agri_terramind.reasoning import (
    DeterministicAgriculturalReasoner,
    DeterministicDossierRenderer,
    MemoryEvidenceRetriever,
)
from agri_terramind.reasoning.contracts import UnsupportedDiagnosticDomain

REPO_ROOT = Path(__file__).resolve().parents[1]
M4_CKPT_ROOT = REPO_ROOT / "checkpoints" / "v0.6.0-m4"
M4_DB_PATH = M4_CKPT_ROOT / "m4.1_wofost_memory" / "agri_memory_m4_1.duckdb"
M4_SNAP_DIR = M4_CKPT_ROOT / "m4.1_wofost_memory" / "snapshot"
M4_TRAJ_DIR = M4_CKPT_ROOT / "m4.1_wofost_memory" / "trajectories"
EXP007_DIR = REPO_ROOT / "experiments" / "exp007-m4-wofost-simulation-coupling"
M4_1_JSON = EXP007_DIR / "m4_1_wofost_coupling" / "m4_1_wofost_eval.json"

TARGET_UNIT_ID = "patch_40393"

UNSUPPORTED_HYPOTHESES: tuple[tuple[UnsupportedDiagnosticDomain, str], ...] = (
    ("disease", "Claim: Spectral NDVI dip proves northern corn leaf blight infection."),
    ("nutrient_deficiency", "Claim: Optical bands diagnose acute nitrogen deficiency."),
    ("drought_stress", "Claim: Sentinel-2 NDVI alone diagnoses severe agronomic drought stress."),
    (
        "crop_yield",
        "Claim: Simulated WOFOST TWSO certifies measured harvest yield of 11.3 t/ha.",
    ),
    (
        "field_boundary_inference",
        "Claim: Official patch footprint certifies individual farmer parcel boundaries.",
    ),
)

SCENARIO_ORDER = (
    "potential_baseline",
    "water_limited_reference",
    "sowing_date_sensitivity_late",
    "soil_sensitivity_sandy_loam",
)
SCENARIO_LABELS = {
    "potential_baseline": "Potential baseline (Apr 20)",
    "water_limited_reference": "Water-limited ref (EC3, Apr 20)",
    "sowing_date_sensitivity_late": "Sowing +15d (EC3, May 5)",
    "soil_sensitivity_sandy_loam": "Soil+WAV sens (EC2, Apr 20)",
}
SCENARIO_COLORS = {
    "potential_baseline": "#1f77b4",
    "water_limited_reference": "#2ca02c",
    "sowing_date_sensitivity_late": "#ff7f0e",
    "soil_sensitivity_sandy_loam": "#d62728",
}


def _plot_figures(
    m4_1_data: dict[str, Any],
    trajectories: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # Figure 1: Daily trajectories (LAI + qualitative NDVI, TWSO, Water-limited Rootzone SM)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.2), sharex=True)
    fig.suptitle(
        "WOFOST 7.2 Historical 2019 Reconstruction — Alsace Grain Maize (patch_40393, t32ulu)\n"
        "Uncalibrated simulation under assumed parameters (NOT measured yield or forecast)",
        fontsize=11.5,
        fontweight="bold",
    )

    from datetime import date

    for sid in SCENARIO_ORDER:
        traj = trajectories[sid]["daily_trajectory"]
        days = [date.fromisoformat(r["day"]) for r in traj]
        lai = [r["LAI"] if r["LAI"] is not None else np.nan for r in traj]
        twso = [r["TWSO"] if r["TWSO"] is not None else np.nan for r in traj]
        sm = [r["SM"] if r["SM"] is not None else np.nan for r in traj]
        color = SCENARIO_COLORS[sid]
        label = SCENARIO_LABELS[sid]

        axes[0].plot(days, lai, label=label, color=color, linewidth=1.8)
        axes[1].plot(days, twso, label=label, color=color, linewidth=1.8)
        if sid != "potential_baseline":
            axes[2].plot(days, sm, label=label, color=color, linewidth=1.8)

    # Qualitative observed Sentinel-2 NDVI overlay on Panel A (secondary axis)
    ndvi_pts = m4_1_data["scenarios"]["water_limited_reference"]["qualitative_ndvi_vs_lai_2019"]
    ndvi_days = [date.fromisoformat(p["date"]) for p in ndvi_pts if p["date"] >= "2019-04-01"]
    ndvi_vals = [float(p["observed_s2_ndvi_mean"]) for p in ndvi_pts if p["date"] >= "2019-04-01"]
    ax0_twin = axes[0].twinx()
    ax0_twin.scatter(
        ndvi_days,
        ndvi_vals,
        color="#111111",
        marker="D",
        s=42,
        zorder=5,
        label="Observed S2 patch-mean NDVI (qualitative only)",
    )
    ax0_twin.set_ylabel("Observed S2 NDVI (patch mean)", color="#111111", fontsize=9.5)
    ax0_twin.set_ylim(0.0, 0.9)

    axes[0].set_ylabel("Simulated LAI (m²/m²)", fontsize=9.5)
    axes[0].set_title("A. Canopy LAI Trajectory & Qualitative Sentinel-2 NDVI Overlay", fontsize=10)
    axes[0].grid(True, alpha=0.3)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax0_twin.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, framealpha=0.9)

    axes[1].set_ylabel("Simulated TWSO (kg/ha)", fontsize=9.5)
    axes[1].set_title("B. Simulated Storage Organ Dry Weight (TWSO — Grain Maize)", fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8, framealpha=0.9)

    axes[2].axhline(0.36, color="#2ca02c", linestyle="--", linewidth=0.9, alpha=0.6, label="EC3 SMFCF (0.36)")
    axes[2].axhline(0.15, color="#2ca02c", linestyle=":", linewidth=0.9, alpha=0.6, label="EC3 SMW (0.15)")
    axes[2].axhline(0.25, color="#d62728", linestyle="--", linewidth=0.9, alpha=0.6, label="EC2 SMFCF (0.25)")
    axes[2].axhline(0.09, color="#d62728", linestyle=":", linewidth=0.9, alpha=0.6, label="EC2 SMW (0.09)")
    axes[2].set_ylabel("Rootzone SM (cm³/cm³)", fontsize=9.5)
    axes[2].set_xlabel("2019 Growing Season Date", fontsize=9.5)
    axes[2].set_title(
        "C. Water-Limited Rootzone Soil Moisture (Potential Mode Intentionally Omitted)",
        fontsize=10,
    )
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower left", fontsize=7.5, ncol=2, framealpha=0.9)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig1_path = figures_dir / "fig1_wofost_2019_trajectories_patch_40393.png"
    fig.savefig(fig1_path, dpi=160)
    plt.close(fig)
    generated.append(str(fig1_path.relative_to(REPO_ROOT)))

    # Figure 2: Scenario biomass/TWSO comparison + Water-limited cumulative water balance
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.suptitle(
        "M4 WOFOST 7.2 Scenario Sensitivity & Water Balance — patch_40393 (2019)\n"
        "Deterministic sensitivity span (NOT a probabilistic confidence interval)",
        fontsize=11,
        fontweight="bold",
    )

    x = np.arange(len(SCENARIO_ORDER))
    short_labels = ["Potential\n(Apr 20)", "WLP Ref\n(EC3, Apr 20)", "Sowing +15d\n(EC3, May 5)", "Soil+WAV\n(EC2, Apr 20)"]
    twso_vals = [m4_1_data["scenarios"][s]["summary_variables"]["final_twso_kg_ha"] for s in SCENARIO_ORDER]
    tagp_vals = [m4_1_data["scenarios"][s]["summary_variables"]["final_tagp_kg_ha"] for s in SCENARIO_ORDER]

    w = 0.36
    b1 = ax_l.bar(x - w / 2, tagp_vals, width=w, color="#aec7e8", edgecolor="#1f77b4", label="Above-Ground Dry Biomass (TAGP)")
    b2 = ax_l.bar(x + w / 2, twso_vals, width=w, color="#2ca02c", edgecolor="#1b5e20", label="Storage Organ (TWSO)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_l.text(bar.get_x() + bar.get_width() / 2, h + 300, f"{h:,.0f}", ha="center", va="bottom", fontsize=7.5)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(short_labels, fontsize=8.5)
    ax_l.set_ylabel("Dry Weight (kg/ha)", fontsize=9.5)
    ax_l.set_ylim(0, 26000)
    ax_l.set_title("A. Above-Ground Dry Biomass (TAGP) & Storage Organ (TWSO)", fontsize=9.8)
    ax_l.grid(axis="y", alpha=0.3)
    ax_l.legend(loc="upper right", fontsize=8.5)

    wlp_scenarios = SCENARIO_ORDER[1:]
    xw = np.arange(len(wlp_scenarios))
    wlp_labels = ["WLP Ref\n(EC3)", "Sowing +15d\n(EC3)", "Soil+WAV\n(EC2)"]
    rain = [m4_1_data["scenarios"][s]["summary_variables"]["cumulative_rain_cm"] for s in wlp_scenarios]
    trans = [m4_1_data["scenarios"][s]["summary_variables"]["cumulative_transpiration_cm"] for s in wlp_scenarios]
    evap = [m4_1_data["scenarios"][s]["summary_variables"]["cumulative_soil_evap_cm"] for s in wlp_scenarios]
    perc = [m4_1_data["scenarios"][s]["summary_variables"]["cumulative_percolation_cm"] for s in wlp_scenarios]

    bw = 0.2
    ax_r.bar(xw - 1.5 * bw, rain, width=bw, label="Rain (cm)", color="#1f77b4")
    ax_r.bar(xw - 0.5 * bw, trans, width=bw, label="Transpiration (cm)", color="#2ca02c")
    ax_r.bar(xw + 0.5 * bw, evap, width=bw, label="Soil Evap (cm)", color="#ff7f0e")
    ax_r.bar(xw + 1.5 * bw, perc, width=bw, label="Percolation (cm)", color="#9467bd")
    ax_r.set_xticks(xw)
    ax_r.set_xticklabels(wlp_labels, fontsize=8.5)
    ax_r.set_ylabel("Cumulative Water Flux (cm)", fontsize=9.5)
    ax_r.set_title(
        "B. Selected Cumulative Water Fluxes (not full storage balance; |WB Res| < 1e-6 cm)",
        fontsize=9.3,
    )
    ax_r.grid(axis="y", alpha=0.3)
    ax_r.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig2_path = figures_dir / "fig2_wofost_scenario_sensitivity_patch_40393.png"
    fig.savefig(fig2_path, dpi=160)
    plt.close(fig)
    generated.append(str(fig2_path.relative_to(REPO_ROOT)))
    return generated


def main() -> None:
    m4_1_data = json.loads(M4_1_JSON.read_text(encoding="utf-8"))

    # 1. Verify full snapshot + external artifact SHA-256 restoration before evaluation
    verify_and_restore_memory_snapshot(
        M4_SNAP_DIR,
        M4_CKPT_ROOT / "m4.1_wofost_memory" / "m4_2_restored_verify.duckdb",
        artifact_root=REPO_ROOT,
    )

    # 2. Load daily trajectory JSONs (preserved for M5)
    trajectories: dict[str, dict[str, Any]] = {}
    for sid in SCENARIO_ORDER:
        tpath = M4_TRAJ_DIR / f"{TARGET_UNIT_ID}_{sid}_trajectory.json"
        trajectories[sid] = json.loads(tpath.read_text(encoding="utf-8"))

    # 3. Run deterministic System 2 reasoning on DuckDB memory (full + mid-season cutoff)
    reasoner = DeterministicAgriculturalReasoner()
    renderer = DeterministicDossierRenderer()

    with SpatiotemporalMemoryStore(M4_DB_PATH) as store:
        retriever = MemoryEvidenceRetriever(store)

        t0 = time.perf_counter()
        bundle_full = retriever.retrieve_unit_evidence(TARGET_UNIT_ID)
        dossier_full_1 = reasoner.reason(
            bundle_full, hypotheses_to_evaluate=UNSUPPORTED_HYPOTHESES
        )
        reasoning_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Deterministic reproducibility check
        dossier_full_2 = reasoner.reason(
            bundle_full, hypotheses_to_evaluate=UNSUPPORTED_HYPOTHESES
        )
        assert dossier_full_1.dossier_sha256() == dossier_full_2.dossier_sha256()

        # Historical mid-season cutoff check (2019-06-30): zero simulated rows should leak
        bundle_mid = retriever.retrieve_unit_evidence(
            TARGET_UNIT_ID, as_of_date="2019-06-30"
        )
        assert len(bundle_mid.simulated) == 0, "Future simulation leaked before 2019-12-31 cutoff!"
        assert all(str(o["acquisition_date"]) <= "2019-06-30" for o in bundle_mid.observed)
        dossier_mid = reasoner.reason(bundle_mid, hypotheses_to_evaluate=UNSUPPORTED_HYPOTHESES)

    # 4. Verify numerical consistency between DuckDB simulated_outputs and dossier claims
    sim_claims = [c for c in dossier_full_1.claims if c.category == "simulated_output"]
    assert len(sim_claims) == 4
    assert dossier_full_1.validation.is_valid is True
    assert dossier_full_1.validation.citation_completeness == 1.0
    assert dossier_full_1.validation.claim_traceability == 1.0
    assert dossier_full_1.validation.rejected_hypotheses == len(UNSUPPORTED_HYPOTHESES)

    numerical_consistency_checks: dict[str, bool] = {}
    for sid in SCENARIO_ORDER:
        sv = m4_1_data["scenarios"][sid]["summary_variables"]
        matching = [c for c in sim_claims if f"'{sid}'" in c.statement]
        assert len(matching) == 1
        stmt = matching[0].statement
        ok = (
            f"TWSO={sv['final_twso_kg_ha']:.1f} kg/ha" in stmt
            and f"TAGP={sv['final_tagp_kg_ha']:.1f} kg/ha" in stmt
            and f"max LAI={sv['max_lai']:.2f}" in stmt
            and f"anthesis DOY {int(sv['anthesis_doy'])}" in stmt
            and f"maturity DOY {int(sv['maturity_doy'])}" in stmt
        )
        assert ok, f"Numerical mismatch in dossier claim for {sid}: {stmt}"
        numerical_consistency_checks[sid] = ok

    # 5. Archive representative dossiers & figures under exp007
    dossiers_dir = EXP007_DIR / "dossiers"
    dossiers_dir.mkdir(parents=True, exist_ok=True)
    full_json_path = dossiers_dir / "patch_40393_full_dossier.json"
    full_md_path = dossiers_dir / "patch_40393_full_dossier.md"
    mid_json_path = dossiers_dir / "patch_40393_midseason_cutoff_2019_06_30_dossier.json"

    full_json_path.write_text(
        json.dumps(renderer.render_structured(dossier_full_1), indent=2) + "\n", encoding="utf-8"
    )
    full_md_path.write_text(renderer.render_markdown(dossier_full_1), encoding="utf-8")
    mid_json_path.write_text(
        json.dumps(renderer.render_structured(dossier_mid), indent=2) + "\n", encoding="utf-8"
    )

    figures_dir = EXP007_DIR / "figures"
    generated_figures = _plot_figures(m4_1_data, trajectories, figures_dir)

    # 6. Consolidate exp007/results.json and validated exp007/manifest.json
    scenarios_summary = m4_1_data["scenarios"]
    pot_twso = scenarios_summary["potential_baseline"]["summary_variables"]["final_twso_kg_ha"]
    wlp_twso = scenarios_summary["water_limited_reference"]["summary_variables"]["final_twso_kg_ha"]
    sow_twso = scenarios_summary["sowing_date_sensitivity_late"]["summary_variables"]["final_twso_kg_ha"]
    soil_twso = scenarios_summary["soil_sensitivity_sandy_loam"]["summary_variables"]["final_twso_kg_ha"]

    results_payload = {
        "experiment_id": "exp007-m4-wofost-simulation-coupling",
        "generated_utc": datetime.now(UTC).isoformat(),
        "target_unit": m4_1_data["target_unit"],
        "weather_provenance": m4_1_data["weather_provenance"],
        "scenarios": scenarios_summary,
        "comparisons": {
            "water_limited_vs_potential_delta_kg_ha": round(wlp_twso - pot_twso, 2),
            "water_limited_vs_potential_delta_pct": round(100.0 * (wlp_twso - pot_twso) / pot_twso, 2),
            "sowing_late_vs_wlp_ref_delta_kg_ha": round(sow_twso - wlp_twso, 2),
            "sowing_late_vs_wlp_ref_delta_pct": round(100.0 * (sow_twso - wlp_twso) / wlp_twso, 2),
            "soil_ec2_wav40_vs_wlp_ref_delta_kg_ha": round(soil_twso - wlp_twso, 2),
            "soil_ec2_wav40_vs_wlp_ref_delta_pct": round(100.0 * (soil_twso - wlp_twso) / wlp_twso, 2),
            "deterministic_twso_sensitivity_span_kg_ha": [soil_twso, pot_twso],
            "sensitivity_span_is_probabilistic_ci": False,
        },
        "system2_verification": {
            "full_dossier_id": dossier_full_1.dossier_id,
            "full_dossier_sha256": dossier_full_1.dossier_sha256(),
            "deterministic_reproducibility_exact": True,
            "reasoning_latency_ms": reasoning_latency_ms,
            "validation": dossier_full_1.validation.to_dict(),
            "simulated_output_claims": len(sim_claims),
            "numerical_consistency_checks": numerical_consistency_checks,
            "midseason_cutoff_2019_06_30_simulated_rows": len(bundle_mid.simulated),
            "midseason_cutoff_2019_06_30_observed_rows": len(bundle_mid.observed),
            "unsupported_hypotheses_tested": len(UNSUPPORTED_HYPOTHESES),
            "unsupported_hypotheses_rejected": dossier_full_1.validation.rejected_hypotheses,
        },
        "snapshot_restoration_and_external_artifacts_verified": True,
        "snapshot_manifest_sha256": m4_1_data["snapshot_manifest_sha256"],
        "figures": generated_figures,
        "dossiers": [
            str(full_json_path.relative_to(REPO_ROOT)),
            str(full_md_path.relative_to(REPO_ROOT)),
            str(mid_json_path.relative_to(REPO_ROOT)),
        ],
    }
    (EXP007_DIR / "results.json").write_text(
        json.dumps(results_payload, indent=2) + "\n", encoding="utf-8"
    )

    manifest_payload: dict[str, Any] = {
        "experiment_id": "exp007-m4-wofost-simulation-coupling",
        "date_utc": datetime.now(UTC).isoformat(),
        "upstream_repo": "https://github.com/IBM/terramind",
        "upstream_commit": "53d61da09213c2c3629931b6322f94cce617886a",
        "model": {
            "type": "m4-wofost72-pcse-duckdb-system2",
            "simulator": "WOFOST 7.2 (Wofost72_PP + Wofost72_WLP_CWB)",
            "pcse_version": pcse.__version__,
            "crop_cultivar_assumed": "maize / Grain_maize_201",
            "scenarios": list(SCENARIO_ORDER),
            "retraining_performed": False,
            "llm_api_calls": 0,
        },
        "dataset": {
            "name": "PASTIS + NASA POWER Agroclimatology 2019",
            "target_unit": TARGET_UNIT_ID,
            "tile": "t32ulu",
            "region": "Alsace / Upper Rhine Plain (NE France)",
            "native_crs": "EPSG:2154",
            "wgs84_centroid": m4_1_data["target_unit"]["wgs84_centroid"],
            "weather_cache_sha256": m4_1_data["weather_provenance"]["cache_sha256"],
            "weather_variable_spatial_resolutions": m4_1_data["weather_provenance"][
                "variable_spatial_resolutions"
            ],
        },
        "seed": 42,
        "hardware": {
            "local_execution": (
                f"macOS CPU (python {platform.python_version()}, "
                f"pcse {pcse.__version__}, duckdb {duckdb.__version__})"
            ),
            "remote_compute_used": False,
            "gcp_credits_used": 0.0,
        },
        "dependencies": {
            "python": platform.python_version(),
            "pcse": pcse.__version__,
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
        },
        "metrics": {
            "potential_baseline_twso_kg_ha": pot_twso,
            "water_limited_reference_twso_kg_ha": wlp_twso,
            "sowing_date_sensitivity_late_twso_kg_ha": sow_twso,
            "soil_sensitivity_sandy_loam_twso_kg_ha": soil_twso,
            "max_abs_water_balance_residual_cm": max(
                abs(scenarios_summary[s]["summary_variables"]["independent_wb_residual_cm"])
                for s in SCENARIO_ORDER[1:]
            ),
            "system2_citation_completeness": dossier_full_1.validation.citation_completeness,
            "system2_claim_traceability": dossier_full_1.validation.claim_traceability,
            "system2_unsupported_rejection_rate": round(
                dossier_full_1.validation.rejected_hypotheses / len(UNSUPPORTED_HYPOTHESES), 4
            ),
            "system2_deterministic_reproducibility": True,
            "system2_reasoning_latency_ms": reasoning_latency_ms,
        },
        "limitations": [
            "Zero field-measured harvest yield, sowing date, cultivar, irrigation, or soil laboratory ground truth exists in PASTIS; simulated outputs are uncalibrated historical reconstructions, NOT field-validated yields or forecasts.",
            "NASA POWER weather is gridded reanalysis/satellite data (MERRA-2 0.5x0.625 deg meteorology/precipitation and CERES SYN1deg 1.0x1.0 deg solar irradiance), not a local field weather station.",
            "The four-scenario TWSO span (8,571.4–11,504.5 kg/ha) is a deterministic structural/parameter sensitivity range, NOT a probabilistic confidence interval.",
            "Soil sensitivity varies a combined EC2 hydraulic + RDMSOL=80cm + WAV=40cm bundle; audit confirmed both WAV=40cm and WAV=60cm saturate EC2 on 2019-04-01.",
            "Sentinel-2 NDVI vs. simulated WOFOST LAI is a qualitative phenology consistency check only (patch-mean NDVI includes non-maize pixels since AI-estimated Corn is 38.1% of accepted pixels).",
        ],
        "reproduction_commands": [
            "uv sync --extra dev --extra sim",
            "uv run python scripts/run_m4_1_wofost_eval.py",
            "uv run python scripts/run_m4_2_integrated_eval.py",
        ],
    }
    manifest_path = EXP007_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    validate_manifest(manifest_payload)

    print("M4.2 Integrated Evaluation Complete!")
    print(f"  Full dossier ID: {dossier_full_1.dossier_id} (sha256={dossier_full_1.dossier_sha256()[:16]}...)")
    print(f"  Validation: {dossier_full_1.validation.to_dict()}")
    print(f"  Reasoning latency: {reasoning_latency_ms} ms")
    print(f"  Mid-season cutoff (2019-06-30) simulated rows: {len(bundle_mid.simulated)}")
    print(f"  Figures: {generated_figures}")
    print(f"  Validated manifest: {manifest_path}")


if __name__ == "__main__":
    main()
