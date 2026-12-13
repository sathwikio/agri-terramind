import { useState } from "react";
import type { CutoffMode, EvidenceDossier, TwinIndex, TwinUnit } from "../types";

interface EvidenceInspectorProps {
  index: TwinIndex;
  unit: TwinUnit;
  dossier: EvidenceDossier | null;
  cutoffMode: CutoffMode;
}

type InspectorTab = "overview" | "dossier" | "limits";

function categoryBadge(cat: string): { cls: string; label: string } {
  if (cat === "observed_fact") return { cls: "badge-obs", label: "Observed Fact" };
  if (cat === "ai_estimate") return { cls: "badge-ai", label: "AI-Estimated" };
  if (cat === "simulated_output") return { cls: "badge-sim", label: "Simulated" };
  if (cat === "unsupported_hypothesis") return { cls: "badge-rej", label: "REJECTED" };
  return { cls: "badge-drv", label: "Derived Conclusion" };
}

export function EvidenceInspector({
  index,
  unit,
  dossier,
  cutoffMode,
}: EvidenceInspectorProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [tab, setTab] = useState<InspectorTab>("dossier");
  const [selectedEvidenceId, setSelectedEvidenceId] = useState<string | null>(null);

  if (collapsed) {
    return (
      <aside className="inspector-panel collapsed">
        <div className="panel-header">
          <span>Evidence</span>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setCollapsed(false)}
            aria-label="Expand evidence inspector"
          >
            +
          </button>
        </div>
      </aside>
    );
  }

  const citedItem =
    selectedEvidenceId && dossier ? dossier.evidence_index[selectedEvidenceId] ?? null : null;

  return (
    <aside className="inspector-panel" aria-label="System 2 Evidence Inspector">
      <div className="panel-header">
        <span>
          Evidence Inspector — <strong style={{ color: "#1f2328" }}>{unit.unit_id}</strong>
        </span>
        <button
          type="button"
          className="icon-btn"
          onClick={() => setCollapsed(true)}
          aria-label="Collapse evidence inspector"
        >
          –
        </button>
      </div>

      <div className="tab-bar" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "overview"}
          className={`tab-btn ${tab === "overview" ? "active" : ""}`}
          onClick={() => setTab("overview")}
        >
          Overview
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "dossier"}
          className={`tab-btn ${tab === "dossier" ? "active" : ""}`}
          onClick={() => setTab("dossier")}
        >
          System 2 Dossier
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "limits"}
          className={`tab-btn ${tab === "limits" ? "active" : ""}`}
          onClick={() => setTab("limits")}
        >
          Limits &amp; Provenance
        </button>
      </div>

      <div className="panel-scroll">
        {tab === "overview" && (
          <>
            <div className="kv-grid">
              <div className="kv-card">
                <div className="kv-label">Region / Tile</div>
                <div className="kv-val">{unit.tile}</div>
              </div>
              <div className="kv-card">
                <div className="kv-label">Decision Status</div>
                <div className="kv-val">{dossier?.decision_status ?? "loading"}</div>
              </div>
              <div className="kv-card">
                <div className="kv-label">Model Agreement</div>
                <div className="kv-val">{(unit.ai_layers.agreement_rate * 100).toFixed(1)}%</div>
              </div>
              <div className="kv-card">
                <div className="kv-label">Abstained [255]</div>
                <div className="kv-val">{(unit.ai_layers.abstention_rate * 100).toFixed(1)}%</div>
              </div>
              <div className="kv-card">
                <div className="kv-label">Mean JSD</div>
                <div className="kv-val">{unit.ai_layers.mean_js_divergence.toFixed(3)}</div>
              </div>
              <div className="kv-card">
                <div className="kv-label">Mean Entropy</div>
                <div className="kv-val">{unit.ai_layers.mean_predictive_entropy.toFixed(3)}</div>
              </div>
            </div>

            <div className="guard-note">
              <strong>Temporal Separation:</strong> S2 obs cutoff{" "}
              <code style={{ fontFamily: "var(--font-mono)" }}>
                {unit.ai_layers.observation_cutoff_date}
              </code>{" "}
              | Evidence available{" "}
              <code style={{ fontFamily: "var(--font-mono)" }}>
                {unit.ai_layers.available_at.slice(0, 10)}
              </code>{" "}
              | Active view:{" "}
              <code style={{ fontFamily: "var(--font-mono)" }}>
                {cutoffMode === "full_2019" ? "Full 2019" : "As-Of 2019-06-30"}
              </code>
            </div>

            <div className="guard-note">
              <strong>M3 Regional Generalization:</strong>{" "}
              <span className="badge badge-ai">UNEVALUATED_IN_M3</span>{" "}
              {index.scientific_disclaimers.loro_status}
            </div>

            <div className="guard-note">
              <strong>Footprint Coordinates ({unit.native_crs}):</strong> centroid{" "}
              <code style={{ fontFamily: "var(--font-mono)" }}>
                ({unit.epsg2154_centroid[0]}, {unit.epsg2154_centroid[1]})
              </code>{" "}
              → WGS84{" "}
              <code style={{ fontFamily: "var(--font-mono)" }}>
                ({unit.wgs84_centroid[1].toFixed(4)}°N, {unit.wgs84_centroid[0].toFixed(4)}°E)
              </code>
              . Official 1.28 km patch footprint (NOT farmer parcel boundaries).
            </div>
          </>
        )}

        {tab === "dossier" && dossier && (
          <>
            <div className="guard-note">
              <strong>Dossier</strong>{" "}
              <code style={{ fontFamily: "var(--font-mono)" }}>{dossier.dossier_id}</code> |
              Citations: <strong>{(dossier.validation.citation_completeness * 100).toFixed(0)}%</strong>{" "}
              | Traceability:{" "}
              <strong>{(dossier.validation.claim_traceability * 100).toFixed(0)}%</strong> |
              Rejected hypotheses: <strong>{dossier.validation.rejected_hypotheses}</strong>
            </div>

            {citedItem && (
              <div className="cite-detail" role="region" aria-label="Selected Citation Record">
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                  <strong style={{ fontFamily: "var(--font-mono)" }}>
                    {citedItem.evidence_id}
                  </strong>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => setSelectedEvidenceId(null)}
                  >
                    ✕
                  </button>
                </div>
                <div>
                  Layer: <code>{citedItem.provenance_layer}</code> | Table:{" "}
                  <code>{citedItem.source_table}</code> | Date: <code>{citedItem.timestamp}</code>
                </div>
                <div style={{ marginTop: 3, color: "#1f2328" }}>{citedItem.summary}</div>
              </div>
            )}

            {dossier.claims.map((claim) => {
              const badge = categoryBadge(claim.category);
              return (
                <div
                  key={claim.claim_id}
                  className={`claim-card ${claim.is_rejected ? "rejected" : ""}`}
                >
                  <div className="claim-head">
                    <span className={`badge ${badge.cls}`}>{badge.label}</span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "#57606a" }}>
                      {claim.claim_id}
                    </span>
                  </div>
                  <p className="claim-text">{claim.statement}</p>
                  {claim.rejection_reason && (
                    <p
                      style={{
                        fontSize: 11,
                        color: "#991b1b",
                        margin: "0 0 5px",
                        fontStyle: "italic",
                      }}
                    >
                      Rejection: {claim.rejection_reason}
                    </p>
                  )}
                  <div className="cite-row">
                    {claim.evidence_ids.map((eid) => (
                      <button
                        key={eid}
                        type="button"
                        className={`cite-pill ${selectedEvidenceId === eid ? "selected" : ""}`}
                        onClick={() =>
                          setSelectedEvidenceId(selectedEvidenceId === eid ? null : eid)
                        }
                        title="Click to inspect DuckDB evidence record"
                      >
                        {eid}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </>
        )}

        {tab === "limits" && (
          <>
            <div className="guard-note">
              <strong>Ground-Truth Exclusion:</strong>{" "}
              {index.scientific_disclaimers.ground_truth_policy}
            </div>
            <div className="guard-note">
              <strong>Historical Reconstruction vs. Forecast:</strong>{" "}
              {index.scientific_disclaimers.historical_reconstruction}
            </div>
            <div className="guard-note">
              <strong>Sensitivity Range vs. Confidence Interval:</strong>{" "}
              {index.scientific_disclaimers.sensitivity_not_ci}
            </div>
            <div className="guard-note">
              <strong>Simulation Scope (1/20 Patches):</strong>{" "}
              {index.scientific_disclaimers.simulation_scope}
            </div>
            {dossier && (
              <>
                <div className="guard-note">{dossier.uncertainty.calibration_note}</div>
                <div className="guard-note">{dossier.uncertainty.ci_misuse_guard_note}</div>
              </>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
