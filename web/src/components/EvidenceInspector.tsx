import { useState } from "react";
import type { CutoffMode, EvidenceDossier, TwinIndex, TwinUnit, ViewMode } from "../types";

interface EvidenceInspectorProps {
  viewMode: ViewMode;
  onSwitchToResearch: () => void;
  index: TwinIndex;
  unit: TwinUnit;
  dossier: EvidenceDossier | null;
  cutoffMode: CutoffMode;
}

type InspectorTab = "overview" | "dossier" | "limits";

function categoryMeta(cat: string): { dot: string; label: string; rejected?: boolean } {
  if (cat === "observed_fact") return { dot: "var(--dot-obs)", label: "Observed fact" };
  if (cat === "ai_estimate") return { dot: "var(--dot-ai)", label: "AI-Estimated" };
  if (cat === "simulated_output") return { dot: "var(--dot-sim)", label: "Simulated" };
  if (cat === "unsupported_hypothesis")
    return { dot: "var(--dot-rej)", label: "Rejected claim", rejected: true };
  return { dot: "var(--dot-drv)", label: "Derived conclusion" };
}

export function EvidenceInspector({
  viewMode,
  onSwitchToResearch,
  index,
  unit,
  dossier,
  cutoffMode,
}: EvidenceInspectorProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [tab, setTab] = useState<InspectorTab>("dossier");
  const [selectedEvidenceId, setSelectedEvidenceId] = useState<string | null>(null);

  const isResearch = viewMode === "research";

  if (collapsed) {
    return (
      <aside className="inspector-panel collapsed">
        <div className="panel-header">
          <span>{isResearch ? "Evidence" : "What the evidence shows"}</span>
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

  const obsFrames =
    cutoffMode === "midseason_2019_06_30"
      ? unit.observed_frames.filter((f) => f.acquisition_date <= "2019-06-30")
      : unit.observed_frames;
  const ndviVals = obsFrames.map((f) => f.ndvi_mean).filter((v): v is number => v != null);
  const peakNdvi = ndviVals.length > 0 ? Math.max(...ndviVals) : null;
  const rejectedCount = dossier?.validation.rejected_hypotheses ?? 0;

  return (
    <aside className="inspector-panel" aria-label="Evidence Inspector">
      <div className="panel-header">
        <span>
          {isResearch ? `Evidence inspector · ${unit.unit_id}` : "What does the evidence tell us?"}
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

      {!isResearch ? (
        <div className="panel-scroll">
          <div className="story-section">
            <div className="story-head">
              <span className="prov-dot" style={{ background: "var(--dot-obs)" }} />
              <span>What the satellite observed</span>
            </div>
            <p className="story-body">
              <strong>{obsFrames.length}</strong> cloud-screened Sentinel-2 images cover this{" "}
              1.28 km area in <strong>{unit.region_name}</strong>
              {peakNdvi != null ? `, reaching peak plant greenness (NDVI ${peakNdvi.toFixed(2)}).` : "."}{" "}
              These are real spaceborne measurements — no missing dates are filled in.
            </p>
          </div>

          <div className="story-section">
            <div className="story-head">
              <span className="prov-dot" style={{ background: "var(--dot-ai)" }} />
              <span>What the AI crop models estimate</span>
            </div>
            <p className="story-body">
              Two independent AI models agree on{" "}
              <strong>{(unit.ai_layers.agreement_rate * 100).toFixed(0)}%</strong> of this area. On
              the remaining <strong>{(unit.ai_layers.abstention_rate * 100).toFixed(0)}%</strong>{" "}
              where uncertainty or disagreement is high, the system deliberately{" "}
              <strong>abstains</strong> (shown in hatched gray) instead of guessing.
            </p>
          </div>

          <div className="story-section">
            <div className="story-head">
              <span className="prov-dot" style={{ background: "var(--dot-sim)" }} />
              <span>What the crop model explores</span>
            </div>
            <p className="story-body">
              {unit.has_simulation && cutoffMode === "full_2019" ? (
                <>
                  Four historical 2019 grain-maize what-if scenarios explore how planting date and
                  soil type affect simulated dry grain yield (<strong>8.6 to 11.5 t/ha</strong>).
                  These are uncalibrated model explorations under assumed soil and weather —{" "}
                  <strong>not actual harvest measurements or forecasts</strong>.
                </>
              ) : cutoffMode === "midseason_2019_06_30" ? (
                <>
                  Mid-season view (June 30, 2019) hides full-season 2019 simulations so no future
                  weather leaks into past analysis. Switch to <strong>Full 2019 season</strong> to
                  explore all four what-if scenarios.
                </>
              ) : (
                <>
                  Crop growth simulations were only run for the Alsace grain-maize study area (
                  <code>patch_40393</code>). This location shows satellite observations, AI crop
                  estimates, and verified evidence records only.
                </>
              )}
            </p>
          </div>

          <div className="story-callout">
            <strong>Important limits:</strong> Satellite images alone cannot prove crop disease,
            nutrient deficiency, drought stress, actual farm harvest yield, or legal field
            boundaries. All <strong>{rejectedCount}</strong> unsupported claims are automatically
            rejected. Ground-truth labels are excluded from this view.
          </div>

          {dossier && (
            <details className="disclosure-block">
              <summary>
                <span>
                  Inspect all {dossier.claims.length} cited statements &amp; rejected claims
                </span>
                <span>▾</span>
              </summary>
              <div style={{ marginTop: 8 }}>
                {citedItem && (
                  <div className="cite-detail">
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                      <strong style={{ fontFamily: "var(--font-mono)" }}>{citedItem.evidence_id}</strong>
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() => setSelectedEvidenceId(null)}
                      >
                        ✕
                      </button>
                    </div>
                    <div>
                      {citedItem.provenance_layer} · {citedItem.timestamp}
                    </div>
                    <div style={{ marginTop: 3 }}>{citedItem.summary}</div>
                  </div>
                )}
                {dossier.claims.map((claim) => {
                  const meta = categoryMeta(claim.category);
                  return (
                    <div
                      key={claim.claim_id}
                      className={`claim-card ${claim.is_rejected ? "rejected" : ""}`}
                    >
                      <div className="claim-head">
                        <span className={`badge ${meta.rejected ? "badge-rej" : ""}`}>
                          <span className="prov-dot" style={{ background: meta.dot }} />
                          {meta.label}
                        </span>
                      </div>
                      <p className="claim-text">{claim.statement}</p>
                      {claim.rejection_reason && (
                        <p style={{ fontSize: 11.5, color: "#991b1b", margin: "0 0 5px" }}>
                          Why rejected: {claim.rejection_reason}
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
                          >
                            {eid}
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            </details>
          )}

          <div style={{ marginTop: 10, textAlign: "right" }}>
            <button type="button" className="link-btn" onClick={onSwitchToResearch}>
              Open full Research workstation →
            </button>
          </div>
        </div>
      ) : (
        <>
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
                    <div className="kv-label">Decision status</div>
                    <div className="kv-val">{dossier?.decision_status ?? "loading"}</div>
                  </div>
                  <div className="kv-card">
                    <div className="kv-label">Model agreement</div>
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
                    <div className="kv-label">Mean entropy</div>
                    <div className="kv-val">{unit.ai_layers.mean_predictive_entropy.toFixed(3)}</div>
                  </div>
                </div>

                <div className="guard-note">
                  <strong>Temporal separation:</strong> S2 obs cutoff{" "}
                  <code>{unit.ai_layers.observation_cutoff_date}</code> · Evidence available{" "}
                  <code>{unit.ai_layers.available_at.slice(0, 10)}</code> · Active view:{" "}
                  <code>{cutoffMode === "full_2019" ? "Full 2019" : "As-Of 2019-06-30"}</code>
                </div>

                <div className="guard-note">
                  <strong>M3 LORO status:</strong> <code>unevaluated_in_m3</code> —{" "}
                  {index.scientific_disclaimers.loro_status}
                </div>

                <div className="guard-note">
                  <strong>Footprint ({unit.native_crs}):</strong> centroid{" "}
                  <code>
                    ({unit.epsg2154_centroid[0]}, {unit.epsg2154_centroid[1]})
                  </code>{" "}
                  → WGS84{" "}
                  <code>
                    ({unit.wgs84_centroid[1].toFixed(4)}°N, {unit.wgs84_centroid[0].toFixed(4)}°E)
                  </code>
                  . Official 1.28 km patch footprint (not cadastral parcel boundaries).
                </div>
              </>
            )}

            {tab === "dossier" && dossier && (
              <>
                <div className="guard-note">
                  <strong>Dossier</strong> <code>{dossier.dossier_id}</code> · Citations:{" "}
                  <strong>{(dossier.validation.citation_completeness * 100).toFixed(0)}%</strong> ·
                  Traceability:{" "}
                  <strong>{(dossier.validation.claim_traceability * 100).toFixed(0)}%</strong> ·
                  Rejected: <strong>{dossier.validation.rejected_hypotheses}</strong>
                </div>

                {citedItem && (
                  <div className="cite-detail" role="region" aria-label="Selected Citation Record">
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                      <strong style={{ fontFamily: "var(--font-mono)" }}>{citedItem.evidence_id}</strong>
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() => setSelectedEvidenceId(null)}
                      >
                        ✕
                      </button>
                    </div>
                    <div>
                      Layer: <code>{citedItem.provenance_layer}</code> · Table:{" "}
                      <code>{citedItem.source_table}</code> · Date: <code>{citedItem.timestamp}</code>
                    </div>
                    <div style={{ marginTop: 3 }}>{citedItem.summary}</div>
                  </div>
                )}

                {dossier.claims.map((claim) => {
                  const meta = categoryMeta(claim.category);
                  return (
                    <div
                      key={claim.claim_id}
                      className={`claim-card ${claim.is_rejected ? "rejected" : ""}`}
                    >
                      <div className="claim-head">
                        <span className={`badge ${meta.rejected ? "badge-rej" : ""}`}>
                          <span className="prov-dot" style={{ background: meta.dot }} />
                          {meta.label}
                        </span>
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--ink-muted)" }}>
                          {claim.claim_id}
                        </span>
                      </div>
                      <p className="claim-text">{claim.statement}</p>
                      {claim.rejection_reason && (
                        <p style={{ fontSize: 11.5, color: "#991b1b", margin: "0 0 5px" }}>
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
                            title="Inspect DuckDB evidence record"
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
                  <strong>Ground-truth exclusion:</strong>{" "}
                  {index.scientific_disclaimers.ground_truth_policy}
                </div>
                <div className="guard-note">
                  <strong>Historical reconstruction vs. forecast:</strong>{" "}
                  {index.scientific_disclaimers.historical_reconstruction}
                </div>
                <div className="guard-note">
                  <strong>Sensitivity range vs. CI:</strong>{" "}
                  {index.scientific_disclaimers.sensitivity_not_ci}
                </div>
                <div className="guard-note">
                  <strong>Simulation scope (1/20 units):</strong>{" "}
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
        </>
      )}
    </aside>
  );
}
