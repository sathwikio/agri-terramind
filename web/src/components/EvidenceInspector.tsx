import { useState } from "react";
import type { CutoffMode, EvidenceDossier, TwinIndex, TwinUnit, ViewMode } from "../types";

interface EvidenceInspectorProps {
  open: boolean;
  onToggleOpen: () => void;
  viewMode: ViewMode;
  onSwitchToResearch: () => void;
  index: TwinIndex;
  unit: TwinUnit;
  dossier: EvidenceDossier | null;
  cutoffMode: CutoffMode;
  releaseBackend: string;
}

type InspectorTab = "overview" | "dossier" | "limits";

function categoryMeta(cat: string): { dot: string; label: string; rejected?: boolean } {
  if (cat === "observed_fact") return { dot: "var(--dot-obs)", label: "Observed" };
  if (cat === "ai_estimate") return { dot: "var(--dot-ai)", label: "AI-Estimated" };
  if (cat === "simulated_output") return { dot: "var(--dot-sim)", label: "Simulated" };
  if (cat === "unsupported_hypothesis")
    return { dot: "var(--dot-rej)", label: "Rejected claim", rejected: true };
  return { dot: "var(--dot-drv)", label: "Derived" };
}

function humanDecisionStatus(status: string | undefined): string {
  if (!status) return "Loading";
  if (status === "accepted_with_caveats") return "Accepted with caveats";
  if (status === "abstained") return "Abstained (high uncertainty)";
  if (status === "insufficient_evidence") return "Insufficient evidence";
  return status;
}

export function EvidenceInspector({
  open,
  onToggleOpen,
  viewMode,
  onSwitchToResearch,
  index,
  unit,
  dossier,
  cutoffMode,
  releaseBackend,
}: EvidenceInspectorProps) {
  // Research mode defaults to Overview (prioritizing findings over internal claim IDs)
  const [tab, setTab] = useState<InspectorTab>("overview");
  const [selectedEvidenceId, setSelectedEvidenceId] = useState<string | null>(null);

  const isResearch = viewMode === "research";

  if (!open) {
    return (
      <aside className="inspector-panel collapsed">
        <div className="panel-header">
          <span>{isResearch ? "Evidence" : "Summary"}</span>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleOpen}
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

  // Extract top AI crop statement for headline finding
  const aiClaim = dossier?.claims.find((c) => c.category === "ai_estimate");

  return (
    <aside className="inspector-panel" aria-label="Evidence Inspector">
      <div className="panel-header">
        <span>{isResearch ? `Evidence · ${unit.unit_id}` : "What does the evidence tell us?"}</span>
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleOpen}
          aria-label="Collapse evidence inspector"
        >
          –
        </button>
      </div>

      {!isResearch ? (
        <div className="panel-scroll">
          {/* Main finding first */}
          <div className="finding-block">
            <h2 className="finding-headline">
              {unit.has_simulation
                ? "Alsace maize & village study area (1.28 km)"
                : `${unit.region_name} (${unit.unit_id})`}
            </h2>
            <p className="finding-sub">
              {obsFrames.length} cloud-screened Sentinel-2 satellite dates observed
              {peakNdvi != null ? ` (peak greenness NDVI ${peakNdvi.toFixed(2)})` : ""}. Missing
              dates are never filled in with synthetic imagery.
            </p>
          </div>

          {/* Separate statistics: Model Agreement vs. Unclassified/Abstained */}
          <div className="stat-row">
            <div className="stat-item">
              <span className="stat-label">AI model agreement</span>
              <span className="stat-value">
                {(unit.ai_layers.agreement_rate * 100).toFixed(1)}%
              </span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Unclassified (abstained)</span>
              <span className="stat-value">
                {(unit.ai_layers.abstention_rate * 100).toFixed(1)}%
              </span>
            </div>
          </div>

          <div className="finding-block">
            <p className="finding-sub">
              <span className="prov-dot" style={{ background: "var(--dot-ai)", marginRight: 6 }} />
              <strong>AI crop estimate:</strong> LightGBM and TerraMind are compared at every 10 m
              pixel. Hatched gray marks unclassified pixels where the system abstains rather than
              guessing.
            </p>
            <p className="finding-limit">
              <strong>Limit:</strong> Agreement between two AI models measures consistency, not
              verified ground accuracy. Ground-truth labels are excluded.
            </p>
          </div>

          <div className="finding-block">
            <p className="finding-sub">
              <span className="prov-dot" style={{ background: "var(--dot-sim)", marginRight: 6 }} />
              <strong>2019 what-if crop model:</strong>{" "}
              {unit.has_simulation && cutoffMode === "full_2019" ? (
                <>
                  Simulated dry grain yield spans <strong>8.6–11.5 t/ha</strong> across four
                  planting-date and soil scenarios (expand the bottom bar to compare curves).
                </>
              ) : cutoffMode === "midseason_2019_06_30" ? (
                <>
                  Hidden under the June 30, 2019 cutoff so no future weather leaks into past
                  analysis.
                </>
              ) : (
                <>
                  Simulations were run only for Alsace <code>patch_40393</code>. This location
                  shows satellite and AI evidence only.
                </>
              )}
            </p>
            {unit.has_simulation && cutoffMode === "full_2019" && (
              <p className="finding-limit">
                <strong>Limit:</strong> Uncalibrated historical 2019 reconstruction under assumed
                soil and gridded weather — not measured harvest yield, a forecast, or a confidence
                interval.
              </p>
            )}
          </div>

          <div className="finding-block">
            <p className="finding-limit" style={{ marginTop: 0 }}>
              <strong>What satellite data cannot prove:</strong> Disease, nutrient deficiency,
              drought stress, certified harvest yield, or legal field boundaries ({rejectedCount}{" "}
              unsupported claims automatically rejected).
            </p>
          </div>

          {dossier && (
            <details className="disclosure">
              <summary>Supporting evidence &amp; {rejectedCount} rejected claims</summary>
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
                      className={`claim-row ${claim.is_rejected ? "rejected" : ""}`}
                    >
                      <div className="claim-head">
                        <span className={`badge ${meta.rejected ? "badge-rej" : ""}`}>
                          <span className="prov-dot" style={{ background: meta.dot }} />
                          {meta.label}
                        </span>
                      </div>
                      <p className="claim-text">{claim.statement}</p>
                      {claim.rejection_reason && (
                        <p className="finding-limit" style={{ color: "#991b1b" }}>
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

          <div style={{ marginTop: 10 }}>
            <button type="button" className="link-btn" onClick={onSwitchToResearch}>
              Switch to Research mode for full technical details →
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
              Limits
            </button>
          </div>

          <div className="panel-scroll">
            {tab === "overview" && (
              <>
                <div className="finding-block">
                  <div className="finding-headline">{humanDecisionStatus(dossier?.decision_status)}</div>
                  <p className="finding-sub">
                    {aiClaim?.statement ?? "Loading System 1 & System 2 synthesis..."}
                  </p>
                  <p className="finding-limit">
                    Model agreement measures LightGBM/TerraMind consistency, not ground-truth
                    accuracy. M3 regional generalization (LORO): <strong>Unevaluated</strong>.
                  </p>
                </div>

                <div className="stat-row">
                  <div className="stat-item">
                    <span className="stat-label">Model agreement</span>
                    <span className="stat-value">
                      {(unit.ai_layers.agreement_rate * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Abstained [255]</span>
                    <span className="stat-value">
                      {(unit.ai_layers.abstention_rate * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Mean JSD</span>
                    <span className="stat-value">
                      {unit.ai_layers.mean_js_divergence.toFixed(3)} nats
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Mean entropy</span>
                    <span className="stat-value">
                      {unit.ai_layers.mean_predictive_entropy.toFixed(3)} nats
                    </span>
                  </div>
                </div>

                <div className="finding-block">
                  <p className="finding-sub">
                    <strong>Temporal provenance:</strong> Obs cutoff{" "}
                    <code>{unit.ai_layers.observation_cutoff_date}</code> · Available{" "}
                    <code>{unit.ai_layers.available_at.slice(0, 10)}</code> · Backend{" "}
                    <code>{releaseBackend}</code>
                  </p>
                  <p className="finding-limit">
                    <strong>Footprint ({unit.native_crs}):</strong> centroid{" "}
                    <code>
                      ({unit.epsg2154_centroid[0].toLocaleString()}, {unit.epsg2154_centroid[1].toLocaleString()})
                    </code>{" "}
                    → WGS84{" "}
                    <code>
                      ({unit.wgs84_centroid[1].toFixed(4)}°N, {unit.wgs84_centroid[0].toFixed(4)}°E)
                    </code>
                    . Official 1.28 km patch footprint (not parcel boundaries).
                  </p>
                </div>
              </>
            )}

            {tab === "dossier" && dossier && (
              <>
                <div className="finding-block">
                  <p className="finding-sub">
                    Citations: <strong>{(dossier.validation.citation_completeness * 100).toFixed(0)}%</strong> ·
                    Traceability: <strong>{(dossier.validation.claim_traceability * 100).toFixed(0)}%</strong> ·
                    Rejected hypotheses: <strong>{dossier.validation.rejected_hypotheses}</strong>
                  </p>
                  <p className="finding-limit" style={{ fontFamily: "var(--font-mono)" }}>
                    Dossier ID: {dossier.dossier_id}
                  </p>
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
                      className={`claim-row ${claim.is_rejected ? "rejected" : ""}`}
                    >
                      <div className="claim-head">
                        <span className={`badge ${meta.rejected ? "badge-rej" : ""}`}>
                          <span className="prov-dot" style={{ background: meta.dot }} />
                          {meta.label}
                        </span>
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--ink-muted)" }}>
                          {claim.claim_id}
                        </span>
                      </div>
                      <p className="claim-text">{claim.statement}</p>
                      {claim.rejection_reason && (
                        <p className="finding-limit" style={{ color: "#991b1b" }}>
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
                <div className="finding-block">
                  <p className="finding-sub">
                    <strong>Ground-truth exclusion:</strong>{" "}
                    {index.scientific_disclaimers.ground_truth_policy}
                  </p>
                </div>
                <div className="finding-block">
                  <p className="finding-sub">
                    <strong>Historical reconstruction vs. forecast:</strong>{" "}
                    {index.scientific_disclaimers.historical_reconstruction}
                  </p>
                </div>
                <div className="finding-block">
                  <p className="finding-sub">
                    <strong>Sensitivity range vs. CI:</strong>{" "}
                    {index.scientific_disclaimers.sensitivity_not_ci}
                  </p>
                </div>
                <div className="finding-block">
                  <p className="finding-sub">
                    <strong>Simulation scope (1/20 units):</strong>{" "}
                    {index.scientific_disclaimers.simulation_scope}
                  </p>
                </div>
                {dossier && (
                  <div className="finding-block">
                    <p className="finding-limit">{dossier.uncertainty.calibration_note}</p>
                    <p className="finding-limit">{dossier.uncertainty.ci_misuse_guard_note}</p>
                  </div>
                )}
              </>
            )}
          </div>
        </>
      )}
    </aside>
  );
}
