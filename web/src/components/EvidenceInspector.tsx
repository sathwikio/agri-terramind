import { useEffect, useState } from "react";
import { summarizeSettledEvidence } from "../guards";
import type { CutoffMode, EvidenceDossier, TwinIndex, TwinUnit, ViewMode } from "../types";

interface EvidenceInspectorProps {
  open: boolean;
  onToggleOpen: () => void;
  viewMode: ViewMode;
  onSwitchToResearch: () => void;
  index: TwinIndex;
  unit: TwinUnit;
  dossier: EvidenceDossier | null;
  dossierLoading: boolean;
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

export function EvidenceInspector({
  open,
  onToggleOpen,
  viewMode,
  onSwitchToResearch,
  index,
  unit,
  dossier,
  dossierLoading,
  cutoffMode,
  releaseBackend,
}: EvidenceInspectorProps) {
  // Research mode defaults to Overview (prioritizing findings over internal claim IDs)
  const [tab, setTab] = useState<InspectorTab>("overview");
  const [selectedEvidenceId, setSelectedEvidenceId] = useState<string | null>(null);

  // Clear selected citation when switching unit or cutoff so no stale citation card persists
  useEffect(() => {
    setSelectedEvidenceId(null);
  }, [unit.unit_id, cutoffMode]);

  const isResearch = viewMode === "research";
  const settled = summarizeSettledEvidence(unit, dossier, cutoffMode, dossierLoading);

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

          {/* Separate statistics: strictly scoped to active historical cutoff */}
          <div className="stat-row">
            <div className="stat-item">
              <span className="stat-label">AI model agreement</span>
              <span className="stat-value">
                {settled.agreementRate != null
                  ? `${(settled.agreementRate * 100).toFixed(1)}%`
                  : "N/A (post-cutoff)"}
              </span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Unclassified (abstained)</span>
              <span className="stat-value">
                {settled.abstentionRate != null
                  ? `${(settled.abstentionRate * 100).toFixed(1)}%`
                  : "N/A (post-cutoff)"}
              </span>
            </div>
          </div>

          <div className="finding-block">
            <p className="finding-sub">
              <span className="prov-dot" style={{ background: "var(--dot-ai)", marginRight: 6 }} />
              <strong>AI crop estimate:</strong>{" "}
              {settled.hasAiEvidenceForCutoff
                ? "LightGBM and TerraMind are compared at every 10 m pixel. Hatched gray marks unclassified pixels where the system abstains rather than guessing."
                : `No AI crop classification existed by June 30, 2019 (full-season classification requires observations through ${settled.fullSeasonAiCutoffDate}).`}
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
                  <div className="finding-headline">{settled.statusLabel}</div>
                  <p className="finding-sub">{settled.primaryStatement}</p>
                  <p className="finding-limit">
                    {settled.hasAiEvidenceForCutoff
                      ? "Model agreement measures LightGBM/TerraMind consistency, not ground-truth accuracy. M3 regional generalization (LORO): Unevaluated."
                      : `Strict historical isolation active (${settled.activeCutoffLabel}): full-season AI classification (${settled.fullSeasonAiCutoffDate}) and WOFOST simulations (2019-12-31) are excluded from this view.`}
                  </p>
                </div>

                <div className="stat-row">
                  <div className="stat-item">
                    <span className="stat-label">Model agreement</span>
                    <span className="stat-value">
                      {settled.agreementRate != null
                        ? `${(settled.agreementRate * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Abstained [255]</span>
                    <span className="stat-value">
                      {settled.abstentionRate != null
                        ? `${(settled.abstentionRate * 100).toFixed(1)}%`
                        : "N/A"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Mean JSD</span>
                    <span className="stat-value">
                      {settled.meanJsd != null ? `${settled.meanJsd.toFixed(3)} nats` : "N/A"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Mean entropy</span>
                    <span className="stat-value">
                      {settled.meanEntropy != null
                        ? `${settled.meanEntropy.toFixed(3)} nats`
                        : "N/A"}
                    </span>
                  </div>
                </div>

                <div className="finding-block">
                  <p className="finding-sub">
                    <strong>Active view cutoff:</strong> <code>{settled.activeCutoffLabel}</code> ·
                    Latest included S2 obs: <code>{settled.latestObservedDate ?? "None"}</code> ·
                    Backend <code>{releaseBackend}</code>
                  </p>
                  <p className="finding-limit">
                    {cutoffMode === "midseason_2019_06_30" ? (
                      <>
                        <strong>Excluded full-season artifacts:</strong> AI classification (
                        <code>{settled.fullSeasonAiCutoffDate}</code>) and WOFOST 2019 (
                        <code>2019-12-31</code>) are withheld under this cutoff.
                      </>
                    ) : (
                      <>
                        <strong>Full-season provenance:</strong> AI obs cutoff{" "}
                        <code>{settled.fullSeasonAiCutoffDate}</code> · Footprint ({unit.native_crs}
                        ) centroid{" "}
                        <code>
                          ({unit.epsg2154_centroid[0].toLocaleString()},{" "}
                          {unit.epsg2154_centroid[1].toLocaleString()})
                        </code>{" "}
                        (official 1.28 km patch footprint, not parcel boundaries).
                      </>
                    )}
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
