import { useState } from "react";
import type { CutoffMode, ObservedFrame, TwinUnit, WofostTrajectoryFile } from "../types";

interface TimelineSimDrawerProps {
  unit: TwinUnit;
  visibleFrames: ObservedFrame[];
  activeFrameIndex: number;
  onSelectFrame: (idx: number) => void;
  cutoffMode: CutoffMode;
  trajectories: Record<string, WofostTrajectoryFile>;
  selectedScenarioId: string;
  onSelectScenario: (id: string) => void;
}

const SCENARIO_META: Record<string, { label: string; color: string }> = {
  potential_baseline: { label: "Potential (Apr 20)", color: "#1d4ed8" },
  water_limited_reference: { label: "WLP Ref EC3 (Apr 20)", color: "#0f766e" },
  sowing_date_sensitivity_late: { label: "Sowing +15d (May 5)", color: "#d97706" },
  soil_sensitivity_sandy_loam: { label: "Soil+WAV EC2 (Apr 20)", color: "#dc2626" },
};

function buildPolyline(
  points: { day: string; value: number | null }[],
  minDayMs: number,
  maxDayMs: number,
  maxVal: number,
  w: number,
  h: number
): string {
  const spanMs = Math.max(maxDayMs - minDayMs, 1);
  const coords: string[] = [];
  for (const pt of points) {
    if (pt.value === null || !Number.isFinite(pt.value)) continue;
    const ms = Date.parse(pt.day);
    const x = 6 + ((ms - minDayMs) / spanMs) * (w - 12);
    const y = h - 10 - (Math.max(0, pt.value) / Math.max(maxVal, 1e-6)) * (h - 18);
    coords.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return coords.join(" ");
}

export function TimelineSimDrawer({
  unit,
  visibleFrames,
  activeFrameIndex,
  onSelectFrame,
  cutoffMode,
  trajectories,
  selectedScenarioId,
  onSelectScenario,
}: TimelineSimDrawerProps) {
  const [collapsed, setCollapsed] = useState(false);

  const showSim = unit.has_simulation && cutoffMode === "full_2019";
  const trajList = Object.values(trajectories);
  const minMs = Date.parse("2019-04-01");
  const maxMs = Date.parse("2019-09-20");

  return (
    <section
      className={`bottom-drawer ${collapsed ? "collapsed" : ""}`}
      aria-label="Historical Timeline and WOFOST 7.2 Simulation"
    >
      <div className="timeline-strip">
        <div className="date-ticks">
          <span
            style={{
              fontSize: 11,
              fontWeight: 650,
              color: "#57606a",
              marginRight: 4,
              textTransform: "uppercase",
              letterSpacing: "0.04em",
            }}
          >
            S2 Exact Dates ({visibleFrames.length}):
          </span>
          {visibleFrames.map((f, idx) => (
            <button
              key={f.observation_id}
              type="button"
              className={`date-tick ${idx === activeFrameIndex ? "active" : ""}`}
              onClick={() => onSelectFrame(idx)}
              title={`Exact Sentinel-2 acquisition ${f.acquisition_date} (shift=${f.displacement_days}d, no interpolation)`}
            >
              {f.acquisition_date}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {showSim ? (
            <span className="badge badge-sim">
              WOFOST 7.2 Historical 2019 (Uncalibrated — NOT Forecast/Harvest)
            </span>
          ) : (
            <span className="badge badge-obs">
              {cutoffMode === "midseason_2019_06_30"
                ? "As-Of 2019-06-30: Future 2019-12-31 Sims Hidden"
                : "No WOFOST Sim for this Unit (Alsace patch_40393 only)"}
            </span>
          )}
          <button
            type="button"
            className="icon-btn"
            onClick={() => setCollapsed(!collapsed)}
            aria-label={collapsed ? "Expand timeline drawer" : "Collapse timeline drawer"}
          >
            {collapsed ? "▲" : "▼"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <>
          {showSim && trajList.length > 0 ? (
            <div className="sim-body">
              <div className="sim-controls">
                <div style={{ fontSize: 10.5, fontWeight: 700, color: "#6d28d9" }}>
                  4 SCENARIOS (DETERMINISTIC SENSITIVITY — NOT CI)
                </div>
                {unit.simulations.map((sim) => {
                  const meta = SCENARIO_META[sim.scenario_id] ?? {
                    label: sim.scenario_id,
                    color: "#6d28d9",
                  };
                  const twso = sim.summary_variables.final_twso_kg_ha;
                  const tagp = sim.summary_variables.final_tagp_kg_ha;
                  return (
                    <button
                      key={sim.simulation_id}
                      type="button"
                      className={`scenario-row ${
                        selectedScenarioId === sim.scenario_id ? "active" : ""
                      }`}
                      onClick={() => onSelectScenario(sim.scenario_id)}
                    >
                      <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                        <span
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: 2,
                            background: meta.color,
                            display: "inline-block",
                          }}
                        />
                        <strong>{meta.label}</strong>
                      </span>
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5 }}>
                        {twso ? `${twso.toFixed(0)} / ${tagp?.toFixed(0) ?? "-"}` : "—"}
                      </span>
                    </button>
                  );
                })}
                <div style={{ fontSize: 10, color: "#57606a", fontFamily: "var(--font-mono)" }}>
                  Columns: TWSO / Above-Ground Dry Biomass TAGP (kg/ha)
                </div>
              </div>

              <div className="sim-charts">
                {/* Chart 1: Daily LAI + qualitative S2 NDVI markers */}
                <div className="chart-card">
                  <div className="chart-title">
                    <span>Canopy LAI (m²/m²)</span>
                    <span style={{ color: "#0f766e", fontWeight: 500 }}>+ S2 NDVI (qual.)</span>
                  </div>
                  <svg viewBox="0 0 260 120" width="100%" height="100%" aria-label="WOFOST LAI chart">
                    <line x1="6" y1="110" x2="254" y2="110" stroke="#e2e8f0" />
                    <line x1="6" y1="60" x2="254" y2="60" stroke="#f1f5f9" strokeDasharray="2 2" />
                    <text x="8" y="14" fontSize="8" fill="#64748b" fontFamily="monospace">6.0</text>
                    <text x="8" y="62" fontSize="8" fill="#64748b" fontFamily="monospace">3.0</text>
                    <text x="8" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Apr</text>
                    <text x="122" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Jun</text>
                    <text x="234" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Sep</text>
                    {trajList.map((t) => (
                      <polyline
                        key={t.scenario_id}
                        fill="none"
                        stroke={SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9"}
                        strokeWidth={t.scenario_id === selectedScenarioId ? 2.4 : 1.2}
                        opacity={t.scenario_id === selectedScenarioId ? 1 : 0.5}
                        points={buildPolyline(
                          t.daily_trajectory.map((d) => ({ day: d.day, value: d.LAI })),
                          minMs,
                          maxMs,
                          6.2,
                          260,
                          120
                        )}
                      />
                    ))}
                    {visibleFrames
                      .filter((f) => f.acquisition_date >= "2019-04-01" && f.ndvi_mean != null)
                      .map((f) => {
                        const x = 6 + ((Date.parse(f.acquisition_date) - minMs) / (maxMs - minMs)) * 248;
                        const y = 110 - ((f.ndvi_mean ?? 0) / 0.9) * 102;
                        return (
                          <circle
                            key={f.observation_id}
                            cx={x}
                            cy={y}
                            r={3.2}
                            fill="#0f766e"
                            stroke="#ffffff"
                            strokeWidth={1}
                          />
                        );
                      })}
                  </svg>
                </div>

                {/* Chart 2: Storage Organ TWSO & Above-Ground Dry Biomass TAGP */}
                <div className="chart-card">
                  <div className="chart-title">
                    <span>TWSO (solid) &amp; TAGP (dashed)</span>
                    <span style={{ fontFamily: "var(--font-mono)", fontWeight: 500 }}>kg/ha</span>
                  </div>
                  <svg viewBox="0 0 260 120" width="100%" height="100%" aria-label="WOFOST TWSO and TAGP chart">
                    <line x1="6" y1="110" x2="254" y2="110" stroke="#e2e8f0" />
                    <line x1="6" y1="60" x2="254" y2="60" stroke="#f1f5f9" strokeDasharray="2 2" />
                    <text x="8" y="14" fontSize="8" fill="#64748b" fontFamily="monospace">24k</text>
                    <text x="8" y="62" fontSize="8" fill="#64748b" fontFamily="monospace">12k</text>
                    <text x="8" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Apr</text>
                    <text x="122" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Jun</text>
                    <text x="234" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Sep</text>
                    {trajList.map((t) => {
                      const color = SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9";
                      const isSel = t.scenario_id === selectedScenarioId;
                      return (
                        <g key={t.scenario_id}>
                          <polyline
                            fill="none"
                            stroke={color}
                            strokeWidth={isSel ? 2.3 : 1.1}
                            opacity={isSel ? 1 : 0.45}
                            points={buildPolyline(
                              t.daily_trajectory.map((d) => ({ day: d.day, value: d.TWSO })),
                              minMs,
                              maxMs,
                              24000,
                              260,
                              120
                            )}
                          />
                          {isSel && (
                            <polyline
                              fill="none"
                              stroke={color}
                              strokeWidth={1.6}
                              strokeDasharray="4 3"
                              points={buildPolyline(
                                t.daily_trajectory.map((d) => ({ day: d.day, value: d.TAGP })),
                                minMs,
                                maxMs,
                                24000,
                                260,
                                120
                              )}
                            />
                          )}
                        </g>
                      );
                    })}
                  </svg>
                </div>

                {/* Chart 3: Water-Limited Rootzone Soil Moisture (Potential Mode Omitted!) */}
                <div className="chart-card">
                  <div className="chart-title">
                    <span>Rootzone SM (Water-Limited Only)</span>
                    <span style={{ color: "#57606a", fontWeight: 500 }}>Potential SM omitted</span>
                  </div>
                  <svg viewBox="0 0 260 120" width="100%" height="100%" aria-label="WOFOST water-limited soil moisture chart">
                    <line x1="6" y1="110" x2="254" y2="110" stroke="#e2e8f0" />
                    <line x1="6" y1="28.4" x2="254" y2="28.4" stroke="#0f766e" strokeOpacity="0.35" strokeDasharray="3 2" />
                    <line x1="6" y1="76.0" x2="254" y2="76.0" stroke="#0f766e" strokeOpacity="0.35" strokeDasharray="1 2" />
                    <text x="172" y="24" fontSize="7.5" fill="#0f766e" fontFamily="monospace">EC3 SMFCF 0.36</text>
                    <text x="178" y="92" fontSize="7.5" fill="#0f766e" fontFamily="monospace">EC3 SMW 0.15</text>
                    <text x="8" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Apr</text>
                    <text x="122" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Jun</text>
                    <text x="234" y="108" fontSize="8" fill="#64748b" fontFamily="monospace">Sep</text>
                    {trajList
                      .filter((t) => t.mode === "water_limited")
                      .map((t) => (
                        <polyline
                          key={t.scenario_id}
                          fill="none"
                          stroke={SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9"}
                          strokeWidth={t.scenario_id === selectedScenarioId ? 2.4 : 1.2}
                          opacity={t.scenario_id === selectedScenarioId ? 1 : 0.55}
                          points={buildPolyline(
                            t.daily_trajectory.map((d) => ({ day: d.day, value: d.SM })),
                            minMs,
                            maxMs,
                            0.45,
                            260,
                            120
                          )}
                        />
                      ))}
                  </svg>
                </div>
              </div>
            </div>
          ) : (
            <div className="empty-sim">
              <div>
                <strong>
                  {cutoffMode === "midseason_2019_06_30"
                    ? "Causal Historical Cutoff Active (As-Of 2019-06-30)"
                    : `No Physical WOFOST Simulation Available for ${unit.unit_id}`}
                </strong>
              </div>
              <div style={{ fontSize: 12 }}>
                {cutoffMode === "midseason_2019_06_30"
                  ? "WOFOST 7.2 historical reconstructions require full 2019 weather forcing (forcing_observation_cutoff_date = 2019-12-31) and became available on 2026-12-13. Switch to 'Full 2019' to inspect all four Alsace scenarios."
                  : "M4 physical simulation scope covers Alsace grain maize (patch_40393, 2019, 4 scenarios). This spatial unit provides verified Observed Sentinel-2 imagery, Observed-Derived NDVI, AI-Estimated perception/uncertainty rasters, and a full System 2 evidence dossier."}
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
