import { useState } from "react";
import { shouldShowSimulations } from "../guards";
import type {
  CutoffMode,
  ObservedFrame,
  TwinUnit,
  ViewMode,
  WofostTrajectoryFile,
} from "../types";

interface TimelineSimDrawerProps {
  viewMode: ViewMode;
  unit: TwinUnit;
  visibleFrames: ObservedFrame[];
  activeFrameIndex: number;
  onSelectFrame: (idx: number) => void;
  cutoffMode: CutoffMode;
  trajectories: Record<string, WofostTrajectoryFile>;
  selectedScenarioId: string;
  onSelectScenario: (id: string) => void;
}

const SCENARIO_META: Record<
  string,
  { researchLabel: string; explorerLabel: string; color: string }
> = {
  potential_baseline: {
    researchLabel: "Potential (Apr 20)",
    explorerLabel: "No water stress (ideal)",
    color: "#2563eb",
  },
  water_limited_reference: {
    researchLabel: "WLP Ref EC3 (Apr 20)",
    explorerLabel: "Typical loam soil",
    color: "#2d6a4f",
  },
  sowing_date_sensitivity_late: {
    researchLabel: "Sowing +15d (May 5)",
    explorerLabel: "Planted 15 days later",
    color: "#d97706",
  },
  soil_sensitivity_sandy_loam: {
    researchLabel: "Soil+WAV EC2 (Apr 20)",
    explorerLabel: "Lighter sandy soil",
    color: "#dc2626",
  },
};

function formatHumanDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`);
  return d.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "2-digit",
    timeZone: "UTC",
  });
}

function buildPolyline(
  points: { day: string; value: number | null }[],
  minDayMs: number,
  maxDayMs: number,
  maxVal: number,
  padLeft: number,
  padRight: number,
  w: number,
  h: number
): string {
  const spanMs = Math.max(maxDayMs - minDayMs, 1);
  const plotW = w - padLeft - padRight;
  const coords: string[] = [];
  for (const pt of points) {
    if (pt.value === null || !Number.isFinite(pt.value)) continue;
    const ms = Date.parse(pt.day);
    const x = padLeft + ((ms - minDayMs) / spanMs) * plotW;
    const y = h - 14 - (Math.max(0, pt.value) / Math.max(maxVal, 1e-6)) * (h - 24);
    coords.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return coords.join(" ");
}

export function TimelineSimDrawer({
  viewMode,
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

  const isResearch = viewMode === "research";
  const showSim = shouldShowSimulations(unit, cutoffMode);
  const trajList = Object.values(trajectories);
  const minMs = Date.parse("2019-04-01");
  const maxMs = Date.parse("2019-09-20");

  return (
    <section
      className={`bottom-drawer ${collapsed ? "collapsed" : ""}`}
      aria-label="Historical Timeline and Crop Growth Scenarios"
    >
      <div className="timeline-strip">
        <div className="date-ticks">
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)", marginRight: 4 }}>
            {isResearch ? `Exact S2 dates (${visibleFrames.length}):` : "Satellite dates:"}
          </span>
          {visibleFrames.map((f, idx) => (
            <button
              key={f.observation_id}
              type="button"
              className={`date-tick ${idx === activeFrameIndex ? "active" : ""}`}
              onClick={() => onSelectFrame(idx)}
              title={`Exact Sentinel-2 acquisition ${f.acquisition_date} (no synthetic interpolation)`}
            >
              {isResearch ? f.acquisition_date : formatHumanDate(f.acquisition_date)}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className="badge">
            <span
              className="prov-dot"
              style={{ background: showSim ? "var(--dot-sim)" : "var(--dot-obs)" }}
            />
            {showSim
              ? isResearch
                ? "WOFOST 7.2 Historical 2019 (Uncalibrated — NOT Forecast/Harvest)"
                : "2019 what-if crop model (not measured yield)"
              : cutoffMode === "midseason_2019_06_30"
                ? "Mid-season cutoff: future 2019 simulations hidden"
                : "No crop simulation for this area (Alsace patch_40393 only)"}
          </span>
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
                <div style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-secondary)" }}>
                  {isResearch
                    ? "WOFOST scenarios (sensitivity range, not CI)"
                    : "Explore what-if scenarios (2019 maize)"}
                </div>
                {unit.simulations.map((sim) => {
                  const meta = SCENARIO_META[sim.scenario_id] ?? {
                    researchLabel: sim.scenario_id,
                    explorerLabel: sim.scenario_id,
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
                      <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: 2,
                            background: meta.color,
                            display: "inline-block",
                          }}
                        />
                        <span>{isResearch ? meta.researchLabel : meta.explorerLabel}</span>
                      </span>
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                        {isResearch
                          ? `${twso?.toFixed(0) ?? "-"} / ${tagp?.toFixed(0) ?? "-"}`
                          : twso
                            ? `${(twso / 1000).toFixed(1)} t/ha`
                            : "—"}
                      </span>
                    </button>
                  );
                })}
                <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>
                  {isResearch
                    ? "TWSO / Above-Ground Dry Biomass TAGP (kg/ha)"
                    : "Simulated dry grain yield · deterministic sensitivity range"}
                </div>
              </div>

              <div className="sim-charts">
                {/* Chart 1: Dual-Axis LAI (left 0-6) & Qualitative S2 NDVI (right 0-0.9) */}
                <div className="chart-card">
                  <div className="chart-title">
                    <span>{isResearch ? "Canopy LAI (L) & S2 NDVI (R)" : "Leaf growth & greenness"}</span>
                    <span style={{ fontSize: 10, color: "var(--dot-drv)", fontWeight: 500 }}>
                      Dual scale (qual.)
                    </span>
                  </div>
                  <svg viewBox="0 0 264 124" width="100%" height="100%" aria-label="Dual-axis LAI and NDVI chart">
                    {/* Left LAI axis & Right NDVI axis */}
                    <line x1="24" y1="10" x2="24" y2="110" stroke="#cbd5e1" />
                    <line x1="240" y1="10" x2="240" y2="110" stroke="#99f6e4" />
                    <line x1="24" y1="110" x2="240" y2="110" stroke="#e2e8f0" />
                    <line x1="24" y1="60" x2="240" y2="60" stroke="#f1f5f9" strokeDasharray="2 2" />
                    {/* Left Y labels (LAI 0..6) */}
                    <text x="2" y="14" fontSize="8" fill="#5e554a" fontFamily="monospace">6.0</text>
                    <text x="2" y="63" fontSize="8" fill="#5e554a" fontFamily="monospace">3.0</text>
                    <text x="6" y="110" fontSize="8" fill="#5e554a" fontFamily="monospace">0</text>
                    {/* Right Y labels (NDVI 0..0.9) */}
                    <text x="243" y="14" fontSize="8" fill="#0f766e" fontFamily="monospace">0.9</text>
                    <text x="243" y="63" fontSize="8" fill="#0f766e" fontFamily="monospace">0.45</text>
                    <text x="243" y="110" fontSize="8" fill="#0f766e" fontFamily="monospace">0.0</text>
                    {/* X axis */}
                    <text x="26" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Apr</text>
                    <text x="124" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Jun</text>
                    <text x="220" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Sep</text>

                    {trajList.map((t) => (
                      <polyline
                        key={t.scenario_id}
                        fill="none"
                        stroke={SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9"}
                        strokeWidth={t.scenario_id === selectedScenarioId ? 2.3 : 1.2}
                        opacity={t.scenario_id === selectedScenarioId ? 1 : 0.45}
                        points={buildPolyline(
                          t.daily_trajectory.map((d) => ({ day: d.day, value: d.LAI })),
                          minMs,
                          maxMs,
                          6.0,
                          24,
                          24,
                          264,
                          124
                        )}
                      />
                    ))}
                    {visibleFrames
                      .filter((f) => f.acquisition_date >= "2019-04-01" && f.ndvi_mean != null)
                      .map((f) => {
                        const x = 24 + ((Date.parse(f.acquisition_date) - minMs) / (maxMs - minMs)) * 216;
                        const y = 110 - ((f.ndvi_mean ?? 0) / 0.9) * 100;
                        return (
                          <circle
                            key={f.observation_id}
                            cx={x}
                            cy={y}
                            r={3.4}
                            fill="#0f766e"
                            stroke="#ffffff"
                            strokeWidth={1.1}
                          />
                        );
                      })}
                  </svg>
                </div>

                {/* Chart 2: Simulated Dry Grain Yield (TWSO) & Above-Ground Dry Biomass (TAGP) */}
                <div className="chart-card">
                  <div className="chart-title">
                    <span>
                      {isResearch ? "TWSO (solid) & TAGP (dashed)" : "Simulated dry grain yield"}
                    </span>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--ink-muted)" }}>
                      kg/ha
                    </span>
                  </div>
                  <svg viewBox="0 0 264 124" width="100%" height="100%" aria-label="Simulated grain yield and biomass chart">
                    <line x1="26" y1="10" x2="26" y2="110" stroke="#cbd5e1" />
                    <line x1="26" y1="110" x2="254" y2="110" stroke="#e2e8f0" />
                    <line x1="26" y1="60" x2="254" y2="60" stroke="#f1f5f9" strokeDasharray="2 2" />
                    <text x="2" y="14" fontSize="8" fill="#5e554a" fontFamily="monospace">24k</text>
                    <text x="2" y="63" fontSize="8" fill="#5e554a" fontFamily="monospace">12k</text>
                    <text x="10" y="110" fontSize="8" fill="#5e554a" fontFamily="monospace">0</text>
                    <text x="28" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Apr</text>
                    <text x="130" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Jun</text>
                    <text x="234" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Sep</text>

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
                              26,
                              10,
                              264,
                              124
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
                                26,
                                10,
                                264,
                                124
                              )}
                            />
                          )}
                        </g>
                      );
                    })}
                  </svg>
                </div>

                {/* Chart 3: Soil Moisture (Water-Limited Only; Potential Mode Omitted) */}
                <div className="chart-card">
                  <div className="chart-title">
                    <span>{isResearch ? "Rootzone SM (WLP only)" : "Soil moisture (rainfed)"}</span>
                    <span style={{ fontSize: 10, color: "var(--ink-muted)", fontWeight: 500 }}>
                      Ideal mode omitted
                    </span>
                  </div>
                  <svg viewBox="0 0 264 124" width="100%" height="100%" aria-label="Rainfed rootzone soil moisture chart">
                    <line x1="26" y1="10" x2="26" y2="110" stroke="#cbd5e1" />
                    <line x1="26" y1="110" x2="254" y2="110" stroke="#e2e8f0" />
                    <line x1="26" y1="30" x2="254" y2="30" stroke="#2d6a4f" strokeOpacity="0.35" strokeDasharray="3 2" />
                    <line x1="26" y1="76.7" x2="254" y2="76.7" stroke="#2d6a4f" strokeOpacity="0.35" strokeDasharray="1 2" />
                    <text x="2" y="14" fontSize="8" fill="#5e554a" fontFamily="monospace">.45</text>
                    <text x="2" y="63" fontSize="8" fill="#5e554a" fontFamily="monospace">.22</text>
                    <text x="10" y="110" fontSize="8" fill="#5e554a" fontFamily="monospace">0</text>
                    <text x="164" y="26" fontSize="7.5" fill="#2d6a4f" fontFamily="monospace">
                      {isResearch ? "EC3 SMFCF 0.36" : "Field cap. 0.36"}
                    </text>
                    <text x="166" y="90" fontSize="7.5" fill="#2d6a4f" fontFamily="monospace">
                      {isResearch ? "EC3 SMW 0.15" : "Wilting pt 0.15"}
                    </text>
                    <text x="28" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Apr</text>
                    <text x="130" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Jun</text>
                    <text x="234" y="121" fontSize="8" fill="#766c60" fontFamily="monospace">Sep</text>

                    {trajList
                      .filter((t) => t.mode === "water_limited")
                      .map((t) => (
                        <polyline
                          key={t.scenario_id}
                          fill="none"
                          stroke={SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9"}
                          strokeWidth={t.scenario_id === selectedScenarioId ? 2.3 : 1.2}
                          opacity={t.scenario_id === selectedScenarioId ? 1 : 0.5}
                          points={buildPolyline(
                            t.daily_trajectory.map((d) => ({ day: d.day, value: d.SM })),
                            minMs,
                            maxMs,
                            0.45,
                            26,
                            10,
                            264,
                            124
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
                    ? "Mid-season historical view (June 30, 2019)"
                    : `No crop growth simulation available for ${unit.unit_id}`}
                </strong>
              </div>
              <div style={{ fontSize: 12.5 }}>
                {cutoffMode === "midseason_2019_06_30"
                  ? "Full-season 2019 crop simulations depend on weather through harvest (2019-12-31) and are hidden to prevent future-data leakage. Switch to 'Full 2019' to compare all four scenarios."
                  : "Physical crop simulations were run only for the Alsace grain-maize study area (patch_40393, 2019). This location provides verified Sentinel-2 imagery, NDVI greenness, AI crop estimates, uncertainty maps, and a cited evidence dossier."}
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
