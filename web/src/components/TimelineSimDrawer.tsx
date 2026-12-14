import { shouldShowSimulations } from "../guards";
import type {
  CutoffMode,
  ObservedFrame,
  TwinUnit,
  ViewMode,
  WofostTrajectoryFile,
} from "../types";

interface TimelineSimDrawerProps {
  expanded: boolean;
  onToggleExpanded: () => void;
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
    color: "#0f766e",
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
    year: "numeric",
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
  const plotH = h - 30;
  const coords: string[] = [];
  for (const pt of points) {
    if (pt.value === null || !Number.isFinite(pt.value)) continue;
    const ms = Date.parse(pt.day);
    const x = padLeft + ((ms - minDayMs) / spanMs) * plotW;
    const y = h - 18 - (Math.max(0, pt.value) / Math.max(maxVal, 1e-6)) * plotH;
    coords.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return coords.join(" ");
}

export function TimelineSimDrawer({
  expanded,
  onToggleExpanded,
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
  const isResearch = viewMode === "research";
  const showSim = shouldShowSimulations(unit, cutoffMode);
  const trajList = Object.values(trajectories);
  // Collapse empty simulation space automatically when no simulation is available
  const isExpanded = expanded && showSim && trajList.length > 0;
  const minMs = Date.parse("2019-04-01");
  const maxMs = Date.parse("2019-09-20");

  return (
    <section
      className={`bottom-drawer ${isExpanded ? "expanded" : ""}`}
      aria-label="Satellite Dates and Crop Growth Scenarios"
    >
      <div className="timeline-strip">
        <div className="date-ticks">
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)", marginRight: 4 }}>
            {isResearch ? `Observed S2 dates (${visibleFrames.length}):` : "Satellite dates:"}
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
          {showSim ? (
            <button
              type="button"
              className="sim-toggle-btn"
              onClick={onToggleExpanded}
              aria-expanded={isExpanded}
            >
              <span className="prov-dot" style={{ background: "var(--dot-sim)" }} />
              <span>
                {isResearch
                  ? isExpanded
                    ? "Hide WOFOST 2019 charts"
                    : "WOFOST 2019 charts (4 scenarios)"
                  : isExpanded
                    ? "Hide 2019 what-if charts"
                    : "Explore 2019 what-if scenarios"}
              </span>
              <span>{isExpanded ? "▾" : "▴"}</span>
            </button>
          ) : (
            <span className="badge">
              <span className="prov-dot" style={{ background: "var(--dot-obs)" }} />
              {cutoffMode === "midseason_2019_06_30"
                ? "Jun 30 cutoff active: 2019 simulations hidden"
                : "No crop simulation for this unit (Alsace patch_40393 only)"}
            </span>
          )}
        </div>
      </div>

      {isExpanded && (
        <div className="sim-body">
          <div className="sim-controls">
            <div style={{ fontSize: 12, fontWeight: 600, color: "var(--ink)" }}>
              {isResearch
                ? "WOFOST 7.2 scenarios (Apr–Sep 2019)"
                : "2019 maize what-if scenarios"}
            </div>
            <div style={{ fontSize: 11, color: "var(--ink-muted)", marginBottom: 2 }}>
              Uncalibrated historical reconstruction — deterministic range, not a forecast or CI.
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
                        width: 9,
                        height: 9,
                        borderRadius: 2,
                        background: meta.color,
                        display: "inline-block",
                      }}
                    />
                    <span>{isResearch ? meta.researchLabel : meta.explorerLabel}</span>
                  </span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5 }}>
                    {isResearch
                      ? `G ${twso ? Math.round(twso).toLocaleString() : "-"} · B ${
                          tagp ? Math.round(tagp).toLocaleString() : "-"
                        }`
                      : twso
                        ? `${(twso / 1000).toFixed(1)} t/ha`
                        : "—"}
                  </span>
                </button>
              );
            })}
            <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>
              {isResearch
                ? "G = Grain (TWSO) · B = Above-Ground Dry Biomass (TAGP), kg/ha"
                : "Simulated dry grain yield (metric tons / hectare)"}
            </div>
          </div>

          <div className="sim-charts">
            {/* Chart 1: Dual-Axis LAI (left 0-6 m²/m²) & Observed S2 NDVI (right 0-0.9) */}
            <div className="chart-panel">
              <div className="chart-head">
                <span className="chart-title">
                  {isResearch ? "Canopy LAI (L) & S2 NDVI (R)" : "Leaf growth & greenness"}
                </span>
                <span className="chart-sub" style={{ color: "var(--dot-drv)" }}>
                  ● S2 NDVI (right)
                </span>
              </div>
              <svg viewBox="0 0 320 172" width="100%" height="100%" aria-label="Dual-axis LAI and NDVI chart">
                <line x1="30" y1="12" x2="30" y2="154" stroke="#cbd5e1" />
                <line x1="286" y1="12" x2="286" y2="154" stroke="#99f6e4" />
                <line x1="30" y1="154" x2="286" y2="154" stroke="#e2e8f0" />
                <line x1="30" y1="83" x2="286" y2="83" stroke="#f1f5f9" strokeDasharray="3 2" />
                {/* Left Y: LAI m2/m2 */}
                <text x="2" y="16" fontSize="11" fill="#3f3830" fontFamily="monospace">6.0</text>
                <text x="2" y="86" fontSize="11" fill="#3f3830" fontFamily="monospace">3.0</text>
                <text x="10" y="156" fontSize="11" fill="#3f3830" fontFamily="monospace">0</text>
                {/* Right Y: NDVI */}
                <text x="289" y="16" fontSize="11" fill="#0f766e" fontFamily="monospace">0.9</text>
                <text x="289" y="86" fontSize="11" fill="#0f766e" fontFamily="monospace">.45</text>
                <text x="289" y="156" fontSize="11" fill="#0f766e" fontFamily="monospace">0.0</text>
                {/* X axis: 2019 simulation window */}
                <text x="32" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Apr 19</text>
                <text x="140" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Jun 19</text>
                <text x="248" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Sep 19</text>

                {trajList.map((t) => (
                  <polyline
                    key={t.scenario_id}
                    fill="none"
                    stroke={SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9"}
                    strokeWidth={t.scenario_id === selectedScenarioId ? 2.6 : 1.5}
                    opacity={t.scenario_id === selectedScenarioId ? 1 : 0.72}
                    points={buildPolyline(
                      t.daily_trajectory.map((d) => ({ day: d.day, value: d.LAI })),
                      minMs,
                      maxMs,
                      6.0,
                      30,
                      34,
                      320,
                      172
                    )}
                  />
                ))}
                {visibleFrames
                  .filter((f) => f.acquisition_date >= "2019-04-01" && f.ndvi_mean != null)
                  .map((f) => {
                    const x = 30 + ((Date.parse(f.acquisition_date) - minMs) / (maxMs - minMs)) * 256;
                    const y = 154 - ((f.ndvi_mean ?? 0) / 0.9) * 142;
                    return (
                      <circle
                        key={f.observation_id}
                        cx={x}
                        cy={y}
                        r={4.2}
                        fill="#0f766e"
                        stroke="#ffffff"
                        strokeWidth={1.3}
                      />
                    );
                  })}
              </svg>
            </div>

            {/* Chart 2: Grain Yield (TWSO, solid) & Above-Ground Dry Biomass (TAGP, dashed) */}
            <div className="chart-panel">
              <div className="chart-head">
                <span className="chart-title">
                  {isResearch ? "TWSO & TAGP (kg/ha)" : "Simulated dry grain yield"}
                </span>
                <span className="chart-sub">― grain · ╌ biomass</span>
              </div>
              <svg viewBox="0 0 320 172" width="100%" height="100%" aria-label="Simulated grain yield and above-ground biomass chart">
                <line x1="34" y1="12" x2="34" y2="154" stroke="#cbd5e1" />
                <line x1="34" y1="154" x2="310" y2="154" stroke="#e2e8f0" />
                <line x1="34" y1="83" x2="310" y2="83" stroke="#f1f5f9" strokeDasharray="3 2" />
                <text x="2" y="16" fontSize="11" fill="#3f3830" fontFamily="monospace">24k</text>
                <text x="2" y="86" fontSize="11" fill="#3f3830" fontFamily="monospace">12k</text>
                <text x="14" y="156" fontSize="11" fill="#3f3830" fontFamily="monospace">0</text>
                <text x="36" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Apr 19</text>
                <text x="156" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Jun 19</text>
                <text x="270" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Sep 19</text>

                {trajList.map((t) => {
                  const color = SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9";
                  const isSel = t.scenario_id === selectedScenarioId;
                  return (
                    <g key={t.scenario_id}>
                      <polyline
                        fill="none"
                        stroke={color}
                        strokeWidth={isSel ? 2.6 : 1.5}
                        opacity={isSel ? 1 : 0.72}
                        points={buildPolyline(
                          t.daily_trajectory.map((d) => ({ day: d.day, value: d.TWSO })),
                          minMs,
                          maxMs,
                          24000,
                          34,
                          10,
                          320,
                          172
                        )}
                      />
                      {isSel && (
                        <polyline
                          fill="none"
                          stroke={color}
                          strokeWidth={1.8}
                          strokeDasharray="5 3"
                          points={buildPolyline(
                            t.daily_trajectory.map((d) => ({ day: d.day, value: d.TAGP })),
                            minMs,
                            maxMs,
                            24000,
                            34,
                            10,
                            320,
                            172
                          )}
                        />
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Chart 3: Rainfed Rootzone Soil Moisture (Potential Mode Omitted) */}
            <div className="chart-panel">
              <div className="chart-head">
                <span className="chart-title">
                  {isResearch ? "Rootzone SM (cm³/cm³)" : "Soil moisture (rainfed)"}
                </span>
                <span className="chart-sub">Ideal mode omitted</span>
              </div>
              <svg viewBox="0 0 320 172" width="100%" height="100%" aria-label="Rainfed soil moisture chart">
                <line x1="32" y1="12" x2="32" y2="154" stroke="#cbd5e1" />
                <line x1="32" y1="154" x2="310" y2="154" stroke="#e2e8f0" />
                <line x1="32" y1="40.4" x2="310" y2="40.4" stroke="#0f766e" strokeOpacity="0.4" strokeDasharray="4 2" />
                <line x1="32" y1="106.7" x2="310" y2="106.7" stroke="#0f766e" strokeOpacity="0.4" strokeDasharray="2 2" />
                <text x="2" y="16" fontSize="11" fill="#3f3830" fontFamily="monospace">.45</text>
                <text x="2" y="86" fontSize="11" fill="#3f3830" fontFamily="monospace">.22</text>
                <text x="12" y="156" fontSize="11" fill="#3f3830" fontFamily="monospace">0</text>
                <text x="184" y="35" fontSize="10.5" fill="#0f766e" fontFamily="monospace">
                  {isResearch ? "EC3 SMFCF 0.36" : "Field cap. 0.36"}
                </text>
                <text x="186" y="122" fontSize="10.5" fill="#0f766e" fontFamily="monospace">
                  {isResearch ? "EC3 SMW 0.15" : "Wilting pt 0.15"}
                </text>
                <text x="34" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Apr 19</text>
                <text x="156" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Jun 19</text>
                <text x="270" y="169" fontSize="10.5" fill="#564e44" fontFamily="monospace">Sep 19</text>

                {trajList
                  .filter((t) => t.mode === "water_limited")
                  .map((t) => (
                    <polyline
                      key={t.scenario_id}
                      fill="none"
                      stroke={SCENARIO_META[t.scenario_id]?.color ?? "#6d28d9"}
                      strokeWidth={t.scenario_id === selectedScenarioId ? 2.6 : 1.5}
                      opacity={t.scenario_id === selectedScenarioId ? 1 : 0.72}
                      points={buildPolyline(
                        t.daily_trajectory.map((d) => ({ day: d.day, value: d.SM })),
                        minMs,
                        maxMs,
                        0.45,
                        32,
                        10,
                        320,
                        172
                      )}
                    />
                  ))}
              </svg>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
