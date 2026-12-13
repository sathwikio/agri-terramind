import type { CutoffMode, TwinUnit, ViewMode } from "../types";

interface TopNavBarProps {
  viewMode: ViewMode;
  onChangeViewMode: (mode: ViewMode) => void;
  units: TwinUnit[];
  selectedUnit: TwinUnit;
  onSelectUnit: (unitId: string) => void;
  cutoffMode: CutoffMode;
  onChangeCutoff: (mode: CutoffMode) => void;
  terrain3D: boolean;
  onToggleTerrain: () => void;
  onResetView: () => void;
  releaseBackend: string;
}

export function TopNavBar({
  viewMode,
  onChangeViewMode,
  units,
  selectedUnit,
  onSelectUnit,
  cutoffMode,
  onChangeCutoff,
  terrain3D,
  onToggleTerrain,
  onResetView,
  releaseBackend,
}: TopNavBarProps) {
  const isResearch = viewMode === "research";

  return (
    <header className="top-nav">
      <div className="nav-left">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
              <path d="M1.5 9.5L4.8 3.2L7.4 7L9.2 4.5L10.8 9.5H1.5Z" fill="currentColor" />
            </svg>
          </span>
          <span>Agri-TerraMind</span>
        </div>
        {isResearch && (
          <span className="version-pill" title="Verified scientific backend release">
            {releaseBackend}
          </span>
        )}
      </div>

      <div className="nav-center">
        <select
          id="unit-select"
          aria-label="Select study area"
          className="nav-select"
          value={selectedUnit.unit_id}
          onChange={(e) => onSelectUnit(e.target.value)}
        >
          {units.map((u) => (
            <option key={u.unit_id} value={u.unit_id}>
              {isResearch
                ? `${u.unit_id} — ${u.region_name}${u.has_simulation ? " [4 WOFOST Sims]" : " [Obs + AI]"}`
                : u.has_simulation
                  ? `${u.region_name} — Study Area (${u.unit_id}, What-If Model)`
                  : `${u.region_name} (${u.unit_id})`}
            </option>
          ))}
        </select>

        <div className="segmented accent-mode" role="group" aria-label="Presentation mode">
          <button
            type="button"
            className={viewMode === "explorer" ? "active" : ""}
            onClick={() => onChangeViewMode("explorer")}
            title="Plain-language view with guided explanations"
          >
            Explorer
          </button>
          <button
            type="button"
            className={viewMode === "research" ? "active" : ""}
            onClick={() => onChangeViewMode("research")}
            title="Full technical controls, scientific metrics, and raw evidence identifiers"
          >
            Research
          </button>
        </div>

        <div className="segmented" role="group" aria-label="Historical time cutoff">
          <button
            type="button"
            className={cutoffMode === "full_2019" ? "active" : ""}
            onClick={() => onChangeCutoff("full_2019")}
            title="Full 2019 historical season"
          >
            {isResearch ? "Full 2019" : "Full 2019 season"}
          </button>
          <button
            type="button"
            className={cutoffMode === "midseason_2019_06_30" ? "active" : ""}
            onClick={() => onChangeCutoff("midseason_2019_06_30")}
            title="Strict historical cutoff: hides observations and simulations after June 30, 2019"
          >
            {isResearch ? "As-Of 2019-06-30" : "Mid-season (Jun 30)"}
          </button>
        </div>
      </div>

      <div className="nav-right">
        <button
          type="button"
          className={`nav-btn ${terrain3D ? "active" : ""}`}
          onClick={onToggleTerrain}
          title="Switch between real 3D elevation terrain and flat 2D map"
        >
          {terrain3D ? "3D Terrain" : "2D Map"}
        </button>
        <button
          type="button"
          className="nav-btn"
          onClick={onResetView}
          title="Center map on selected study area"
        >
          Center
        </button>
      </div>
    </header>
  );
}
