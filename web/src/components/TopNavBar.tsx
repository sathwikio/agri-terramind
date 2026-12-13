import type { CutoffMode, TwinUnit } from "../types";

interface TopNavBarProps {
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
  return (
    <header className="top-nav">
      <div className="nav-left">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span>Agri-TerraMind</span>
        </div>
        <span className="version-pill" title="Verified scientific backend release">
          {releaseBackend}
        </span>
      </div>

      <div className="nav-center">
        <label htmlFor="unit-select" style={{ fontSize: 11.5, color: "#57606a" }}>
          Spatial Unit:
        </label>
        <select
          id="unit-select"
          className="nav-select"
          value={selectedUnit.unit_id}
          onChange={(e) => onSelectUnit(e.target.value)}
        >
          {units.map((u) => (
            <option key={u.unit_id} value={u.unit_id}>
              {u.unit_id} — {u.region_name}
              {u.has_simulation ? " [4 WOFOST Sims]" : " [Observed + AI]"}
            </option>
          ))}
        </select>

        <div className="segmented" role="group" aria-label="Historical As-Of Cutoff">
          <button
            type="button"
            className={cutoffMode === "full_2019" ? "active" : ""}
            onClick={() => onChangeCutoff("full_2019")}
            title="Show full historical 2019 reconstruction (available_at: 2026-12-13)"
          >
            Full 2019
          </button>
          <button
            type="button"
            className={cutoffMode === "midseason_2019_06_30" ? "active" : ""}
            onClick={() => onChangeCutoff("midseason_2019_06_30")}
            title="Enforce strict mid-season causal cutoff (2019-06-30): hides future observations & simulations"
          >
            As-Of 2019-06-30
          </button>
        </div>
      </div>

      <div className="nav-right">
        <button
          type="button"
          className={`nav-btn ${terrain3D ? "active" : ""}`}
          onClick={onToggleTerrain}
          title="Toggle real AWS Terrarium 3D DEM terrain vs. flat 2D map fallback"
        >
          {terrain3D ? "3D Terrain: ON" : "Flat 2D Map"}
        </button>
        <button
          type="button"
          className="nav-btn"
          onClick={onResetView}
          title="Fly camera back to selected official patch footprint"
        >
          Focus Patch
        </button>
      </div>
    </header>
  );
}
