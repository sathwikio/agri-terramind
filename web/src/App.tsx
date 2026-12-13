import { useEffect, useMemo, useState } from "react";
import { EvidenceInspector } from "./components/EvidenceInspector";
import { LayerPanel } from "./components/LayerPanel";
import { MapCanvas } from "./components/MapCanvas";
import { TimelineSimDrawer } from "./components/TimelineSimDrawer";
import { TopNavBar } from "./components/TopNavBar";
import { filterFramesByCutoff } from "./guards";
import type {
  CutoffMode,
  EvidenceDossier,
  LayerId,
  TwinIndex,
  ViewMode,
  WofostTrajectoryFile,
} from "./types";

export function App() {
  const [index, setIndex] = useState<TwinIndex | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("explorer");
  const [selectedUnitId, setSelectedUnitId] = useState<string>("patch_40393");
  const [activeLayer, setActiveLayer] = useState<LayerId>("ai_routed");
  const [opacity, setOpacity] = useState<number>(0.85);
  const [cutoffMode, setCutoffMode] = useState<CutoffMode>("full_2019");
  const [terrain3D, setTerrain3D] = useState<boolean>(true);
  const [activeFrameIdx, setActiveFrameIdx] = useState<number>(0);
  const [focusTrigger, setFocusTrigger] = useState<number>(0);
  const [dossier, setDossier] = useState<EvidenceDossier | null>(null);
  const [trajectories, setTrajectories] = useState<Record<string, WofostTrajectoryFile>>({});
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>("water_limited_reference");

  // Load static verified twin_index.json
  useEffect(() => {
    fetch("/data/twin_index.json")
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load twin_index.json (${res.status})`);
        return res.json() as Promise<TwinIndex>;
      })
      .then((data) => {
        setIndex(data);
        setSelectedUnitId(data.default_unit_id);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const selectedUnit = useMemo(() => {
    if (!index) return null;
    return index.units.find((u) => u.unit_id === selectedUnitId) ?? index.units[0] ?? null;
  }, [index, selectedUnitId]);

  const visibleFrames = useMemo(() => {
    if (!selectedUnit) return [];
    return filterFramesByCutoff(selectedUnit.observed_frames, cutoffMode);
  }, [selectedUnit, cutoffMode]);

  // Clamp frame index to latest visible frame when switching unit or cutoff (NOT on viewMode switch!)
  useEffect(() => {
    if (visibleFrames.length > 0) {
      setActiveFrameIdx(visibleFrames.length - 1);
    } else {
      setActiveFrameIdx(0);
    }
  }, [selectedUnitId, cutoffMode, visibleFrames.length]);

  // Load System 2 dossier matching selected unit & causal cutoff
  useEffect(() => {
    if (!selectedUnit) return;
    const relPath =
      cutoffMode === "midseason_2019_06_30"
        ? selectedUnit.dossiers.cutoff_2019_06_30_path
        : selectedUnit.dossiers.full_path;
    fetch(`/data/${relPath}`)
      .then((r) => (r.ok ? (r.json() as Promise<EvidenceDossier>) : null))
      .then((d) => setDossier(d))
      .catch(() => setDossier(null));
  }, [selectedUnit, cutoffMode]);

  // Load daily WOFOST trajectories only when unit has simulations & full_2019 is active
  useEffect(() => {
    if (!selectedUnit || !selectedUnit.has_simulation || cutoffMode !== "full_2019") {
      setTrajectories({});
      return;
    }
    const paths = selectedUnit.simulations
      .map((s) => s.trajectory_path)
      .filter((p): p is string => Boolean(p));
    Promise.all(
      paths.map((p) =>
        fetch(`/data/${p}`).then((r) => r.json() as Promise<WofostTrajectoryFile>)
      )
    )
      .then((files) => {
        const map: Record<string, WofostTrajectoryFile> = {};
        for (const f of files) map[f.scenario_id] = f;
        setTrajectories(map);
      })
      .catch(() => setTrajectories({}));
  }, [selectedUnit, cutoffMode]);

  if (error) {
    return (
      <div style={{ padding: 24, fontFamily: "var(--font-mono)" }}>
        <strong>Error loading M5 digital twin bundle:</strong> {error}. Run{" "}
        <code>uv run python scripts/export_m5_twin_bundle.py</code> first.
      </div>
    );
  }

  if (!index || !selectedUnit) {
    return (
      <div style={{ padding: 24, fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
        Loading verified Agri-TerraMind digital twin bundle...
      </div>
    );
  }

  const activeFrame = visibleFrames[activeFrameIdx] ?? null;

  return (
    <div className="app-shell">
      <TopNavBar
        viewMode={viewMode}
        onChangeViewMode={setViewMode}
        units={index.units}
        selectedUnit={selectedUnit}
        onSelectUnit={(uid) => setSelectedUnitId(uid)}
        cutoffMode={cutoffMode}
        onChangeCutoff={setCutoffMode}
        terrain3D={terrain3D}
        onToggleTerrain={() => setTerrain3D((t) => !t)}
        onResetView={() => setFocusTrigger((n) => n + 1)}
        releaseBackend={index.release_backend}
      />

      <main className="workspace-stage">
        <MapCanvas
          viewMode={viewMode}
          index={index}
          selectedUnit={selectedUnit}
          activeLayer={activeLayer}
          activeFrame={activeFrame}
          opacity={opacity}
          terrain3D={terrain3D}
          focusTrigger={focusTrigger}
          onSelectUnit={(uid) => setSelectedUnitId(uid)}
        />

        <LayerPanel
          viewMode={viewMode}
          activeLayer={activeLayer}
          onChangeLayer={setActiveLayer}
          opacity={opacity}
          onChangeOpacity={setOpacity}
          classLegend={index.class_legend}
          activeFrame={activeFrame}
          selectedUnit={selectedUnit}
        />

        <EvidenceInspector
          viewMode={viewMode}
          onSwitchToResearch={() => setViewMode("research")}
          index={index}
          unit={selectedUnit}
          dossier={dossier}
          cutoffMode={cutoffMode}
        />

        <TimelineSimDrawer
          viewMode={viewMode}
          unit={selectedUnit}
          visibleFrames={visibleFrames}
          activeFrameIndex={activeFrameIdx}
          onSelectFrame={setActiveFrameIdx}
          cutoffMode={cutoffMode}
          trajectories={trajectories}
          selectedScenarioId={selectedScenarioId}
          onSelectScenario={setSelectedScenarioId}
        />
      </main>
    </div>
  );
}
