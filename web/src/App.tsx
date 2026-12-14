import { useEffect, useMemo, useState, type CSSProperties } from "react";
import { EvidenceInspector } from "./components/EvidenceInspector";
import { LayerPanel } from "./components/LayerPanel";
import { MapCanvas } from "./components/MapCanvas";
import { TimelineSimDrawer } from "./components/TimelineSimDrawer";
import { TopNavBar } from "./components/TopNavBar";
import { filterFramesByCutoff, shouldShowSimulations } from "./guards";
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
  const [leftPanelOpen, setLeftPanelOpen] = useState<boolean>(true);
  const [rightPanelOpen, setRightPanelOpen] = useState<boolean>(true);
  // Collapse detailed simulation charts by default on first entry so the map dominates
  const [simDrawerExpanded, setSimDrawerExpanded] = useState<boolean>(false);
  const [dossier, setDossier] = useState<EvidenceDossier | null>(null);
  const [dossierLoading, setDossierLoading] = useState<boolean>(true);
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

  // Load System 2 dossier matching selected unit & causal cutoff with stale-response cancellation
  useEffect(() => {
    if (!selectedUnit) return;
    let cancelled = false;
    setDossierLoading(true);
    const relPath =
      cutoffMode === "midseason_2019_06_30"
        ? selectedUnit.dossiers.cutoff_2019_06_30_path
        : selectedUnit.dossiers.full_path;
    fetch(`/data/${relPath}`)
      .then((r) => (r.ok ? (r.json() as Promise<EvidenceDossier>) : null))
      .then((d) => {
        if (!cancelled) {
          setDossier(d);
          setDossierLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setDossier(null);
          setDossierLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedUnit, cutoffMode]);

  // Load daily WOFOST trajectories only when unit has simulations & full_2019 is active
  useEffect(() => {
    if (!selectedUnit || !shouldShowSimulations(selectedUnit, cutoffMode)) {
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
  const simAvailable =
    shouldShowSimulations(selectedUnit, cutoffMode) && Object.keys(trajectories).length > 0;
  const effectiveBottomHeight = simDrawerExpanded && simAvailable ? 316 : 46;

  return (
    <div
      className="app-shell"
      style={
        {
          "--bottom-bar-h": `${effectiveBottomHeight}px`,
          "--right-ctrl-offset": rightPanelOpen ? "356px" : "12px",
          "--left-ctrl-offset": "12px",
        } as CSSProperties
      }
    >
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
          leftPanelOpen={leftPanelOpen}
          rightPanelOpen={rightPanelOpen}
          bottomBarHeight={effectiveBottomHeight}
          onSelectUnit={(uid) => setSelectedUnitId(uid)}
        />

        <LayerPanel
          open={leftPanelOpen}
          onToggleOpen={() => setLeftPanelOpen((o) => !o)}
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
          open={rightPanelOpen}
          onToggleOpen={() => setRightPanelOpen((o) => !o)}
          viewMode={viewMode}
          onSwitchToResearch={() => setViewMode("research")}
          index={index}
          unit={selectedUnit}
          dossier={dossier}
          dossierLoading={dossierLoading}
          cutoffMode={cutoffMode}
          releaseBackend={index.release_backend}
        />

        <TimelineSimDrawer
          expanded={simDrawerExpanded}
          onToggleExpanded={() => setSimDrawerExpanded((e) => !e)}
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
