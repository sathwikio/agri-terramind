import { useState } from "react";
import type { ClassLegendItem, LayerId, ObservedFrame, TwinUnit, ViewMode } from "../types";

interface LayerPanelProps {
  open: boolean;
  onToggleOpen: () => void;
  viewMode: ViewMode;
  activeLayer: LayerId;
  onChangeLayer: (layer: LayerId) => void;
  opacity: number;
  onChangeOpacity: (v: number) => void;
  classLegend: ClassLegendItem[];
  activeFrame: ObservedFrame | null;
  selectedUnit: TwinUnit;
}

const EXPLORER_KEY_CLASSES = new Set([0, 1, 2, 3, 5, 8, 14, 255]);

const EXPLORER_LAYERS: {
  id: LayerId;
  label: string;
  tag: string;
  dot: string;
  desc: string;
}[] = [
  {
    id: "observed_rgb",
    label: "See the land",
    tag: "Observed",
    dot: "var(--dot-obs)",
    desc: "Actual Sentinel-2 satellite photo on the selected date (10 m pixels).",
  },
  {
    id: "derived_ndvi",
    label: "Explore vegetation",
    tag: "Derived",
    dot: "var(--dot-drv)",
    desc: "Plant greenness (NDVI) calculated directly from satellite light.",
  },
  {
    id: "ai_routed",
    label: "Identify crops",
    tag: "AI-Estimated",
    dot: "var(--dot-ai)",
    desc: "Combined AI crop map. Hatched gray shows unclassified pixels where the system abstains rather than guessing.",
  },
  {
    id: "ai_entropy",
    label: "Prediction uncertainty",
    tag: "AI-Estimated",
    dot: "var(--dot-ai)",
    desc: "Shows where crop classification is less certain (higher = less sure).",
  },
];

export function LayerPanel({
  open,
  onToggleOpen,
  viewMode,
  activeLayer,
  onChangeLayer,
  opacity,
  onChangeOpacity,
  classLegend,
  activeFrame,
  selectedUnit,
}: LayerPanelProps) {
  const [showAllClasses, setShowAllClasses] = useState(false);

  const isResearch = viewMode === "research";

  if (!open) {
    return (
      <aside className="layer-panel collapsed">
        <div className="panel-header">
          <span>{isResearch ? "Layers" : "Map views"}</span>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleOpen}
            aria-label="Expand layers panel"
          >
            +
          </button>
        </div>
      </aside>
    );
  }

  const isCategorical =
    activeLayer === "ai_routed" || activeLayer === "ai_lightgbm" || activeLayer === "ai_terramind";
  const displayedLegend =
    isResearch || showAllClasses
      ? classLegend
      : classLegend.filter((c) => EXPLORER_KEY_CLASSES.has(c.id));

  return (
    <aside className="layer-panel" aria-label="Map Layer Controls">
      <div className="panel-header">
        <span>{isResearch ? "Data layers" : "Map views"}</span>
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleOpen}
          aria-label="Collapse layers panel"
        >
          –
        </button>
      </div>

      <div className="panel-scroll">
        {!isResearch ? (
          <div className="layer-group">
            {EXPLORER_LAYERS.map((item) => {
              const isActive = activeLayer === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`layer-option ${isActive ? "active" : ""}`}
                  onClick={() => onChangeLayer(item.id)}
                >
                  <span className="layer-option-top">
                    <span>
                      <span className="prov-dot" style={{ background: item.dot, marginRight: 6 }} />
                      {item.label}
                    </span>
                    <span style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>{item.tag}</span>
                  </span>
                  {isActive && <span className="layer-option-desc">{item.desc}</span>}
                </button>
              );
            })}

            <details className="disclosure">
              <summary>Compare individual AI models</summary>
              <div style={{ marginTop: 6 }}>
                <button
                  type="button"
                  className={`layer-option ${activeLayer === "ai_jsd" ? "active" : ""}`}
                  onClick={() => onChangeLayer("ai_jsd")}
                >
                  <span className="layer-option-top">
                    <span>Where the two AI models disagree</span>
                  </span>
                </button>
                <button
                  type="button"
                  className={`layer-option ${activeLayer === "ai_lightgbm" ? "active" : ""}`}
                  onClick={() => onChangeLayer("ai_lightgbm")}
                >
                  <span className="layer-option-top">
                    <span>LightGBM model only</span>
                  </span>
                </button>
                <button
                  type="button"
                  className={`layer-option ${activeLayer === "ai_terramind" ? "active" : ""}`}
                  onClick={() => onChangeLayer("ai_terramind")}
                >
                  <span className="layer-option-top">
                    <span>TerraMind model only</span>
                  </span>
                </button>
              </div>
            </details>
          </div>
        ) : (
          <>
            <div className="layer-group">
              <div className="layer-group-title">
                <span className="prov-dot" style={{ background: "var(--dot-obs)" }} />
                <span>Observed</span>
              </div>
              <button
                type="button"
                className={`layer-option ${activeLayer === "observed_rgb" ? "active" : ""}`}
                onClick={() => onChangeLayer("observed_rgb")}
              >
                <span className="layer-option-top">
                  <span>Sentinel-2 RGB</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>10 m</span>
                </span>
              </button>
            </div>

            <div className="layer-group">
              <div className="layer-group-title">
                <span className="prov-dot" style={{ background: "var(--dot-drv)" }} />
                <span>Observed-Derived</span>
              </div>
              <button
                type="button"
                className={`layer-option ${activeLayer === "derived_ndvi" ? "active" : ""}`}
                onClick={() => onChangeLayer("derived_ndvi")}
              >
                <span className="layer-option-top">
                  <span>Sentinel-2 NDVI</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    {activeFrame?.ndvi_mean != null ? activeFrame.ndvi_mean.toFixed(2) : "—"}
                  </span>
                </span>
              </button>
            </div>

            <div className="layer-group">
              <div className="layer-group-title">
                <span className="prov-dot" style={{ background: "var(--dot-ai)" }} />
                <span>AI-Estimated (System 1)</span>
              </div>
              <button
                type="button"
                className={`layer-option ${activeLayer === "ai_routed" ? "active" : ""}`}
                onClick={() => onChangeLayer("ai_routed")}
              >
                <span className="layer-option-top">
                  <span>Routed Crop Map</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    {(100 * (1 - selectedUnit.ai_layers.abstention_rate)).toFixed(0)}% cov
                  </span>
                </span>
              </button>
              <button
                type="button"
                className={`layer-option ${activeLayer === "ai_lightgbm" ? "active" : ""}`}
                onClick={() => onChangeLayer("ai_lightgbm")}
              >
                <span className="layer-option-top">
                  <span>LightGBM Balanced</span>
                </span>
              </button>
              <button
                type="button"
                className={`layer-option ${activeLayer === "ai_terramind" ? "active" : ""}`}
                onClick={() => onChangeLayer("ai_terramind")}
              >
                <span className="layer-option-top">
                  <span>TerraMind Small DOY-Attn</span>
                </span>
              </button>
              <button
                type="button"
                className={`layer-option ${activeLayer === "ai_entropy" ? "active" : ""}`}
                onClick={() => onChangeLayer("ai_entropy")}
              >
                <span className="layer-option-top">
                  <span>Predictive Entropy</span>
                </span>
              </button>
              <button
                type="button"
                className={`layer-option ${activeLayer === "ai_jsd" ? "active" : ""}`}
                onClick={() => onChangeLayer("ai_jsd")}
              >
                <span className="layer-option-top">
                  <span>Model Disagreement (JSD)</span>
                </span>
              </button>
            </div>
          </>
        )}

        <div className="opacity-row" style={{ borderBottom: "none", marginBottom: 0 }}>
          <span>Opacity</span>
          <input
            type="range"
            min={0.15}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => onChangeOpacity(Number(e.target.value))}
            aria-label="Raster layer opacity"
          />
          <span style={{ fontFamily: "var(--font-mono)" }}>{Math.round(opacity * 100)}%</span>
        </div>
      </div>

      <div className="legend-box">
          {isCategorical && (
            <>
              <div className="legend-title">
                <span>{isResearch ? "PASTIS classes (GT excluded)" : "Crop key"}</span>
                {!isResearch && (
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => setShowAllClasses((s) => !s)}
                  >
                    {showAllClasses ? "Fewer" : "All 19"}
                  </button>
                )}
              </div>
              <div className="legend-grid">
                {displayedLegend.map((item) => (
                  <div key={item.id} className="legend-item" title={`${item.id}: ${item.name}`}>
                    <span
                      className={`swatch ${item.hatched ? "hatched" : ""}`}
                      style={item.hatched ? undefined : { backgroundColor: item.color }}
                    />
                    <span>
                      {item.hatched
                        ? isResearch
                          ? "Abstained [255]"
                          : "Unclassified"
                        : item.name}
                    </span>
                  </div>
                ))}
              </div>
            </>
          )}

          {activeLayer === "derived_ndvi" && (
            <>
              <div className="legend-title">
                <span>{isResearch ? "NDVI (B08−B04)/(B08+B04)" : "Vegetation greenness (NDVI)"}</span>
              </div>
              <div
                className="ramp-bar"
                style={{
                  background: "linear-gradient(90deg, #8c510a, #e0d4a0, #7fbc41, #106030)",
                }}
              />
              <div className="ramp-labels">
                <span>{isResearch ? "-0.1" : "Bare"}</span>
                <span>{isResearch ? "0.4" : "Moderate"}</span>
                <span>{isResearch ? "0.9" : "Dense green"}</span>
              </div>
            </>
          )}

          {activeLayer === "ai_entropy" && (
            <>
              <div className="legend-title">
                <span>{isResearch ? "Predictive entropy (nats)" : "Uncertainty (higher = less sure)"}</span>
              </div>
              <div
                className="ramp-bar"
                style={{
                  background: "linear-gradient(90deg, #f7fbff, #fdcc8a, #f16913, #99000d)",
                }}
              />
              <div className="ramp-labels">
                <span>{isResearch ? "0.0" : "Lower"}</span>
                <span>{isResearch ? "0.9" : "Medium"}</span>
                <span>{isResearch ? "1.8" : "Higher"}</span>
              </div>
            </>
          )}

          {activeLayer === "ai_jsd" && (
            <>
              <div className="legend-title">
                <span>{isResearch ? "JSD disagreement (nats)" : "Model disagreement (JSD)"}</span>
              </div>
              <div
                className="ramp-bar"
                style={{
                  background: "linear-gradient(90deg, #f2f0f7, #bcbddc, #8856a7, #4d004b)",
                }}
              />
              <div className="ramp-labels">
                <span>{isResearch ? "0.0" : "Agree"}</span>
                <span>{isResearch ? "0.35" : "Mixed"}</span>
                <span>{isResearch ? "0.69" : "Disagree"}</span>
              </div>
            </>
          )}

          {activeLayer === "observed_rgb" && (
            <div style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
              Observed date:{" "}
              <strong style={{ fontFamily: "var(--font-mono)" }}>
                {activeFrame?.acquisition_date ?? "None before cutoff"}
              </strong>
              . Ground truth excluded.
            </div>
          )}
      </div>
    </aside>
  );
}
