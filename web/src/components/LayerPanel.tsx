import { useState } from "react";
import type { ClassLegendItem, LayerId, ObservedFrame, TwinUnit } from "../types";

interface LayerPanelProps {
  activeLayer: LayerId;
  onChangeLayer: (layer: LayerId) => void;
  opacity: number;
  onChangeOpacity: (v: number) => void;
  classLegend: ClassLegendItem[];
  activeFrame: ObservedFrame | null;
  selectedUnit: TwinUnit;
}

export function LayerPanel({
  activeLayer,
  onChangeLayer,
  opacity,
  onChangeOpacity,
  classLegend,
  activeFrame,
  selectedUnit,
}: LayerPanelProps) {
  const [collapsed, setCollapsed] = useState(false);

  if (collapsed) {
    return (
      <aside className="layer-panel collapsed">
        <div className="panel-header">
          <span>Layers</span>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setCollapsed(false)}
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

  return (
    <aside className="layer-panel" aria-label="Scientific Layer Selector">
      <div className="panel-header">
        <span>Data Layers &amp; Legend</span>
        <button
          type="button"
          className="icon-btn"
          onClick={() => setCollapsed(true)}
          aria-label="Collapse layers panel"
        >
          –
        </button>
      </div>

      <div className="panel-scroll">
        <div className="layer-group">
          <div className="layer-group-title" style={{ color: "#1d4ed8" }}>
            <span className="badge badge-obs">Observed</span>
            <span>Satellite Measurement</span>
          </div>
          <button
            type="button"
            className={`layer-option ${activeLayer === "observed_rgb" ? "active" : ""}`}
            onClick={() => onChangeLayer("observed_rgb")}
          >
            <span>Sentinel-2 True Color (RGB)</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 10 }}>10m</span>
          </button>
        </div>

        <div className="layer-group">
          <div className="layer-group-title" style={{ color: "#0f766e" }}>
            <span className="badge badge-drv">Derived</span>
            <span>Spectral Index</span>
          </div>
          <button
            type="button"
            className={`layer-option ${activeLayer === "derived_ndvi" ? "active" : ""}`}
            onClick={() => onChangeLayer("derived_ndvi")}
          >
            <span>Sentinel-2 NDVI</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 10 }}>
              {activeFrame?.ndvi_mean != null ? activeFrame.ndvi_mean.toFixed(2) : "—"}
            </span>
          </button>
        </div>

        <div className="layer-group">
          <div className="layer-group-title" style={{ color: "#b45309" }}>
            <span className="badge badge-ai">AI-Estimated</span>
            <span>System 1 Perception</span>
          </div>
          <button
            type="button"
            className={`layer-option ${activeLayer === "ai_routed" ? "active" : ""}`}
            onClick={() => onChangeLayer("ai_routed")}
          >
            <span>Routed Crop Map (+Abstention)</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 10 }}>
              {(100 * (1 - selectedUnit.ai_layers.abstention_rate)).toFixed(0)}% cov
            </span>
          </button>
          <button
            type="button"
            className={`layer-option ${activeLayer === "ai_lightgbm" ? "active" : ""}`}
            onClick={() => onChangeLayer("ai_lightgbm")}
          >
            <span>LightGBM Balanced (v0.4.0)</span>
          </button>
          <button
            type="button"
            className={`layer-option ${activeLayer === "ai_terramind" ? "active" : ""}`}
            onClick={() => onChangeLayer("ai_terramind")}
          >
            <span>TerraMind Small DOY-Attn</span>
          </button>
          <button
            type="button"
            className={`layer-option ${activeLayer === "ai_entropy" ? "active" : ""}`}
            onClick={() => onChangeLayer("ai_entropy")}
          >
            <span>Predictive Entropy (Uncertainty)</span>
          </button>
          <button
            type="button"
            className={`layer-option ${activeLayer === "ai_jsd" ? "active" : ""}`}
            onClick={() => onChangeLayer("ai_jsd")}
          >
            <span>Model Disagreement (JSD)</span>
          </button>
        </div>

        <div className="opacity-row">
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

        <div className="legend-box">
          {isCategorical && (
            <>
              <div className="legend-title">
                PASTIS Crop Classes (Ground Truth Excluded)
              </div>
              <div className="legend-grid">
                {classLegend.map((item) => (
                  <div key={item.id} className="legend-item" title={`${item.id}: ${item.name}`}>
                    <span
                      className={`swatch ${item.hatched ? "hatched" : ""}`}
                      style={item.hatched ? undefined : { backgroundColor: item.color }}
                    />
                    <span>{item.hatched ? "Abstained [255]" : item.name}</span>
                  </div>
                ))}
              </div>
            </>
          )}

          {activeLayer === "derived_ndvi" && (
            <>
              <div className="legend-title">Observed-Derived NDVI (B08−B04)/(B08+B04)</div>
              <div
                className="ramp-bar"
                style={{
                  background: "linear-gradient(90deg, #8c510a, #e0d4a0, #7fbc41, #106030)",
                }}
              />
              <div className="ramp-labels">
                <span>-0.1</span>
                <span>0.4</span>
                <span>0.9</span>
              </div>
            </>
          )}

          {activeLayer === "ai_entropy" && (
            <>
              <div className="legend-title">Predictive Entropy (nats) — Not Calibrated Certainty</div>
              <div
                className="ramp-bar"
                style={{
                  background: "linear-gradient(90deg, #f7fbff, #fdcc8a, #f16913, #99000d)",
                }}
              />
              <div className="ramp-labels">
                <span>0.0 (low)</span>
                <span>0.9</span>
                <span>1.8 (high)</span>
              </div>
            </>
          )}

          {activeLayer === "ai_jsd" && (
            <>
              <div className="legend-title">LightGBM vs. TerraMind JSD Disagreement</div>
              <div
                className="ramp-bar"
                style={{
                  background: "linear-gradient(90deg, #f2f0f7, #bcbddc, #8856a7, #4d004b)",
                }}
              />
              <div className="ramp-labels">
                <span>0.0 (agree)</span>
                <span>0.35</span>
                <span>0.69 (max)</span>
              </div>
            </>
          )}

          {activeLayer === "observed_rgb" && (
            <div style={{ fontSize: 11, color: "#57606a" }}>
              Quality-screened Sentinel-2 L2A reflectance (B04/B03/B02, 10 m). Exact acquisition:{" "}
              <strong style={{ fontFamily: "var(--font-mono)" }}>
                {activeFrame?.acquisition_date ?? "None before cutoff"}
              </strong>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
