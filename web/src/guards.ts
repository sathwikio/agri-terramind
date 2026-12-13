import type { CutoffMode, LayerId, ObservedFrame, TwinUnit } from "./types";

export function filterFramesByCutoff<T extends { acquisition_date: string }>(
  frames: T[],
  cutoffMode: CutoffMode
): T[] {
  if (cutoffMode === "midseason_2019_06_30") {
    return frames.filter((f) => f.acquisition_date <= "2019-06-30");
  }
  return frames;
}

export function resolveRasterUrl(
  unit: TwinUnit,
  layer: LayerId,
  frame: ObservedFrame | null
): { url: string | null; categorical: boolean } {
  if (layer === "observed_rgb") {
    return { url: frame ? `/data/${frame.rgb_path}` : null, categorical: false };
  }
  if (layer === "derived_ndvi") {
    return { url: frame ? `/data/${frame.ndvi_path}` : null, categorical: false };
  }
  if (layer === "ai_routed") {
    return { url: `/data/${unit.ai_layers.routed_path}`, categorical: true };
  }
  if (layer === "ai_lightgbm") {
    return { url: `/data/${unit.ai_layers.lightgbm_path}`, categorical: true };
  }
  if (layer === "ai_terramind") {
    return { url: `/data/${unit.ai_layers.terramind_path}`, categorical: true };
  }
  if (layer === "ai_entropy") {
    return { url: `/data/${unit.ai_layers.entropy_path}`, categorical: false };
  }
  return { url: `/data/${unit.ai_layers.jsd_path}`, categorical: false };
}

export function shouldShowSimulations(unit: Pick<TwinUnit, "has_simulation">, cutoffMode: CutoffMode): boolean {
  return unit.has_simulation && cutoffMode === "full_2019";
}
