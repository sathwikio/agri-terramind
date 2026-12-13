import { describe, expect, it } from "vitest";
import { filterFramesByCutoff, resolveRasterUrl, shouldShowSimulations } from "./guards";
import type { TwinUnit } from "./types";

const MOCK_UNIT: TwinUnit = {
  unit_id: "patch_40393",
  patch_id: 40393,
  tile: "t32ulu",
  region_name: "Alsace / Upper Rhine Plain (NE France)",
  fold: 5,
  native_crs: "EPSG:2154",
  boundary_source: "official_reference_footprint",
  epsg2154_centroid: [1026550.21, 6776287.74],
  wgs84_centroid: [7.381242, 48.005421],
  wgs84_quad: [
    [7.37248, 48.01106],
    [7.38964, 48.0113],
    [7.39, 47.99979],
    [7.37285, 47.99954],
  ],
  has_simulation: true,
  observed_frames: [
    {
      observation_id: "obs_1",
      acquisition_date: "2019-06-19",
      displacement_days: 0,
      invalid_pixel_fraction: 0,
      ndvi_mean: 0.56,
      rgb_path: "rasters/patch_40393_rgb_2019-06-19.png",
      ndvi_path: "rasters/patch_40393_ndvi_2019-06-19.png",
    },
    {
      observation_id: "obs_2",
      acquisition_date: "2019-08-28",
      displacement_days: 0,
      invalid_pixel_fraction: 0,
      ndvi_mean: 0.65,
      rgb_path: "rasters/patch_40393_rgb_2019-08-28.png",
      ndvi_path: "rasters/patch_40393_ndvi_2019-08-28.png",
    },
  ],
  ai_layers: {
    prediction_id: "pred_1",
    observation_cutoff_date: "2019-08-28",
    available_at: "2026-12-13T00:00:00Z",
    routing_strategy: "uncertainty_gated_fusion",
    agreement_rate: 0.91,
    abstention_rate: 0.08,
    mean_js_divergence: 0.15,
    mean_predictive_entropy: 0.27,
    routed_path: "rasters/patch_40393_ai_routed.png",
    lightgbm_path: "rasters/patch_40393_ai_lightgbm.png",
    terramind_path: "rasters/patch_40393_ai_terramind.png",
    entropy_path: "rasters/patch_40393_ai_entropy.png",
    jsd_path: "rasters/patch_40393_ai_jsd.png",
  },
  dossiers: {
    full_path: "dossiers/patch_40393_full.json",
    cutoff_2019_06_30_path: "dossiers/patch_40393_cutoff_2019_06_30.json",
  },
  simulations: [],
};

describe("M5 Digital Twin Scientific Guards", () => {
  it("enforces strict 2019-06-30 historical cutoff without leaking future observations", () => {
    const full = filterFramesByCutoff(MOCK_UNIT.observed_frames, "full_2019");
    const mid = filterFramesByCutoff(MOCK_UNIT.observed_frames, "midseason_2019_06_30");
    expect(full).toHaveLength(2);
    expect(mid.map((f) => f.acquisition_date)).toEqual(["2019-06-19"]);
  });

  it("hides 2019-12-31 WOFOST simulations under 2019-06-30 causal cutoff and for non-sim units", () => {
    expect(shouldShowSimulations({ has_simulation: true }, "full_2019")).toBe(true);
    expect(shouldShowSimulations({ has_simulation: true }, "midseason_2019_06_30")).toBe(false);
    expect(shouldShowSimulations({ has_simulation: false }, "full_2019")).toBe(false);
  });

  it("uses nearest-neighbor categorical rendering for crop maps and linear for continuous rasters", () => {
    expect(resolveRasterUrl(MOCK_UNIT, "ai_routed", MOCK_UNIT.observed_frames[0]).categorical).toBe(true);
    expect(resolveRasterUrl(MOCK_UNIT, "ai_lightgbm", MOCK_UNIT.observed_frames[0]).categorical).toBe(true);
    expect(resolveRasterUrl(MOCK_UNIT, "ai_terramind", MOCK_UNIT.observed_frames[0]).categorical).toBe(true);
    expect(resolveRasterUrl(MOCK_UNIT, "observed_rgb", MOCK_UNIT.observed_frames[0]).categorical).toBe(false);
    expect(resolveRasterUrl(MOCK_UNIT, "derived_ndvi", MOCK_UNIT.observed_frames[0]).categorical).toBe(false);
    expect(resolveRasterUrl(MOCK_UNIT, "ai_entropy", MOCK_UNIT.observed_frames[0]).categorical).toBe(false);
    expect(resolveRasterUrl(MOCK_UNIT, "ai_jsd", MOCK_UNIT.observed_frames[0]).categorical).toBe(false);
  });
});
