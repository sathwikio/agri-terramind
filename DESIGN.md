# M5 Design Baseline (`DESIGN.md`)

Design specification for the **Agri-TerraMind Interactive 3D Agricultural Digital Twin** (`web/`). Informed by [NASA Worldview](docs/design/references/README.md#reference-01--nasa-worldview), [Copernicus Browser](docs/design/references/README.md#reference-02--copernicus-browser-copernicus-data-space-ecosystem), and [CesiumJS Terrain](docs/design/references/README.md#reference-03--cesiumjs-3d-terrain-visualization), while maintaining an original, restrained scientific workstation identity.

---

## 1. Visual & Typographic Identity
- **Aesthetic:** High-contrast light/neutral scientific cartographic workstation (no dark-neon glassmorphism, no decorative gradient cards, no generic dashboard clutter).
- **Surface Hierarchy:**
  - Full-bleed WebGL MapLibre canvas (`#e9eef2` fallback) occupying the entire viewport.
  - Translucent crisp white instrument panels (`rgba(255, 255, 255, 0.94)`, `1px solid #d0d7de`, subtle elevation shadow) with high-legibility slate ink (`#1f2328` primary, `#57606a` secondary).
- **Typography:** Clean geometric sans (`Inter` / system UI sans) for labels + monospace (`JetBrains Mono` / `ui-monospace`) for coordinates (`EPSG:2154` / `WGS84`), dates, metrics, `SHA-256` hashes, and evidence citation IDs (`obs_*`, `drv_*`, `pred_*`, `sim_*`).
- **Epistemic Color Semantics (Strict Layer Separation):**
  - **Observed (`observed`):** Slate Blue (`#1d4ed8`) — quality-screened Sentinel-2 reflectance & official footprints.
  - **Observed-Derived (`observed_derived`):** Teal (`#0f766e`) — Sentinel-2 NDVI derived from observed bands.
  - **AI-Estimated (`ai_estimated`):** Amber/Indigo (`#b45309` / `#4338ca`) + unmistakable hatched neutral gray (`#9ca3af`) for **`ABSTAINED_CLASS_ID = 255`**.
  - **Simulated (`simulated`):** Violet (`#6d28d9`) with explicit dashed/uncalibrated cues — WOFOST 7.2 historical reconstructions (`patch_40393` only).
  - **Rejected Hypothesis:** Crimson outline (`#b91c1c`) with explicit `REJECTED` tag and scientific reason.

---

## 2. Workspace Layout (5 Minimal Integrated Surfaces)
1. **Compact Top Navigation Bar (`44px` height):**
   - Brand mark + release badge (`v0.6.0-m4` backend), Patch/Region selector (defaults to **Alsace `patch_40393`** with `4 WOFOST Scenarios` badge; lists all 20 Test Fold 5 patches across 4 regions), **As-Of Cutoff** toggle (`Full 2019 Reconstruction` vs. `Mid-Season 2019-06-30`), **3D Terrain / Flat 2D** toggle, and camera pitch/reset button.
2. **Primary Interactive 3D Geographic Map (Full Viewport):**
   - MapLibre GL JS v5 with AWS Terrarium 3D DEM (`SRTM / EU-DEM / ALOS`, graceful flat-map fallback) and Carto Positron vector basemap.
   - All 20 official `EPSG:2154 → WGS84` footprints (`official_reference_footprint`) clickable to fly-to and inspect.
   - Exact 4-corner WGS84 raster draping (`nearest` resampling for categorical crop maps; `linear` for continuous RGB/NDVI/Entropy/JSD).
3. **Compact Floating Layer Selector (Left, `272px` wide, collapsible):**
   - Grouped strictly by epistemic provenance: `Observed (S2 RGB)`, `Observed-Derived (NDVI)`, `AI-Estimated (Routed Crop / LightGBM / TerraMind / Entropy / JSD Disagreement)`.
   - Raster opacity slider + dynamic categorical/continuous legend (always surfacing `ABSTAINED [255]` on Routed Crop).
4. **Collapsible Evidence Inspector (Right, `376px` wide):**
   - Three concise tabs:
     - **Overview:** Spatial metadata (`EPSG:2154`, `WGS84`, `10 m`), model agreement/abstention/JSD/entropy, calibration & bootstrap-CI misuse guards, and `M3 LORO: Unevaluated` badge.
     - **System 2 Dossier:** Every typed claim (`observed_fact`, `ai_estimate`, `simulated_output`, `derived_conclusion`, and `5/5 REJECTED unsupported_hypothesis`) with clickable citation pills (`obs_*`, `drv_*`, `pred_*`, `sim_*`) that inspect the underlying DuckDB evidence record.
     - **Assumptions & Limits:** NASA POWER variable-specific grid metadata (`MERRA-2 0.5°×0.625°`, `CERES 1.0°×1.0°`), assumed `Grain_maize_201` / `EC3` / `EC2` / `WAV` audit, and explicit reconstruction-vs-forecast disclaimer.
5. **Bottom Historical Timeline & WOFOST Simulation Drawer (`230px` expanded / `48px` collapsed):**
   - **Left/Top Strip:** Exact Sentinel-2 acquisition date selector (`T=6` discrete ticks — never interpolating missing satellite imagery).
   - **Main Body (`patch_40393`):** Synchronized 2019 WOFOST 7.2 interactive charts (`LAI + Qualitative S2 NDVI`, `TWSO & Above-Ground Dry Biomass (TAGP)`, `Water-Limited Rootzone SM` with potential-mode `SM` explicitly omitted, and 4-scenario comparison table/selector). For the other 19 patches, displays an explicit notice that physical simulation was executed only for Alsace `patch_40393`.

---

## 3. Scientific Integrity Rules Enforced in UI
1. **Zero Ground-Truth Leakage:** PASTIS `masks` are excluded from the browser data bundle.
2. **Zero Fabricated Geometry or Imagery:** No fake crop heights, no synthetic plants, no fabricated parcel boundaries, no interpolated satellite dates.
3. **Temporal Separation:** Clearly distinguishes satellite `acquisition_date`, simulation `forcing_observation_cutoff_date` (`2019-12-31`), and evidence `available_at` (`2026-12-13`), demonstrated interactively by the `Mid-Season 2019-06-30` causal cutoff toggle.
4. **Honest Uncertainty & Sensitivity:** Raw probabilities are never labeled calibrated certainty; the 4-scenario WOFOST span (`8,571.4–11,504.5 kg/ha`) is always labeled a deterministic sensitivity range, never a probabilistic confidence interval.
