# M5 Design Baseline (`DESIGN.md`)

Design specification for the **Agri-TerraMind Interactive 3D Agricultural Digital Twin** (`web/`). Informed by [NASA Worldview](docs/design/references/README.md#reference-01--nasa-worldview), [Copernicus Browser](docs/design/references/README.md#reference-02--copernicus-browser-copernicus-data-space-ecosystem), and [CesiumJS Terrain](docs/design/references/README.md#reference-03--cesiumjs-3d-terrain-visualization), while maintaining an original, restrained scientific workstation identity.

---

## 1. Visual & Typographic Identity (Unslop Warm-Natural Craft)
- **Attribution:** Visual hierarchy, warm-natural light ramp, quiet chrome, sentence-case typography, and progressive disclosure adapt design guidance from [heydamir/unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (`CC-BY-4.0`, attributed in [NOTICE](NOTICE)).
- **Aesthetic:** Calm, warm-paper scientific workstation (`#fdfbf7` panels, `#f3efe6` raised surfaces, `#1f1b16` warm ink, `rgba(31,27,22,0.10)` hairlines) using **neutral charcoal ink (`#1f1b16`) strictly for UI selection chrome** so chromatic hues (`observed` blue, `derived` teal, `ai_estimated` amber, `simulated` violet, `rejected` crimson) belong exclusively to scientific data — zero uppercase tracked labels, zero gradient chrome, zero nested cards inside panels.
- **Map-First Spatial Framing:** Dynamic `fitBounds` padding accounts for open side panels (`256px` left, `332px` right) and bottom bar height (`46px` collapsed by default on first entry / `316px` expanded for charts), centering the selected `1.28 km` patch cleanly in the unobstructed viewport at a flatter `24°` default 3D terrain pitch (3D terrain & pitch drag preserved). MapLibre zoom/compass and scale controls remain unobstructed at both `1280×800` and `1440×900`.
- **Two Presentation Modes on One Shared State (`Explorer` default · `Research`):**
  - **Explorer (Default):** Collapsed `46px` satellite-date bar on first entry, active-layer-first map views (`See the land`, `Explore vegetation`, `Identify crops`, `Prediction uncertainty`), plain-English main findings first, separate Model Agreement vs. Unclassified (Abstained) stats with explicit *"agreement does not guarantee ground accuracy"* note, inline limits beside findings, and standardized `▸`/`▾` disclosures.
  - **Research:** Defaults to the `Overview` tab (`Accepted with caveats`, readable units `kg/ha`, `nats`, `cm³/cm³`, `m²/m²`), preserves all exact identifiers (`obs_*`, `drv_*`, `pred_*`, `sim_*`) in `System 2 Dossier`, provides spacious `316px` dual-axis scientific charts (`LAI` left `0–6` vs. `S2 NDVI` right `0–0.9`) with clearly visible unselected scenario trajectories (`opacity: 0.72`), and auto-collapses empty simulation space on non-simulation patches.
  - **State Preservation & Stable Header:** Identical header slot geometry across modes; switching `Explorer` ↔ `Research` preserves unit, date, map layer, opacity, scenario, drawer state, causal cutoff, and live camera.

---

## 2. Workspace Layout (5 Minimal Integrated Surfaces)
1. **Compact Top Navigation Bar (`44px` height):**
   - Brand mark + release badge (`v0.6.0-m4` backend), Patch/Region selector (defaults to **Alsace `patch_40393`** with `4 WOFOST Scenarios` badge; lists all 20 Test Fold 5 patches across 4 regions), **As-Of Cutoff** toggle (`Full 2019 Reconstruction` vs. `Mid-Season 2019-06-30`), **3D Terrain / Flat 2D** toggle, and camera pitch/reset button.
2. **Primary Interactive 3D Geographic Map (Full Viewport):**
   - MapLibre GL JS v5 with real **AWS Terrarium 3D DEM** (`SRTM / EU-DEM / ALOS`, graceful flat-map fallback) and continuous **Esri World Imagery** contextual satellite basemap (explicitly attributed in [NOTICE](NOTICE) and clearly distinguished from dated 2018–2019 Sentinel-2 scientific layers).
   - Subtle exterior dimming (`24%` dark vignette outside the selected study area) and a restrained `1.15px` warm-white hairline boundary with dark casing integrate the `1.28 km` study area naturally into the surrounding landscape.
   - Exact 4-corner `EPSG:2154 → WGS84` raster draping (`nearest` resampling for categorical crop maps; `linear` for continuous RGB/NDVI/Entropy/JSD).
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
   - **Main Body (`patch_40393`):** Synchronized 2019 WOFOST 7.2 interactive charts — **dual-axis** `LAI (left 0–6 m²/m²)` & `Qualitative S2 NDVI (right 0–0.9)` with explicit separate scales, `Simulated dry grain yield (TWSO) & Above-Ground Dry Biomass (TAGP)`, `Rainfed rootzone SM` with potential-mode `SM` explicitly omitted, and 4-scenario comparison selector. For the other 19 patches, displays an explicit notice that physical simulation was executed only for Alsace `patch_40393`.

---

## 3. Scientific Integrity Rules Enforced in UI
1. **Zero Ground-Truth Leakage:** PASTIS `masks` are excluded from the browser data bundle.
2. **Zero Fabricated Geometry or Imagery:** No fake crop heights, no synthetic plants, no fabricated parcel boundaries, no interpolated satellite dates.
3. **Temporal Separation:** Clearly distinguishes satellite `acquisition_date`, simulation `forcing_observation_cutoff_date` (`2019-12-31`), and evidence `available_at` (`2026-12-13`), demonstrated interactively by the `Mid-Season 2019-06-30` causal cutoff toggle.
4. **Honest Uncertainty & Sensitivity:** Raw probabilities are never labeled calibrated certainty; the 4-scenario WOFOST span (`8,571.4–11,504.5 kg/ha`) is always labeled a deterministic sensitivity range, never a probabilistic confidence interval.
