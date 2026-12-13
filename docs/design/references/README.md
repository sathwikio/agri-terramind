# M5 Design References (`docs/design/references/`)

Real scientific Earth-observation and 3D geospatial references studied before designing the M5 Interactive Agricultural Digital Twin (`DESIGN.md`). No branding, layout, or proprietary assets from these applications are cloned.

## Reference 01 — NASA Worldview
- **Source URL:** https://worldview.earthdata.nasa.gov/
- **Capture Date:** 2026-12-13 (`1440×900` desktop viewport)
- **Attribution & License:** NASA Earth Observing System Data and Information System (EOSDIS) / Earthdata — U.S. Government work (public domain).
- **Preserved Screenshot:** [ref01_nasa_worldview.png](ref01_nasa_worldview.png)
- **Design Principles Adopted:**
  1. **Map-First Full-Bleed Workspace:** The interactive geographic canvas dominates the viewport (`>= 65%`), with controls anchored cleanly along the edges rather than boxing the map inside decorative cards.
  2. **Compact Floating Layer Selector:** Left-aligned floating layer switcher with visibility/opacity controls and immediate legend readability.
  3. **Bottom Historical Timeline:** Docked horizontal temporal scrubber with discrete observation date ticks and unambiguous date display.

## Reference 02 — Copernicus Browser (Copernicus Data Space Ecosystem)
- **Source URLs:**
  - https://browser.dataspace.copernicus.eu/
  - https://documentation.dataspace.copernicus.eu/Applications/Browser.html
- **Capture Date:** 2026-12-13 (`1440×900` desktop viewport)
- **Attribution & License:** European Union / ESA Copernicus Data Space Ecosystem (open Copernicus data & documentation, CC-BY-4.0).
- **Preserved Screenshot:** [ref02_copernicus_docs.png](ref02_copernicus_docs.png) (live app at `browser.dataspace.copernicus.eu` inspected directly in browser; official documentation screenshot preserved for clarity)
- **Design Principles Adopted:**
  1. **Scientific Raster Presentation:** Crisp Sentinel-2 RGB and spectral index (NDVI) visualization with exact acquisition dates and zero synthetic interpolation between dates.
  2. **Categorical & Continuous Legends:** Dedicated legend blocks with exact class colors, numeric ramp bounds, and explicit nodata/abstention encoding.
  3. **Direct Layer Comparison:** Fast one-click switching between Observed, Derived, and AI-Estimated model outputs (Routed, LightGBM, TerraMind, Entropy, JSD) over the identical geographic footprint.

## Reference 03 — CesiumJS 3D Terrain Visualization
- **Source URL:** https://cesium.com/learn/cesiumjs-learn/cesiumjs-terrain/
- **Inspection Date:** 2026-12-13 (`1440×900` desktop viewport)
- **Attribution & Redistribution Note:** © Cesium GS, Inc. Screenshot redistribution is restricted by commercial website copyright; therefore, only the source URL and adopted 3D interaction principles are preserved here (no Cesium dependency is added; **MapLibre GL JS** is retained).
- **Design Principles Adopted:**
  1. **Real Geographic Relief & Depth:** Use real elevation tiles (AWS Open Data / Mapzen Terrarium DEM) to provide authentic terrain context (e.g., Alsace Upper Rhine Plain & Vosges foothills) with an explicit flat-map fallback.
  2. **Smooth 3D Camera Movement:** Controlled pitch (`0°`–`55°`), bearing rotation, and smooth `flyTo` transitions across the 4 French PASTIS regions without disorienting animations.
  3. **Zero Fabricated 3D Geometry:** Drape verified 2D satellite and classification rasters onto real terrain without inventing fake crop heights, synthetic plants, or fabricated parcel boundaries.
