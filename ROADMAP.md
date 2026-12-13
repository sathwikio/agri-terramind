# Roadmap

## M0 — Foundation & Verified Baselines (`v0.1.0-baseline`) — **Complete**
- Validate remote GPU/CPU compute (Colab T4, Kaggle T4×2, GCP `e2-standard-2`).
- Run and archive `TerraMind-1.0-tiny` any-to-any generation baseline (`exp001`).
- Run and archive `TerraMind-1.0-small` 3-epoch multitemporal crop baseline + leakage audit (`exp002`).
- Establish `agri-terramind` private repo, `sathwikio/terramind` public contribution fork, CI, tests, ADRs, and evaluation governance.

## M1 — European Agricultural Data Foundation & Leakage-Free Splits — **Next**
- Select and document an open European agricultural benchmark dataset (e.g., EuroCrops / PASTIS / Sen4AgriNet) with verified licensing.
- Implement native-CRS (`EPSG:3035` / UTM) spatially blocked train/validation/test splits and temporal holdout splits.
- Package raster/vector metadata with OGC STAC, Cloud Optimized GeoTIFF (COG), and GeoParquet where applicable.
- Add a non-AI baseline (e.g., Random Forest / LightGBM on temporal spectral indices).

## M2 — Controlled TerraMind Fine-Tuning & Ablations
- Run multi-epoch Kaggle T4×2 batch training with class-weighted / Focal / Dice+CE losses to address minority crop classes.
- Compare frozen vs. unfrozen backbone, `terramind_v1_tiny` vs. `terramind_v1_small`, and Thinking-in-Modalities (`_tim`).
- Evaluate uncertainty calibration and per-class confusion matrices on truly independent spatially blocked test regions.

## M3 — Multimodal Fusion & Persistent Spatiotemporal Memory
- Integrate Sentinel-1/2, DEM/LiDAR, soil, and weather observations into a versioned parcel-level spatiotemporal store.
- Enforce strict schema separation between observed measurements and AI-generated estimates.

## M4 — Physical Simulation & System 2 Scientific Reasoning
- Couple perception outputs with established crop/hydrology simulation engines.
- Introduce evidence-grounded System 2 reasoning agents that cite data provenance and simulation outputs.

## M5 — Interactive 3D Terrain & Weather-Style Scientific Visualization
- Build interactive 3D field/terrain visualization over verified geospatial products and simulator outputs.
