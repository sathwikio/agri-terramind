# Extending TerraDune to a dataset

1. Record dataset identity, version, persistent source, license, and native CRS
   in `DatasetProvenance`. Maintain input hashes and acquisition provenance in
   the project that supplies the dataset.
2. Define an ordered `BandSchema` with names, scale divisor, radiometric offset,
   and nodata sentinel. Define a `CropTaxonomy` with explicit class order and a
   separate void ID. Record the crosswalk when importing external labels.
3. Construct a `SatelliteObservationCube` from arrays or use
   `load_geotiff_observation_cube` with `[geo]`. Inputs must share a projected
   CRS, dimensions, and square north-up grid. The loader allows at most
   0.000001 pixel of absolute discrepancy at each corner in each axis.
   Pixel-width and pixel-height magnitudes must agree within 1e-9 relative.
   Rotation, shear, flips, geographic grids, and incompatible grids require
   explicit preprocessing. Resampling method and validity-mask handling belong
   in that preprocessing record.
4. GeoTIFF band descriptions, when populated, must match the schema in order.
   Unlabelled bands rely on the caller's order. The loader preserves raw sample
   units, does not apply GDAL scale/offset, and maps GDAL masks, declared nodata,
   and non-finite samples to the schema sentinel or NaN. Choose a sentinel
   outside the valid raw-data range. Configure downstream quality and
   reflectance functions for the sensor and radiometry. The built-in screening
   thresholds are Sentinel-2 heuristics.
5. Keep native affine and extent in CRS units and resolution in metres.
   `project_to_wgs84` returns latitude, longitude in degrees. Use an explicit
   external reprojection step before combining grids or comparing extents.
6. Record observed, observed-derived, model-estimated, and simulated evidence
   in their respective layers, with timestamps and citations. Synthetic
   geometry is excluded from default evidence queries and twin export.
   Demonstrations may opt in with `include_synthetic_geometry=True`.

A benchmark identifier is descriptive. Canonical PASTIS metadata plus a
compatible tile and CRS allow historical context. This is a declaration made
by the caller. A dataset-specific evaluation requires independently verified
inputs, splits, and appropriate baselines.
