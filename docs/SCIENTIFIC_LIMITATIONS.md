# Scientific limitations

- Synthetic inputs exercise software and provenance contracts. They provide
  no estimates of geographic transfer, calibration, crop accuracy, or yield.
- The archived French study concerns 2018–2019 PASTIS observations. Fold 5
  had prior M2 exposure. M3 regional transfer remains unevaluated because
  matching region-held-out checkpoints are unavailable in the public archive.
- The evidence validator tests citations and provenance categories. It does
  not evaluate whether a field-level agronomic diagnosis is true.
- WOFOST scenarios use model assumptions for crop, soil, initial state,
  management and weather. The archived French scenario range is sensitivity
  analysis, with no field-level yield/soil validation. Synthetic simulations
  demonstrate execution only.
- The built-in WGS84 UTM inverse uses a truncated series and six-decimal
  output. Across 45 sampled interior points in zones 1N, 14N, 60N, 22S and
  56S, the independent comparison is limited to the sampled coordinates.
  Use a geodetic tool for survey-grade work, grids beyond UTM limits,
  and explicit datum transformations. Lambert-93 output also rounds to
  six decimals. The generic projection entry point returns latitude before
  longitude and raises `ValueError` for invalid inputs or unsupported CRSs.
- The M5 basemap is undated context. Its imagery terms are independent
  of TerraDune's source license.

See [EVAL.md](../EVAL.md) for historical protocols and [NOTICE](../NOTICE)
for source attribution and rights.
