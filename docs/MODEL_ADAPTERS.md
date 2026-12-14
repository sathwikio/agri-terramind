# Model integration

Use `CallableSegmentationAdapter` to wrap a predictor accepting a
`SatelliteObservationCube`. Its output is a float probability array
`[class, row, column]` in the exact order of your `CropTaxonomy`. Provide a
`ModelLineage` with the model family, weight and input fingerprints, split
assignments, and seed convention. The adapter returns a
`System1InferenceOutput` with the observation metadata and the
`ai_estimated` provenance layer.

A tabular estimator with `predict_proba` can use
`TabularPixelModelAdapter`. Its feature extraction is Sentinel-2-specific.
Adapters do not install or load any training framework or download weights.
Keep framework dependencies and license review in the consuming project.

The standalone example shows a NumPy callable and a LightGBM predictor with
the same output contract. DuckDB's existing lineage registry supports the
historical LightGBM and TerraMind families. Other adapters can return
predictions in memory. The twin exporter currently consumes precomputed
probability NPZs in two legacy slots and a corresponding AI estimate in memory.
Its compatibility slot labels can be misleading for custom models. The
demonstration twin discloses that both slots contain the same synthetic model
scores. There is no evidence of independent model agreement.
