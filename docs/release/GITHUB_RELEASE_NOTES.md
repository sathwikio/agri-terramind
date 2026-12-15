# Draft GitHub release notes — TerraDune 0.1.0

TerraDune's first public Python-library release provides evidence-grounded
tools for agricultural Earth observation and crop simulation. This release
line is versioned separately from the historical research application.

- Screen satellite observations, compute spectral indices, and define sensor
  band schemas and crop taxonomies.
- Load aligned GeoTIFFs with the optional `geo` extra, persist dated
  evidence in DuckDB, and validate reasoned claims against their provenance.
- Wrap model callables, load weather CSVs, and run optional PCSE/WOFOST
  simulations. Export geographically referenced static twin bundles.
- Follow the installed-wheel quickstart through a complete synthetic field
  workflow and inspect the evidence, predictions, and simulated results.

Verified on Linux with Python 3.11, 3.12 and 3.13. The standalone example and
archived French reference checks support software verification. International
scientific validation and full historical replay remain follow-up work.

[Quickstart](../QUICKSTART.md) · [API](../API.md) ·
[Scientific limitations](../SCIENTIFIC_LIMITATIONS.md) ·
[Artifact inventory](ARTIFACT_INVENTORY.md) · [SHA-256 checksums](SHA256SUMS)
