# TerraDune M6.4 handoff

The active branch is `feature/pypi-release`. M6.3-R recovery was accepted at
`88edc28419e0dd46b743319026b54b12dfcc3441`. That commit retains the original
AGY handoff and recovery instructions.

M6.4 hardens GeoTIFF alignment, CRS validation and benchmark applicability,
restores Ruff, packages the sdist fixtures and adds a new install/build matrix.
The standalone synthetic example exercises screening, spectral indices,
geometry, custom taxonomies, adapters, evidence validation, WOFOST and twin
export from a clean wheel installation.

- [Release readiness report](docs/M6_4_RELEASE_READINESS.md)
- [Installed-wheel quickstart](docs/QUICKSTART.md)
- [API inventory](docs/API.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md)
- [GitHub CI](https://github.com/sathwikio/terradune/actions/workflows/ci.yml?query=branch%3Afeature%2Fpypi-release)

Local combined regression results were 102 passing tests on Python 3.11,
3.12 and 3.13 with exact statement coverage of 93.07444966608954%. Strict
Twine, 12 clean-wheel runs, the extracted sdist suite and frontend checks
passed. The recommended first library release is 0.1.0, pending review.
The current engineering metadata remains 1.0.0.

The next gate is independent review. Preserve `main`, all historical tags,
and the archived research results. Publisher setup, index uploads, tags,
and any merge require separate maintainer authorization. Synthetic portability
checks and archived French reference parity support software verification.
Real-world international agronomic validation remains outside this milestone.
