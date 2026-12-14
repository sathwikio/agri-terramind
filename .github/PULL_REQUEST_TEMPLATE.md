## Summary

<!-- Concise description of what changed and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature / enhancement
- [ ] Scientific evaluation / experiment documentation
- [ ] Documentation / repository governance

## Scientific Integrity & Provenance Checklist

- [ ] **Epistemic separation preserved:** `Observed`, `Observed-Derived`, `AI-Estimated`, and `Simulated` layers remain strictly distinct.
- [ ] **Honest reporting:** All reported numbers are actual measured outputs (no fabricated metrics, synthetic imagery interpolation, or unverified agronomic claims).
- [ ] **Limitations preserved:** Existing scientific caveats (no field yield GT in PASTIS, unevaluated M3 LORO, deterministic sensitivity vs. probabilistic CI) are not weakened.
- [ ] **No ground-truth leakage:** PASTIS ground-truth labels remain isolated to offline evaluation and excluded from browser bundles.

## Testing, Security & Reproducibility Checklist

- [ ] Python quality gates pass (`uv run ruff check src tests`, `uv run mypy src/agri_terramind`, `uv run pytest --cov=src/agri_terramind`).
- [ ] Frontend quality gates pass if `web/` changed (`cd web && npm run typecheck && npm test && npm run build`).
- [ ] New or modified behavior includes automated tests; existing tests are preserved without skipping or weakening assertions.
- [ ] No credentials, personal paths/emails, raw datasets, or large checkpoints are committed.
- [ ] Third-party data/model/imagery attributions are accurate in `NOTICE` and `CITATION.cff`.
