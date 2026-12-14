# Contributing to TerraDune

Thank you for your interest in contributing to **TerraDune**. This project is an evidence-grounded agricultural digital twin research prototype governed by strict scientific reproducibility and provenance standards.

By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Development Workflow

1. **Branching:** Create a narrowly scoped branch from `main` using a descriptive prefix (`feat/...`, `fix/...`, `docs/...`).
2. **Design & Scope:** Review [ARCHITECTURE.md](ARCHITECTURE.md), [EVAL.md](EVAL.md), and the relevant Architecture Decision Records under [docs/adr/](docs/adr/) before proposing structural changes.
3. **Tests Required:** Every new feature, bug fix, or pipeline change must include automated tests. Preserve all existing regression tests—never weaken, skip, or delete failing tests to obtain a passing result.
4. **Local Quality Gates:** Run both Python and frontend checks before opening a pull request:

   ```bash
   # Python lint, static typing, and offline test suite (with optional PCSE/WOFOST extra)
   uv sync --extra dev --extra sim
   uv run ruff check src tests
   uv run mypy src/agri_terramind
   uv run pytest --cov=src/agri_terramind --cov-report=term-missing

   # Frontend TypeScript check, unit tests, and production build
   cd web
   npm ci
   npm run typecheck
   npm test
   npm run build
   ```

5. **Pull Requests:** Complete every applicable item in [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) and ensure GitHub Actions CI (`quality` and `frontend` jobs) passes.

---

## Scientific Integrity & Provenance Rules

Contributions that touch models, data pipelines, DuckDB memory, System 2 reasoning, simulation, or visualization must uphold these non-negotiable invariants:

- **Epistemic Separation:** Strictly distinguish **observed** measurements, **observed-derived** indices, **AI-estimated** outputs, and **simulated** physical-model outputs at both schema and presentation levels.
- **No Fabricated Evidence:** Record actual measured metrics, hardware, seeds, dependency versions, and limitations. Never use LLMs or synthetic placeholders to fabricate scientific measurements or ground-truth claims.
- **Causal & Spatial Isolation:** Preserve spatial leakage guards (`EPSG:2154`), `ABSTAINED_CLASS_ID = 255` sentinel handling, and 4-timestamp `As-Of` causal cutoffs so future observations cannot leak into historical claims.
- **No Ground-Truth Leakage in Public Bundles:** Static web exports (`web/public/data/`) must exclude ground-truth crop labels (`ground_truth_excluded=True`).
- **Repository Hygiene:** Never commit credentials, personal emails, local machine paths, raw satellite datasets, trained checkpoints, or unverified third-party assets.

---

## AI-Assisted Contributions

- Both human and AI-assisted contributors must follow this guide, [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), and the detailed agent governance rules in [AGENTS.md](AGENTS.md).
- All AI-assisted edits must be reviewed, verified against actual local test and runtime outputs, and owned by a human contributor before submission.
- Upstream contributions to `IBM/terramind` or `torchgeo/terratorch` are developed in separate upstream fork branches and follow the target repository's contribution and disclosure policies.


## Library verification

Install `uv sync --locked --extra dev --extra geo --extra sim`. Run
`uv run --no-sync ruff check src tests examples`,
`uv run --no-sync mypy src/terradune src/agri_terramind`, and
`uv run --no-sync pytest --cov=src/terradune --cov-report=term-missing`.
CI uses statement counts to enforce 93.00% coverage before rounding.
Exercise affected extras with the installed-wheel quickstart. Preserve
archived scientific records and describe synthetic inputs in test reports.

See [versioning](docs/VERSIONING.md) and the [release checklist](docs/RELEASE_CHECKLIST.md).
