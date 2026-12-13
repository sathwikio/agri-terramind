# Contributing

## Development Workflow
1. Create a narrowly scoped branch from `main` (e.g., `feat/spatial-blocking`, `fix/manifest-check`).
2. Keep changes focused and add unit tests for new or modified behavior.
3. Run local checks before committing:
   ```bash
   uv run ruff check src tests
   uv run mypy src/agri_terramind
   uv run pytest
   ```
4. Never commit credentials, raw datasets, model checkpoints, or personal machine paths.

## AI-Assisted Contributions
- All AI-assisted edits must be reviewed, verified against actual test/runtime outputs, and owned by the human repository maintainer.
- Upstream contributions to `IBM/terramind` or `torchgeo/terratorch` are prepared on separate branches in `sathwikio/terramind` and follow the target project's contribution and disclosure guidelines.
