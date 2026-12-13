# ADR-0003: Scientific Evaluation Gates and Data-Layer Separation

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
During `exp002`, auditing the official multitemporal crop demo subset revealed that `val` and `test` share all 250 chips, train/val chips are spatially interleaved on the same grid, and omitting `datamodule.aug` in standalone evaluation collapsed mIoU from `0.2011` to `0.0295`.

## Decision
1. Enforce automated pre-training leakage checks in the dataset's **native projected CRS** (`agri_terramind.eval.audit_split_leakage`).
2. Never report validation metrics as independent test performance; require spatially blocked (and where available temporally held-out) test splits for all benchmark claims.
3. Require every experiment to store an immutable `manifest.json` validated by `agri_terramind.experiments.validate_manifest`.
4. Strictly separate **Observed** sensor/field data, **AI-Estimated** predictions, and **Simulated** physical model outputs across schemas and documentation.

## Consequences
- Prevents inflated accuracy claims from spatial autocorrelation or val/test duplication.
- Ensures full reproducibility and scientific defensibility as the platform scales to European agricultural datasets.
