# ADR-0007: M3.1 Unified System 1 Contracts, Lineage Guards & Deterministic Capability Routing

- **Status:** Accepted (M3.1 — `feat/m3-system1-routing`, staged for M3 integration)
- **Date:** 2026-12-13

## Context

Milestone M2 (`v0.4.0-m2-terramind-eval`) preserved two complementary, SHA-256-verified System 1 perception models trained on PASTIS Official Folds 1–3 (`60` patches, `T=6` quality-screened 10-band Sentinel-2 L2A):
1. `lightgbm_balanced` (`checkpoints/v0.4.0-m2/lightgbm/lightgbm_balanced.joblib`) — stronger global pixel accuracy and sharp `10 m` spectral/small-crop separation, but fragmented boundaries (`1.72×` GT boundary density on Val Fold 4) and sharper/overconfident probabilities (`mean_max_prob = 0.8080`, `ECE = 0.0862`).
2. `tm_small_ft4_doy_attn_wce` (`checkpoints/v0.4.0-m2/terramind/tm_small_ft4_doy_attn_wce_weights.pt`) — smoother, coherent parcel interiors (`0.80×` GT boundary density on Val Fold 4) and stronger performance on spatially textured crops (`Meadow`, `Winter barley`, `Spring barley`, `Sunflower`, `Winter durum wheat`, `Winter triticale` on Val Fold 4), but lower boundary recall (`0.4734`) and softer probabilities (`mean_max_prob = 0.5709`, `ECE = 0.1190`).

Before building persistent spatiotemporal memory (M3.2, DuckDB) and deterministic System 2 reasoning (M3.3), M3.1 must establish unified inference contracts, strict lineage/leakage enforcement, validation-only capability profiling, and deterministic inference-time routing with explicit disagreement and abstention.

## Decisions

### 1. Unified System 1 Inference & Provenance Contracts (`src/agri_terramind/perception/contracts.py`)
- Both LightGBM and TerraMind outputs are normalized into immutable `System1InferenceOutput` records with:
  - Hard-enforced `provenance_layer = "ai_estimated"` (never `"observed"` or `"simulated"`).
  - `SpatialMetadata` (`patch_id`, `tile`, `native_crs="EPSG:2154"`, `resolution_m=10.0`, `shape_hw`).
  - `TemporalMetadata` enforcing monotonic ISO dates and causal `max_date` guarding (rejecting future acquisition dates).
  - Verified probability simplex `[C, H, W]` (`C=19`, excluding `Void=19`).

### 2. Checkpoint Integrity, Dataset Fingerprint Reconciliation & LORO Leakage Guards (`lineage.py`)
- `verify_bundle_integrity()` verifies all files in `bundle_manifest.json` in-place (read-only) by byte size and full 64-character SHA-256 before inference or routing.
- `reconcile_dataset_fingerprints()` explicitly reconciles `exp004`'s `bronze_manifest.json` SHA-256 (`ddd61c98...`) against `prepare_kaggle_cache_job.py`'s sorted `member:sha256` inventory hash (`ef31669c...`) over the identical 202 Bronze files (verified bit-identical patch IDs and `5,898,240`-pixel train-fold norm stats).
- A post-hoc full SHA-256 `bundle_manifest.json` was added to gitignored `checkpoints/v0.4.0-m2/dataset/`; it records the prior 16-char prefix (`f6dfd4c3e8f8705c`) and explicitly documents that a newly generated full hash does not retroactively prove historical identity beyond that prefix.
- `ModelLineage.assert_eligible_for_fold()` blocks training folds (`1, 2, 3`) and guards held-out Test Fold `5`.
- `ModelLineage.assert_eligible_for_loro_region()` and `audit_loro_checkpoint_availability()` **block** evaluating the preserved official checkpoints on any LORO regional holdout because both models trained on all 4 French regions (`t30uxv`, `t31tfj`, `t31tfm`, `t32ulu`).

### 3. Explicit Separation of Probability, Calibration, Uncertainty & Metric CIs (`calibration.py`)
`ModelCapabilityProfile` strictly separates four distinct statistical quantities (built exclusively from eligible validation data; `source_split="test"` raises `ValueError`):
1. **Model probability:** raw `mean_max_probability` and per-pixel class probabilities $p(y=c \mid x)$.
2. **Empirical calibration:** `ECE`, `MCE`, multi-class `Brier score`, and 10-bin reliability tables (`compute_empirical_calibration`).
3. **Predictive uncertainty (GT-free):** normalized Shannon entropy $H(p)/\log(C)$, `p95` entropy, top-2 margin, and inter-model Jensen-Shannon divergence $\text{JSD}(p_{\text{lgbm}} \| p_{\text{tm}})$.
4. **Aggregate metric confidence intervals:** patch-level 95% bootstrap CIs (`bootstrap_patch_metric_ci`).

### 4. Deterministic Inference-Time Routing, Disagreement & Abstention (`router.py`)
- `DeterministicSystem1Router` uses **only inference-time signals** ($p_{\text{lgbm}}$, $p_{\text{tm}}$, normalized entropies, JSD) combined with Validation Fold 4 per-class capability weights (never ground-truth labels, future acquisition dates, or held-out regional labels).
- Three deterministic strategies are implemented and benchmarked on Validation Fold 4 (`297,019` valid pixels, zero retraining, zero Test Fold 5 access):
  - `capability_weighted_prob`: Full `mIoU = 0.3684`, `F1 = 0.4714`, `Acc = 75.41%`, `BF1@10m = 0.6625`, `ECE = 0.0869`, `Brier = 0.3636`.
  - `uncertainty_gated_fusion` (**default**): Full `mIoU = 0.3675`, `F1 = 0.4709`, `Acc = 75.19%`, `BF1@10m = 0.6633`, **`ECE = 0.0633`**, **`Brier = 0.3612`**, boundary density `1.39×` (down from LightGBM `1.72×`). Selective non-abstained (`72.3%` coverage): `mIoU = 0.4136`, `Acc = 83.97%`.
  - `class_specialist_switch`: Full `mIoU = 0.3629`, `F1 = 0.4691`, `Acc = 74.10%`, `BF1@10m = 0.6596`, `ECE = 0.0859`.
- **Inter-model disagreement signal:** Across Val Fold 4, models agree on `69.4%` of valid pixels (`85.13%` accuracy when agreeing vs. `52.64%` when disagreeing under `uncertainty_gated_fusion`), validating disagreement + JSD as an informative abstention trigger for System 2 reasoning.

## Consequences & Documented Limitations

- **Validation Optimism Caveat:** Validation Fold 4 routing results are in-sample with respect to the 19-class Val-Fold-4 capability weights, and `tm_small_ft4_doy_attn_wce` used Val Fold 4 for early-stopping checkpoint selection (`patience=9`). True out-of-sample routing generalization will be evaluated **once** on held-out Test Fold 5 in **M3.4 (`feat/m3-integrated-eval`)**.
- **LORO Checkpoint Limitation:** Zero fold-specific LORO checkpoints exist in `checkpoints/v0.4.0-m2/`. Future out-of-region LORO routing evaluation requires either explicit human approval to train/preserve 4 fold-specific LORO checkpoint pairs or restricting regional-shift reasoning to historical `exp004`/`exp005` LORO priors.
- **M3.2 Readiness:** `RoutedPredictionRecord` and `evidence_provenance` provide a stable, SHA-256-grounded `ai_estimated` payload ready for ingestion into the M3.2 DuckDB persistent spatiotemporal memory layer (`feat/m3-spatiotemporal-memory`).
