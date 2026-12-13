# ADR-0007: M3.1 Unified System 1 Contracts, Lineage Guards & Deterministic Capability Routing

- **Status:** Accepted (M3.1 — `feat/m3-system1-routing`, hardened for M3 integration)
- **Date:** 2026-12-13

## Context

Milestone M2 (`v0.4.0-m2-terramind-eval`) preserved two complementary, SHA-256-verified System 1 perception models trained on PASTIS Official Folds 1–3 (`60` patches, `T=6` quality-screened 10-band Sentinel-2 L2A):
1. `lightgbm_balanced` (`checkpoints/v0.4.0-m2/lightgbm/lightgbm_balanced.joblib`) — stronger pooled pixel accuracy and sharp `10 m` spectral/small-crop separation, but fragmented boundaries (`1.72×` GT boundary density on Val Fold 4) and sharper probabilities (`mean_max_prob = 0.8080`, `ECE = 0.0862`).
2. `tm_small_ft4_doy_attn_wce` (`checkpoints/v0.4.0-m2/terramind/tm_small_ft4_doy_attn_wce_weights.pt`) — smoother parcel interiors (`0.80×` GT boundary density on Val Fold 4) and stronger performance on spatially textured crops (`Meadow`, `Winter barley`, `Spring barley`, `Sunflower`, `Winter durum wheat`, `Winter triticale` on Val Fold 4), but lower boundary recall (`0.4734`) and softer probabilities (`mean_max_prob = 0.5709`, `ECE = 0.1190`).

Before building persistent spatiotemporal memory (M3.2, DuckDB) and deterministic System 2 reasoning (M3.3), M3.1 establishes strict spatial, temporal, lineage, calibration, and abstention contracts.

## Decisions

### 1. Unified Inference, Spatial Alignment & Temporal Compatibility Contracts (`contracts.py`)
- Both LightGBM and TerraMind outputs are normalized into immutable `System1InferenceOutput` records with hard-enforced `provenance_layer = "ai_estimated"` and validated probability simplexes (`[C, H, W]`, finite, non-negative, unit-sum, unique `class_names`).
- `SpatialMetadata.assert_spatial_compatible()` enforces exact alignment between model outputs across `patch_id`, `tile`, `native_crs`, `utm_epsg`, `resolution_m`, `shape_hw`, `affine_transform`, `extent`, and per-record `fold`.
- `TemporalMetadata.assert_temporal_compatible()` enforces identical `acquisition_dates`, causal observation cutoff (`max_date`), `max_displacement_days`, and `date_provenance`, rejecting any future acquisition date `> max_date`.
- `DeterministicSystem1Router.route_patch()` enforces spatial compatibility, temporal compatibility, exact `class_names` ordering, and exact `ModelLineage.assert_matches_lineage()` (model identity, `run_id`, checkpoint SHA-256 map, training folds/regions, and dataset fingerprints) against the router's capability profiles.

### 2. Validation Isolation, Lineage Verification & M2 Reconciliation (`lineage.py`, `calibration.py`)
- `build_validation_capability_profile()` refuses to trust caller-supplied `source_split` / `eligible_folds` alone: every record must carry an explicit `spatial.fold`, match the profile's `ModelLineage` and `class_names`, and pass `assert_eligible_for_fold(fold, allow_test=False)` (blocking training folds `1–3` and held-out Test Fold `5` even if mislabeled as `"val"`).
- **Dataset Fingerprint Reconciliation:** `exp004` hashed JSON-serialized `bronze_manifest.json` (`ddd61c98...`), while `prepare_kaggle_cache_job.py` hashed sorted `member:sha256` lines over the identical 202 PASTIS Bronze files (`ef31669c...`). Verified bit-identical 100 patch IDs and `5,898,240`-pixel train-fold norm stats (`max_norm_abs_diff = 0.0`).
- **Original vs. Preserved M2 Metric Differences (Measured Causes vs. Plausible Explanations):**
  - `lightgbm_balanced` (`exp004` Test `0.3712` [18 classes] vs. preserved `0.3503` [19 classes]; Val `0.3478` vs. `0.3523`):
    - *Measured cause:* Sparse false-positive `Potatoes` predictions on Test Fold 5 (0 GT pixels) switched `Potatoes` from `None` (excluded) to `0.0000` (included), shifting the macro denominator `18 → 19` (`18`-class equiv. `0.3698`, accounting for `-0.0195` of `-0.0209`). Exact `SEED + i_local`, `lightgbm 4.6.0`, and norm stats were verified.
    - *Plausible (unisolated) explanation:* Residual Val (`+0.0045`) and 18-class Test (`-0.0014`) deltas are plausibly due to multithreaded histogram-binning non-determinism (`n_jobs=-1`) across Colab 2-vCPU vs. T4-host CPU hardware (not isolated by an `n_jobs=1` ablation).
  - `tm_small_ft4_doy_attn_wce` (`exp005` Val `0.3283` / Test `0.3249` vs. preserved Val `0.3310` / Test `0.3013`):
    - *Measured facts:* Identical dataset cache, train-only normalization, architecture, hyperparameters, and `SEED=42`.
    - *Plausible (unisolated) explanation:* Run-to-run variance is plausibly attributable to small-sample (`N=60`) GPU/cuDNN/DataLoader non-determinism across independent runs (not isolated by deterministic cuDNN-locked multi-seed ablations).

### 3. Calibration Availability, Pooled vs. Patch-Mean Metrics & Explicit Abstention (`calibration.py`, `router.py`)
- **Zero-Sample Calibration Unavailability:** When `n_valid_pixels == 0`, `compute_empirical_calibration()` returns `is_available=False`, `unavailable_reason="zero_valid_pixels_after_ignore_mask"`, and `ece = mce = brier_score = None` — never `0.0` (which would falsely imply perfect calibration).
- **Pooled vs. Patch-Mean Metric Distinction:** Outputs explicitly separate **pooled pixel-level confusion-matrix metrics** (`pooled_macro_miou`, `pooled_macro_f1`, `pooled_overall_pixel_accuracy`) from **per-patch mean metrics and 95% bootstrap CIs** (`mean_patch_miou_ci`, `mean_patch_acc_ci`, `mean_patch_bf1_tol1_ci`), which differ because not all 19 classes appear in every patch.
- **Explicit Abstention Sentinel (`ABSTAINED_CLASS_ID = 255`):** `RoutedPredictionRecord.accepted_class` (aliased as `routed_class`) writes `255` on all abstained pixels so downstream consumers cannot silently treat abstained pixels as valid crop classifications (`0..18`). `require_accepted_pixel(y, x)` raises `ValueError` on abstained pixels; `raw_argmax_class` is retained strictly for full-coverage diagnostic evaluation.
- **Default Strategy (`uncertainty_gated_fusion`):** Preserved as default on Val Fold 4 (`pooled_macro_miou = 0.3675`, `pooled_overall_pixel_accuracy = 75.19%`, `BF1@10m = 0.6633`, `ECE = 0.0633`, `Brier = 0.3612`, boundary density `1.39×`; selective accepted-only at `72.3%` coverage: `pooled_macro_miou = 0.4136`, `pooled_overall_pixel_accuracy = 83.97%`; agreement rate `69.4%` with `85.13%` accuracy when models agree vs. `52.64%` when they disagree).

## Consequences & Documented Limitations

- **M3 LORO Evaluation Is UNAVAILABLE:** Zero fold-specific regional holdout checkpoints exist in `checkpoints/v0.4.0-m2/` (both preserved models trained on all 4 French regions). `audit_loro_checkpoint_availability()` explicitly reports `loro_evaluation_status = "unavailable"`, and `ModelLineage.assert_eligible_for_loro_region()` blocks in-region evaluation as out-of-region.
- **Validation Optimism Caveat:** Val Fold 4 routing metrics are in-sample with respect to the 19-class Val-Fold-4 capability weights (and TerraMind's Val-Fold-4 early stopping); out-of-sample routing generalization will be evaluated **once** on held-out Test Fold 5 in M3.4 (`feat/m3-integrated-eval`).
- **Post-Hoc Dataset Full Hash:** `checkpoints/v0.4.0-m2/dataset/bundle_manifest.json` was generated post-hoc during M3.1 preflight (matching the prior 16-char prefix `f6dfd4c3e8f8705c` but not retroactively proving historical identity beyond that prefix).
