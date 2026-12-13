# Roadmap

## M0 — Foundation & Verified Baselines (`v0.1.0-baseline`) — **Complete**
- Validate remote GPU/CPU compute (Colab T4, Kaggle T4×2, GCP `e2-standard-2`).
- Run and archive `TerraMind-1.0-tiny` any-to-any generation baseline (`exp001`).
- Run and archive `TerraMind-1.0-small` 3-epoch multitemporal crop baseline + leakage audit (`exp002`).
- Establish `agri-terramind` private repo, `sathwikio/terramind` public contribution fork, CI, tests, ADRs, and evaluation governance.

## M1 — European Agricultural Data Foundation (`v0.2.0-m1-data-foundation`) — **Complete**
- Selected and documented **PASTIS** (`DOI: 10.5281/zenodo.5012942`, `CC-BY-4.0`) in ADR-0004.
- Built and verified the Bronze→Silver→Gold pipeline (`src/agri_terramind/data/pastis.py`, `scripts/run_pastis_pipeline.py`) with atomic writes, SHA-256 corrupt-file recovery, `NORM_S2_patch.json` ingestion, Silver GeoParquet (`2,433` rows in `EPSG:2154`), `80/80` validated native-UTM `10.0 m` Gold COGs, and `20` validated OGC STAC Items (`proj` + `sci` extensions).
- Audited all `2,433` official PASTIS patches in `EPSG:2154` (`0` geometric overlaps, min inter-split centroid distance `2,557.23 m`).

## M2 — Cloud Screening, Non-AI Baseline & Controlled TerraMind Fine-Tuning (`v0.4.0-m2-terramind-eval`) — **Complete**
- **M2 Attempt 1 (`v0.3.0-m2-ml-baseline`) — Complete:**
  - Implemented and tested read-only 10-band Sentinel-2 cloud, cloud-shadow, snow, and partial-band `-10000` nodata screening (`src/agri_terramind/data/cloud_screening.py`) with `max_date` temporal guarding; reduced mean invalid pixels from `19.74%` → `0.36%` and boosted Val Fold 4 mIoU by `+0.0799` (`0.2679` → `0.3478`).
  - Expanded PASTIS ingestion 5× to 100 unbiased stratified random patches (`1.64M` pixels, `1,480.51 MiB`, `dataset_fp = ddd61c983805`) with train-only normalization, `Void=19` exclusion, and native-CRS `EPSG:2154` leakage audits.
  - Benchmarked Random Forest vs. LightGBM on Val Fold 4; selected `lightgbm_balanced`, achieving **Official Test Fold 5 `mIoU = 0.3712` (`F1 = 0.4902`, `Acc = 73.33%`)** and **4-fold LORO Aggregate `mIoU = 0.2167` (`F1 = 0.2935`, `Acc = 66.52%`)**.
- **M2 Attempt 2 (`v0.4.0-m2-terramind-eval`, `exp005`) — Complete:**
  - Evaluated `terramind_v1_tiny` and `terramind_v1_small` (10-band `S2L2A`, `224×224` preserving pretrained `pos_emb`, `Void=19` excluded, train-only normalization/weights) against `lightgbm_balanced` on the identical 100-patch PASTIS dataset (`T=6`, `seed=42`).
  - Added acquisition-date `DOYTemporalAttentionFusion` (`+0.0648` Val mIoU over mean pooling; verified monotonic dates with zero leakage) and selective 4-block fine-tuning (`tm_small_ft4_doy_attn_wce`: Val Fold 4 `mIoU = 0.3283`, Official Test Fold 5 `mIoU = 0.3249`, `F1 = 0.4364`, `Acc = 71.89%`, `B-Prec@10m = 0.5936` with coherent `0.71×` boundary density vs. LightGBM refit `B-Prec@10m = 0.5297–0.5395` / `1.67×–1.71×` fragmentation, though TerraMind misses some parcel edges with `BF1@10m = 0.5042` vs `0.6351–0.6410`; 4-fold LORO Aggregate `0.2171` vs `0.2167` = virtual parity within noise).
  - Preserved durable SHA-256-verified weights for both models outside Git (`checkpoints/v0.4.0-m2/`, gitignored) with bit-exact Test Fold 5 restoration & inference parity; expanded automated suite to `39` passing tests (`92%` coverage).

## M3 — System 2 Evidence-Based Agricultural Reasoning & Spatiotemporal Memory (Next)
- **System 1 Perception Layer (Ready):** Integrate both verified System 1 models (**LightGBM** + **TerraMind**) with capability-based model selection/routing (LightGBM for sharp 10 m spectral/small-crop accuracy; TerraMind for coherent parcels and textured crops like Grapevine/Soybeans).
- **System 2 Reasoning Agents:** Build evidence-based agricultural reasoning agents consuming System 1 predictions, explicit uncertainty (`bootstrap CIs`, per-class precision/recall), and data provenance.
- **Persistent Spatiotemporal Memory & Strict Provenance Separation:** Store parcel-level time series enforcing strict separation between **Observed** satellite measurements, **AI-Estimated** crop classifications/uncertainties, and **Simulated** outputs.
- **Optional Future Perception Upgrades (Non-Blocking for M3 System 2):** Scaling to PASTIS-R (Sentinel-1 + Sentinel-2), larger training subsets, high-resolution `10 m` skip-connection decoders, and hybrid LightGBM+TerraMind ensembles.

## M4 — Physical Simulation Coupling
- Couple System 1 perception and System 2 reasoning with established crop/hydrology simulation engines (e.g., WOFOST/PCSE, SWAT) — never replacing physics simulators with LLM text generation.

## M5 — Interactive 3D Agricultural Digital Twin
- Build interactive 3D terrain and weather-style scientific visualization over verified geospatial products, System 1/2 evidence, and simulator outputs.
