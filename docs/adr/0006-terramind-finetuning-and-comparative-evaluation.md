# ADR-0006: Controlled TerraMind Fine-Tuning, DOY Temporal Attention & Comparative Evaluation (M2 Attempt 2)

- **Status:** Accepted
- **Date:** 2026-12-13

## Context
Milestone M2 Attempt 2 evaluates whether IBM/ESA **TerraMind** (`terramind_v1_tiny` / `terramind_v1_small`, 10-band `S2L2A`) provides measurable advantages over our verified `lightgbm_balanced` baseline (`exp004`: Official Test Fold 5 `mIoU = 0.3712`, 4-fold LORO `mIoU = 0.2167`) on the **identical 100-patch PASTIS dataset** (`per_fold_tile=5`, `seed=42`, `T=6` quality-screened observations, `Void=19` excluded).

## Key Architectural Findings & Decisions

1. **Spatial Input Resolution (`128×128 → 224×224` bilinear, logits `224×224 → 128×128`):**
   - Our Colab T4 smoke test revealed that passing `backbone_img_size=128` causes `terramind` to skip its pretrained `pos_emb` (`[1, 196, D]` vs `[1, 64, D]`) and randomly initialize it — leaving frozen positional embeddings as random noise.
   - Resizing inputs to `224×224` loads **100% of pretrained weights with zero warnings** while evaluating all losses and metrics at native `10 m` (`128×128`) resolution.

2. **Acquisition-Date (DOY) Conditioned Temporal Attention (`DOYTemporalAttentionFusion`):**
   - Inspection of `terratorch 1.2.16` confirmed that `terratorch.models.utils.TemporalWrapper.forward(x)` does **not** accept acquisition dates natively, and `pooling="mean"` collapses seasonal phenology.
   - Auditing the 600 quality-selected frames revealed temporal displacement up to **`75` days** (`p95 = 50` days, `40/600` frames shifted `>30` days).
   - Adding a lightweight (`151K` params) sinusoidal DOY + season-progress attention fusion module (`[sin(DOY), cos(DOY), season_progress]`) boosted Validation Fold 4 mIoU by **`+0.0648`** (`0.2190 → 0.2838`) over `TemporalWrapper(pooling="mean")`.

3. **Selective Backbone Fine-Tuning & Class-Weighted Loss:**
   - `sqrt_inv` class weights (computed strictly from training masks, excluding `Void=19`) boosted `terramind_v1_tiny` by **`+0.0397 mIoU`** (`0.1364 → 0.1761`).
   - Selective unfreezing of the last 4 ViT blocks + `encoder_norm` with differential AdamW LR (`backbone_lr=1e-4`, `head_lr=1e-3`) further boosted `terramind_v1_small` + DOY-attn to **Validation Fold 4 `mIoU = 0.3283`** (`+0.0445` over frozen). Adding soft Dice loss slightly degraded Val mIoU (`0.3109`).

4. **Compute & Off-VM Checkpoint Persistence:**
   - Kaggle CPU cached the exact 100-patch dataset (`139 MiB`, `0.0h` GPU quota), verifying bit-for-bit normalization parity with `exp004`.
   - Kaggle T4×2 batch GPU remained `QUEUED` for `>45 min`; Colab Free Tier T4 provisioned in `5 s` and executed all 10 training/LORO runs in `1,491.61 s` (`905.1 MiB` peak VRAM, `$0` cost).
   - `export_checkpoint_bundle` / `verify_and_restore_checkpoint_bundle` verified live epoch-5 interruption recovery with SHA-256 checksums and **exact validation metric parity (`0.0719 == 0.0719`)** in `1.666 s`.

## Empirical Verdict & Consequences
- **Transparent scientific outcome:** On the 100-patch (60-train) regime, TerraMind Small (`tm_small_ft4_doy_attn_wce`) achieves:
  - **Official Test Fold 5:** `mIoU = 0.3249`, `F1 = 0.4364`, `Acc = 71.89%` (trails `exp004` official LightGBM `0.3712 / 0.4902 / 73.33%` globally, though beating LightGBM on spatially textured/medium-rare crops: Grapevine `+0.1469`, Soybeans `+0.1276`, Leguminous fodder `+0.0887`, Fruits/veg/flowers `+0.0482`, Winter triticale `+0.0399`). GPU inference on Tesla T4 was `28.79 ms/patch` vs. LightGBM CPU inference (`4,335 ms/patch` on 2-vCPU Colab / `1,300 ms/patch` on 4-vCPU Kaggle — hardware-dependent, not an algorithmic speedup claim).
  - **Visual Coherence vs. Crop Boundaries:** TerraMind produces fewer fragmented predictions (`0.71×` boundary density) and higher Boundary Precision@10m (`0.5936` vs `0.5297–0.5395` for LightGBM refits), **but misses some agricultural parcel boundaries** (`Boundary Recall@10m = 0.4382` vs `0.7897–0.7929`; `BF1@10m = 0.5042` vs `0.6351–0.6410`) due to `16×16` ViT patch-stride smoothing without native `10 m` skip connections.
  - **4-Fold LORO (Unseen Regions >124 km):** TerraMind (`0.2171` mIoU, `0.2956` F1, `67.11%` Acc) achieves **virtual parity within noise** against LightGBM (`0.2167` mIoU, `0.2935` F1, `66.52%` Acc); no superiority in regional generalization is claimed from a `0.0004` mIoU difference.
- **Durable Artifact Preservation:** Verified SHA-256 bundles for both `lightgbm_balanced.joblib` (`4.41 MiB`) and `tm_small_ft4_doy_attn_wce_weights.pt` (`100.76 MiB`) are stored outside Git in `checkpoints/v0.4.0-m2/` (gitignored) with bit-exact restoration and Test Fold 5 inference parity confirmed.
- **M3 Handoff Alignment:** Both System 1 perception models (LightGBM + TerraMind) are ready to feed **M3 System 2 evidence-based agricultural reasoning agents** with measured per-class capabilities, bootstrap uncertainty, and strict Observed / AI-Estimated / Simulated provenance separation. Scaling to PASTIS-R, larger datasets, high-resolution `10 m` skip decoders, or hybrid ensembles are optional future perception upgrades rather than blockers for System 2 integration.
