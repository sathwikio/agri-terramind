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
  - **Official Test Fold 5:** `mIoU = 0.3249`, `F1 = 0.4364`, `Acc = 71.89%` (trails `exp004` LightGBM `0.3712 / 0.4902 / 73.33%` globally, though beating LightGBM on spatially textured/medium-rare crops: Grapevine `+0.1469`, Soybeans `+0.1276`, Leguminous fodder `+0.0887`, Fruits/veg/flowers `+0.0482`, Winter triticale `+0.0399`, and `150×` faster GPU inference at `28.8 ms/patch`).
  - **Crop Boundaries:** TerraMind produces spatially coherent parcels with **higher Boundary Precision@10m (`0.5936` vs `0.5395`)** and `0.71×` boundary density, whereas LightGBM's salt-and-pepper noise (`1.67×` boundary density) inflates Boundary Recall (`0.7897` vs `0.4382`) and `BF1@10m` (`0.6410` vs `0.5042`).
  - **4-Fold LORO (Unseen Regions >124 km):** TerraMind matches/edges LightGBM (**`0.2171` vs `0.2167` mIoU**, `0.2956` vs `0.2935` F1, `67.11%` vs `66.52%` Acc) with a smaller regional drop (`-0.1078` vs `-0.1545`).
- **Next engineering path for M3+:** Scale beyond 60 training patches (full PASTIS / PASTIS-R multimodal S1+S2) and add high-resolution `10 m` skip connections or a multi-scale Conv/FPN stem alongside TerraMind ViT tokens to recover fine `10 m` parcel edges.
