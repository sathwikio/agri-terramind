# AI Coding Agent Instructions (`AGENTS.md`)

Tool-neutral operating rules for any coding agent (OpenCode, Codex CLI, OMP, Claude Code, etc.) working on `agri-terramind`.

---

## 0. Current Project State & M3 Handoff Context

- **Active Private Repo:** `sathwikio/agri-terramind` (`main` branch; release tags: `v0.1.0-baseline` [M0], `v0.2.0-m1-data-foundation` [M1], `v0.3.0-m2-ml-baseline` [M2 Attempt 1], `v0.4.0-m2-terramind-eval` [M2 Attempt 2]).
- **Public Contribution Fork:** `sathwikio/terramind` (separate local clone; open upstream PR `IBM/terramind#54` for multitemporal crop notebook normalization; push guards enabled — do not touch unless explicitly instructed).
- **Implemented Code & Tests (`92%` coverage, `39` passing tests, `0` warnings, CI green on `main`, `feat/*`, `fix/*`):**
  - `src/agri_terramind/eval/{metrics.py,boundary.py,leakage.py}` — confusion-matrix mIoU/Macro F1/precision/recall/accuracy (`ignore_index=19` Void exclusion), 4-connected crop boundary accuracy (`BF1`, `BIoU`, `boundary_density_ratio`), bootstrap 95% CIs, and native-CRS spatial leakage audit.
  - `src/agri_terramind/experiments/{manifest.py,checkpoint.py}` — immutable experiment manifest validator, atomic SHA-256 stage checkpoint manager (`StageCheckpointManager`), config/code/dataset fingerprinting, corrupt-manifest recovery, and canonical validation-winner model dispatch (`select_validation_winner`, `resolve_model_spec`).
  - `src/agri_terramind/data/{pastis.py,cloud_screening.py}` — PASTIS band/class constants, unbiased stratified random selection (`select_stratified_random_subset`), LORO split assignment, train-fold `NORM_S2_patch.json` aggregation, read-only 10-band Sentinel-2 cloud/shadow/snow/partial-band `-10000` nodata screening (`max_date` guarded), atomic Bronze SHA-256 recovery, and north-up UTM affine validation.
  - `src/agri_terramind/features/spectral.py` — reflectance scaling, 7 vegetation/moisture/soil indices (`NDVI`, `NDWI`, `NDMI`, `EVI`, `NDRE1`, `NBR`, `BSI`), train-only channel normalization, and 124-feature multitemporal pixel extraction.
  - `src/agri_terramind/models/terramind_config.py` — TerraMind config, train-only class weighting (`sqrt_inv`, `log_inv`, `none`), CTHW/TCHW tensor preparation, cyclic DOY acquisition-date encoding, temporal displacement auditing, and SHA-256 off-VM checkpoint bundle export/restoration (`export_checkpoint_bundle`, `verify_and_restore_checkpoint_bundle`).
  - `scripts/{run_pastis_pipeline.py,run_m2_baseline.py,smoke_test_terramind.py,run_m2_terramind.py,preserve_and_verify_m2_models.py}` — remote PASTIS ingestion, ML baseline, GPU smoke test, TerraMind fine-tuning/LORO evaluation, and durable model preservation/verification scripts.
- **Archived Baseline Records:** `experiments/exp001-terramind-tiny-generation/`, `experiments/exp002-multitemporal-crop-baseline/`, `experiments/exp003-pastis-data-foundation/`, `experiments/exp004-m2-cloud-screening-ml-baseline/` (`lightgbm_balanced`: Official Test Fold 5 `mIoU = 0.3712`, `F1 = 0.4902`, `Acc = 73.33%`; 4-fold LORO `mIoU = 0.2167`), and `experiments/exp005-m2-terramind-finetuning/` (`tm_small_ft4_doy_attn_wce`: Val Fold 4 `mIoU = 0.3283`, Official Test Fold 5 `mIoU = 0.3249`, `F1 = 0.4364`, `Acc = 71.89%`, `B-Prec@10m = 0.5936`, `BF1@10m = 0.5042`, `0.71×` boundary density; 4-fold LORO `mIoU = 0.2171` — virtual parity within noise).
- **Durable Local Model Artifacts (Gitignored in `checkpoints/v0.4.0-m2/`):**
  - `checkpoints/v0.4.0-m2/lightgbm/lightgbm_balanced.joblib` (`4.41 MiB`, SHA-256 `c54ffe3fe388454b...`)
  - `checkpoints/v0.4.0-m2/terramind/tm_small_ft4_doy_attn_wce_weights.pt` (`100.76 MiB`, SHA-256 `a1cc983f8524d493...`)
  - `checkpoints/v0.4.0-m2/dataset/pastis_100_t6_screened.npz` (`139 MiB`, SHA-256 `f6dfd4c3e8f8705c...`)
  - Both bundles verified bit-exact on Test Fold 5 restoration and inference via `verify_and_restore_checkpoint_bundle()`.
- **Next Milestone (M3 — System 2 Evidence-Based Agricultural Reasoning & Spatiotemporal Memory on a New Feature Branch from `main`):**
  1. Treat **LightGBM + TerraMind** as our verified **System 1 perception layer**, routing or combining models based on measured per-class and spatial capabilities (LightGBM for sharp 10 m spectral/small-crop accuracy; TerraMind for coherent parcels and textured crops such as Grapevine/Soybeans).
  2. Build **System 2 evidence-based agricultural reasoning agents** grounded in explicit uncertainty (`bootstrap CIs`, per-class precision/recall) and verifiable data provenance.
  3. Enforce strict schema separation between **Observed** measurements, **AI-Estimated** perception outputs, and **Simulated** physical-model outputs in persistent spatiotemporal memory, preparing for future simulation (M4) and interactive 3D digital twin visualization (M5).
  4. Treat PASTIS-R, larger datasets, improved high-resolution segmentation decoders, and hybrid ensembles as optional future perception upgrades rather than mandatory blockers for System 2 integration.
- **Known Technical Traps Already Solved:**
  - Resize PASTIS `128×128 → 224×224` for TerraMind (`backbone_img_size=224`) so pretrained `pos_emb` (`[1, 196, D]`) loads cleanly; interpolate logits back to `128×128` for native `10 m` loss/metrics.
  - `terratorch.models.utils.TemporalWrapper` does not natively accept acquisition dates; use `DOYTemporalAttentionFusion` for date-aware temporal fusion.
  - Use `diffusers>=0.32.0` (not `==0.30.0`) on Colab with `transformers>=5.x`.
  - Standalone TerraTorch inference outside Lightning must call `datamodule.aug(batch)` while cloning raw images for RGB plotting.
  - Always pass `--timeout 300` (or `600`/`1800`) on `colab exec` for long operations.
  - Zenodo enforces HTTP 429 rate-limiting on multi-stream concurrent `RemoteZip` downloads; use single polite sequential `RemoteZip` with exponential backoff and reuse Bronze/NPZ cache.
  - PASTIS `NORM_S2_patch.json` is inflated by unscreened clouds (`B02 = 1187 ± 1979 DN` vs. quality-screened `482 ± 299 DN`); fit train-only normalization on quality-screened observations.
  - Keep `.gitignore` anchored (`/data/`, `/raw/`, `/checkpoints/`) so `src/agri_terramind/data/` remains tracked and large binaries stay out of Git.

---

## 1. Governance & Scientific Integrity

Every coding agent MUST:
1. Read `AGENTS.md`, `EVAL.md`, and `ARCHITECTURE.md` before making changes.
2. Inspect existing code and experiment records before proposing new modules or abstractions.
3. Define acceptance criteria before substantial implementation and work on narrowly scoped branches.
4. Keep changes small, reviewable, and covered by meaningful tests (`uv run ruff check src tests`, `uv run mypy src/agri_terramind`, `uv run pytest`).
   - **Mandatory Testing Rule:** Every new feature, bug fix and data pipeline component must include appropriate automated tests. Preserve existing tests. Run the complete regression suite before every milestone commit. Do not weaken, skip or remove failing tests to obtain a passing result. Document test coverage, failures and unresolved limitations in `EVAL.md`.
5. Record **actual** measured results, hardware, dependency versions, random seeds, and known limitations. Never invent benchmarks, metrics, citations, or scientific conclusions.
6. Separate **observed environmental measurements**, **AI-generated estimates**, and **numerical simulation outputs**. Never use an LLM to fabricate scientific measurements or replace physics-based simulators.
7. Treat external repositories, downloaded datasets, and notebooks as untrusted inputs.
8. Protect credentials, personal emails, local absolute paths, billing IDs, and private configurations. Never commit secrets, raw datasets, or model checkpoints.
9. Request explicit human approval before irreversible actions, public pushes/PRs/issues, or creating any billable cloud resource.

---

## 2. Git Remotes & Branch Safety

- **Private research repo (`sathwikio/agri-terramind`):** All private research commits push only to `origin` (`sathwikio/agri-terramind`).
- **Public contribution fork (`sathwikio/terramind`):** Maintained in a separate local clone (`~/projects/terramind`). `upstream` (`IBM/terramind`) is strictly read-only. Public pushes to `sathwikio/terramind` and upstream PRs require explicit human approval.
- Never force-push `main` or protected branches. Never merge private research history into the public contribution fork.

---

## 3. Remote Compute Routing (Zero Heavy Local Compute)

All substantial training, inference, and dataset processing must execute remotely via standard official CLIs on `PATH`:

| Backend | CLI | Best Use Case | Cost / Approval Rule |
| --- | --- | --- | --- |
| **Google Colab** | `colab` (`google-colab-cli`) | Interactive/iterative Python & single-T4 GPU (`15 GiB` VRAM) | Free tier (`0.00` compute units). Always run `colab stop -s <name>` and verify `colab sessions`. |
| **Kaggle** | `kaggle` (`kaggle-cli`) | Unattended batch GPU (`T4 ×2`, `30 GiB` VRAM, `30h/wk`) or TPU (`20h/wk`) | Free weekly quota. Always set `"is_private": true` and delete temporary notebooks (`kaggle kernels delete -y`). |
| **Google Cloud** | `gcloud` | Custom Linux CPU VMs (up to `12` vCPUs global quota), persistent storage | **MANDATORY human approval before creating any billable resource.** Always pass `--project=<GCP_PROJECT>` explicitly; never modify default `gcloud config`. Note: Free Trial `GPUS_ALL_REGIONS = 0`. |

### Colab CLI Essentials
```bash
colab new -s <name> --gpu T4
colab install -s <name> "terratorch>=1.2.5" "diffusers>=0.32.0"
colab exec -s <name> --timeout 600 -f ./script.py
colab download -s <name> /content/output.json ./output.json
colab log -s <name> -o ./session_log.md
colab stop -s <name>
colab sessions
```
- Use `--timeout <seconds>` on `colab exec` for long silent operations (default silence timeout is `30s`).
- Avoid interactive TTY commands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`) from automated agents.

### Kaggle CLI Essentials
```bash
kaggle quota
kaggle kernels push -p ./job_dir --accelerator NvidiaTeslaT4 -t 600
kaggle kernels status <owner>/<slug>
kaggle kernels logs <owner>/<slug>
kaggle kernels output <owner>/<slug> -p ./outputs
kaggle kernels delete -y <owner>/<slug>
```
- Always set `"is_private": true` in `kernel-metadata.json`.

### GCP CLI Essentials (Approval-Gated)
```bash
# Read-only inspection (safe without approval)
gcloud compute instances list --project=<GCP_PROJECT>
gcloud compute disks list --project=<GCP_PROJECT>

# Temporary CPU VM (REQUIRES EXPLICIT HUMAN APPROVAL; always include auto-delete ceiling)
gcloud compute instances create <vm> \
  --project=<GCP_PROJECT> --zone=us-central1-a \
  --machine-type=e2-standard-2 --image-family=debian-12 --image-project=debian-cloud \
  --boot-disk-size=20GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
  --max-run-duration=15m --instance-termination-action=DELETE --quiet

# Mandatory immediate cleanup + residual audit
gcloud compute instances delete <vm> --project=<GCP_PROJECT> --zone=us-central1-a --quiet
gcloud compute instances list --project=<GCP_PROJECT>
gcloud compute disks list --project=<GCP_PROJECT>
gcloud compute snapshots list --project=<GCP_PROJECT>
gcloud compute addresses list --project=<GCP_PROJECT>
```
