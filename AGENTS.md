# AI Coding Agent Instructions (`AGENTS.md`)

Tool-neutral operating rules for any coding agent (OpenCode, Codex CLI, OMP, Claude Code, etc.) working on `agri-terramind`.

---

## 0. Current Project State & M4 Handoff Context

- **Active Private Repo:** `sathwikio/agri-terramind` (`main` branch; release tags: `v0.1.0-baseline` [M0], `v0.2.0-m1-data-foundation` [M1], `v0.3.0-m2-ml-baseline` [M2 Attempt 1], `v0.4.0-m2-terramind-eval` [M2 Attempt 2], `v0.5.0-m3-system2-reasoning` [M3]).
- **Public Contribution Fork:** `sathwikio/terramind` (separate local clone; open upstream PR `IBM/terramind#54` for multitemporal crop notebook normalization; push guards enabled — do not touch unless explicitly instructed).
- **Implemented Code & Tests (`92%` coverage, `65` passing tests, `0` warnings, CI green on `main`, `feat/*`, `fix/*`):**
  - `src/agri_terramind/eval/{metrics.py,boundary.py,leakage.py}` — confusion-matrix mIoU/Macro F1/precision/recall/accuracy (`ignore_index=19` Void exclusion), 4-connected crop boundary accuracy (`BF1`, `BIoU`, `boundary_density_ratio`), bootstrap 95% CIs, and native-CRS spatial leakage audit.
  - `src/agri_terramind/experiments/{manifest.py,checkpoint.py}` — immutable experiment manifest validator, atomic SHA-256 stage checkpoint manager (`StageCheckpointManager`), config/code/dataset fingerprinting, corrupt-manifest recovery, and canonical validation-winner model dispatch (`select_validation_winner`, `resolve_model_spec`).
  - `src/agri_terramind/data/{pastis.py,cloud_screening.py}` — PASTIS band/class constants, unbiased stratified random selection (`select_stratified_random_subset`), LORO split assignment, train-fold `NORM_S2_patch.json` aggregation, read-only 10-band Sentinel-2 cloud/shadow/snow/partial-band `-10000` nodata screening (`max_date` guarded), atomic Bronze SHA-256 recovery, and north-up UTM affine validation.
  - `src/agri_terramind/features/spectral.py` — reflectance scaling, 7 vegetation/moisture/soil indices (`NDVI`, `NDWI`, `NDMI`, `EVI`, `NDRE1`, `NBR`, `BSI`), train-only channel normalization, and 124-feature multitemporal pixel extraction.
  - `src/agri_terramind/models/terramind_config.py` — TerraMind config, train-only class weighting (`sqrt_inv`, `log_inv`, `none`), CTHW/TCHW tensor preparation, cyclic DOY acquisition-date encoding, temporal displacement auditing, and SHA-256 off-VM checkpoint bundle export/restoration.
  - `src/agri_terramind/perception/{contracts.py,lineage.py,calibration.py,router.py}` — unified LightGBM/TerraMind inference contracts (`provenance_layer="ai_estimated"`), spatial/temporal/lineage alignment guards, LORO unavailability audit, explicit probability vs. calibration vs. uncertainty vs. bootstrap-CI separation, `ABSTAINED_CLASS_ID = 255` sentinel, and deterministic `uncertainty_gated_fusion` router (`ADR-0007`).
  - `src/agri_terramind/memory/{contracts.py,schema.py,store.py,io.py}` — versioned DuckDB spatiotemporal memory strictly separating `observed`, `observed_derived`, `ai_estimated`, and schema-ready `simulated` layers, 4-timestamp as-of isolation (`acquisition_date`, `observation_cutoff_date`, `generated_at`, `available_at`), `synthetic_test_geometry` exclusion by default, GeoParquet 1.1.0 export, and checksummed snapshots with external artifact SHA-256 validation (`ADR-0008`).
  - `src/agri_terramind/reasoning/{contracts.py,retrieval.py,uncertainty.py,rules.py,validator.py,renderer.py}` — deterministic System 2 agricultural evidence engine independent of any LLM, enforcing 100% citation completeness, provenance-layer purity, abstention/insufficient-evidence gating, and rejection of unsupported spectral diagnoses (`disease`, `nutrient_deficiency`, `drought_stress`, `crop_yield`, `field_boundary_inference`), plus a provider-neutral LLM hook (`ADR-0009`).
- **Archived Experiment Records:** `exp001`–`exp005` plus **`experiments/exp006-m3-system2-reasoning-eval/`** (Frozen `uncertainty_gated_fusion` Test Fold 5 `mIoU = 0.3531`, `F1 = 0.4655`, `Acc = 75.15%`, `BF1@10m = 0.6415`, `ECE = 0.0616` vs. preserved `v0.4.0` LightGBM `0.3503`/`73.21%`/`0.0735` and TerraMind `0.3013`/`70.84%`/`0.1155`; Selective `78.4%` cov `mIoU = 0.4358`, `Acc = 82.96%`; `20/20` official PASTIS `EPSG:2154` footprints recovered; `100%` System 2 citation traceability & `100/100` unsupported claim rejection).
- **Documented M3 Scientific Limitations (Preserved):**
  - Test Fold 5 was previously evaluated during M2 (`exp004`/`exp005`); while M3 performed zero Test Fold 5 tuning, this split is not an unseen geographic dataset.
  - M3 LORO regional generalization remains **unevaluated** because preserved `v0.4.0-m2` checkpoints trained on all 4 French regions and zero fold-specific regional holdout checkpoints exist.
  - System 2 contract validation verifies citation traceability, abstention, and unsupported-claim rejection, and is **not** independent field-level agronomic validation.
  - Physical simulation remains **unimplemented** (`simulated_outputs` is schema-ready only).
- **Durable Local Artifacts (Gitignored in `checkpoints/`):**
  - `checkpoints/v0.4.0-m2/{lightgbm,terramind,dataset}/` — verified SHA-256 M2 model weights and 100-patch screened PASTIS cache.
  - `checkpoints/v0.5.0-m3/{m3.1_val_fold4_inference,m3.2_spatiotemporal_memory,m3.4_test_fold5_inference,m3.4_integrated_memory}/` — SHA-256-verified Val Fold 4 & Test Fold 5 probability bundles, official footprints, DuckDB stores, GeoParquet exports, and checksummed snapshots.
- **Next Milestone (M4 — Physical Simulation Coupling on a New Feature Branch from `main`):**
  1. Couple established physics-based crop growth and hydrology simulators (e.g., **WOFOST/PCSE**, **SWAT**) directly to the existing DuckDB `simulated_outputs` table, consuming strictly as-of-filtered `observed_measurements` and accepted `ai_estimated_predictions` (excluding `ABSTAINED_CLASS_ID = 255`).
  2. Extend System 2 reasoning to cite verified `simulated` evidence for yield and water-balance assessments while continuing to reject unsupported spectral-only diagnoses and never using LLMs to replace physics simulators.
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
