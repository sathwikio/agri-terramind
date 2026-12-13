# AI Coding Agent Instructions (`AGENTS.md`)

Tool-neutral operating rules for any coding agent (OpenCode, Codex CLI, OMP, Claude Code, etc.) working on `agri-terramind`.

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
