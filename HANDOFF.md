# TerraDune Development Handoff (`feature/pypi-release`)

- **Handoff Date:** 2026-12-14
- **Repository:** `https://github.com/sathwikio/terradune`
- **Active Branch:** `feature/pypi-release` (branched from `main` @ `d3d62db01f9f481c4ae1d48df55ef5d99c9fc104`)
- **Last Completed Milestone:** **M6.3** (all M6.0, M6.1, M6.2, and M6.3 objectives and verification gates **COMPLETE**)
- **Next Milestone to Resume:** **M6.4** (External Model Adapter Cleanup, Standalone Examples & Docs) → **M6.5** (TestPyPI Dry Run & Controlled PyPI Release)
- **Live Website & Tags:** Untouched (`https://terradune.vercel.app`, `main` @ `d3d62db`, tags `v0.1.0-baseline` through `v1.0.0-agri-terramind`).
- **PyPI Publication Status:** **NOT published** to PyPI or TestPyPI.

---

## 1. Exact Restoration Instructions (For Codex Cloud or Local Machine)

All M6.0–M6.3 commits are preserved in the private Google Drive folder `TerraDune-Development-Backup`:
- **Google Drive Folder URL:** https://drive.google.com/drive/folders/1VTc4ztaxMbu8vXdk_qieahC7Cs2vT_sR
- **Folder ID:** `1VTc4ztaxMbu8vXdk_qieahC7Cs2vT_sR`

To restore `feature/pypi-release` onto a fresh clone of `sathwikio/terradune` using the latest incremental bundle (`terradune-m6.3-handoff-incremental.bundle`):

```bash
git clone https://github.com/sathwikio/terradune.git
cd terradune
git checkout main
# Verify base commit matches d3d62db01f9f481c4ae1d48df55ef5d99c9fc104
git rev-parse HEAD

# Verify bundle checksum (compare against BACKUP_SHA256SUMS_HANDOFF.txt)
sha256sum terradune-m6.3-handoff-incremental.bundle
git bundle verify terradune-m6.3-handoff-incremental.bundle

# Restore branch and push to GitHub (from an environment with push access)
git fetch /path/to/terradune-m6.3-handoff-incremental.bundle feature/pypi-release:feature/pypi-release
git checkout feature/pypi-release
git push -u origin feature/pypi-release
```

Verify the restored environment:
```bash
uv sync --extra dev --extra sim
uv run ruff check src tests
uv run mypy src/terradune src/agri_terramind
uv run pytest --cov=src/terradune --cov-report=term-missing
```

---

## 2. Completed Milestones & Commit History (Do Not Repeat)

| Milestone | Key Commits | Verification Report | Status |
| --- | --- | --- | --- |
| **M6.0** Library Readiness Audit | `0ae2bf4` | `docs/M6_LIBRARY_READINESS.md` | **Complete** (`50/100` baseline) |
| **M6.1** Python Library Foundation | `24eca7e`, `657c5e8`, `4974355`, `c2058fc` | `docs/M6_1_LIBRARY_FOUNDATION.md` | **Complete** (`terradune` package + `agri_terramind` shim, lean `<150 KiB` wheel/sdist, `README_PYPI.md`, `py.typed`, `[sim]` guard, CRS validation) |
| **M6.2** Geographic, Dataset & Model Portability | `002195d`, `62cd90f`, `80cb5eb`, `9296ebb` | `docs/M6_2_PORTABILITY.md` | **Complete** (`84/100`; `contracts.py`, strict verified-provenance LORO gating, global WGS84 UTM N/S + `project_to_wgs84`, configurable band mappings/PB04.00, `models/adapters.py`, registries) |
| **M6.3** Region-Independent `[geo]` I/O, Weather CSV & Twin Exporter | `7b0e0da`, `93959ef`, `e0904a2` | `docs/M6_3_GEO_WEATHER_TWIN.md` | **Complete** (`91/100`; `[geo]` extra, `load_geotiff_observation_cube`, `pyproj` fallback, `load_weather_csv` + non-French WOFOST test, `export_twin_bundle`) |

---

## 3. Verified Baseline Test & Packaging Results (M6.3)

- **Python Lint (`uv run ruff check src tests`):** `All checks passed!`
- **Static Typing (`uv run mypy src/terradune src/agri_terramind`):** `Success: no issues found in 43 source files`
- **Regression Suite (`uv run pytest --cov=src/terradune --cov-report=term-missing`):** **`85 passed in 15.32s`**, **93% coverage** (`3,977` statements, `279` missed).
  - Includes all 71 original M0–M5 tests + 6 M6.1 tests (`tests/test_library_foundation.py`) + 5 M6.2 tests (`tests/test_portability.py`) + 3 M6.3 tests (`tests/test_m6_3_geo_weather_twin.py`).
- **Distributions (`uv build` + `uvx twine check --strict`):**
  - `terradune-1.0.0-py3-none-any.whl`: **124 KiB** — **PASSED**
  - `terradune-1.0.0.tar.gz`: **140 KiB** — **PASSED**
- **Clean-Environment Wheel Installs Outside Repo (`CWD=/tmp`):**
  - **Python 3.11.18** & **Python 3.12.16**: **PASS** (`73` curated top-level exports, `py.typed`, `agri_terramind` shim, `[geo]` & `[sim]` guards, CSV weather loader, strict non-French provenance isolation).
- **Frontend (`web/`):** `npm run typecheck` **PASS**, `npm test` **`4 passed (4)`**, `npm run build` **PASS** (`built in 7.27s`).

---

## 4. Known Constraints & Remaining Technical Debt

1. **GitHub Push Restriction in Previous VM:** The non-Project AGY web VM received HTTP 403 on `git push` to `sathwikio/terradune` and `Resource not accessible by integration` on `gh repo create`. Pushing `feature/pypi-release` must be performed from a local machine or a Project-attached coding environment with write scope.
2. **Dependency Hygiene (`pyproject.toml`):**
   - `sim = ["pcse==6.1.1"]` pins an exact version that pulls `traitlets-pcse==5.0.0.dev0` (sdist build). Evaluate compatibility with `pcse>=6.1.1,<7` or document the build prerequisite clearly.
   - `remote = [...]` still bundles unused script-era dependencies (`terratorch`, `diffusers`, `rioxarray`, `albumentations`) not imported by `src/terradune/`. Reorganize into clean optional extras (`[geo]`, `[sim]`, `[ml]`, `[terramind]`) or document clearly before PyPI release.
3. **PyPI Name Confirmation:** `terradune` returned HTTP 404 on PyPI JSON/Simple APIs (2026-12-14), confirming absence of a published project but not guaranteed registration until first authenticated upload on TestPyPI/PyPI.
4. **Scientific Boundary:** All M6.1–M6.3 non-French tests (US `EPSG:32614`, Canada `EPSG:32613`, Brazil `EPSG:32722`, India `EPSG:32643`) are **synthetic portability tests**, NOT real-world agronomic validation. Real-world scientific claims remain bounded to `EVAL.md` (French PASTIS 2018–2019).

---

## 5. Remaining Milestones & Action Plan

### M6.4 — Dependency Cleanup, Standalone Examples & Optional Model Adapters
1. Clean up `[project.optional-dependencies]` (`[remote]` vs. `[ml]` / `[terramind]`) and verify `pcse` version constraint.
2. Add runnable standalone quickstart examples (`examples/`) that run purely against an installed `terradune` wheel without cloning or private checkpoints.
3. Update `.github/workflows/ci.yml` to add a `packaging` job running `uv build`, `twine check --strict`, and clean-venv wheel installation on Python 3.11, 3.12, and 3.13.
4. Update `README_PYPI.md` and `CHANGELOG.md` with M6.1–M6.4 API additions and verified limitations.
5. Produce `docs/M6_4_RELEASE_PREP.md` and verify `>=93%` coverage + all tests green.

### M6.5 — TestPyPI Dry Run & Controlled PyPI Release
1. Push `feature/pypi-release` to `sathwikio/terradune` and open PR into `main` (do not merge without maintainer review).
2. Configure PyPI Trusted Publishing (OIDC) for TestPyPI and PyPI.
3. Publish release candidate to TestPyPI, install from TestPyPI in a clean container, and run standalone smoke tests.
4. After sign-off, tag and publish `terradune` to PyPI while preserving all M0–M5 tags, experimental artifacts, and the live Vercel digital twin.

---

## 6. Mandatory Constraints for Resuming Agents

- **Do NOT modify `main` or existing release tags** (`v0.1.0-baseline`..`v1.0.0-agri-terramind`).
- **Do NOT publish to PyPI or TestPyPI** without explicit user authorization.
- **Do NOT fabricate test results or scientific claims**; preserve all limitations in `EVAL.md` and `NOTICE`.
- **Maintain `>= 93%` coverage** on `src/terradune`, zero `ruff` errors, zero `mypy` errors, and `web/` build/test parity.
