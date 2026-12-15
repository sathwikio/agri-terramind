# TerraDune 0.1.0 release candidate

M6.5-A prepares the first public Python library distribution from the
independently reviewed M6.4 commit
`22a49f24000744d1193464d2e8784a4cdbf0366f`. Version 0.1.0 is approved.
Versioning for the historical research application and its seven release
tags is preserved. The candidate is ready for maintainer approval of
publisher setup and a TestPyPI rehearsal.

## Exact artifacts

| Artifact | Files | Bytes | SHA-256 |
|---|---:|---:|---|
| `terradune-0.1.0-py3-none-any.whl` | 50 | 130,007 | `6c4d7042a90c880a3ba96892a28a3413a02e84a923481c1a8b3cede4f9a6de17` |
| `terradune-0.1.0.tar.gz` | 78 | 160,078 | `2fe4bbee21c9442716b48b30a0a08ff207bbd793aee43b1ce3c7699d5dddd08f` |

The [file-by-file inventory](release/ARTIFACT_INVENTORY.md) records
uncompressed byte counts and SHA-256 hashes for every entry. The
[checksum manifest](release/SHA256SUMS) identifies both publishable archives.
Download the `terradune-distributions` artifact from the successful
[CI run for the feature branch tip](https://github.com/sathwikio/terradune/actions/workflows/ci.yml?query=branch%3Afeature%2Fpypi-release).
CI checks both hashes before retaining the artifact. The publishing workflow
checks those hashes again and passes the same files to the selected index.

## Artifact and metadata audit

- The wheel contains TerraDune Python modules, the compatibility shim,
  typing markers, distribution metadata, and copies of LICENSE and NOTICE.
  The sdist adds build metadata, tests, seven archived experiment manifests
  and the existing exp002 training-results JSON. The audit matched the
  source and fixture bytes to their tracked counterparts.
- Every entry is text and every archive path is relative. The tar contains
  regular files. No credential-pattern or private-path hits were found.
  The public author name is present as intentional attribution. The included
  experiment fixtures contain historical derived results and references to
  model artifacts. Neither distribution contains model weights, raw imagery,
  weather caches, private bundles, field data, frontend assets, dependency
  binaries, or account settings.
- The prior LICENSE file abridged Apache 2.0. The candidate includes the
  canonical [Apache 2.0 license text](https://www.apache.org/licenses/LICENSE-2.0.txt).
  TerraDune copyright and third-party attribution remain in NOTICE.
  LICENSE and NOTICE were verified byte for byte in both archives.
  External software, weights, datasets, crop parameters, and basemaps
  retain their own terms. Repackaging those dependencies or artifacts
  requires separate review. [Dependency audit](M6_4_RELEASE_READINESS.md#dependencies-and-redistribution)
- Both metadata files declare `Name: terradune`, `Version: 0.1.0`,
  `License-Expression: Apache-2.0` and `Requires-Python: >=3.11`.
  The candidate declares and tests Python 3.11 through 3.13. Versions above
  that matrix have no verification result here. Dependencies are DuckDB,
  NumPy and PyArrow. The declared extras match `pyproject.toml`:
  `geo` for PyProj and Rasterio, `sim` for PCSE 6.1.1, `dev` for development
  tools, and `remote` for legacy research tooling. The legacy extra is
  outside the supported release matrix.
- Repository, issue tracker and demo links resolve. Package documentation
  and changelog links target the release branch where the library material
  lives. Keep that branch available while those URLs are present in the
  immutable distribution metadata.

## Verification

| Check | Result |
|---|---|
| Linux Python 3.12.14 with dev, geo and sim | 102 tests passed. Exact coverage 3,763 / 4,043 statements, **93.07444966608954%**. |
| Ruff and mypy | Ruff passed for source, tests and examples. mypy passed for 43 source files. |
| Strict Twine | Passed for both final distributions. |
| Extracted final sdist | Rebuilt wheel matches the audited wheel byte for byte. All 102 tests ran against that rebuilt wheel. |
| Installed wheel | Base, geo, sim and combined passed independently on Python 3.11.18, 3.12.14 and 3.13.18. Each fresh environment reported 0.1.0 for distribution metadata, TerraDune and the legacy alias. |
| Standalone workflow | Executed outside the checkout using the final installed wheel. Combined runs produced a cited synthetic evidence dossier, a one-unit twin with ground truth excluded, and a 136-day simulated WOFOST trajectory with peak LAI 5.428. |
| Remote matrix | Three quality, three packaging and one frontend job are required on the final commit. [Branch CI](https://github.com/sathwikio/terradune/actions/workflows/ci.yml?query=branch%3Afeature%2Fpypi-release) |

Quality commands were `uv sync --locked --extra dev --extra geo --extra sim --python 3.12`,
`uv run --no-sync ruff check src tests examples`,
`uv run --no-sync mypy src/terradune src/agri_terramind` and
`uv run --no-sync pytest --cov=src/terradune --cov-report=json --tb=short`.
The artifact commands were `uv build --out-dir <dist>`,
`uvx twine check --strict <dist>/*`, `tar -xzf <sdist>`,
`uv build --wheel --out-dir <rebuilt>` from the extracted tree, and `cmp`
against the audited wheel. The extracted tests ran with a fresh virtual
environment, the rebuilt wheel with `[geo,sim,dev]`, and
`.venv/bin/python -m pytest tests --tb=short`. The four isolated app runs per
interpreter followed the [quickstart](QUICKSTART.md). PCSE used the documented
temporary-directory fallback locally for the read-only account home.

## Registry visibility and authorization

On 2026-12-14, the JSON project endpoint and Simple index both returned
HTTP 404 for `terradune` on PyPI and TestPyPI. This establishes public
visibility only. Neither the ability to claim the name nor any existing
pending-publisher registration can be confirmed without signed-in registry
access. Both account Publishing pages redirected to login. GitHub reports
repository administration access and zero environments. The connector
received HTTP 403 reading repository Actions variables, so the variable
state remains unverified. No variables, environments or registry accounts
were changed.

The staged workflow uses manual dispatch from `main`, an explicit approval
input, the `TERRADUNE_ENABLE_PYPI` gate and separate `testpypi` / `pypi`
review environments. It prepares OIDC authorization and promotes a hashed CI
artifact. Maintainers must verify eligibility and configure both registry
publishers and GitHub protection manually. [Publication checklist](RELEASE_CHECKLIST.md)

## Follow-up issues

| Issue | Known limitation |
|---|---|
| [#1](https://github.com/sathwikio/terradune/issues/1) | Model-independent adapters can emit custom model families, while persisted memory still limits lineage families. |
| [#2](https://github.com/sathwikio/terradune/issues/2) | Twin export retains the legacy two-input probability layout. |
| [#3](https://github.com/sathwikio/terradune/issues/3) | Canonical provenance declarations do not authenticate benchmark datasets and splits. |
| [#4](https://github.com/sathwikio/terradune/issues/4) | Synthetic portability and archived French parity leave international agronomic validation open. |
| [#5](https://github.com/sathwikio/terradune/issues/5) | The legacy remote dependency stack is outside release CI. |
| [#6](https://github.com/sathwikio/terradune/issues/6) | Full historical replay still requires external inputs, checkpoints and caches. |

[Draft GitHub release notes](release/GITHUB_RELEASE_NOTES.md) · [Handoff](../HANDOFF.md)
