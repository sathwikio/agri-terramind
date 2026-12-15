# TerraDune 0.1.0 publication checklist

This checklist is for a later, separately authorized publication. M6.5-A
prepared the two distributions and the workflow. Publisher registration,
environment setup, workflow dispatch, tagging, and uploads remain pending.

## Verify and retain the approved artifacts

- Confirm the M6.5-A commit and all seven successful jobs in the
  [feature branch CI runs](https://github.com/sathwikio/terradune/actions/workflows/ci.yml?query=branch%3Afeature%2Fpypi-release).
  Record the successful run ID. Download its `terradune-distributions`
  artifact from the run summary or with the commands below. If GitHub has
  expired it, obtain a new successful reviewed CI run and confirm the same
  hashes before proceeding.
- Compare both hashes with [SHA256SUMS](release/SHA256SUMS). Save the two
  files, checksums, commit SHA and CI run ID together. The workflow verifies
  the same hashes before either index can receive the files.
- Confirm the project name `terradune` on each registry separately. A public
  HTTP 404 indicates no visible project and cannot establish eligibility or
  ownership. If either registry already lists the project, confirm authority
  in that registry's project settings before making any changes.

```sh
gh run download "$CI_RUN_ID" --repo sathwikio/terradune \
  --name terradune-distributions --dir ./reviewed-dist
(cd reviewed-dist && sha256sum --strict --check ../docs/release/SHA256SUMS)
uvx twine check --strict reviewed-dist/*
```

## Configure Trusted Publishing after approval

| Form field | TestPyPI | Production PyPI |
|---|---|---|
| Registry account | [TestPyPI](https://test.pypi.org/account/login/) | [PyPI](https://pypi.org/account/login/) |
| Project name | `terradune` | `terradune` |
| Owner | `sathwikio` | `sathwikio` |
| Repository | `terradune` | `terradune` |
| Workflow filename | `publish.yml` | `publish.yml` |
| GitHub environment | `testpypi` | `pypi` |

1. **Manual access, registry maintainer.** Sign in to each registry with its
   own verified account and 2FA. For a new project, open account **Publishing**
   on [TestPyPI](https://test.pypi.org/manage/account/publishing/) or
   [PyPI](https://pypi.org/manage/account/publishing/) and add a pending
   GitHub Actions publisher using the matching column above. A pending
   publisher creates a project only with its first successful upload. If
   the project exists, use **Your projects → Manage → Publishing** and
   have an authorized project owner add the publisher. Resolve rejection,
   name restrictions or ownership disputes with the registry before proceeding.
   [Pending publisher documentation](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) · [Existing project documentation](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
2. **Manual access, GitHub administrator.** In repository **Settings →
   Environments**, create `testpypi` and `pypi` independently. Set
   deployment branches to `main` only. Assign authorized required reviewers
   and prevent self-review where supported. Confirm the desired protections
   are available under the repository's GitHub plan before enabling dispatch.
3. **Manual access, repository maintainer.** After separately authorizing
   integration, verify the reviewed workflow and exact checksum manifest are
   present on the default branch. The workflow uses GitHub OIDC and grants
   `id-token: write` only to the publishing jobs. It needs no long-lived
   PyPI API token. An administrator sets the repository Actions variable
   `TERRADUNE_ENABLE_PYPI=true` only for a separately approved upload window.
   [GitHub environment settings](https://github.com/sathwikio/terradune/settings/environments) · [OIDC publishing documentation](https://docs.pypi.org/trusted-publishers/using-a-publisher/)

## TestPyPI rehearsal

- Obtain explicit TestPyPI approval. In GitHub Actions, select
  **TerraDune Trusted Publishing (gated) → Run workflow**. Choose branch
  `main`, registry `testpypi`, enter the reviewed CI run ID, and check
  the authorization input. Have the designated reviewer approve the
  `testpypi` environment. Check that only the matching registry job runs.
- From the [TestPyPI release files](https://test.pypi.org/project/terradune/0.1.0/#files),
  download the wheel and sdist and verify both hashes. In a clean environment
  install the downloaded wheel with `uv pip install ./terradune-0.1.0-py3-none-any.whl`
  and use normal PyPI for dependencies. This keeps TestPyPI out of dependency
  resolution. Confirm the installed version is 0.1.0 and run the
  [standalone quickstart](QUICKSTART.md). Record the index links,
  workflow run, hashes, and installation result. Close the upload window.

## Production PyPI promotion

- Obtain separate approval after the TestPyPI rehearsal. Check that the
  TestPyPI files, reviewed CI artifacts and committed checksum manifest
  still agree byte for byte. Confirm production ownership and the
  `pypi` environment gate. Recheck that version 0.1.0 and its filenames
  are available. PyPI does not permit replacement of previously used
  filenames, so use a new version if the approved bytes need to change.
- Dispatch from `main` with registry `pypi`, using the **same** CI run ID
  and explicit production approval. Have the designated reviewer approve the
  `pypi` environment. After success, close the upload window, verify hashes
  from the production release's Files page, and run a clean
  `uv pip install 'terradune==0.1.0'` plus the standalone smoke test.
- After maintainer authorization, associate the reviewed commit with a new
  library release tag and use the [draft GitHub notes](release/GITHUB_RELEASE_NOTES.md).
  Preserve the historical application tags.
