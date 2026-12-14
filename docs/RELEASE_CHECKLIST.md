# Release checklist

- Obtain maintainer review of M6.4, including unresolved scientific and
  interoperability limitations. Confirm the first public package version.
- Confirm GitHub CI is green on the reviewed commit. Review licenses for the
  selected dependency and artifact set. Review links in distribution metadata.
- Build wheel and sdist and run strict Twine validation, the documented sdist
  suite, installed-wheel examples, and the frontend checks.
- Confirm PyPI project ownership and configure the PyPI Trusted Publisher for
  the exact repository, workflow filename, and protected `pypi` environment.
  Set environment reviewers and allowed branches before any enablement.
- TestPyPI and PyPI uploads require separate explicit authorization. The staged
  workflow is manually dispatched, requires a confirmation input, requires
  `main`, and runs only after a maintainer sets `TERRADUNE_ENABLE_PYPI=true`.
  Keep that variable disabled until publication is approved.
- After an authorized release, verify installation from the selected index
  in a fresh environment and archive the CI run, version, and hashes.
