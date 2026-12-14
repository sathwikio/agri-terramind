# TerraDune M6.5-A handoff

The branch is `feature/pypi-release`. M6.4 passed independent review at
`22a49f24000744d1193464d2e8784a4cdbf0366f`. The maintainer approved
**0.1.0** for the first public Python library distribution.

The reviewed candidate is the wheel and sdist identified by the committed
SHA-256 manifest. The packaging job on Python 3.12 retains the same audited
files as the `terradune-distributions` artifact. Retrieve them from the
verified CI run for the branch tip and compare both hashes.

- [Release candidate report](docs/M6_5_A_RELEASE_CANDIDATE.md)
- [Artifact inventory](docs/release/ARTIFACT_INVENTORY.md) and [checksums](docs/release/SHA256SUMS)
- [Draft GitHub release notes](docs/release/GITHUB_RELEASE_NOTES.md)
- [TestPyPI and production checklist](docs/RELEASE_CHECKLIST.md)
- [Feature branch CI](https://github.com/sathwikio/terradune/actions/workflows/ci.yml?query=branch%3Afeature%2Fpypi-release)

The next gate is maintainer approval and manual account verification.
The workflow remains gated. GitHub publisher environments and registry
ownership need manual confirmation. No publication, merge or release tag
occurred during M6.5-A. The six interoperability and scientific follow-ups
are tracked in the release candidate report.
