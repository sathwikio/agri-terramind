# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `v1.0.x` (`main`) | Yes |
| `< v1.0.0` (milestone pre-releases) | No |

## Reporting a Vulnerability

If you discover a security vulnerability, accidental secret exposure, or unsafe data handling issue in this repository, **do not open a public GitHub issue**.

Please report it privately using **GitHub Private Security Advisories** (`Security` → `Advisories` → `Report a vulnerability` on `sathwikio/terradune`). Include:

- A description of the issue and potential impact.
- Reproduction steps or affected file paths/commits.
- Any suggested remediation, if known.

Reports are reviewed by the maintainer as promptly as possible, and confirmed issues will be remediated before public disclosure.

## Security & Data Hygiene Practices

- **Credentials & Private Metadata:** Never store API tokens, OAuth secrets, SSH private keys, billing IDs, personal emails, or local machine paths in the repository. Automated regression tests (`tests/test_manifests.py`) verify tracked files against forbidden secret and path patterns.
- **Untrusted Inputs:** Treat third-party notebooks, datasets, model weights/pickles, and external scripts as untrusted inputs; inspect code before executing and run heavy remote workloads in isolated ephemeral runtimes.
- **Public Bundle Safety:** Static browser bundles (`web/public/data/`) are verified via SHA-256 manifests and exclude ground-truth labels, credentials, and local filesystem paths.
- **CI Least Privilege:** GitHub Actions workflows enforce `permissions: { contents: read }` and run offline unit/integration suites without repository secrets.


## Library and artifact reports

Report package, workflow, and dependency vulnerabilities through the private
reporting route above. Include the source commit, package version, optional
extras, operating system, and dependency version where known. Share only
redistributable or generated reproductions. Scientific limitations and data
quality findings can be discussed in an issue with appropriately shareable
evidence.
