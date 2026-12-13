# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability or accidental secret exposure in this repository, do not open a public issue. Contact the repository owner directly via GitHub security advisories or private communication.

## Security Practices
- **Credentials:** Never store API tokens, OAuth secrets, SSH private keys, or cloud credentials in the repository. Use OS keychains (`colab`, `kaggle`, `gh`) or standard CLI authentication (`gcloud`).
- **Untrusted Inputs:** Treat third-party notebooks, datasets, model pickles, and external scripts as untrusted inputs; inspect code before executing and run remote workloads in isolated ephemeral runtimes.
- **CI Permissions:** GitHub Actions workflows follow least-privilege `permissions: { contents: read }`.
