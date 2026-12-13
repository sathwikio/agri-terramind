"""Schema validation for immutable experiment manifests."""

from __future__ import annotations

from typing import Any

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "experiment_id",
    "date_utc",
    "upstream_repo",
    "upstream_commit",
    "model",
    "dataset",
    "seed",
    "hardware",
    "dependencies",
    "metrics",
    "limitations",
    "reproduction_commands",
)


def validate_manifest(data: dict[str, Any]) -> list[str]:
    """Return a list of schema violations for an experiment manifest (empty if valid)."""
    errors: list[str] = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in data:
            errors.append(f"Missing required key: {key}")
        elif data[key] is None or data[key] == "" or data[key] == []:
            errors.append(f"Empty required key: {key}")

    commit = data.get("upstream_commit")
    if isinstance(commit, str) and len(commit) < 7:
        errors.append("upstream_commit must be a valid Git SHA (>=7 chars)")

    return errors
