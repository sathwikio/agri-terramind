"""Validation tests for preserved experiment manifests and basic sanitization."""

from __future__ import annotations

import json
import re
from pathlib import Path

from agri_terramind.experiments import validate_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

FORBIDDEN_PATTERNS = [
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"billingAccounts/[A-Z0-9-]+"),
    re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
]


def test_all_experiment_manifests_valid() -> None:
    manifests = sorted(EXPERIMENTS_DIR.glob("exp*/manifest.json"))
    assert len(manifests) >= 2
    for manifest_path in manifests:
        data = json.loads(manifest_path.read_text())
        errors = validate_manifest(data)
        assert errors == [], f"{manifest_path}: {errors}"


def test_no_sensitive_paths_or_personal_identifiers_in_tracked_text_files() -> None:
    text_exts = {".md", ".json", ".py", ".toml", ".yml", ".yaml", ".cff", ".txt"}
    for path in REPO_ROOT.rglob("*"):
        if (
            ".git" in path.parts
            or ".venv" in path.parts
            or "node_modules" in path.parts
            or "dist" in path.parts
            or not path.is_file()
        ):
            continue
        if path.suffix not in text_exts:
            continue
        content = path.read_text(errors="ignore")
        for pat in FORBIDDEN_PATTERNS:
            assert not pat.search(content), f"Forbidden pattern {pat.pattern} found in {path}"
