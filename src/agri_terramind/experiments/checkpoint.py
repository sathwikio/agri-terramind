"""Persistent atomic stage checkpointing, invalidation, recovery, and model selection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agri_terramind.data.pastis import atomic_write_bytes, compute_sha256

SUPPORTED_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "random_forest_balanced": {
        "family": "random_forest",
        "params": {
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "n_jobs": -1,
        },
    },
    "lightgbm_standard": {
        "family": "lightgbm",
        "params": {
            "objective": "multiclass",
            "n_estimators": 150,
            "learning_rate": 0.08,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "class_weight": None,
            "n_jobs": -1,
            "verbose": -1,
        },
    },
    "lightgbm_balanced": {
        "family": "lightgbm",
        "params": {
            "objective": "multiclass",
            "n_estimators": 150,
            "learning_rate": 0.08,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "class_weight": "balanced",
            "n_jobs": -1,
            "verbose": -1,
        },
    },
}


def compute_stage_fingerprint(
    stage_name: str,
    config: Mapping[str, Any],
    dataset_fingerprint: str,
    code_paths: Sequence[Path] = (),
) -> str:
    """Compute a deterministic SHA-256 fingerprint over stage config, data, and code."""
    h = hashlib.sha256()
    h.update(stage_name.encode("utf-8"))
    h.update(b"\0")
    h.update(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\0")
    h.update(dataset_fingerprint.encode("utf-8"))
    for p in sorted(code_paths, key=lambda x: str(x)):
        h.update(b"\0")
        h.update(p.name.encode("utf-8"))
        h.update(b":")
        h.update(compute_sha256(p).encode("utf-8"))
    return h.hexdigest()


def select_validation_winner(candidates: Mapping[str, Mapping[str, Any]]) -> str:
    """Select the winning model candidate strictly by Validation macro mIoU then macro F1."""
    if not candidates:
        raise ValueError("Cannot select validation winner from empty candidates mapping")

    def _score(name: str) -> tuple[float, float, str]:
        entry = candidates[name]
        metrics = entry.get("val_metrics", entry)
        if "macro_miou" not in metrics or "macro_f1" not in metrics:
            raise ValueError(
                f"Candidate {name!r} is missing required 'macro_miou' or 'macro_f1' metrics"
            )
        return (float(metrics["macro_miou"]), float(metrics["macro_f1"]), name)

    return max(candidates.keys(), key=_score)


def resolve_model_spec(model_name: str) -> dict[str, Any]:
    """Return a copy of the canonical model family and hyperparameter spec for ``model_name``."""
    if model_name not in SUPPORTED_MODEL_SPECS:
        valid = sorted(SUPPORTED_MODEL_SPECS)
        raise ValueError(f"Unknown model candidate {model_name!r}; expected one of {valid}")
    spec = SUPPORTED_MODEL_SPECS[model_name]
    return {"family": spec["family"], "params": dict(spec["params"])}


class StageCheckpointManager:
    """Atomic, checksum-verified stage checkpoint manager with automatic invalidation & recovery."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.checkpoint_dir / "stage_manifest.json"
        self.recovered_corrupt_manifest = False
        self._manifest = self._load_or_recover_manifest()

    def _load_or_recover_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"schema_version": 1, "stages": {}}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("stages"), dict):
                return data
            raise ValueError("Invalid stage manifest structure")
        except Exception:
            # Recover gracefully from truncated/corrupt manifest by backing it up and resetting
            backup = self.manifest_path.with_suffix(".json.corrupt")
            self.manifest_path.replace(backup)
            self.recovered_corrupt_manifest = True
            return {"schema_version": 1, "stages": {}}

    def _save_manifest(self) -> None:
        payload = json.dumps(self._manifest, indent=2, sort_keys=True).encode("utf-8")
        atomic_write_bytes(self.manifest_path, payload)

    @property
    def manifest(self) -> dict[str, Any]:
        return self._manifest

    def is_stage_valid(self, stage_name: str, expected_fingerprint: str) -> bool:
        """Return True iff ``stage_name`` completed with matching fingerprint & valid artifacts."""
        entry = self._manifest["stages"].get(stage_name)
        if not isinstance(entry, dict):
            return False
        if entry.get("status") != "completed":
            return False
        if entry.get("fingerprint") != expected_fingerprint:
            return False
        artifacts = entry.get("artifacts", [])
        if not isinstance(artifacts, list) or not artifacts:
            return False
        for art in artifacts:
            rel = art.get("relative_path")
            exp_sha = art.get("sha256")
            if not rel or not exp_sha:
                return False
            path = self.checkpoint_dir / rel
            if not path.exists() or path.stat().st_size == 0:
                return False
            if compute_sha256(path) != exp_sha:
                return False
        return True

    def mark_stage_started(
        self,
        stage_name: str,
        fingerprint: str,
        dataset_fingerprint: str,
    ) -> None:
        """Atomically record a stage as ``in_progress`` before computation begins."""
        self._manifest["stages"][stage_name] = {
            "status": "in_progress",
            "fingerprint": fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "started_utc": datetime.now(UTC).isoformat(),
            "artifacts": [],
        }
        self._save_manifest()

    def write_json_artifact(self, relative_path: str, payload: Any) -> Path:
        """Atomically write a JSON artifact inside ``checkpoint_dir``."""
        target = self.checkpoint_dir / relative_path
        raw = json.dumps(payload, indent=2).encode("utf-8")
        atomic_write_bytes(target, raw)
        return target

    def write_bytes_artifact(self, relative_path: str, payload: bytes) -> Path:
        """Atomically write a binary artifact inside ``checkpoint_dir``."""
        target = self.checkpoint_dir / relative_path
        atomic_write_bytes(target, payload)
        return target

    def commit_stage(
        self,
        stage_name: str,
        fingerprint: str,
        dataset_fingerprint: str,
        artifact_paths: Sequence[Path],
        duration_sec: float,
        summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify artifacts, compute SHA-256 checksums, and atomically mark stage completed."""
        if not artifact_paths:
            raise ValueError(f"Stage {stage_name!r} must commit at least one artifact")

        art_records: list[dict[str, Any]] = []
        for path in artifact_paths:
            if not path.exists() or path.stat().st_size == 0:
                raise ValueError(f"Missing or empty artifact for stage {stage_name!r}: {path}")
            art_records.append(
                {
                    "relative_path": str(path.relative_to(self.checkpoint_dir)),
                    "size_bytes": path.stat().st_size,
                    "sha256": compute_sha256(path),
                }
            )

        prev = self._manifest["stages"].get(stage_name, {})
        record: dict[str, Any] = {
            "status": "completed",
            "fingerprint": fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "started_utc": prev.get("started_utc", datetime.now(UTC).isoformat()),
            "completed_utc": datetime.now(UTC).isoformat(),
            "duration_sec": round(float(duration_sec), 3),
            "artifacts": art_records,
        }
        if summary is not None:
            record["summary"] = dict(summary)

        self._manifest["stages"][stage_name] = record
        self._save_manifest()
        return record

    def invalidate_stage(self, stage_name: str, reason: str) -> None:
        """Mark a stage invalidated so the next run will recompute it."""
        if stage_name in self._manifest["stages"]:
            self._manifest["stages"][stage_name]["status"] = "invalidated"
            self._manifest["stages"][stage_name]["invalidation_reason"] = reason
            self._save_manifest()
