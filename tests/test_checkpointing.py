"""Automated tests for atomic stage checkpointing, interruption recovery, and model selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from agri_terramind.experiments import (
    StageCheckpointManager,
    compute_stage_fingerprint,
    resolve_model_spec,
    select_validation_winner,
)


def test_checkpoint_commit_resume_and_invalidation(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    code_file = tmp_path / "module.py"
    code_file.write_text("v = 1\n", encoding="utf-8")

    mgr = StageCheckpointManager(ckpt_dir)
    fp1 = compute_stage_fingerprint(
        "candidate_rf", {"n_estimators": 100}, "dataset-sha-aaa", [code_file]
    )
    assert not mgr.is_stage_valid("candidate_rf", fp1)

    mgr.mark_stage_started("candidate_rf", fp1, "dataset-sha-aaa")
    assert mgr.manifest["stages"]["candidate_rf"]["status"] == "in_progress"
    assert not mgr.is_stage_valid("candidate_rf", fp1)

    art_json = mgr.write_json_artifact("candidate_rf/metrics.json", {"macro_miou": 0.34})
    art_bin = mgr.write_bytes_artifact("candidate_rf/model.bin", b"serialized-model-bytes")
    rec = mgr.commit_stage(
        "candidate_rf", fp1, "dataset-sha-aaa", [art_json, art_bin], duration_sec=12.3
    )
    assert rec["status"] == "completed"
    assert len(rec["artifacts"]) == 2

    # Fresh manager instance resumes cleanly and skips completed verified stage
    mgr_reloaded = StageCheckpointManager(ckpt_dir)
    assert mgr_reloaded.is_stage_valid("candidate_rf", fp1)

    # Config change invalidates checkpoint automatically
    fp_cfg_changed = compute_stage_fingerprint(
        "candidate_rf", {"n_estimators": 150}, "dataset-sha-aaa", [code_file]
    )
    assert not mgr_reloaded.is_stage_valid("candidate_rf", fp_cfg_changed)

    # Dataset fingerprint change invalidates checkpoint automatically
    fp_data_changed = compute_stage_fingerprint(
        "candidate_rf", {"n_estimators": 100}, "dataset-sha-bbb", [code_file]
    )
    assert not mgr_reloaded.is_stage_valid("candidate_rf", fp_data_changed)

    # Code change invalidates checkpoint automatically
    code_file.write_text("v = 2\n", encoding="utf-8")
    fp_code_changed = compute_stage_fingerprint(
        "candidate_rf", {"n_estimators": 100}, "dataset-sha-aaa", [code_file]
    )
    assert fp_code_changed != fp1
    assert not mgr_reloaded.is_stage_valid("candidate_rf", fp_code_changed)


def test_checkpoint_corruption_truncation_and_manifest_recovery(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    mgr = StageCheckpointManager(ckpt_dir)
    fp = compute_stage_fingerprint("stage_a", {"seed": 42}, "ds-1")

    art = mgr.write_json_artifact("stage_a/out.json", {"ok": True})
    mgr.commit_stage("stage_a", fp, "ds-1", [art], duration_sec=1.0)
    assert mgr.is_stage_valid("stage_a", fp)

    # Corrupted artifact bytes -> SHA-256 mismatch invalidates stage
    art.write_text('{"ok": false, "tampered": true}', encoding="utf-8")
    assert not mgr.is_stage_valid("stage_a", fp)

    # Truncated 0-byte artifact -> invalidated
    art.write_bytes(b"")
    assert not mgr.is_stage_valid("stage_a", fp)

    # Missing artifact -> invalidated
    art.unlink()
    assert not mgr.is_stage_valid("stage_a", fp)

    # Corrupt stage_manifest.json -> automatic backup & clean recovery
    mgr.manifest_path.write_text("{corrupt-json-truncated", encoding="utf-8")
    recovered = StageCheckpointManager(ckpt_dir)
    assert recovered.recovered_corrupt_manifest is True
    assert (ckpt_dir / "stage_manifest.json.corrupt").exists()
    assert recovered.manifest["stages"] == {}


def test_validation_winner_selection_and_model_dispatch() -> None:
    candidates = {
        "random_forest_balanced": {
            "val_metrics": {"macro_miou": 0.3414, "macro_f1": 0.4440},
        },
        "lightgbm_standard": {
            "val_metrics": {"macro_miou": 0.3054, "macro_f1": 0.3979},
        },
        "lightgbm_balanced": {
            "val_metrics": {"macro_miou": 0.3200, "macro_f1": 0.4100},
        },
    }
    winner = select_validation_winner(candidates)
    assert winner == "random_forest_balanced"

    # Dispatch MUST resolve to random_forest (never hardcoded lightgbm!)
    spec_rf = resolve_model_spec(winner)
    assert spec_rf["family"] == "random_forest"
    assert spec_rf["params"]["class_weight"] == "balanced_subsample"

    spec_lgb = resolve_model_spec("lightgbm_balanced")
    assert spec_lgb["family"] == "lightgbm"
    assert spec_lgb["params"]["class_weight"] == "balanced"

    with pytest.raises(ValueError, match="Unknown model candidate"):
        resolve_model_spec("xgboost_unsupported")

    with pytest.raises(ValueError, match="empty candidates"):
        select_validation_winner({})
