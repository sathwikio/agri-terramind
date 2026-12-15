"""TerraMind fine-tuning configuration, class weighting, DOY encoding, and off-VM checkpoint sync.

Pure-Python/NumPy implementation so all logic is unit-tested locally in lightweight CI
without requiring PyTorch or TerraTorch on the host machine.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from terradune.data.pastis import (
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_VOID_CLASS,
    atomic_write_bytes,
    compute_sha256,
)
from terradune.features.spectral import (
    ChannelNormalizationStats,
    apply_channel_normalization,
    scale_s2_reflectance,
)


@dataclass(frozen=True)
class TerraMindExperimentConfig:
    """Immutable configuration for a controlled TerraMind PASTIS segmentation run."""

    name: str
    backbone_name: str  # e.g. "terramind_v1_tiny" or "terramind_v1_small"
    freeze_backbone: bool
    unfreeze_last_n_blocks: int = 0
    class_weight_mode: str = "sqrt_inv"  # "none" | "sqrt_inv" | "log_inv"
    use_doy_encoding: bool = False
    learning_rate: float = 1e-3
    backbone_lr_multiplier: float = 0.1
    weight_decay: float = 1e-4
    batch_size: int = 8
    max_epochs: int = 25
    early_stopping_patience: int = 7
    img_size: int = 128
    n_timesteps: int = 6
    num_classes: int = 19
    ignore_index: int = PASTIS_VOID_CLASS
    band_names: tuple[str, ...] = PASTIS_BAND_NAMES_TERRAMIND
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "backbone_name": self.backbone_name,
            "backbone_bands": {"S2L2A": list(self.band_names)},
            "freeze_backbone": self.freeze_backbone,
            "unfreeze_last_n_blocks": self.unfreeze_last_n_blocks,
            "class_weight_mode": self.class_weight_mode,
            "use_doy_encoding": self.use_doy_encoding,
            "learning_rate": self.learning_rate,
            "backbone_lr_multiplier": self.backbone_lr_multiplier,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "img_size": self.img_size,
            "n_timesteps": self.n_timesteps,
            "num_classes": self.num_classes,
            "ignore_index": self.ignore_index,
            "seed": self.seed,
        }


def compute_class_weights(
    train_masks: Sequence[NDArray[np.integer]],
    num_classes: int = 19,
    ignore_index: int = PASTIS_VOID_CLASS,
    mode: str = "sqrt_inv",
    min_weight: float = 0.25,
    max_weight: float = 5.0,
) -> NDArray[np.float32]:
    """Compute per-class loss weights strictly from training masks, excluding ``ignore_index``.

    Parameters
    ----------
    train_masks:
        Sequence of 2D semantic label arrays from the training partition ONLY.
    num_classes:
        Number of supervised classes (``19`` for PASTIS ``0..18``).
    ignore_index:
        Void class label excluded from counts (``19`` for PASTIS).
    mode:
        - ``"none"``: uniform weights of ``1.0`` for all classes.
        - ``"sqrt_inv"``: ``sqrt(total / (n_present * count))`` clamped to
          ``[min_weight, max_weight]`` and normalized to mean ``1.0`` over present classes.
        - ``"log_inv"``: ``1 / log(1.02 + freq)`` normalized to mean ``1.0`` over present classes.

    Absent classes (0 training pixels) receive weight ``0.0`` (never ``inf`` or ``nan``).
    """
    if not train_masks:
        raise ValueError("train_masks must not be empty")
    if mode not in ("none", "sqrt_inv", "log_inv"):
        raise ValueError(f"Unsupported class weight mode {mode!r}")

    if mode == "none":
        return np.ones(num_classes, dtype=np.float32)

    counts = np.zeros(num_classes, dtype=np.int64)
    for mask in train_masks:
        valid = (mask != ignore_index) & (mask >= 0) & (mask < num_classes)
        if valid.any():
            vals = mask[valid].astype(np.int64, copy=False)
            counts += np.bincount(vals, minlength=num_classes)

    total = int(counts.sum())
    if total == 0:
        raise ValueError("No valid supervised pixels found in train_masks")

    present = counts > 0
    n_present = int(present.sum())
    weights = np.zeros(num_classes, dtype=np.float64)

    if mode == "sqrt_inv":
        raw = np.sqrt(float(total) / (float(n_present) * counts[present].astype(np.float64)))
        clamped = np.clip(raw, min_weight, max_weight)
        weights[present] = clamped / clamped.mean()
    elif mode == "log_inv":
        freqs = counts[present].astype(np.float64) / float(total)
        raw = 1.0 / np.log(1.02 + freqs)
        clamped = np.clip(raw, min_weight, max_weight)
        weights[present] = clamped / clamped.mean()

    return weights.astype(np.float32)


def prepare_terramind_s2_tensor(
    s2_selected: NDArray[np.number],
    norm_stats: ChannelNormalizationStats,
    reflectance_scale: float = 10000.0,
    layout: str = "CTHW",
) -> NDArray[np.float32]:
    """Scale and standardize ``(T, 10, H, W)`` S2 data for TerraMind temporal input.

    Returns ``(10, T, H, W)`` when ``layout == "CTHW"`` (standard ``TemporalWrapper``
    input for TerraTorch) or ``(T, 10, H, W)`` when ``layout == "TCHW"``.
    Original ``s2_selected`` is never mutated.
    """
    if layout not in ("CTHW", "TCHW"):
        raise ValueError(f"Unsupported layout {layout!r}; expected 'CTHW' or 'TCHW'")
    refl = scale_s2_reflectance(s2_selected, reflectance_scale=reflectance_scale)
    normed = apply_channel_normalization(refl, norm_stats)
    if layout == "CTHW":
        return np.ascontiguousarray(normed.transpose(1, 0, 2, 3), dtype=np.float32)
    return np.ascontiguousarray(normed, dtype=np.float32)


def encode_acquisition_dates_doy(
    iso_dates: Sequence[str],
    season_start: str = "2018-09-01",
) -> NDArray[np.float32]:
    """Encode ISO-8601 acquisition dates ``YYYY-MM-DD`` into cyclic DOY + season progress.

    Returns an array of shape ``(T, 3)`` with columns:
      0. ``sin(2 * pi * doy / 365.25)``
      1. ``cos(2 * pi * doy / 365.25)``
      2. ``(date - season_start).days / 365.25`` (clamped to ``[-0.5, 2.0]``)
    """
    if not iso_dates:
        raise ValueError("iso_dates must not be empty")
    start_dt = date.fromisoformat(season_start)
    rows: list[tuple[float, float, float]] = []
    for ds in iso_dates:
        dt = date.fromisoformat(ds)
        doy = dt.timetuple().tm_yday
        angle = 2.0 * np.pi * (float(doy) / 365.25)
        season_prog = float(np.clip((dt - start_dt).days / 365.25, -0.5, 2.0))
        rows.append((float(np.sin(angle)), float(np.cos(angle)), season_prog))
    return np.asarray(rows, dtype=np.float32)


def compute_temporal_displacement_stats(
    selected_iso_dates_per_patch: Sequence[Sequence[str]],
    baseline_iso_dates_per_patch: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Audit day-level temporal displacement between quality-selected and quantile dates."""
    if len(selected_iso_dates_per_patch) != len(baseline_iso_dates_per_patch):
        raise ValueError("Selected and baseline patch lists must have equal length")
    if not selected_iso_dates_per_patch:
        raise ValueError("Input date lists must not be empty")

    all_abs_shifts: list[int] = []
    replaced_abs_shifts: list[int] = []
    for sel_dates, base_dates in zip(
        selected_iso_dates_per_patch, baseline_iso_dates_per_patch, strict=True
    ):
        if len(sel_dates) != len(base_dates):
            raise ValueError("Timestep count mismatch between selected and baseline dates")
        for sd, bd in zip(sel_dates, base_dates, strict=True):
            shift = abs((date.fromisoformat(sd) - date.fromisoformat(bd)).days)
            all_abs_shifts.append(shift)
            if shift > 0:
                replaced_abs_shifts.append(shift)

    arr_all = np.asarray(all_abs_shifts, dtype=np.float64)
    arr_rep = np.asarray(replaced_abs_shifts, dtype=np.float64)
    return {
        "total_frames": int(arr_all.size),
        "replaced_frames": int(arr_rep.size),
        "replaced_pct": round(100.0 * float(arr_rep.size) / float(arr_all.size), 2),
        "mean_abs_shift_all_days": round(float(arr_all.mean()), 2),
        "mean_abs_shift_replaced_days": (
            round(float(arr_rep.mean()), 2) if arr_rep.size > 0 else 0.0
        ),
        "median_abs_shift_replaced_days": (
            round(float(np.median(arr_rep)), 2) if arr_rep.size > 0 else 0.0
        ),
        "p95_abs_shift_days": round(float(np.quantile(arr_all, 0.95)), 2),
        "max_abs_shift_days": int(np.max(arr_all)),
        "frames_shift_gt_30d": int((arr_all > 30).sum()),
        "frames_shift_gt_45d": int((arr_all > 45).sum()),
    }


def export_checkpoint_bundle(
    source_dir: Path,
    bundle_dir: Path,
    run_id: str,
    metadata: Mapping[str, Any],
    required_files: Sequence[str],
) -> dict[str, Any]:
    """Copy and SHA-256 verify training checkpoint files into an off-VM sync bundle directory.

    Writes an atomic ``bundle_manifest.json`` recording every file's relative path, byte size,
    and SHA-256 digest so restoration on a fresh VM can cryptographically verify integrity.
    """
    if not required_files:
        raise ValueError("required_files must not be empty")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    file_records: list[dict[str, Any]] = []
    for rel in required_files:
        src = source_dir / rel
        if not src.exists() or src.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty checkpoint file: {src}")
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Copy atomically via sibling temp file
        tmp = dst.with_name(f".{dst.name}.tmp")
        try:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        file_records.append(
            {
                "relative_path": rel,
                "size_bytes": dst.stat().st_size,
                "sha256": compute_sha256(dst),
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "exported_utc": datetime.now(UTC).isoformat(),
        "metadata": dict(metadata),
        "files": file_records,
    }
    atomic_write_bytes(
        bundle_dir / "bundle_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )
    return manifest


def verify_and_restore_checkpoint_bundle(
    bundle_dir: Path,
    target_dir: Path,
) -> dict[str, Any]:
    """Verify SHA-256 checksums of an off-VM checkpoint bundle and restore it to ``target_dir``.

    Raises ``FileNotFoundError`` or ``ValueError`` if the manifest or any file is missing,
    truncated, or fails SHA-256 verification.
    """
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing bundle_manifest.json in {bundle_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Invalid or empty 'files' list in bundle_manifest.json")

    target_dir.mkdir(parents=True, exist_ok=True)
    for entry in files:
        rel = str(entry["relative_path"])
        exp_sha = str(entry["sha256"])
        src = bundle_dir / rel
        if not src.exists() or src.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty bundle file: {src}")
        actual_sha = compute_sha256(src)
        if actual_sha != exp_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: expected {exp_sha[:12]}, got {actual_sha[:12]}"
            )
        dst = target_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp")
        try:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    return manifest
