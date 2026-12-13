"""Unit, integration, regression, and failure-path tests for PASTIS data pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agri_terramind.data import (
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_CLASS_NAMES,
    PASTIS_SCALING_NOTE,
    assign_official_split,
    atomic_write_bytes,
    compute_sha256,
    select_phenological_timesteps,
    select_stratified_subset,
    validate_north_up_utm_bounds,
    validate_patch_arrays,
    verify_or_recover_bronze_files,
)


def test_official_split_mapping() -> None:
    assert assign_official_split(1) == "train"
    assert assign_official_split(2) == "train"
    assert assign_official_split(3) == "train"
    assert assign_official_split(4) == "val"
    assert assign_official_split(5) == "test"
    with pytest.raises(ValueError, match="Invalid PASTIS fold"):
        assign_official_split(6)


def test_stratified_subset_is_deterministic_and_balanced() -> None:
    records = [
        {"Fold": 1, "TILE": "t30uxv", "ID_PATCH": 10001, "Parcel_Cover": 0.50},
        {"Fold": 1, "TILE": "t30uxv", "ID_PATCH": 10002, "Parcel_Cover": 0.90},
        {"Fold": 4, "TILE": "t31tfm", "ID_PATCH": 20001, "Parcel_Cover": 0.80},
        {"Fold": 5, "TILE": "t32ulu", "ID_PATCH": 30001, "Parcel_Cover": 0.70},
    ]
    selected = select_stratified_subset(records, per_fold_tile=1)
    assert selected == [10002, 20001, 30001]
    assert select_stratified_subset(records, per_fold_tile=1) == selected
    with pytest.raises(ValueError, match="per_fold_tile"):
        select_stratified_subset(records, per_fold_tile=0)


def test_select_phenological_timesteps_and_max_date_guard() -> None:
    dates = {
        "0": 20181001,
        "1": 20181115,
        "2": 20190110,
        "3": 20190320,
        "4": 20190515,
        "5": 20190701,
        "6": 20190820,
        "7": 20191010,
    }
    idxs, isos = select_phenological_timesteps(dates, n_timesteps=3)
    assert len(idxs) == 3
    assert isos == sorted(isos)
    assert idxs == [1, 4, 6]
    assert isos == ["2018-11-15", "2019-05-15", "2019-08-20"]

    # In-season cutoff prevents future-date leakage
    idxs_cut, isos_cut = select_phenological_timesteps(dates, n_timesteps=3, max_date="2019-04-01")
    assert all(d <= "2019-04-01" for d in isos_cut)
    assert len(idxs_cut) == 3

    with pytest.raises(ValueError, match="Only 2 dates available"):
        select_phenological_timesteps(dates, n_timesteps=3, max_date="2018-12-01")


def test_atomic_write_and_empty_payload_rejected(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.bin"
    atomic_write_bytes(target, b"valid-bytes")
    assert target.read_bytes() == b"valid-bytes"
    assert len(compute_sha256(target)) == 64

    with pytest.raises(ValueError, match="empty payload"):
        atomic_write_bytes(tmp_path / "empty.bin", b"")


def test_bronze_idempotency_and_corrupt_file_recovery(tmp_path: Path) -> None:
    remote_store = {
        "PASTIS/metadata.geojson": b'{"type":"FeatureCollection","features":[]}',
        "PASTIS/DATA_S2/S2_10000.npy": b"valid-s2-array-payload",
    }
    fetch_calls: list[str] = []

    def fake_fetcher(logical_name: str) -> bytes:
        fetch_calls.append(logical_name)
        return remote_store[logical_name]

    pairs = [
        ("PASTIS/metadata.geojson", tmp_path / "bronze" / "metadata.geojson"),
        ("PASTIS/DATA_S2/S2_10000.npy", tmp_path / "bronze" / "DATA_S2" / "S2_10000.npy"),
    ]

    # Run 1: cold ingestion downloads both files
    recs1, dl1, reuse1, recov1 = verify_or_recover_bronze_files(tmp_path, pairs, fake_fetcher)
    assert (dl1, reuse1, recov1) == (2, 0, 0)
    assert len(fetch_calls) == 2
    manifest1 = {"files": recs1}

    # Run 2: offline idempotency reuses both files with 0 network calls
    fetch_calls.clear()
    recs2, dl2, reuse2, recov2 = verify_or_recover_bronze_files(
        tmp_path, pairs, fake_fetcher, previous_manifest=manifest1
    )
    assert (dl2, reuse2, recov2) == (0, 2, 0)
    assert fetch_calls == []
    assert recs2 == recs1

    # Run 3: corrupt one cached file & truncate the other -> both automatically recovered!
    pairs[0][1].write_bytes(b"")  # truncated 0-byte file
    pairs[1][1].write_bytes(b"corrupted-bytes")  # checksum mismatch
    recs3, dl3, reuse3, recov3 = verify_or_recover_bronze_files(
        tmp_path, pairs, fake_fetcher, previous_manifest=manifest1
    )
    assert (dl3, reuse3, recov3) == (0, 0, 2)
    assert len(fetch_calls) == 2
    assert recs3 == recs1


def test_validate_patch_arrays_valid_and_failure_paths() -> None:
    s2 = np.full((5, 10, 128, 128), 1500, dtype=np.int16)
    tgt = np.zeros((3, 128, 128), dtype=np.int64)
    tgt[0, :64, :64] = 2  # Soft winter wheat
    tgt[0, 64:, 64:] = 19  # Void label

    mask, stats = validate_patch_arrays(s2, tgt, expected_n_dates=5)
    assert mask.shape == (128, 128)
    assert mask.dtype == np.uint8
    assert stats["unique_classes"] == [0, 2, 19]

    # Failure: date count mismatch
    with pytest.raises(ValueError, match="temporal length"):
        validate_patch_arrays(s2, tgt, expected_n_dates=6)

    # Failure: NaN in S2
    s2_nan = s2.astype(np.float32)
    s2_nan[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_patch_arrays(s2_nan, tgt, expected_n_dates=5)

    # Failure: out-of-range semantic label
    tgt_bad = tgt.copy()
    tgt_bad[0, 0, 0] = 25
    with pytest.raises(ValueError, match="out of range"):
        validate_patch_arrays(s2, tgt_bad, expected_n_dates=5)


def test_validate_north_up_utm_bounds_exact_and_distorted() -> None:
    # Exact 1280m x 1280m UTM patch -> 10.0m x 10.0m north-up affine
    res_x, res_y, transform = validate_north_up_utm_bounds(
        (500000.0, 5200000.0, 501280.0, 5201280.0)
    )
    assert (res_x, res_y) == (10.0, 10.0)
    assert transform == [10.0, 0.0, 500000.0, 0.0, -10.0, 5201280.0]

    # Regression guard: rotated EPSG:2154 bbox (~1376m -> 10.75m/px) must be rejected!
    with pytest.raises(ValueError, match="deviates from expected 10.0m"):
        validate_north_up_utm_bounds((391406.0, 6955430.0, 392782.0, 6956806.0))


def test_band_mapping_and_scaling_constants() -> None:
    assert len(PASTIS_BAND_NAMES_TERRAMIND) == 10
    assert "COASTAL_AEROSOL" not in PASTIS_BAND_NAMES_TERRAMIND
    assert "WATER_VAPOR" not in PASTIS_BAND_NAMES_TERRAMIND
    assert len(PASTIS_CLASS_NAMES) == 20
    assert "10000" in PASTIS_SCALING_NOTE
