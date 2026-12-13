"""Unit tests for PASTIS European agricultural data pipeline helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from agri_terramind.data import (
    PASTIS_BAND_NAMES_TERRAMIND,
    PASTIS_CLASS_NAMES,
    assign_official_split,
    compute_sha256,
    select_phenological_timesteps,
    select_stratified_subset,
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


def test_select_phenological_timesteps_chronological() -> None:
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


def test_compute_sha256_and_constants(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    p.write_bytes(b"pastis-bronze-test")
    h1 = compute_sha256(p)
    h2 = compute_sha256(p)
    assert h1 == h2
    assert len(h1) == 64
    assert len(PASTIS_BAND_NAMES_TERRAMIND) == 10
    assert len(PASTIS_CLASS_NAMES) == 20
