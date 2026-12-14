"""Regression tests for M6.1 Python Library Foundation.

Covers:
1. Curated top-level ``terradune`` public API exports.
2. Zero-duplication ``agri_terramind`` backward-compatibility alias.
3. Actionable optional-dependency ``ImportError`` guidance.
4. Pre-ingestion CRS and ``SpatialMetadata`` type/value validation.
5. Provenance-aware decoupling of French PASTIS M2 LORO benchmarks from generic
   non-French workflows.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

import agri_terramind
import terradune
from terradune import (
    DeterministicAgriculturalReasoner,
    DeterministicDossierRenderer,
    MemoryEvidenceRetriever,
    SpatialMetadata,
    SpatialUnitRecord,
    SpatiotemporalMemoryStore,
    UncertaintyThresholds,
    assess_pixel_quality,
    compute_confusion_matrix,
    compute_spectral_indices,
    scale_s2_reflectance,
    summarize_confusion_matrix,
)
from terradune._optional import require_optional_module
from terradune.reasoning import build_pastis_m2_benchmark_context


def test_top_level_public_api_exports() -> None:
    """Every symbol declared in terradune.__all__ must exist and be importable."""
    assert terradune.__version__ == "0.1.0"
    assert len(terradune.__all__) >= 30
    for name in terradune.__all__:
        assert hasattr(terradune, name), f"Missing top-level export: {name}"
        assert getattr(terradune, name) is not None


def test_agri_terramind_backward_compatibility_shim() -> None:
    """Legacy agri_terramind imports must resolve identically to terradune modules."""
    assert agri_terramind.__version__ == terradune.__version__

    legacy_store_mod = importlib.import_module("agri_terramind.memory.store")
    modern_store_mod = importlib.import_module("terradune.memory.store")
    assert legacy_store_mod is modern_store_mod
    assert legacy_store_mod.SpatiotemporalMemoryStore is SpatiotemporalMemoryStore

    legacy_pastis = importlib.import_module("agri_terramind.data.pastis")
    modern_pastis = importlib.import_module("terradune.data.pastis")
    assert legacy_pastis.PASTIS_VOID_CLASS == modern_pastis.PASTIS_VOID_CLASS

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("agri_terramind.nonexistent_module_xyz")


def test_require_optional_module_success_and_actionable_error() -> None:
    """Optional dependency guard returns installed modules and guides pip install when missing."""
    math_mod = require_optional_module("math", extra="sim", feature="math test")
    assert hasattr(math_mod, "sqrt")

    with pytest.raises(ImportError, match=r"pip install 'terradune\[sim\]'"):
        require_optional_module(
            "nonexistent_optional_pkg_xyz.sub",
            extra="sim",
            feature="WOFOST 7.2 crop simulation",
        )


def test_spatial_metadata_crs_and_type_validation_before_db_ingestion() -> None:
    """SpatialMetadata must reject invalid CRS strings and non-integer utm_epsg eagerly."""
    # Non-integer utm_epsg (previously crashed late inside DuckDB SQL binding)
    with pytest.raises(TypeError, match="integer EPSG code"):
        SpatialMetadata(
            patch_id=1,
            tile="us_midwest_14t",
            native_crs="EPSG:32614",
            utm_epsg="EPSG:32614",  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError, match="integer EPSG code"):
        SpatialMetadata(patch_id=1, tile="us_midwest_14t", utm_epsg=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="positive EPSG integer"):
        SpatialMetadata(patch_id=1, tile="us_midwest_14t", utm_epsg=0)

    # Invalid native_crs strings
    with pytest.raises(ValueError, match="non-empty CRS string"):
        SpatialMetadata(patch_id=1, tile="us_midwest_14t", native_crs="   ")

    with pytest.raises(ValueError, match="Invalid EPSG code"):
        SpatialMetadata(patch_id=1, tile="us_midwest_14t", native_crs="EPSG:abc")

    with pytest.raises(ValueError, match="Invalid EPSG code"):
        SpatialMetadata(patch_id=1, tile="us_midwest_14t", native_crs="EPSG:0")

    # Invalid patch_id, tile, and fold
    with pytest.raises(TypeError, match="patch_id must be an int"):
        SpatialMetadata(patch_id=True, tile="us_midwest_14t")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="tile must be a non-empty string"):
        SpatialMetadata(patch_id=1, tile="")

    with pytest.raises(TypeError, match="fold must be an int or None"):
        SpatialMetadata(patch_id=1, tile="us_midwest_14t", fold="1")  # type: ignore[arg-type]


def test_generic_non_french_workflow_never_inherits_pastis_benchmarks(tmp_path: Path) -> None:
    """Non-French CRS/tile workflows must not inherit French M2 LORO or ECE=0.0633 numbers."""
    # 1. Pure NumPy screening + spectral indices + evaluation
    s2 = np.full((1, 10, 16, 16), 1500, dtype=np.float32)
    s2[:, 6] = 4500  # B08 NIR
    s2[:, 2] = 600  # B04 Red
    q = assess_pixel_quality(s2)
    assert float(q["clear_mask"].mean()) == pytest.approx(1.0)
    indices = compute_spectral_indices(scale_s2_reflectance(s2))
    assert indices.shape == (1, 7, 16, 16)

    cm = compute_confusion_matrix(
        np.array([0, 1, 2, 19]), np.array([0, 1, 1, 0]), num_classes=3, ignore_index=19
    )
    summary = summarize_confusion_matrix(cm, class_names=["bg", "wheat", "maize"])
    assert summary.macro_miou == pytest.approx(0.5)

    # 2. Non-French DuckDB spatiotemporal memory + deterministic System 2 reasoning
    db_path = tmp_path / "us_midwest.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        sm = SpatialMetadata(
            patch_id=7001,
            tile="us_midwest_14t",
            fold=1,
            native_crs="EPSG:32614",
            utm_epsg=32614,
            resolution_m=10.0,
            shape_hw=(16, 16),
            affine_transform=(10.0, 0.0, 500000.0, 0.0, -10.0, 4500000.0),
            extent=(500000.0, 4499840.0, 500160.0, 4500000.0),
        )
        store.register_spatial_unit(
            SpatialUnitRecord(
                unit_id="us_unit_7001",
                unit_type="patch",
                spatial=sm,
                geometry_wkt=(
                    "POLYGON ((500000 4499840, 500160 4499840, "
                    "500160 4500000, 500000 4500000, 500000 4499840))"
                ),
                boundary_source="official_reference_footprint",
            )
        )
        bundle = MemoryEvidenceRetriever(store).retrieve_unit_evidence("us_unit_7001")
        dossier = DeterministicAgriculturalReasoner().reason(bundle)

    assert dossier.validation.is_valid
    assert dossier.decision_status == "insufficient_evidence"
    assert dossier.uncertainty.historical_m2_loro_context["status"] == "not_configured"
    assert dossier.uncertainty.historical_m2_loro_context["native_crs"] == "EPSG:32614"

    serialized = json.dumps(dossier.to_dict())
    for forbidden in ("exp004", "exp005", "0.2167", "0.2171", "0.0633", "t32ulu", "Alsace"):
        assert forbidden not in serialized, f"Leaked French PASTIS artifact {forbidden!r}"

    md = DeterministicDossierRenderer().render_markdown(dossier)
    assert "us_unit_7001" in md


def test_explicit_regional_benchmark_and_pastis_provenance_controls(tmp_path: Path) -> None:
    """PASTIS provenance preserves M2 LORO context; explicit config overrides or disables it."""
    db_path = tmp_path / "provenance.duckdb"
    with SpatiotemporalMemoryStore(db_path) as store:
        sm_fr = SpatialMetadata(
            patch_id=40393,
            tile="t32ulu",
            fold=5,
            native_crs="EPSG:2154",
            utm_epsg=32632,
            resolution_m=10.0,
            shape_hw=(16, 16),
            affine_transform=(10.0, 0.0, 1025910.0, 0.0, -10.0, 6776927.0),
            extent=(1025910.0, 6776767.0, 1026070.0, 6776927.0),
        )
        store.register_spatial_unit(
            SpatialUnitRecord(
                unit_id="patch_40393",
                unit_type="patch",
                spatial=sm_fr,
                geometry_wkt=(
                    "POLYGON ((1025910 6776767, 1026070 6776767, "
                    "1026070 6776927, 1025910 6776927, 1025910 6776767))"
                ),
                boundary_source="official_reference_footprint",
            )
        )
        bundle = MemoryEvidenceRetriever(store).retrieve_unit_evidence("patch_40393")

    # Geographic match alone (EPSG:2154 + t32ulu) WITHOUT verified provenance must NOT attach PASTIS
    unverified_dossier = DeterministicAgriculturalReasoner().reason(bundle)
    assert unverified_dossier.uncertainty.historical_m2_loro_context["status"] == "not_configured"
    assert "0.0633" not in unverified_dossier.uncertainty.calibration_note

    # Explicit verified PASTIS provenance preserves historical French PASTIS M2 LORO context
    from terradune.data import build_pastis_provenance

    pastis_dossier = DeterministicAgriculturalReasoner(
        thresholds=UncertaintyThresholds(dataset_provenance=build_pastis_provenance())
    ).reason(bundle)
    expected_ctx = build_pastis_m2_benchmark_context("t32ulu")
    assert pastis_dossier.uncertainty.historical_m2_loro_context == expected_ctx
    assert "0.0633" in pastis_dossier.uncertainty.calibration_note

    # Explicit opt-out suppresses PASTIS context even with verified provenance
    suppressed = DeterministicAgriculturalReasoner(
        thresholds=UncertaintyThresholds(
            dataset_provenance=build_pastis_provenance(),
            include_pastis_historical_context=False,
        )
    ).reason(bundle)
    assert suppressed.uncertainty.historical_m2_loro_context["status"] == "not_configured"
    assert "0.0633" not in suppressed.uncertainty.calibration_note

    # Explicit custom benchmark context overrides built-in context
    custom_ctx = {"status": "custom_verified", "region": "iowa_2025", "loro_miou": 0.61}
    custom_dossier = DeterministicAgriculturalReasoner(
        thresholds=UncertaintyThresholds(regional_benchmark_context=custom_ctx)
    ).reason(bundle)
    assert custom_dossier.uncertainty.historical_m2_loro_context == custom_ctx
