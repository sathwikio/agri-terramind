"""DuckDB persistent spatiotemporal memory store with transactional & provenance guards."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb

from agri_terramind.memory.contracts import (
    AIEstimatedPredictionRecord,
    ArtifactReference,
    DerivedSpectralFeatureRecord,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SimulatedOutputRecord,
    SpatialUnitRecord,
    compute_payload_sha256,
)
from agri_terramind.memory.schema import apply_migrations

IngestStatus = Literal["inserted", "duplicate_identical"]

TRACKED_TABLES: tuple[str, ...] = (
    "artifact_registry",
    "spatial_units",
    "model_lineage_registry",
    "observed_measurements",
    "derived_spectral_features",
    "ai_estimated_predictions",
    "simulated_outputs",
)


class SpatiotemporalMemoryStore:
    """Persistent DuckDB spatiotemporal memory strictly separating data provenance layers."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(db_path))
        self._in_tx = False
        self.schema_version = apply_migrations(self._conn)

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        return self._conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SpatiotemporalMemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Explicit transactional block with automatic rollback on any exception."""
        if self._in_tx:
            yield
            return
        self._conn.execute("BEGIN TRANSACTION")
        self._in_tx = True
        try:
            yield
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            self._in_tx = False

    def _check_duplicate(
        self, table: str, pk_col: str, pk_val: str, payload_sha: str
    ) -> IngestStatus | None:
        row = self._conn.execute(
            f"SELECT payload_sha256 FROM {table} WHERE {pk_col} = ?", [pk_val]
        ).fetchone()
        if row is None:
            return None
        existing_sha = str(row[0])
        if existing_sha == payload_sha:
            return "duplicate_identical"
        raise ValueError(
            f"Conflicting duplicate for {table}.{pk_col}='{pk_val}': "
            f"existing_sha={existing_sha[:12]} != incoming_sha={payload_sha[:12]}"
        )

    def _assert_artifact_layer(self, artifact_id: str | None, expected_layer: str) -> None:
        if artifact_id is None:
            return
        row = self._conn.execute(
            "SELECT provenance_layer FROM artifact_registry WHERE artifact_id = ?",
            [artifact_id],
        ).fetchone()
        if row is None:
            raise ValueError(f"Unregistered artifact_id='{artifact_id}'")
        actual_layer = str(row[0])
        if actual_layer != expected_layer:
            raise ValueError(
                f"Cross-layer artifact contamination blocked: artifact '{artifact_id}' has "
                f"provenance_layer='{actual_layer}', expected '{expected_layer}'."
            )

    def register_artifact(self, record: ArtifactReference) -> IngestStatus:
        """Idempotently register an immutable SHA-256 external raster/bundle artifact."""
        if not isinstance(record, ArtifactReference):
            raise TypeError(f"Expected ArtifactReference, got {type(record).__name__}")
        payload_sha = compute_payload_sha256(record.canonical_dict())
        dup = self._check_duplicate(
            "artifact_registry", "artifact_id", record.artifact_id, payload_sha
        )
        if dup is not None:
            return dup
        self._conn.execute(
            """
            INSERT INTO artifact_registry (
                artifact_id, provenance_layer, artifact_type, relative_path,
                sha256, size_bytes, metadata_json, payload_sha256, registered_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.artifact_id,
                record.provenance_layer,
                record.artifact_type,
                record.relative_path,
                record.sha256,
                record.size_bytes,
                json.dumps(record.metadata, sort_keys=True),
                payload_sha,
                datetime.now(UTC).isoformat(),
            ],
        )
        return "inserted"

    def register_spatial_unit(self, record: SpatialUnitRecord) -> IngestStatus:
        """Idempotently register a patch or parcel spatial unit with boundary provenance."""
        if not isinstance(record, SpatialUnitRecord):
            raise TypeError(f"Expected SpatialUnitRecord, got {type(record).__name__}")
        payload_sha = compute_payload_sha256(record.canonical_dict())
        dup = self._check_duplicate("spatial_units", "unit_id", record.unit_id, payload_sha)
        if dup is not None:
            return dup
        sp = record.spatial
        aff = sp.affine_transform or (None, None, None, None, None, None)
        ext = sp.extent or (None, None, None, None)
        self._conn.execute(
            """
            INSERT INTO spatial_units (
                unit_id, unit_type, patch_id, parcel_id, tile, fold,
                native_crs, utm_epsg, resolution_m, shape_h, shape_w,
                affine_a, affine_b, affine_c, affine_d, affine_e, affine_f,
                minx, miny, maxx, maxy, geometry_wkt, boundary_source, payload_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.unit_id,
                record.unit_type,
                sp.patch_id,
                record.parcel_id,
                sp.tile,
                sp.fold,
                sp.native_crs,
                sp.utm_epsg,
                sp.resolution_m,
                sp.shape_hw[0],
                sp.shape_hw[1],
                aff[0],
                aff[1],
                aff[2],
                aff[3],
                aff[4],
                aff[5],
                ext[0],
                ext[1],
                ext[2],
                ext[3],
                record.geometry_wkt,
                record.boundary_source,
                payload_sha,
            ],
        )
        return "inserted"

    def register_model_lineage(self, ref: ModelLineageReference) -> IngestStatus:
        """Idempotently register a verified System 1 model lineage & routing config reference."""
        if not isinstance(ref, ModelLineageReference):
            raise TypeError(f"Expected ModelLineageReference, got {type(ref).__name__}")
        payload_sha = compute_payload_sha256(ref.canonical_dict())
        dup = self._check_duplicate(
            "model_lineage_registry", "lineage_id", ref.lineage_id, payload_sha
        )
        if dup is not None:
            return dup
        lin = ref.lineage
        self._conn.execute(
            """
            INSERT INTO model_lineage_registry (
                lineage_id, model_id, model_family, run_id, bundle_sha256_json,
                training_folds_json, validation_folds_json, held_out_test_folds_json,
                training_regions_json, dataset_fingerprints_json,
                validation_used_for_early_stopping, seed_convention,
                routing_config_sha256, routing_config_json, payload_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ref.lineage_id,
                lin.model_id,
                lin.model_family,
                lin.run_id,
                json.dumps(lin.bundle_sha256, sort_keys=True),
                json.dumps(list(lin.training_folds)),
                json.dumps(list(lin.validation_folds)),
                json.dumps(list(lin.held_out_test_folds)),
                json.dumps(list(lin.training_regions)),
                json.dumps(lin.dataset_fingerprints, sort_keys=True),
                lin.validation_used_for_early_stopping,
                lin.seed_convention,
                ref.routing_config_sha256,
                json.dumps(ref.routing_config, sort_keys=True)
                if ref.routing_config is not None
                else None,
                payload_sha,
            ],
        )
        return "inserted"

    def ingest_observed(self, record: ObservedMeasurementRecord) -> IngestStatus:
        """Ingest a raw Observed satellite measurement (strictly rejects non-observed inputs)."""
        if not isinstance(record, ObservedMeasurementRecord):
            raise TypeError(
                f"Cross-layer ingestion blocked: ingest_observed requires "
                f"ObservedMeasurementRecord, got {type(record).__name__}"
            )
        self._assert_artifact_layer(record.artifact_id, "observed")
        payload_sha = compute_payload_sha256(record.canonical_dict())
        dup = self._check_duplicate(
            "observed_measurements", "observation_id", record.observation_id, payload_sha
        )
        if dup is not None:
            return dup
        self._conn.execute(
            """
            INSERT INTO observed_measurements (
                observation_id, unit_id, provenance_layer, acquisition_date,
                observation_cutoff_date, available_at, displacement_days, date_provenance,
                band_summary_stats_json, invalid_pixel_fraction, cloud_fraction,
                shadow_fraction, artifact_id, payload_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.observation_id,
                record.unit_id,
                record.provenance_layer,
                record.acquisition_date,
                record.observation_cutoff_date,
                record.effective_available_at,
                record.displacement_days,
                record.date_provenance,
                json.dumps(record.band_summary_stats, sort_keys=True),
                record.invalid_pixel_fraction,
                record.cloud_fraction,
                record.shadow_fraction,
                record.artifact_id,
                payload_sha,
            ],
        )
        return "inserted"

    def ingest_derived_spectral(self, record: DerivedSpectralFeatureRecord) -> IngestStatus:
        """Ingest derived spectral indices linked strictly to a verified observed measurement."""
        if not isinstance(record, DerivedSpectralFeatureRecord):
            raise TypeError(
                f"Cross-layer ingestion blocked: ingest_derived_spectral requires "
                f"DerivedSpectralFeatureRecord, got {type(record).__name__}"
            )
        src = self._conn.execute(
            "SELECT unit_id, acquisition_date, observation_cutoff_date "
            "FROM observed_measurements WHERE observation_id = ?",
            [record.source_observation_id],
        ).fetchone()
        if src is None:
            raise ValueError(
                f"Missing source_observation_id='{record.source_observation_id}' "
                f"in observed_measurements"
            )
        if str(src[0]) != record.unit_id or str(src[1]) != record.acquisition_date:
            raise ValueError(
                f"Derived spectral lineage mismatch with source observation "
                f"'{record.source_observation_id}': expected unit={src[0]}, date={src[1]}"
            )
        self._assert_artifact_layer(record.artifact_id, "observed_derived")
        payload_sha = compute_payload_sha256(record.canonical_dict())
        dup = self._check_duplicate(
            "derived_spectral_features", "derived_id", record.derived_id, payload_sha
        )
        if dup is not None:
            return dup
        self._conn.execute(
            """
            INSERT INTO derived_spectral_features (
                derived_id, source_observation_id, unit_id, provenance_layer,
                acquisition_date, observation_cutoff_date, generated_at, available_at,
                transform_name, transform_version, transform_params_json,
                index_summary_stats_json, artifact_id, payload_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.derived_id,
                record.source_observation_id,
                record.unit_id,
                record.provenance_layer,
                record.acquisition_date,
                record.observation_cutoff_date,
                record.effective_generated_at,
                record.effective_available_at,
                record.transform_name,
                record.transform_version,
                json.dumps(record.transform_params, sort_keys=True),
                json.dumps(record.index_summary_stats, sort_keys=True),
                record.artifact_id,
                payload_sha,
            ],
        )
        return "inserted"

    def ingest_ai_estimated(
        self,
        record: AIEstimatedPredictionRecord,
        *,
        allow_test_fold: bool = False,
    ) -> IngestStatus:
        """Ingest an AI-Estimated System 1 prediction enforcing lineage, fold & abstention."""
        if not isinstance(record, AIEstimatedPredictionRecord):
            raise TypeError(
                f"Cross-layer ingestion blocked: ingest_ai_estimated requires "
                f"AIEstimatedPredictionRecord, got {type(record).__name__}"
            )
        self._assert_artifact_layer(record.artifact_id, "ai_estimated")

        # Verify primary (and optional secondary) model lineage exists & check fold eligibility
        unit_row = self._conn.execute(
            "SELECT fold FROM spatial_units WHERE unit_id = ?", [record.unit_id]
        ).fetchone()
        if unit_row is None:
            raise ValueError(f"Unregistered spatial unit_id='{record.unit_id}'")
        unit_fold = int(unit_row[0]) if unit_row[0] is not None else None

        lineage_ids = [record.lineage_id]
        if record.secondary_lineage_id is not None:
            lineage_ids.append(record.secondary_lineage_id)

        for lid in lineage_ids:
            lrow = self._conn.execute(
                "SELECT training_folds_json, held_out_test_folds_json "
                "FROM model_lineage_registry WHERE lineage_id = ?",
                [lid],
            ).fetchone()
            if lrow is None:
                raise ValueError(f"Missing model lineage_id='{lid}' in model_lineage_registry")
            train_folds = set(json.loads(str(lrow[0])))
            test_folds = set(json.loads(str(lrow[1])))
            if unit_fold is not None:
                if unit_fold in train_folds:
                    raise ValueError(
                        f"Leakage blocked: spatial unit '{record.unit_id}' (fold={unit_fold}) "
                        f"is in training_folds={sorted(train_folds)} for lineage '{lid}'."
                    )
                if not allow_test_fold and unit_fold in test_folds:
                    raise ValueError(
                        f"Test fold guard blocked: spatial unit '{record.unit_id}' "
                        f"(fold={unit_fold}) is in held_out_test_folds={sorted(test_folds)}."
                    )

        payload_sha = compute_payload_sha256(record.canonical_dict())
        dup = self._check_duplicate(
            "ai_estimated_predictions", "prediction_id", record.prediction_id, payload_sha
        )
        if dup is not None:
            return dup
        self._conn.execute(
            """
            INSERT INTO ai_estimated_predictions (
                prediction_id, unit_id, lineage_id, secondary_lineage_id, artifact_id,
                provenance_layer, abstained_sentinel_id, acquisition_dates_json,
                observation_cutoff_date, generated_at, available_at, date_provenance,
                routing_strategy, routing_config_sha256, capability_profile_sha256s_json,
                accepted_class_pixel_counts_json, abstained_pixel_count, abstention_rate,
                agreement_rate, disagreement_rate, mean_js_divergence,
                mean_predictive_entropy, mean_max_probability,
                rare_class_caution_fraction, provenance_json, payload_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.prediction_id,
                record.unit_id,
                record.lineage_id,
                record.secondary_lineage_id,
                record.artifact_id,
                record.provenance_layer,
                record.abstained_sentinel_id,
                json.dumps(list(record.acquisition_dates)),
                record.observation_cutoff_date,
                record.effective_generated_at,
                record.effective_available_at,
                record.date_provenance,
                record.routing_strategy,
                record.routing_config_sha256,
                json.dumps(record.capability_profile_sha256s, sort_keys=True),
                json.dumps(record.accepted_class_pixel_counts, sort_keys=True),
                record.abstained_pixel_count,
                record.abstention_rate,
                record.agreement_rate,
                record.disagreement_rate,
                record.mean_js_divergence,
                record.mean_predictive_entropy,
                record.mean_max_probability,
                record.rare_class_caution_fraction,
                json.dumps(record.provenance, sort_keys=True),
                payload_sha,
            ],
        )
        return "inserted"

    def ingest_simulated(self, record: SimulatedOutputRecord) -> IngestStatus:
        """Schema-ready ingestion for M4 physical simulation outputs with causal cutoff guards."""
        if not isinstance(record, SimulatedOutputRecord):
            raise TypeError(
                f"Cross-layer ingestion blocked: ingest_simulated requires "
                f"SimulatedOutputRecord, got {type(record).__name__}"
            )
        self._assert_artifact_layer(record.artifact_id, "simulated")
        for obs_id in record.input_observed_ids:
            row = self._conn.execute(
                "SELECT acquisition_date FROM observed_measurements WHERE observation_id = ?",
                [obs_id],
            ).fetchone()
            if row is None:
                raise ValueError(f"Missing input_observed_id='{obs_id}'")
            if str(row[0]) > record.forcing_observation_cutoff_date:
                raise ValueError(
                    f"Future forcing leakage: observed '{obs_id}' ({row[0]}) > "
                    f"cutoff {record.forcing_observation_cutoff_date}"
                )
        for pred_id in record.input_ai_estimated_ids:
            row = self._conn.execute(
                "SELECT observation_cutoff_date FROM ai_estimated_predictions "
                "WHERE prediction_id = ?",
                [pred_id],
            ).fetchone()
            if row is None:
                raise ValueError(f"Missing input_ai_estimated_id='{pred_id}'")
            if str(row[0]) > record.forcing_observation_cutoff_date:
                raise ValueError(
                    f"Future forcing leakage: ai_estimated '{pred_id}' ({row[0]}) > "
                    f"cutoff {record.forcing_observation_cutoff_date}"
                )

        payload_sha = compute_payload_sha256(record.canonical_dict())
        dup = self._check_duplicate(
            "simulated_outputs", "simulation_id", record.simulation_id, payload_sha
        )
        if dup is not None:
            return dup
        self._conn.execute(
            """
            INSERT INTO simulated_outputs (
                simulation_id, unit_id, provenance_layer, simulator_name,
                simulator_version, forcing_observation_cutoff_date,
                generated_at, available_at, parameter_set_sha256,
                input_observed_ids_json, input_ai_estimated_ids_json,
                output_variables_json, artifact_id, payload_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.simulation_id,
                record.unit_id,
                record.provenance_layer,
                record.simulator_name,
                record.simulator_version,
                record.forcing_observation_cutoff_date,
                record.effective_generated_at,
                record.effective_available_at,
                record.parameter_set_sha256,
                json.dumps(list(record.input_observed_ids)),
                json.dumps(list(record.input_ai_estimated_ids)),
                json.dumps(record.output_variables, sort_keys=True),
                record.artifact_id,
                payload_sha,
            ],
        )
        return "inserted"

    def _rows_to_dicts(self, query: str, params: list[Any]) -> list[dict[str, Any]]:
        cur = self._conn.execute(query, params)
        cols = [d[0] for d in cur.description] if cur.description else []
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def query_spatial_units(
        self,
        *,
        tile: str | None = None,
        fold: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        boundary_source: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> list[dict[str, Any]]:
        """Deterministic spatial query (excludes synthetic_test_geometry by default)."""
        clauses = ["1=1"]
        params: list[Any] = []
        if not include_synthetic_geometry and boundary_source != "synthetic_test_geometry":
            clauses.append("boundary_source != 'synthetic_test_geometry'")
        if tile is not None:
            clauses.append("tile = ?")
            params.append(tile)
        if fold is not None:
            clauses.append("fold = ?")
            params.append(int(fold))
        if boundary_source is not None:
            clauses.append("boundary_source = ?")
            params.append(boundary_source)
        if bbox is not None:
            minx, miny, maxx, maxy = bbox
            clauses.append("maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?")
            params.extend([minx, maxx, miny, maxy])
        sql = f"SELECT * FROM spatial_units WHERE {' AND '.join(clauses)} ORDER BY unit_id ASC"
        return self._rows_to_dicts(sql, params)

    def query_observed(
        self,
        *,
        unit_id: str | None = None,
        tile: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        as_of_date: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> list[dict[str, Any]]:
        """Deterministic temporal & strict as-of query over raw Observed measurements."""
        clauses = ["1=1"]
        params: list[Any] = []
        if not include_synthetic_geometry:
            clauses.append("s.boundary_source != 'synthetic_test_geometry'")
        if unit_id is not None:
            clauses.append("o.unit_id = ?")
            params.append(unit_id)
        if tile is not None:
            clauses.append("s.tile = ?")
            params.append(tile)
        if start_date is not None:
            clauses.append("o.acquisition_date >= ?")
            params.append(start_date)
        if end_date is not None:
            clauses.append("o.acquisition_date <= ?")
            params.append(end_date)
        if as_of_date is not None:
            clauses.append(
                "o.acquisition_date <= ? AND o.observation_cutoff_date <= ? "
                "AND substr(o.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date, as_of_date])
        sql = (
            "SELECT o.*, s.tile, s.patch_id, s.fold, s.native_crs, s.boundary_source "
            "FROM observed_measurements o "
            "JOIN spatial_units s ON o.unit_id = s.unit_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY o.acquisition_date ASC, o.observation_id ASC"
        )
        return self._rows_to_dicts(sql, params)

    def query_derived_spectral(
        self,
        *,
        unit_id: str | None = None,
        source_observation_id: str | None = None,
        transform_name: str | None = None,
        as_of_date: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> list[dict[str, Any]]:
        """Deterministic query over derived spectral indices with strict as-of cutoff."""
        clauses = ["1=1"]
        params: list[Any] = []
        if not include_synthetic_geometry:
            clauses.append("s.boundary_source != 'synthetic_test_geometry'")
        if unit_id is not None:
            clauses.append("d.unit_id = ?")
            params.append(unit_id)
        if source_observation_id is not None:
            clauses.append("d.source_observation_id = ?")
            params.append(source_observation_id)
        if transform_name is not None:
            clauses.append("d.transform_name = ?")
            params.append(transform_name)
        if as_of_date is not None:
            clauses.append(
                "d.acquisition_date <= ? AND d.observation_cutoff_date <= ? "
                "AND substr(d.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date, as_of_date])
        sql = (
            "SELECT d.*, s.tile, s.boundary_source "
            "FROM derived_spectral_features d "
            "JOIN spatial_units s ON d.unit_id = s.unit_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY d.acquisition_date ASC, d.derived_id ASC"
        )
        return self._rows_to_dicts(sql, params)

    def query_ai_estimated(
        self,
        *,
        unit_id: str | None = None,
        tile: str | None = None,
        routing_strategy: str | None = None,
        as_of_date: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> list[dict[str, Any]]:
        """Deterministic query over AI-Estimated outputs with strict as-of cutoff."""
        clauses = ["1=1"]
        params: list[Any] = []
        if not include_synthetic_geometry:
            clauses.append("s.boundary_source != 'synthetic_test_geometry'")
        if unit_id is not None:
            clauses.append("p.unit_id = ?")
            params.append(unit_id)
        if tile is not None:
            clauses.append("s.tile = ?")
            params.append(tile)
        if routing_strategy is not None:
            clauses.append("p.routing_strategy = ?")
            params.append(routing_strategy)
        if as_of_date is not None:
            clauses.append(
                "p.observation_cutoff_date <= ? AND substr(p.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date])
        sql = (
            "SELECT p.*, s.tile, s.patch_id, s.fold, s.native_crs, s.boundary_source "
            "FROM ai_estimated_predictions p "
            "JOIN spatial_units s ON p.unit_id = s.unit_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY p.observation_cutoff_date ASC, p.prediction_id ASC"
        )
        return self._rows_to_dicts(sql, params)

    def query_simulated(
        self,
        *,
        unit_id: str | None = None,
        simulator_name: str | None = None,
        as_of_date: str | None = None,
        include_synthetic_geometry: bool = False,
    ) -> list[dict[str, Any]]:
        """Deterministic query over schema-ready Simulated outputs with strict as-of cutoff."""
        clauses = ["1=1"]
        params: list[Any] = []
        if not include_synthetic_geometry:
            clauses.append("s.boundary_source != 'synthetic_test_geometry'")
        if unit_id is not None:
            clauses.append("sim.unit_id = ?")
            params.append(unit_id)
        if simulator_name is not None:
            clauses.append("sim.simulator_name = ?")
            params.append(simulator_name)
        if as_of_date is not None:
            clauses.append(
                "sim.forcing_observation_cutoff_date <= ? "
                "AND substr(sim.available_at, 1, 10) <= ?"
            )
            params.extend([as_of_date, as_of_date])
        sql = (
            "SELECT sim.*, s.tile, s.boundary_source, "
            "a.metadata_json AS artifact_metadata_json, "
            "a.relative_path AS artifact_relative_path, "
            "a.sha256 AS artifact_sha256 "
            "FROM simulated_outputs sim "
            "JOIN spatial_units s ON sim.unit_id = s.unit_id "
            "LEFT JOIN artifact_registry a ON sim.artifact_id = a.artifact_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY sim.forcing_observation_cutoff_date ASC, sim.simulation_id ASC"
        )
        return self._rows_to_dicts(sql, params)

    def layer_row_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in TRACKED_TABLES:
            row = self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            counts[table] = int(row[0]) if row is not None else 0
        return counts

    def compute_table_digests(self) -> dict[str, str]:
        """Compute deterministic SHA-256 content digests over every tracked table."""
        digests: dict[str, str] = {}
        for table in TRACKED_TABLES:
            rows = self._conn.execute(
                f"SELECT payload_sha256 FROM {table} ORDER BY payload_sha256 ASC"
            ).fetchall()
            h = hashlib.sha256()
            for (sha,) in rows:
                h.update(f"{sha}\n".encode())
            digests[table] = h.hexdigest()
        return digests
