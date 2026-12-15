"""Versioned DuckDB schemas and migrations with strict provenance-layer isolation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

import duckdb

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SchemaMigration:
    """Single immutable DDL migration step."""

    version: int
    description: str
    statements: tuple[str, ...]

    @property
    def checksum(self) -> str:
        joined = "\n".join(self.statements).encode("utf-8")
        return hashlib.sha256(joined).hexdigest()


MIGRATION_V1 = SchemaMigration(
    version=1,
    description=(
        "Initial M3.2 spatiotemporal memory schema with strict separation of observed, "
        "observed_derived, ai_estimated, and schema-ready simulated layers"
    ),
    statements=(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            description VARCHAR NOT NULL,
            checksum VARCHAR NOT NULL,
            applied_utc VARCHAR NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS artifact_registry (
            artifact_id VARCHAR PRIMARY KEY,
            provenance_layer VARCHAR NOT NULL CHECK (
                provenance_layer IN ('observed', 'observed_derived', 'ai_estimated', 'simulated')
            ),
            artifact_type VARCHAR NOT NULL,
            relative_path VARCHAR NOT NULL,
            sha256 VARCHAR NOT NULL CHECK (length(sha256) = 64),
            size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
            metadata_json VARCHAR NOT NULL,
            payload_sha256 VARCHAR NOT NULL,
            registered_utc VARCHAR NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS spatial_units (
            unit_id VARCHAR PRIMARY KEY,
            unit_type VARCHAR NOT NULL CHECK (unit_type IN ('patch', 'parcel')),
            patch_id BIGINT NOT NULL,
            parcel_id VARCHAR,
            tile VARCHAR NOT NULL,
            fold INTEGER,
            native_crs VARCHAR NOT NULL,
            utm_epsg INTEGER,
            resolution_m DOUBLE NOT NULL CHECK (resolution_m > 0),
            shape_h INTEGER NOT NULL CHECK (shape_h > 0),
            shape_w INTEGER NOT NULL CHECK (shape_w > 0),
            affine_a DOUBLE,
            affine_b DOUBLE,
            affine_c DOUBLE,
            affine_d DOUBLE,
            affine_e DOUBLE,
            affine_f DOUBLE,
            minx DOUBLE,
            miny DOUBLE,
            maxx DOUBLE,
            maxy DOUBLE,
            geometry_wkt VARCHAR NOT NULL,
            boundary_source VARCHAR NOT NULL CHECK (
                boundary_source IN (
                    'official_reference_footprint',
                    'reference_parcel_annotation',
                    'ai_inferred_geometry',
                    'synthetic_test_geometry'
                )
            ),
            payload_sha256 VARCHAR NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS model_lineage_registry (
            lineage_id VARCHAR PRIMARY KEY,
            model_id VARCHAR NOT NULL,
            model_family VARCHAR NOT NULL CHECK (model_family IN ('lightgbm', 'terramind')),
            run_id VARCHAR NOT NULL,
            bundle_sha256_json VARCHAR NOT NULL,
            training_folds_json VARCHAR NOT NULL,
            validation_folds_json VARCHAR NOT NULL,
            held_out_test_folds_json VARCHAR NOT NULL,
            training_regions_json VARCHAR NOT NULL,
            dataset_fingerprints_json VARCHAR NOT NULL,
            validation_used_for_early_stopping BOOLEAN NOT NULL,
            seed_convention VARCHAR NOT NULL,
            routing_config_sha256 VARCHAR,
            routing_config_json VARCHAR,
            payload_sha256 VARCHAR NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS observed_measurements (
            observation_id VARCHAR PRIMARY KEY,
            unit_id VARCHAR NOT NULL REFERENCES spatial_units(unit_id),
            provenance_layer VARCHAR NOT NULL CHECK (provenance_layer = 'observed'),
            acquisition_date VARCHAR NOT NULL,
            observation_cutoff_date VARCHAR NOT NULL,
            available_at VARCHAR NOT NULL,
            displacement_days INTEGER NOT NULL CHECK (displacement_days >= 0),
            date_provenance VARCHAR NOT NULL,
            band_summary_stats_json VARCHAR NOT NULL,
            invalid_pixel_fraction DOUBLE NOT NULL CHECK (
                invalid_pixel_fraction >= 0.0 AND invalid_pixel_fraction <= 1.0
            ),
            cloud_fraction DOUBLE NOT NULL CHECK (
                cloud_fraction >= 0.0 AND cloud_fraction <= 1.0
            ),
            shadow_fraction DOUBLE NOT NULL CHECK (
                shadow_fraction >= 0.0 AND shadow_fraction <= 1.0
            ),
            artifact_id VARCHAR REFERENCES artifact_registry(artifact_id),
            payload_sha256 VARCHAR NOT NULL,
            CHECK (acquisition_date <= observation_cutoff_date)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS derived_spectral_features (
            derived_id VARCHAR PRIMARY KEY,
            source_observation_id VARCHAR NOT NULL REFERENCES observed_measurements(observation_id),
            unit_id VARCHAR NOT NULL REFERENCES spatial_units(unit_id),
            provenance_layer VARCHAR NOT NULL CHECK (provenance_layer = 'observed_derived'),
            acquisition_date VARCHAR NOT NULL,
            observation_cutoff_date VARCHAR NOT NULL,
            generated_at VARCHAR NOT NULL,
            available_at VARCHAR NOT NULL,
            transform_name VARCHAR NOT NULL,
            transform_version VARCHAR NOT NULL,
            transform_params_json VARCHAR NOT NULL,
            index_summary_stats_json VARCHAR NOT NULL,
            artifact_id VARCHAR REFERENCES artifact_registry(artifact_id),
            payload_sha256 VARCHAR NOT NULL,
            CHECK (acquisition_date <= observation_cutoff_date)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS ai_estimated_predictions (
            prediction_id VARCHAR PRIMARY KEY,
            unit_id VARCHAR NOT NULL REFERENCES spatial_units(unit_id),
            lineage_id VARCHAR NOT NULL REFERENCES model_lineage_registry(lineage_id),
            secondary_lineage_id VARCHAR REFERENCES model_lineage_registry(lineage_id),
            artifact_id VARCHAR REFERENCES artifact_registry(artifact_id),
            provenance_layer VARCHAR NOT NULL CHECK (provenance_layer = 'ai_estimated'),
            abstained_sentinel_id INTEGER NOT NULL CHECK (abstained_sentinel_id = 255),
            acquisition_dates_json VARCHAR NOT NULL,
            observation_cutoff_date VARCHAR NOT NULL,
            generated_at VARCHAR NOT NULL,
            available_at VARCHAR NOT NULL,
            date_provenance VARCHAR NOT NULL,
            routing_strategy VARCHAR NOT NULL,
            routing_config_sha256 VARCHAR,
            capability_profile_sha256s_json VARCHAR NOT NULL,
            accepted_class_pixel_counts_json VARCHAR NOT NULL,
            abstained_pixel_count BIGINT NOT NULL CHECK (abstained_pixel_count >= 0),
            abstention_rate DOUBLE NOT NULL CHECK (
                abstention_rate >= 0.0 AND abstention_rate <= 1.0
            ),
            agreement_rate DOUBLE NOT NULL CHECK (
                agreement_rate >= 0.0 AND agreement_rate <= 1.0
            ),
            disagreement_rate DOUBLE NOT NULL CHECK (
                disagreement_rate >= 0.0 AND disagreement_rate <= 1.0
            ),
            mean_js_divergence DOUBLE NOT NULL CHECK (
                mean_js_divergence >= 0.0 AND mean_js_divergence <= 1.0
            ),
            mean_predictive_entropy DOUBLE NOT NULL CHECK (
                mean_predictive_entropy >= 0.0 AND mean_predictive_entropy <= 1.0
            ),
            mean_max_probability DOUBLE NOT NULL CHECK (
                mean_max_probability >= 0.0 AND mean_max_probability <= 1.0
            ),
            rare_class_caution_fraction DOUBLE NOT NULL CHECK (
                rare_class_caution_fraction >= 0.0 AND rare_class_caution_fraction <= 1.0
            ),
            provenance_json VARCHAR NOT NULL,
            payload_sha256 VARCHAR NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS simulated_outputs (
            simulation_id VARCHAR PRIMARY KEY,
            unit_id VARCHAR NOT NULL REFERENCES spatial_units(unit_id),
            provenance_layer VARCHAR NOT NULL CHECK (provenance_layer = 'simulated'),
            simulator_name VARCHAR NOT NULL,
            simulator_version VARCHAR NOT NULL,
            forcing_observation_cutoff_date VARCHAR NOT NULL,
            generated_at VARCHAR NOT NULL,
            available_at VARCHAR NOT NULL,
            parameter_set_sha256 VARCHAR NOT NULL CHECK (length(parameter_set_sha256) = 64),
            input_observed_ids_json VARCHAR NOT NULL,
            input_ai_estimated_ids_json VARCHAR NOT NULL,
            output_variables_json VARCHAR NOT NULL,
            artifact_id VARCHAR REFERENCES artifact_registry(artifact_id),
            payload_sha256 VARCHAR NOT NULL
        )
        """,
    ),
)

MIGRATIONS: tuple[SchemaMigration, ...] = (MIGRATION_V1,)


def apply_migrations(conn: duckdb.DuckDBPyConnection) -> int:
    """Apply all pending versioned schema migrations and verify checksums of applied ones."""
    conn.execute(MIGRATION_V1.statements[0])
    applied_rows = conn.execute(
        "SELECT version, checksum FROM schema_migrations ORDER BY version"
    ).fetchall()
    applied_map = {int(v): str(c) for v, c in applied_rows}

    for mig in MIGRATIONS:
        if mig.version in applied_map:
            if applied_map[mig.version] != mig.checksum:
                raise ValueError(
                    f"Schema migration checksum mismatch for v{mig.version}: "
                    f"db={applied_map[mig.version]} != code={mig.checksum}"
                )
            continue
        for stmt in mig.statements:
            conn.execute(stmt)
        conn.execute(
            "INSERT INTO schema_migrations (version, description, checksum, applied_utc) "
            "VALUES (?, ?, ?, ?)",
            [mig.version, mig.description, mig.checksum, datetime.now(UTC).isoformat()],
        )

    current = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(current[0]) if current is not None else 0
