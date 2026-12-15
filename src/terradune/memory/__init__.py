"""M3.2 DuckDB persistent spatiotemporal memory with strict provenance separation."""

from terradune.memory.contracts import (
    VALID_BOUNDARY_SOURCES,
    VALID_PROVENANCE_LAYERS,
    AIEstimatedPredictionRecord,
    ArtifactReference,
    BoundarySource,
    DerivedSpectralFeatureRecord,
    MemoryProvenanceLayer,
    ModelLineageReference,
    ObservedMeasurementRecord,
    SimulatedOutputRecord,
    SpatialUnitRecord,
    SpatialUnitType,
    compute_evidence_id,
    compute_payload_sha256,
)
from terradune.memory.io import (
    create_memory_snapshot,
    export_layer_geoparquet,
    read_geoparquet_with_metadata,
    verify_and_restore_memory_snapshot,
)
from terradune.memory.schema import MIGRATIONS, SCHEMA_VERSION, apply_migrations
from terradune.memory.store import TRACKED_TABLES, IngestStatus, SpatiotemporalMemoryStore

__all__ = [
    "AIEstimatedPredictionRecord",
    "ArtifactReference",
    "BoundarySource",
    "DerivedSpectralFeatureRecord",
    "IngestStatus",
    "MIGRATIONS",
    "MemoryProvenanceLayer",
    "ModelLineageReference",
    "ObservedMeasurementRecord",
    "SCHEMA_VERSION",
    "SimulatedOutputRecord",
    "SpatialUnitRecord",
    "SpatialUnitType",
    "SpatiotemporalMemoryStore",
    "TRACKED_TABLES",
    "VALID_BOUNDARY_SOURCES",
    "VALID_PROVENANCE_LAYERS",
    "apply_migrations",
    "compute_evidence_id",
    "compute_payload_sha256",
    "create_memory_snapshot",
    "export_layer_geoparquet",
    "read_geoparquet_with_metadata",
    "verify_and_restore_memory_snapshot",
]
