"""TerraDune: evidence-grounded agricultural Earth observation and digital twin library.

This top-level module exposes a minimal, stable public API covering TerraDune's
reusable scientific primitives:

- Observation quality screening and Sentinel-2 spectral feature extraction
- Confusion-matrix, boundary, bootstrap CI, and native-CRS spatial leakage evaluation
- System 1 capability-based routing, uncertainty quantification, and abstention
- Epistemic DuckDB spatiotemporal memory and GeoParquet export
- Deterministic System 2 evidence retrieval, reasoning, validation, and rendering
- Optional WOFOST 7.2 / PCSE physical crop simulation (requires ``terradune[sim]``)

Domain-specific subpackages remain available under ``terradune.<subpackage>``.
"""

from __future__ import annotations

from terradune.contracts import (
    PASTIS_M2_BENCHMARK_ID,
    SENTINEL2_10BAND_SCHEMA,
    BandSchema,
    CropLabelMask,
    CropTaxonomy,
    DatasetProvenance,
    SatelliteObservationCube,
    WeatherTimeSeries,
)
from terradune.data.cloud_screening import (
    QualitySelectionResult,
    TimestepQuality,
    assess_pixel_quality,
    score_timesteps,
    select_quality_aware_timesteps,
)
from terradune.data.geotiff import load_geotiff_observation_cube
from terradune.eval.boundary import (
    BootstrapCI,
    BoundaryMetrics,
    bootstrap_patch_metric_ci,
    compute_boundary_metrics,
)
from terradune.eval.leakage import LeakageReport, ProjectedBBox, audit_split_leakage
from terradune.eval.metrics import (
    SegmentationSummary,
    compute_confusion_matrix,
    summarize_confusion_matrix,
)
from terradune.features.spectral import (
    ChannelNormalizationStats,
    apply_channel_normalization,
    compute_spectral_indices,
    fit_channel_normalization,
    scale_s2_reflectance,
)
from terradune.memory.contracts import (
    AIEstimatedPredictionRecord,
    DerivedSpectralFeatureRecord,
    ObservedMeasurementRecord,
    SimulatedOutputRecord,
    SpatialUnitRecord,
)
from terradune.memory.io import export_layer_geoparquet
from terradune.memory.store import SpatiotemporalMemoryStore
from terradune.models.adapters import (
    CallableSegmentationAdapter,
    SegmentationModelAdapter,
    TabularPixelModelAdapter,
    get_dataset_provenance,
    get_model_adapter,
    list_dataset_provenances,
    list_model_adapters,
    register_dataset_provenance,
    register_model_adapter,
)
from terradune.perception.calibration import (
    EmpiricalCalibrationMetrics,
    compute_empirical_calibration,
)
from terradune.perception.contracts import (
    ModelLineage,
    SpatialMetadata,
    System1InferenceOutput,
    TemporalMetadata,
)
from terradune.perception.router import (
    ABSTAINED_CLASS_ID,
    DeterministicSystem1Router,
    RoutedPredictionRecord,
    RoutingConfig,
)
from terradune.reasoning.contracts import (
    EvidenceBundle,
    EvidenceDossier,
    UncertaintyAssessment,
)
from terradune.reasoning.renderer import DeterministicDossierRenderer
from terradune.reasoning.retrieval import MemoryEvidenceRetriever
from terradune.reasoning.rules import DeterministicAgriculturalReasoner
from terradune.reasoning.uncertainty import UncertaintyThresholds, assess_uncertainty
from terradune.reasoning.validator import validate_claims
from terradune.simulation.contracts import (
    WeatherCacheBundle,
    WofostScenarioSpec,
    WofostSimulationResult,
)
from terradune.simulation.weather import (
    load_weather_csv,
    project_to_wgs84,
    register_crs_projector,
)
from terradune.simulation.wofost_runner import run_wofost_scenario
from terradune.twin.exporter import export_twin_bundle

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Dataset provenance & reusable input contracts
    "PASTIS_M2_BENCHMARK_ID",
    "SENTINEL2_10BAND_SCHEMA",
    "DatasetProvenance",
    "BandSchema",
    "CropTaxonomy",
    "SatelliteObservationCube",
    "CropLabelMask",
    "WeatherTimeSeries",
    # Observation quality & spectral features
    "TimestepQuality",
    "QualitySelectionResult",
    "assess_pixel_quality",
    "score_timesteps",
    "select_quality_aware_timesteps",
    "load_geotiff_observation_cube",
    "ChannelNormalizationStats",
    "scale_s2_reflectance",
    "compute_spectral_indices",
    "fit_channel_normalization",
    "apply_channel_normalization",
    # Evaluation & leakage auditing
    "SegmentationSummary",
    "compute_confusion_matrix",
    "summarize_confusion_matrix",
    "BoundaryMetrics",
    "BootstrapCI",
    "compute_boundary_metrics",
    "bootstrap_patch_metric_ci",
    "ProjectedBBox",
    "LeakageReport",
    "audit_split_leakage",
    # Model-independent adapters & registries
    "SegmentationModelAdapter",
    "CallableSegmentationAdapter",
    "TabularPixelModelAdapter",
    "register_model_adapter",
    "get_model_adapter",
    "list_model_adapters",
    "register_dataset_provenance",
    "get_dataset_provenance",
    "list_dataset_provenances",
    # System 1 perception, routing & calibration
    "ABSTAINED_CLASS_ID",
    "SpatialMetadata",
    "TemporalMetadata",
    "ModelLineage",
    "System1InferenceOutput",
    "RoutingConfig",
    "RoutedPredictionRecord",
    "DeterministicSystem1Router",
    "EmpiricalCalibrationMetrics",
    "compute_empirical_calibration",
    # Epistemic spatiotemporal memory
    "SpatialUnitRecord",
    "ObservedMeasurementRecord",
    "DerivedSpectralFeatureRecord",
    "AIEstimatedPredictionRecord",
    "SimulatedOutputRecord",
    "SpatiotemporalMemoryStore",
    "export_layer_geoparquet",
    # Deterministic System 2 reasoning
    "EvidenceBundle",
    "UncertaintyAssessment",
    "UncertaintyThresholds",
    "EvidenceDossier",
    "MemoryEvidenceRetriever",
    "assess_uncertainty",
    "DeterministicAgriculturalReasoner",
    "validate_claims",
    "DeterministicDossierRenderer",
    # Physical simulation, weather & CRS projection (optional [sim] / [geo] extras)
    "project_to_wgs84",
    "register_crs_projector",
    "load_weather_csv",
    "WeatherCacheBundle",
    "WofostScenarioSpec",
    "WofostSimulationResult",
    "run_wofost_scenario",
    # Region-independent static digital twin export
    "export_twin_bundle",
]
