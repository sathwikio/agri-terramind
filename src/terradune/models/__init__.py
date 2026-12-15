"""Model configuration, adapters, DOY encoding, and off-VM checkpoint synchronization."""

from terradune.models.adapters import (
    CallableSegmentationAdapter,
    ProbabilityEstimator,
    SegmentationModelAdapter,
    TabularPixelModelAdapter,
    build_adapter_summary,
    get_dataset_provenance,
    get_model_adapter,
    list_dataset_provenances,
    list_model_adapters,
    register_dataset_provenance,
    register_model_adapter,
)
from terradune.models.terramind_config import (
    TerraMindExperimentConfig,
    compute_class_weights,
    compute_temporal_displacement_stats,
    encode_acquisition_dates_doy,
    export_checkpoint_bundle,
    prepare_terramind_s2_tensor,
    verify_and_restore_checkpoint_bundle,
)

__all__ = [
    "CallableSegmentationAdapter",
    "ProbabilityEstimator",
    "SegmentationModelAdapter",
    "TabularPixelModelAdapter",
    "TerraMindExperimentConfig",
    "build_adapter_summary",
    "compute_class_weights",
    "compute_temporal_displacement_stats",
    "encode_acquisition_dates_doy",
    "export_checkpoint_bundle",
    "get_dataset_provenance",
    "get_model_adapter",
    "list_dataset_provenances",
    "list_model_adapters",
    "prepare_terramind_s2_tensor",
    "register_dataset_provenance",
    "register_model_adapter",
    "verify_and_restore_checkpoint_bundle",
]
