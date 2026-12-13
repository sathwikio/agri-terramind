export type ViewMode = "explorer" | "research";

export type LayerId =
  | "observed_rgb"
  | "derived_ndvi"
  | "ai_routed"
  | "ai_lightgbm"
  | "ai_terramind"
  | "ai_entropy"
  | "ai_jsd";

export type CutoffMode = "full_2019" | "midseason_2019_06_30";

export type ProvenanceLayer =
  | "observed"
  | "observed_derived"
  | "ai_estimated"
  | "simulated";

export interface ClassLegendItem {
  id: number;
  name: string;
  color: string;
  hatched?: boolean;
}

export interface ObservedFrame {
  observation_id: string;
  acquisition_date: string;
  displacement_days: number;
  invalid_pixel_fraction: number;
  ndvi_mean: number | null;
  rgb_path: string;
  ndvi_path: string;
}

export interface AILayersInfo {
  prediction_id: string;
  observation_cutoff_date: string;
  available_at: string;
  routing_strategy: string;
  agreement_rate: number;
  abstention_rate: number;
  mean_js_divergence: number;
  mean_predictive_entropy: number;
  routed_path: string;
  lightgbm_path: string;
  terramind_path: string;
  entropy_path: string;
  jsd_path: string;
}

export interface SimulationSummaryRef {
  simulation_id: string;
  scenario_id: string;
  mode: "potential" | "water_limited";
  simulator_name: string;
  simulator_version: string;
  forcing_observation_cutoff_date: string;
  available_at: string;
  summary_variables: Record<string, number>;
  trajectory_path: string | null;
}

export interface TwinUnit {
  unit_id: string;
  patch_id: number;
  tile: string;
  region_name: string;
  fold: number;
  native_crs: string;
  boundary_source: string;
  epsg2154_centroid: [number, number];
  wgs84_centroid: [number, number];
  wgs84_quad: [[number, number], [number, number], [number, number], [number, number]];
  has_simulation: boolean;
  observed_frames: ObservedFrame[];
  ai_layers: AILayersInfo;
  dossiers: {
    full_path: string;
    cutoff_2019_06_30_path: string;
  };
  simulations: SimulationSummaryRef[];
}

export interface TwinIndex {
  schema_version: number;
  release_backend: string;
  generated_utc: string;
  default_unit_id: string;
  ground_truth_excluded: boolean;
  class_legend: ClassLegendItem[];
  terrain_source: {
    name: string;
    tile_url: string;
    encoding: string;
    license: string;
    fallback: string;
  };
  scientific_disclaimers: Record<string, string>;
  units: TwinUnit[];
}

export interface DailyWofostPoint {
  day: string;
  DVS: number | null;
  LAI: number | null;
  TAGP: number | null;
  TWSO: number | null;
  TWLV: number | null;
  TWST: number | null;
  TWRT: number | null;
  TRA: number | null;
  RD: number | null;
  SM: number | null;
}

export interface WofostTrajectoryFile {
  scenario_id: string;
  unit_id: string;
  provenance_layer: "simulated";
  simulator_name: string;
  simulator_version: string;
  mode: "potential" | "water_limited";
  parameter_set_sha256: string;
  summary_variables: Record<string, number>;
  input_provenance: Record<string, unknown>;
  daily_trajectory: DailyWofostPoint[];
}

export interface EvidenceItem {
  evidence_id: string;
  provenance_layer: string;
  source_table: string;
  timestamp: string;
  summary: string;
}

export interface ReasoningClaim {
  claim_id: string;
  category:
    | "observed_fact"
    | "ai_estimate"
    | "simulated_output"
    | "derived_conclusion"
    | "unsupported_hypothesis";
  statement: string;
  evidence_ids: string[];
  confidence_qualifier: string;
  is_rejected: boolean;
  rejection_reason: string | null;
}

export interface EvidenceDossier {
  dossier_id: string;
  unit_id: string;
  tile: string;
  as_of_date: string | null;
  boundary_source: string;
  decision_status: string;
  uncertainty: {
    decision_status: string;
    abstention_rate: number | null;
    agreement_rate: number | null;
    disagreement_rate: number | null;
    mean_js_divergence: number | null;
    mean_predictive_entropy: number | null;
    mean_max_probability: number | null;
    calibration_note: string;
    ci_misuse_guard_note: string;
    rare_class_cautions: string[];
    cloud_warnings: string[];
    temporal_displacement_warnings: string[];
    geometry_warnings: string[];
    regional_generalization_status: string;
  };
  claims: ReasoningClaim[];
  evidence_index: Record<string, EvidenceItem>;
  validation: {
    is_valid: boolean;
    total_claims: number;
    active_claims: number;
    rejected_hypotheses: number;
    citation_completeness: number;
    claim_traceability: number;
    violations: string[];
  };
}
