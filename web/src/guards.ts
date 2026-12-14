import type { CutoffMode, EvidenceDossier, LayerId, ObservedFrame, TwinUnit } from "./types";

export function filterFramesByCutoff<T extends { acquisition_date: string }>(
  frames: T[],
  cutoffMode: CutoffMode
): T[] {
  if (cutoffMode === "midseason_2019_06_30") {
    return frames.filter((f) => f.acquisition_date <= "2019-06-30");
  }
  return frames;
}

export function resolveRasterUrl(
  unit: TwinUnit,
  layer: LayerId,
  frame: ObservedFrame | null
): { url: string | null; categorical: boolean } {
  if (layer === "observed_rgb") {
    return { url: frame ? `/data/${frame.rgb_path}` : null, categorical: false };
  }
  if (layer === "derived_ndvi") {
    return { url: frame ? `/data/${frame.ndvi_path}` : null, categorical: false };
  }
  if (layer === "ai_routed") {
    return { url: `/data/${unit.ai_layers.routed_path}`, categorical: true };
  }
  if (layer === "ai_lightgbm") {
    return { url: `/data/${unit.ai_layers.lightgbm_path}`, categorical: true };
  }
  if (layer === "ai_terramind") {
    return { url: `/data/${unit.ai_layers.terramind_path}`, categorical: true };
  }
  if (layer === "ai_entropy") {
    return { url: `/data/${unit.ai_layers.entropy_path}`, categorical: false };
  }
  return { url: `/data/${unit.ai_layers.jsd_path}`, categorical: false };
}

export function shouldShowSimulations(
  unit: Pick<TwinUnit, "has_simulation">,
  cutoffMode: CutoffMode
): boolean {
  return unit.has_simulation && cutoffMode === "full_2019";
}

export interface SettledEvidenceSummary {
  isLoading: boolean;
  statusLabel: string;
  primaryStatement: string;
  hasAiEvidenceForCutoff: boolean;
  agreementRate: number | null;
  abstentionRate: number | null;
  meanJsd: number | null;
  meanEntropy: number | null;
  activeCutoffLabel: string;
  latestObservedDate: string | null;
  fullSeasonAiCutoffDate: string;
}

export function summarizeSettledEvidence(
  unit: TwinUnit,
  dossier: EvidenceDossier | null,
  cutoffMode: CutoffMode,
  isLoading: boolean
): SettledEvidenceSummary {
  const visibleFrames = filterFramesByCutoff(unit.observed_frames, cutoffMode);
  const latestObservedDate =
    visibleFrames.length > 0 ? visibleFrames[visibleFrames.length - 1].acquisition_date : null;
  const activeCutoffLabel =
    cutoffMode === "midseason_2019_06_30" ? "As-Of 2019-06-30" : "Full 2019";

  if (isLoading || !dossier) {
    return {
      isLoading: true,
      statusLabel: "Loading evidence…",
      primaryStatement: "Retrieving verified evidence for the selected cutoff…",
      hasAiEvidenceForCutoff: false,
      agreementRate: null,
      abstentionRate: null,
      meanJsd: null,
      meanEntropy: null,
      activeCutoffLabel,
      latestObservedDate,
      fullSeasonAiCutoffDate: unit.ai_layers.observation_cutoff_date,
    };
  }

  const hasAiEvidenceForCutoff =
    dossier.decision_status !== "insufficient_evidence" &&
    dossier.uncertainty.agreement_rate !== null;

  let statusLabel = "Accepted with caveats";
  if (dossier.decision_status === "insufficient_evidence") {
    statusLabel =
      cutoffMode === "midseason_2019_06_30"
        ? "Insufficient evidence (as of 2019-06-30)"
        : "Insufficient evidence";
  } else if (dossier.decision_status === "abstained") {
    statusLabel = "Abstained (high uncertainty)";
  }

  const aiClaim = dossier.claims.find((c) => c.category === "ai_estimate");
  const insufficientClaim = dossier.claims.find(
    (c) => c.category === "derived_conclusion" && c.confidence_qualifier === "insufficient_evidence"
  );
  const fallbackClaim = dossier.claims.find((c) => !c.is_rejected);

  const primaryStatement = hasAiEvidenceForCutoff
    ? (aiClaim?.statement ?? fallbackClaim?.statement ?? "Verified evidence loaded.")
    : (insufficientClaim?.statement ??
      `No AI crop classification is available as of ${activeCutoffLabel}; full-season classification requires observations through ${unit.ai_layers.observation_cutoff_date}.`);

  return {
    isLoading: false,
    statusLabel,
    primaryStatement,
    hasAiEvidenceForCutoff,
    agreementRate: hasAiEvidenceForCutoff ? dossier.uncertainty.agreement_rate : null,
    abstentionRate: hasAiEvidenceForCutoff ? dossier.uncertainty.abstention_rate : null,
    meanJsd: hasAiEvidenceForCutoff ? dossier.uncertainty.mean_js_divergence : null,
    meanEntropy: hasAiEvidenceForCutoff ? dossier.uncertainty.mean_predictive_entropy : null,
    activeCutoffLabel,
    latestObservedDate,
    fullSeasonAiCutoffDate: unit.ai_layers.observation_cutoff_date,
  };
}
