"""Typed contracts for M4.1 WOFOST/PCSE physical crop simulation coupling."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from agri_terramind.memory.contracts import SimulatedOutputRecord, compute_evidence_id

WofostMode = Literal["potential", "water_limited"]
InputEpistemicCategory = Literal[
    "actual_measurement",
    "ai_estimated_input",
    "gridded_reanalysis_estimate",
    "assumed_reference_parameter",
]


@dataclass(frozen=True)
class WeatherRecord:
    """Single daily meteorological record in explicit PCSE/WOFOST native units."""

    day: str  # ISO YYYY-MM-DD
    irrad_j_m2_d: float  # Incoming global solar radiation [J m-2 d-1]
    tmin_c: float  # Minimum daily temperature [degC]
    tmax_c: float  # Maximum daily temperature [degC]
    vap_hpa: float  # Early morning vapor pressure [hPa]
    wind_m_s: float  # Mean wind speed at 2m [m s-1]
    rain_cm_d: float  # Daily precipitation [cm d-1]
    e0_cm_d: float = 0.0  # Penman potential evaporation from free water [cm d-1]
    es0_cm_d: float = 0.0  # Penman potential evaporation from bare soil [cm d-1]
    et0_cm_d: float = 0.0  # Penman potential evapotranspiration [cm d-1]

    def __post_init__(self) -> None:
        date.fromisoformat(self.day)
        vals = (
            self.irrad_j_m2_d,
            self.tmin_c,
            self.tmax_c,
            self.vap_hpa,
            self.wind_m_s,
            self.rain_cm_d,
            self.e0_cm_d,
            self.es0_cm_d,
            self.et0_cm_d,
        )
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite weather value on {self.day}")
        if self.tmin_c > self.tmax_c + 1e-6:
            raise ValueError(f"TMIN ({self.tmin_c}) > TMAX ({self.tmax_c}) on {self.day}")
        if self.irrad_j_m2_d < 0.0 or self.rain_cm_d < 0.0 or self.wind_m_s < 0.0:
            raise ValueError(f"Negative radiation/rain/wind on {self.day}")
        if self.vap_hpa < 0.0:
            raise ValueError(f"Negative vapor pressure on {self.day}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "irrad_j_m2_d": self.irrad_j_m2_d,
            "tmin_c": self.tmin_c,
            "tmax_c": self.tmax_c,
            "vap_hpa": self.vap_hpa,
            "wind_m_s": self.wind_m_s,
            "rain_cm_d": self.rain_cm_d,
            "e0_cm_d": self.e0_cm_d,
            "es0_cm_d": self.es0_cm_d,
            "et0_cm_d": self.et0_cm_d,
        }


@dataclass(frozen=True)
class WeatherCacheBundle:
    """Verified offline historical weather bundle with source resolution, units & SHA-256."""

    patch_id: int
    tile: str
    latitude: float
    longitude: float
    elevation_m: float
    source_name: str
    spatial_resolution_deg: float
    units: dict[str, str]
    start_date: str
    end_date: str
    retrieved_utc: str
    records: tuple[WeatherRecord, ...]
    cache_sha256: str = ""
    variable_spatial_resolutions: dict[str, str] = field(default_factory=dict)
    epistemic_category: Literal["gridded_reanalysis_estimate"] = "gridded_reanalysis_estimate"

    def validate_completeness(self, required_start: str, required_end: str) -> None:
        """Verify continuous daily coverage with zero missing dates in [start, end]."""
        d0 = date.fromisoformat(required_start)
        d1 = date.fromisoformat(required_end)
        if d0 > d1:
            raise ValueError(f"required_start ({required_start}) > required_end ({required_end})")
        present = {r.day for r in self.records}
        missing: list[str] = []
        cur = d0
        while cur <= d1:
            iso = cur.isoformat()
            if iso not in present:
                missing.append(iso)
            cur += timedelta(days=1)
        if missing:
            raise ValueError(
                f"Incomplete weather cache: {len(missing)} missing dates "
                f"(first 5: {missing[:5]})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "tile": self.tile,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation_m": self.elevation_m,
            "source_name": self.source_name,
            "spatial_resolution_deg": self.spatial_resolution_deg,
            "variable_spatial_resolutions": dict(self.variable_spatial_resolutions),
            "epistemic_category": self.epistemic_category,
            "units": dict(self.units),
            "start_date": self.start_date,
            "end_date": self.end_date,
            "retrieved_utc": self.retrieved_utc,
            "n_days": len(self.records),
            "records": [r.to_dict() for r in self.records],
        }


@dataclass(frozen=True)
class WofostScenarioSpec:
    """Immutable WOFOST 7.2 scenario specification with explicit parameter assumptions."""

    scenario_id: str
    description: str
    mode: WofostMode
    crop_name: str
    variety_name: str
    campaign_start_date: str
    sowing_date: str
    max_duration_days: int
    soil_profile_name: str
    soil_params: dict[str, Any]
    site_params: dict[str, Any]
    parameter_assumptions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        d_camp = date.fromisoformat(self.campaign_start_date)
        d_sow = date.fromisoformat(self.sowing_date)
        if d_camp > d_sow:
            raise ValueError("campaign_start_date must be <= sowing_date")
        if self.max_duration_days <= 0:
            raise ValueError("max_duration_days must be > 0")
        if not self.parameter_assumptions:
            raise ValueError("parameter_assumptions must explicitly document assumed parameters")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "mode": self.mode,
            "crop_name": self.crop_name,
            "variety_name": self.variety_name,
            "campaign_start_date": self.campaign_start_date,
            "sowing_date": self.sowing_date,
            "max_duration_days": self.max_duration_days,
            "soil_profile_name": self.soil_profile_name,
            "soil_params": self.soil_params,
            "site_params": self.site_params,
            "parameter_assumptions": self.parameter_assumptions,
        }

    def parameter_set_sha256(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class WofostSimulationResult:
    """Immutable historical WOFOST 7.2 simulation result with daily trajectory & sanity checks."""

    scenario_id: str
    unit_id: str
    simulator_name: str
    simulator_version: str
    mode: WofostMode
    forcing_observation_cutoff_date: str
    generated_at: str
    available_at: str
    parameter_set_sha256: str
    input_observed_ids: tuple[str, ...]
    input_ai_estimated_ids: tuple[str, ...]
    summary_variables: dict[str, float]
    daily_trajectory: tuple[dict[str, Any], ...]
    numerical_sanity_ok: bool
    water_balance_sanity_ok: bool
    runtime_ms: float
    input_provenance: dict[str, Any]
    provenance_layer: Literal["simulated"] = "simulated"

    def to_simulated_output_record(self, artifact_id: str | None = None) -> SimulatedOutputRecord:
        sim_id = compute_evidence_id(
            "sim",
            {
                "unit_id": self.unit_id,
                "scenario_id": self.scenario_id,
                "simulator_name": self.simulator_name,
                "simulator_version": self.simulator_version,
                "parameter_set_sha256": self.parameter_set_sha256,
                "forcing_observation_cutoff_date": self.forcing_observation_cutoff_date,
            },
        )
        return SimulatedOutputRecord(
            simulation_id=sim_id,
            unit_id=self.unit_id,
            simulator_name=f"{self.simulator_name}_{self.mode}",
            simulator_version=self.simulator_version,
            forcing_observation_cutoff_date=self.forcing_observation_cutoff_date,
            generated_at=self.generated_at,
            available_at=self.available_at,
            parameter_set_sha256=self.parameter_set_sha256,
            input_observed_ids=self.input_observed_ids,
            input_ai_estimated_ids=self.input_ai_estimated_ids,
            output_variables=dict(self.summary_variables),
            artifact_id=artifact_id,
        )
