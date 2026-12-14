"""M4.1 WOFOST 7.2 / PCSE physical crop simulation coupling."""

from terradune.simulation.contracts import (
    InputEpistemicCategory,
    WeatherCacheBundle,
    WeatherRecord,
    WofostMode,
    WofostScenarioSpec,
    WofostSimulationResult,
)
from terradune.simulation.weather import (
    NASA_POWER_UNITS,
    NASA_POWER_VARIABLE_RESOLUTIONS,
    build_pcse_weather_provider,
    epsg2154_to_wgs84,
    fetch_and_cache_nasa_power_weather,
    load_verified_weather_cache,
    load_weather_csv,
    project_to_wgs84,
    register_crs_projector,
    utm_to_wgs84,
)
from terradune.simulation.wofost_runner import (
    EC2_SANDY_LOAM_SOIL,
    EC3_MEDIUM_LOAM_SOIL,
    build_alsace_maize_2019_scenarios,
    persist_simulation_to_memory,
    run_wofost_scenario,
    verify_trajectory_sanity,
)

__all__ = [
    "EC2_SANDY_LOAM_SOIL",
    "EC3_MEDIUM_LOAM_SOIL",
    "InputEpistemicCategory",
    "NASA_POWER_UNITS",
    "NASA_POWER_VARIABLE_RESOLUTIONS",
    "WeatherCacheBundle",
    "WeatherRecord",
    "WofostMode",
    "WofostScenarioSpec",
    "WofostSimulationResult",
    "build_alsace_maize_2019_scenarios",
    "build_pcse_weather_provider",
    "epsg2154_to_wgs84",
    "fetch_and_cache_nasa_power_weather",
    "load_verified_weather_cache",
    "load_weather_csv",
    "persist_simulation_to_memory",
    "project_to_wgs84",
    "register_crs_projector",
    "run_wofost_scenario",
    "utm_to_wgs84",
    "verify_trajectory_sanity",
]
