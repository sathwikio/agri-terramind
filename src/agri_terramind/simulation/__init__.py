"""M4.1 WOFOST 7.2 / PCSE physical crop simulation coupling."""

from agri_terramind.simulation.contracts import (
    InputEpistemicCategory,
    WeatherCacheBundle,
    WeatherRecord,
    WofostMode,
    WofostScenarioSpec,
    WofostSimulationResult,
)
from agri_terramind.simulation.weather import (
    NASA_POWER_UNITS,
    NASA_POWER_VARIABLE_RESOLUTIONS,
    build_pcse_weather_provider,
    epsg2154_to_wgs84,
    fetch_and_cache_nasa_power_weather,
    load_verified_weather_cache,
)
from agri_terramind.simulation.wofost_runner import (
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
    "persist_simulation_to_memory",
    "run_wofost_scenario",
    "verify_trajectory_sanity",
]
