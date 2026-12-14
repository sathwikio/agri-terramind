"""EPSG:2154 coordinate conversion and SHA-256 verified offline NASA POWER weather cache."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from terradune._optional import require_optional_module
from terradune.models.terramind_config import export_checkpoint_bundle
from terradune.perception.lineage import verify_bundle_integrity
from terradune.simulation.contracts import WeatherCacheBundle, WeatherRecord

NASA_POWER_UNITS: dict[str, str] = {
    "irrad_j_m2_d": "J m-2 d-1",
    "tmin_c": "degC",
    "tmax_c": "degC",
    "vap_hpa": "hPa",
    "wind_m_s": "m s-1",
    "rain_cm_d": "cm d-1",
    "e0_cm_d": "cm d-1",
    "es0_cm_d": "cm d-1",
    "et0_cm_d": "cm d-1",
}

NASA_POWER_VARIABLE_RESOLUTIONS: dict[str, str] = {
    "irrad_j_m2_d": "1.0 deg x 1.0 deg (CERES SYN1deg solar irradiance)",
    "tmin_c": "0.5 deg x 0.625 deg (MERRA-2 meteorology)",
    "tmax_c": "0.5 deg x 0.625 deg (MERRA-2 meteorology)",
    "vap_hpa": "0.5 deg x 0.625 deg (MERRA-2 meteorology)",
    "wind_m_s": "0.5 deg x 0.625 deg (MERRA-2 meteorology)",
    "rain_cm_d": "0.5 deg x 0.625 deg (MERRA-2 precipitation)",
    "e0_cm_d": "derived_by_pcse_penman_from_ceres_1.0deg_and_merra2_0.5x0.625deg",
    "es0_cm_d": "derived_by_pcse_penman_from_ceres_1.0deg_and_merra2_0.5x0.625deg",
    "et0_cm_d": "derived_by_pcse_penman_from_ceres_1.0deg_and_merra2_0.5x0.625deg",
}


def epsg2154_to_wgs84(x: float, y: float) -> tuple[float, float]:
    """Convert French Lambert-93 (EPSG:2154, GRS80) coordinates (x, y) to WGS84 (lat, lon) deg.

    Exact IGN ALG0004 inverse Lambert Conic Conformal 2SP algorithm (accuracy < 0.01 m).
    """
    # GRS80 ellipsoid & Lambert-93 official projection constants
    e = 0.0818191910428158
    n = 0.7256077650532670
    c = 11754255.426096
    xs = 700000.0
    ys = 12655612.049876
    lon0 = math.radians(3.0)

    dx = x - xs
    dy = y - ys
    r = math.hypot(dx, dy)
    gamma = math.atan2(dx, -dy)
    lon = lon0 + gamma / n

    lat_iso = -math.log(abs(r / c)) / n
    phi = 2.0 * math.atan(math.exp(lat_iso)) - math.pi / 2.0
    for _ in range(12):
        sin_p = math.sin(phi)
        phi_next = (
            2.0
            * math.atan(
                math.exp(lat_iso) * ((1.0 + e * sin_p) / (1.0 - e * sin_p)) ** (e / 2.0)
            )
            - math.pi / 2.0
        )
        if abs(phi_next - phi) < 1e-12:
            phi = phi_next
            break
        phi = phi_next

    return round(math.degrees(phi), 6), round(math.degrees(lon), 6)


def fetch_and_cache_nasa_power_weather(
    *,
    patch_id: int,
    tile: str,
    latitude: float,
    longitude: float,
    cache_dir: Path,
    start_date: str = "2019-01-01",
    end_date: str = "2019-12-31",
) -> tuple[WeatherCacheBundle, dict[str, Any]]:
    """Fetch historical NASA POWER daily weather via PCSE and archive with SHA-256 manifest."""
    pcse_input = require_optional_module(
        "pcse.input",
        extra="sim",
        feature="NASA POWER weather fetching (fetch_and_cache_nasa_power_weather)",
    )
    NASAPowerWeatherDataProvider = pcse_input.NASAPowerWeatherDataProvider

    provider = NASAPowerWeatherDataProvider(latitude=latitude, longitude=longitude)
    d0 = date.fromisoformat(start_date)
    d1 = date.fromisoformat(end_date)
    recs: list[WeatherRecord] = []
    cur = d0
    while cur <= d1:
        wdc = provider(cur)
        recs.append(
            WeatherRecord(
                day=cur.isoformat(),
                irrad_j_m2_d=round(float(wdc.IRRAD), 2),
                tmin_c=round(float(wdc.TMIN), 3),
                tmax_c=round(float(wdc.TMAX), 3),
                vap_hpa=round(float(wdc.VAP), 4),
                wind_m_s=round(float(wdc.WIND), 4),
                rain_cm_d=round(float(wdc.RAIN), 5),
                e0_cm_d=round(float(wdc.E0), 5),
                es0_cm_d=round(float(wdc.ES0), 5),
                et0_cm_d=round(float(wdc.ET0), 5),
            )
        )
        cur += timedelta(days=1)

    bundle = WeatherCacheBundle(
        patch_id=patch_id,
        tile=tile,
        latitude=latitude,
        longitude=longitude,
        elevation_m=round(float(getattr(provider, "elevation", 0.0)), 2),
        source_name="NASA POWER Agroclimatology Daily (via PCSE NASAPowerWeatherDataProvider)",
        spatial_resolution_deg=0.5,
        variable_spatial_resolutions=dict(NASA_POWER_VARIABLE_RESOLUTIONS),
        units=dict(NASA_POWER_UNITS),
        start_date=start_date,
        end_date=end_date,
        retrieved_utc=datetime.now(UTC).isoformat(),
        records=tuple(recs),
    )
    bundle.validate_completeness(start_date, end_date)

    src_dir = cache_dir.parent / f".{cache_dir.name}_staging"
    src_dir.mkdir(parents=True, exist_ok=True)
    weather_json = src_dir / "weather_cache.json"
    weather_json.write_text(json.dumps(bundle.to_dict(), indent=2) + "\n", encoding="utf-8")

    manifest = export_checkpoint_bundle(
        source_dir=src_dir,
        bundle_dir=cache_dir,
        run_id=f"nasa-power-patch-{patch_id}-{start_date[:4]}",
        metadata={
            "patch_id": patch_id,
            "tile": tile,
            "latitude": latitude,
            "longitude": longitude,
            "spatial_resolution_deg": 0.5,
            "source_name": bundle.source_name,
        },
        required_files=["weather_cache.json"],
    )
    for child in src_dir.iterdir():
        child.unlink()
    src_dir.rmdir()

    loaded = load_verified_weather_cache(cache_dir)
    return loaded, manifest


def load_verified_weather_cache(cache_dir: Path) -> WeatherCacheBundle:
    """Verify SHA-256 bundle_manifest.json and load offline WeatherCacheBundle."""
    integrity = verify_bundle_integrity(cache_dir, required_files=["weather_cache.json"])
    raw = json.loads((cache_dir / "weather_cache.json").read_text(encoding="utf-8"))
    records = tuple(
        WeatherRecord(
            day=str(r["day"]),
            irrad_j_m2_d=float(r["irrad_j_m2_d"]),
            tmin_c=float(r["tmin_c"]),
            tmax_c=float(r["tmax_c"]),
            vap_hpa=float(r["vap_hpa"]),
            wind_m_s=float(r["wind_m_s"]),
            rain_cm_d=float(r["rain_cm_d"]),
            e0_cm_d=float(r.get("e0_cm_d", 0.0)),
            es0_cm_d=float(r.get("es0_cm_d", 0.0)),
            et0_cm_d=float(r.get("et0_cm_d", 0.0)),
        )
        for r in raw["records"]
    )
    bundle = WeatherCacheBundle(
        patch_id=int(raw["patch_id"]),
        tile=str(raw["tile"]),
        latitude=float(raw["latitude"]),
        longitude=float(raw["longitude"]),
        elevation_m=float(raw["elevation_m"]),
        source_name=str(raw["source_name"]),
        spatial_resolution_deg=float(raw["spatial_resolution_deg"]),
        variable_spatial_resolutions=dict(
            raw.get("variable_spatial_resolutions") or NASA_POWER_VARIABLE_RESOLUTIONS
        ),
        units=dict(raw["units"]),
        start_date=str(raw["start_date"]),
        end_date=str(raw["end_date"]),
        retrieved_utc=str(raw["retrieved_utc"]),
        records=records,
        cache_sha256=integrity.verified_files["weather_cache.json"],
    )
    bundle.validate_completeness(bundle.start_date, bundle.end_date)
    return bundle


def build_pcse_weather_provider(bundle: WeatherCacheBundle) -> Any:
    """Build an offline PCSE WeatherDataProvider directly from a verified WeatherCacheBundle."""
    pcse_base = require_optional_module(
        "pcse.base",
        extra="sim",
        feature="PCSE weather provider construction (build_pcse_weather_provider)",
    )
    WeatherDataContainer = pcse_base.WeatherDataContainer
    WeatherDataProvider = pcse_base.WeatherDataProvider

    wdp = WeatherDataProvider()
    wdp.latitude = bundle.latitude
    wdp.longitude = bundle.longitude
    wdp.elevation = bundle.elevation_m
    wdp.description = [f"Offline SHA-256 verified cache: {bundle.source_name}"]
    for rec in bundle.records:
        d = date.fromisoformat(rec.day)
        wdc = WeatherDataContainer(
            DAY=d,
            LAT=bundle.latitude,
            LON=bundle.longitude,
            ELEV=bundle.elevation_m,
            IRRAD=rec.irrad_j_m2_d,
            TMIN=rec.tmin_c,
            TMAX=rec.tmax_c,
            VAP=rec.vap_hpa,
            WIND=rec.wind_m_s,
            RAIN=rec.rain_cm_d,
            E0=rec.e0_cm_d,
            ES0=rec.es0_cm_d,
            ET0=rec.et0_cm_d,
        )
        wdp._store_WeatherDataContainer(wdc, d)
    return wdp
