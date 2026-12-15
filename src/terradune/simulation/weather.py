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


def _check_coordinates(x: float, y: float) -> None:
    try:
        finite = math.isfinite(x) and math.isfinite(y)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Coordinates must be finite numbers") from exc
    if not finite:
        raise ValueError("Coordinates must be finite numbers")


def _check_wgs84(latitude: float, longitude: float) -> tuple[float, float]:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Coordinates are outside the WGS84 latitude/longitude range")
    return round(float(latitude), 6), round(float(longitude), 6)


def epsg2154_to_wgs84(x: float, y: float) -> tuple[float, float]:
    """Convert French Lambert-93 (EPSG:2154, GRS80) coordinates (x, y) to WGS84 (lat, lon) deg.

    Uses IGN ALG0004, with output rounded to six decimal places.
    """
    _check_coordinates(x, y)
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

    return _check_wgs84(math.degrees(phi), math.degrees(lon))


def utm_to_wgs84(
    zone: int,
    easting: float,
    northing: float,
    *,
    northern: bool = True,
) -> tuple[float, float]:
    """Convert WGS84 UTM coordinates to WGS84 ``(latitude, longitude)`` in degrees.

    Uses the USGS/Snyder inverse Transverse Mercator approximation and rounds
    output to six decimal places. Intended for coordinates within their UTM zone.
    """
    _check_coordinates(easting, northing)
    if not isinstance(zone, int) or isinstance(zone, bool) or not (1 <= zone <= 60):
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")
    if not (100_000 <= easting <= 900_000 and 0 <= northing <= 10_000_000):
        raise ValueError("UTM easting or northing is outside the supported range")
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    e_prime2 = e2 / (1.0 - e2)
    k0 = 0.9996

    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0

    m = y / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_p = math.sin(phi1)
    cos_p = math.cos(phi1)
    tan_p = math.tan(phi1)
    n1 = a / math.sqrt(1.0 - e2 * sin_p**2)
    t1 = tan_p**2
    c1 = e_prime2 * cos_p**2
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p**2) ** 1.5)
    d = x / (n1 * k0)

    lat = phi1 - (n1 * tan_p / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * e_prime2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * e_prime2 - 3.0 * c1**2)
        * d**6
        / 720.0
    )
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * e_prime2 + 24.0 * t1**2)
        * d**5
        / 120.0
    ) / cos_p

    latitude, longitude = math.degrees(lat), math.degrees(lon)
    if not (-0.000001 <= latitude <= 84.000001 if northern else -80.000001 <= latitude <= 0.000001):
        raise ValueError("Coordinate is outside the UTM latitude range for its hemisphere")
    longitude = (longitude + 180) % 360 - 180
    return _check_wgs84(latitude, longitude)


_CRS_PROJECTORS: dict[str, Any] = {}


def register_crs_projector(crs: str, projector: Any) -> None:
    """Register a custom ``(x, y) -> (lat, lon)`` WGS84 projector for an EPSG/CRS code."""
    key = crs.strip().upper()
    if not key:
        raise ValueError("crs must be a non-empty string")
    _CRS_PROJECTORS[key] = projector


def project_to_wgs84(crs: str, x: float, y: float) -> tuple[float, float]:
    """Project coordinates ``(x, y)`` from ``crs`` to WGS84 ``(latitude, longitude)`` degrees.

    Built-in zero-dependency support:
    - ``EPSG:4326`` (returns ``(y, x)`` as ``(lat, lon)``)
    - ``EPSG:2154`` (French Lambert-93 via exact IGN inverse algorithm)
    - ``EPSG:32601``..``EPSG:32660`` (WGS84 UTM Northern Hemisphere)
    - ``EPSG:32701``..``EPSG:32760`` (WGS84 UTM Southern Hemisphere)
    - Any custom projector registered via ``register_crs_projector``

    With ``[geo]``, other CRS definitions are handled by PyProj. Invalid or
    unsupported CRS definitions and invalid, non-finite, or out-of-range
    coordinates raise ``ValueError`` with or without the extra.
    """
    _check_coordinates(x, y)
    if not isinstance(crs, str) or not crs.strip():
        raise ValueError("CRS must be a non-empty string")
    key = crs.strip().upper()
    if key in _CRS_PROJECTORS:
        lat, lon = _CRS_PROJECTORS[key](x, y)
        return _check_wgs84(lat, lon)
    if key == "EPSG:4326":
        return _check_wgs84(y, x)
    if key == "EPSG:2154":
        return epsg2154_to_wgs84(x, y)
    if key.startswith("EPSG:"):
        suffix = key.split(":", 1)[1]
        if suffix.isascii() and suffix.isdecimal() and len(suffix) <= 10:
            code = int(suffix)
            if 32601 <= code <= 32660:
                return utm_to_wgs84(code - 32600, x, y, northern=True)
            if 32701 <= code <= 32760:
                return utm_to_wgs84(code - 32700, x, y, northern=False)

    unsupported = (
        f"Unsupported CRS {crs!r} for WGS84 projection. Use a supported CRS, install "
        "'terradune[geo]' (pyproj), or register a custom projector."
    )
    try:
        pyproj = require_optional_module("pyproj", extra="geo", feature="CRS projection")
    except ImportError as exc:
        raise ValueError(unsupported) from exc
    try:
        transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    except pyproj.exceptions.CRSError as exc:
        raise ValueError(unsupported) from exc
    try:
        lon_val, lat_val = transformer.transform(x, y, errcheck=True)
    except pyproj.exceptions.ProjError as exc:
        raise ValueError(f"Invalid coordinates for CRS {crs!r}: {exc}") from exc
    return _check_wgs84(lat_val, lon_val)


def load_weather_csv(
    csv_path: Path,
    *,
    unit_id: str,
    latitude: float,
    longitude: float,
    elevation_m: float = 0.0,
    source_name: str = "User CSV Weather",
    spatial_resolution_deg: float = 0.0,
    dataset: Any | None = None,
) -> Any:
    """Load daily weather CSV into a region-independent ``WeatherTimeSeries`` (zero extra deps).

    Required CSV columns: ``day`` (ISO ``YYYY-MM-DD``), ``irrad_j_m2_d``, ``tmin_c``,
    ``tmax_c``, ``vap_hpa``, ``wind_m_s``, ``rain_cm_d``.
    Optional CSV columns: ``e0_cm_d``, ``es0_cm_d``, ``et0_cm_d`` (default ``0.0``).
    """
    import csv

    from terradune.contracts import WeatherTimeSeries

    required_cols = {
        "day",
        "irrad_j_m2_d",
        "tmin_c",
        "tmax_c",
        "vap_hpa",
        "wind_m_s",
        "rain_cm_d",
    }
    records: list[WeatherRecord] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(required_cols - fieldnames)
        if missing:
            raise ValueError(f"Weather CSV {csv_path} is missing required columns: {missing}")
        for row in reader:
            records.append(
                WeatherRecord(
                    day=str(row["day"]).strip(),
                    irrad_j_m2_d=float(row["irrad_j_m2_d"]),
                    tmin_c=float(row["tmin_c"]),
                    tmax_c=float(row["tmax_c"]),
                    vap_hpa=float(row["vap_hpa"]),
                    wind_m_s=float(row["wind_m_s"]),
                    rain_cm_d=float(row["rain_cm_d"]),
                    e0_cm_d=float(row["e0_cm_d"]) if row.get("e0_cm_d") else 0.0,
                    es0_cm_d=float(row["es0_cm_d"]) if row.get("es0_cm_d") else 0.0,
                    et0_cm_d=float(row["et0_cm_d"]) if row.get("et0_cm_d") else 0.0,
                )
            )
    records.sort(key=lambda r: r.day)
    return WeatherTimeSeries(
        unit_id=unit_id,
        latitude=latitude,
        longitude=longitude,
        elevation_m=elevation_m,
        source_name=source_name,
        spatial_resolution_deg=spatial_resolution_deg,
        units=dict(NASA_POWER_UNITS),
        records=tuple(records),
        dataset=dataset,
    )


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
