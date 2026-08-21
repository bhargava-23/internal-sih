"""
Open-Meteo forecast adapter  (T3-02).

Responsibility
--------------
This module is the ONLY place in the codebase where Open-Meteo-specific
field names, URL structure, and JSON schema are permitted to appear.

It translates provider responses into the canonical WeatherForecast
contract defined in app/contracts/weather.py.

Boundaries
----------
- Layer 1, Layer 2, routes, WebSocket, and frontend must NOT import
  this module directly.  They work with the canonical WeatherForecast.
- This adapter is the only module that knows Open-Meteo field names.
- Provider failure produces an explicit UNAVAILABLE forecast.
  It never returns stale, fabricated, or randomly generated values.

Open-Meteo API contract (V1 prototype)
---------------------------------------
Endpoint : GET https://api.open-meteo.com/v1/forecast
Required hourly variables:
  temperature_2m          -> temperature_c         (deg C)
  relativehumidity_2m     -> relative_humidity_pct  (%,  0-100)
  windspeed_10m           -> wind_speed_mps         (km/h -> m/s  ÷ 3.6)
  precipitation           -> precipitation_mm       (mm, already per-hour)
  shortwave_radiation     -> radiation_mj_m2        (W/m2 -> MJ/m2 * 3600/1e6)
  et0_fao_evapotranspiration -> et0_mm             (mm, already per-hour)

All other provider fields are ignored.

Unit conversions performed in _normalize_slot()
-----------------------------------------------
  wind_speed_mps  = provider_km_h / 3.6
  radiation_mj_m2 = provider_w_m2 * 3600 / 1_000_000

Source of truth
---------------
AGENTS.md §4 (V1 external data dependency: Open-Meteo only)
docs/04_BACKEND_SCHEMA.docx §3.3 (forecasts table — canonical columns)
docs/03_TRD.docx (Open-Meteo via HTTPX adapter)
docs/06_LAYER2_SPEC.docx §5 (forecast feature representation)
"""

from __future__ import annotations

import dataclasses
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import settings
from app.contracts.weather import (
    ForecastRequest,
    ForecastStatus,
    HourlyForecastSlot,
    WeatherForecast,
    make_unavailable_forecast,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Provider identity string — stored with every fetched forecast row
# ---------------------------------------------------------------------------

_PROVIDER_ID = "open_meteo_v1"

# ---------------------------------------------------------------------------
# Open-Meteo hourly variable names — ONLY defined here
# ---------------------------------------------------------------------------

_OM_TEMPERATURE = "temperature_2m"
_OM_HUMIDITY = "relativehumidity_2m"
_OM_WINDSPEED = "windspeed_10m"
_OM_PRECIPITATION = "precipitation"
_OM_RADIATION = "shortwave_radiation"
_OM_ET0 = "et0_fao_evapotranspiration"

_REQUIRED_VARIABLES = [
    _OM_TEMPERATURE,
    _OM_HUMIDITY,
    _OM_WINDSPEED,
    _OM_PRECIPITATION,
    _OM_RADIATION,
    _OM_ET0,
]

# ---------------------------------------------------------------------------
# Unit conversion helpers — pure functions, no I/O
# ---------------------------------------------------------------------------


def _kmh_to_mps(km_h: float) -> float:
    """Convert km/h to m/s.  Open-Meteo windspeed_10m is in km/h."""
    return km_h / 3.6


def _wm2_to_mj_m2_per_hour(w_m2: float) -> float:
    """
    Convert W/m2 (mean over one hour) to MJ/m2 per hour.

    Energy = Power × time
    MJ/m2 = W/m2 × 3600 s × 10⁻⁶ MJ/J
    """
    return w_m2 * 3600.0 / 1_000_000.0


# ---------------------------------------------------------------------------
# Provider response parsing — all Open-Meteo knowledge lives here
# ---------------------------------------------------------------------------


def _parse_iso_timestamp(ts: str) -> datetime:
    """
    Parse an Open-Meteo ISO-8601 timestamp string to a UTC-aware datetime.

    Open-Meteo returns naive timestamps in UTC when timezone=UTC is requested,
    or local-time strings when a timezone is specified.  We treat them as UTC
    and attach the UTC tzinfo so downstream code is always timezone-aware.
    """
    # Open-Meteo uses "YYYY-MM-DDTHH:MM" format (no seconds, no Z)
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        # Provider returned a naive string — attach UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _normalize_slot(
    timestamp_str: str,
    temperature_c: float,
    relative_humidity_pct: float,
    wind_speed_kmh: float,
    precipitation_mm: float,
    shortwave_radiation_wm2: float,
    et0_mm: float | None,
) -> HourlyForecastSlot:
    """
    Build one canonical HourlyForecastSlot from raw Open-Meteo hourly values.

    All unit conversions happen here.  The canonical contract never sees
    provider-native units.

    Args:
        timestamp_str          : ISO-8601 string from Open-Meteo time array.
        temperature_c          : Already in deg C (no conversion needed).
        relative_humidity_pct  : Already in % (no conversion needed).
        wind_speed_kmh         : km/h — converted to m/s.
        precipitation_mm       : Already in mm per hour (no conversion needed).
        shortwave_radiation_wm2: W/m2 — converted to MJ/m2.
        et0_mm                 : mm per hour or None.

    Returns:
        HourlyForecastSlot in canonical units.
    """
    return HourlyForecastSlot(
        valid_at=_parse_iso_timestamp(timestamp_str),
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_mps=_kmh_to_mps(wind_speed_kmh),
        precipitation_mm=precipitation_mm,
        radiation_mj_m2=_wm2_to_mj_m2_per_hour(shortwave_radiation_wm2),
        et0_mm=et0_mm,
    )


def _parse_provider_response(
    raw: dict[str, Any],
    issued_at: datetime,
) -> WeatherForecast:
    """
    Parse a complete Open-Meteo JSON response into a canonical WeatherForecast.

    Args:
        raw      : Parsed JSON dict from Open-Meteo.
        issued_at: UTC datetime when the HTTP request was made.

    Returns:
        WeatherForecast with status=AVAILABLE if parsing succeeds.
        WeatherForecast with status=UNAVAILABLE if any required field is absent.

    This function is pure (no I/O) so it can be called with fixture data in tests.
    """
    # Validate top-level structure
    hourly = raw.get("hourly")
    if not isinstance(hourly, dict):
        return make_unavailable_forecast(
            reason="Provider response missing 'hourly' block.",
            provider=_PROVIDER_ID,
            issued_at=issued_at,
        )

    # Validate all required variable arrays are present
    for var in _REQUIRED_VARIABLES:
        if var not in hourly:
            return make_unavailable_forecast(
                reason=f"Provider response missing required hourly variable: '{var}'.",
                provider=_PROVIDER_ID,
                issued_at=issued_at,
            )

    time_array: list[str] = hourly.get("time", [])
    if not time_array:
        return make_unavailable_forecast(
            reason="Provider response has empty 'hourly.time' array.",
            provider=_PROVIDER_ID,
            issued_at=issued_at,
        )

    # Extract arrays
    temps: list[float | None] = hourly[_OM_TEMPERATURE]
    humidities: list[float | None] = hourly[_OM_HUMIDITY]
    winds: list[float | None] = hourly[_OM_WINDSPEED]
    precips: list[float | None] = hourly[_OM_PRECIPITATION]
    radiations: list[float | None] = hourly[_OM_RADIATION]
    et0s: list[float | None] = hourly[_OM_ET0]

    # All arrays must be the same length as time
    n = len(time_array)
    for arr_name, arr in [
        (_OM_TEMPERATURE, temps),
        (_OM_HUMIDITY, humidities),
        (_OM_WINDSPEED, winds),
        (_OM_PRECIPITATION, precips),
        (_OM_RADIATION, radiations),
        (_OM_ET0, et0s),
    ]:
        if len(arr) != n:
            return make_unavailable_forecast(
                reason=(
                    f"Provider array length mismatch: '{arr_name}' has {len(arr)} "
                    f"entries but time has {n}."
                ),
                provider=_PROVIDER_ID,
                issued_at=issued_at,
            )

    # Build slots — use only the first 24 hours (V1 horizon)
    horizon = min(n, 24)
    slots: list[HourlyForecastSlot] = []

    for i in range(horizon):
        # Required fields: if provider returns None for a required numeric
        # field, the forecast is degraded — return UNAVAILABLE for that slot's hour.
        temp = temps[i]
        hum = humidities[i]
        wind = winds[i]
        precip = precips[i]
        rad = radiations[i]

        if any(v is None for v in (temp, hum, wind, precip, rad)):
            return make_unavailable_forecast(
                reason=(
                    f"Provider returned None for a required variable at hour index {i}. "
                    f"Refusing to fabricate a value."
                ),
                provider=_PROVIDER_ID,
                issued_at=issued_at,
            )

        # et0 is optional — None is acceptable
        et0 = et0s[i]  # may be None

        slot = _normalize_slot(
            timestamp_str=time_array[i],
            temperature_c=float(temp),       # type: ignore[arg-type]
            relative_humidity_pct=float(hum), # type: ignore[arg-type]
            wind_speed_kmh=float(wind),       # type: ignore[arg-type]
            precipitation_mm=float(precip),   # type: ignore[arg-type]
            shortwave_radiation_wm2=float(rad), # type: ignore[arg-type]
            et0_mm=float(et0) if et0 is not None else None,
        )
        slots.append(slot)

    # Extract confirmed location from provider response
    latitude = raw.get("latitude")
    longitude = raw.get("longitude")

    # Build a partial WeatherForecast to compute aggregates
    partial = WeatherForecast(
        status=ForecastStatus.AVAILABLE,
        provider=_PROVIDER_ID,
        issued_at=issued_at,
        latitude=float(latitude) if latitude is not None else None,
        longitude=float(longitude) if longitude is not None else None,
        hourly_slots=slots,
        aggregates=None,
        error_detail=None,
    )
    aggregates = partial.compute_aggregates()

    return dataclasses.replace(partial, aggregates=aggregates)


# ---------------------------------------------------------------------------
# Public adapter function — the only entry point used by domain services
# ---------------------------------------------------------------------------


async def fetch_forecast(request: ForecastRequest) -> WeatherForecast:
    """
    Fetch a 24-hour weather forecast from Open-Meteo for the given location.

    This is an async function because it makes an HTTP request.

    Args:
        request: Canonical ForecastRequest with location and horizon.

    Returns:
        WeatherForecast with status=AVAILABLE on success,
        WeatherForecast with status=UNAVAILABLE on any failure.

    Failure behavior
    ----------------
    Provider failure is NEVER silent.  On any of the following:
      - network error or timeout
      - HTTP error status (4xx, 5xx)
      - malformed JSON
      - missing required field
      - None for a required numeric value
    the function returns an UNAVAILABLE forecast with error_detail set.

    It does NOT:
      - fabricate weather values
      - return stale previously-fetched data
      - fall back to zeros or random values
      - swallow exceptions silently
    """
    issued_at = datetime.now(tz=timezone.utc)
    url = f"{settings.open_meteo_base_url}/forecast"

    params = {
        "latitude": request.latitude,
        "longitude": request.longitude,
        "hourly": ",".join(_REQUIRED_VARIABLES),
        "timezone": request.timezone,
        "forecast_days": 1,  # V1 requests exactly 1 day = 24 hours
    }

    logger.info(
        "Fetching Open-Meteo forecast: lat=%.4f lon=%.4f",
        request.latitude,
        request.longitude,
    )

    try:
        async with httpx.AsyncClient(
            timeout=settings.open_meteo_timeout_seconds
        ) as client:
            response = await client.get(url, params=params)

        if response.status_code != 200:
            reason = (
                f"Open-Meteo returned HTTP {response.status_code}. "
                f"Body: {response.text[:200]}"
            )
            logger.warning("Forecast unavailable: %s", reason)
            return make_unavailable_forecast(
                reason=reason,
                provider=_PROVIDER_ID,
                issued_at=issued_at,
            )

        try:
            raw = response.json()
        except Exception as exc:
            reason = f"Failed to parse Open-Meteo JSON response: {exc}"
            logger.warning("Forecast unavailable: %s", reason)
            return make_unavailable_forecast(
                reason=reason,
                provider=_PROVIDER_ID,
                issued_at=issued_at,
            )

    except httpx.TimeoutException as exc:
        reason = f"Open-Meteo request timed out after {settings.open_meteo_timeout_seconds}s: {exc}"
        logger.warning("Forecast unavailable: %s", reason)
        return make_unavailable_forecast(
            reason=reason,
            provider=_PROVIDER_ID,
            issued_at=issued_at,
        )
    except httpx.RequestError as exc:
        reason = f"Network error fetching Open-Meteo forecast: {exc}"
        logger.warning("Forecast unavailable: %s", reason)
        return make_unavailable_forecast(
            reason=reason,
            provider=_PROVIDER_ID,
            issued_at=issued_at,
        )

    forecast = _parse_provider_response(raw, issued_at=issued_at)

    if forecast.is_available:
        logger.info(
            "Forecast fetched: %d hourly slots, issued_at=%s",
            len(forecast.hourly_slots),
            forecast.issued_at,
        )
    else:
        logger.warning("Forecast parsing failed: %s", forecast.error_detail)

    return forecast
