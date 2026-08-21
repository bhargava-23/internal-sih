"""
Canonical weather forecast contract  (T3-01).

Defines provider-neutral request and response models for the 24-hour
weather forecast used by:

  - Layer 1 physics-forward simulation (T4-01)
  - Layer 2 XGBoost feature engineering
  - Forecast freshness display in the dashboard

Design rules
------------
1. Every field name in this module is CANONICAL — independent of the
   weather provider (Open-Meteo or any future provider).
   Provider-specific field names remain inside the adapter module.

2. Every numeric field carries an explicit unit in its docstring.

3. The 24-hour forecast is represented as hourly slots.
   T4-01 (physics forward) iterates these slots to run Layer 1 forward.

4. The canonical degraded state is ForecastStatus.UNAVAILABLE.
   The adapter is the only module that sets this status; it must never
   silently return stale or fabricated data.

5. This module has no import from Open-Meteo, FastAPI, SQLAlchemy,
   Layer 1, Layer 2, or the simulation package.

Source of truth
---------------
docs/04_BACKEND_SCHEMA.docx §3.3 (forecasts table)
docs/04_BACKEND_SCHEMA.docx §6.3 (canonical telemetry request)
docs/06_LAYER2_SPEC.docx §5   (forecast feature representation)
docs/03_TRD.docx               (Open-Meteo as sole approved provider)
AGENTS.md §6 (Layer 1 inputs), §7 (Layer 2 forecast dependency)

Canonical forecast variables required by Layer 1 / Layer 2
-----------------------------------------------------------
The following variables are the minimum required by the physics-forward
model and the XGBoost feature contract.  Each is represented in the
HourlyForecastSlot below with canonical units.

  temperature_c         deg C   — 2 m air temperature
  relative_humidity_pct %       — relative humidity at 2 m
  wind_speed_mps        m/s     — wind speed at 2 m
  precipitation_mm      mm      — precipitation per hour
  radiation_mj_m2       MJ/m2   — solar/net radiation per hour
                                  (converted from W/m2 if necessary)
  et0_mm                mm      — reference ET0 per hour (if provider
                                  supplies it; None if not available)

Derived 24-hour aggregates (used by XGBoost feature block)
-----------------------------------------------------------
  forecast_rain_0_6h    mm    — rainfall in hours 0–6
  forecast_rain_6_12h   mm    — rainfall in hours 6–12
  forecast_rain_12_24h  mm    — rainfall in hours 12–24
  forecast_temp_mean_24h deg C — mean 2m temperature over 24h
  forecast_temp_max_24h  deg C — max 2m temperature over 24h
  forecast_rh_mean_24h   %    — mean relative humidity over 24h
  forecast_wind_mean_24h m/s  — mean wind speed over 24h
  forecast_radiation_24h MJ/m2 — total radiation over 24h
  forecast_et0_24h       mm   — total ET0 over 24h

These aggregates are computed by WeatherForecast.compute_aggregates().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Status / degraded-state enumeration
# ---------------------------------------------------------------------------


class ForecastStatus(str, Enum):
    """
    Canonical forecast availability status.

    The adapter sets this status on every response.
    Downstream layers must check this before using forecast values.

    AVAILABLE   — fresh forecast was retrieved and parsed successfully.
    UNAVAILABLE — provider failed, response was malformed, or the
                  forecast is too stale to use.  Numeric forecast fields
                  will be None or absent.  Downstream must NOT fabricate
                  values; it must degrade gracefully.
    """

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


# ---------------------------------------------------------------------------
# Canonical location request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastRequest:
    """
    Canonical parameters for a 24-hour weather forecast request.

    Provider-neutral: the adapter translates these into provider-specific
    query parameters.

    Fields
    ------
    latitude   : float   — WGS-84 latitude,  degrees north  (-90 to +90)
    longitude  : float   — WGS-84 longitude, degrees east  (-180 to +180)
    timezone   : str     — IANA timezone string, e.g. "Asia/Kolkata" or "auto"
    horizon_hours : int  — Forecast horizon in hours from now (V1 = 24)
    """

    latitude: float
    """WGS-84 latitude, degrees north (-90 to +90)."""

    longitude: float
    """WGS-84 longitude, degrees east (-180 to +180)."""

    timezone: str = "auto"
    """IANA timezone string passed to the provider for local-time alignment."""

    horizon_hours: int = 24
    """Forecast horizon, hours.  V1 uses 24h exclusively."""

    def __post_init__(self) -> None:
        if not (-90.0 <= self.latitude <= 90.0):
            raise ValueError(
                f"latitude must be in [-90, 90]; got {self.latitude}"
            )
        if not (-180.0 <= self.longitude <= 180.0):
            raise ValueError(
                f"longitude must be in [-180, 180]; got {self.longitude}"
            )
        if self.horizon_hours < 1:
            raise ValueError(
                f"horizon_hours must be >= 1; got {self.horizon_hours}"
            )


# ---------------------------------------------------------------------------
# One hour of forecast data — canonical representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HourlyForecastSlot:
    """
    Canonical weather forecast for one hour.

    All numeric values use canonical Layer 1 / Layer 2 units.
    None means the provider did not supply that variable for this slot.

    Fields
    ------
    valid_at              : datetime — UTC time this slot applies to
    temperature_c         : float   — 2 m air temperature, deg C
    relative_humidity_pct : float   — relative humidity, %  (0-100)
    wind_speed_mps        : float   — wind speed at 2 m, m/s
    precipitation_mm      : float   — precipitation this hour, mm
    radiation_mj_m2       : float   — net/solar radiation this hour, MJ/m2
    et0_mm                : Optional[float] — reference ET0 this hour, mm
                            None if the provider does not supply it.
    """

    valid_at: datetime
    """UTC timestamp for which this slot is valid."""

    temperature_c: float
    """2 m air temperature, deg C."""

    relative_humidity_pct: float
    """Relative humidity at 2 m, percent (0-100)."""

    wind_speed_mps: float
    """Wind speed at 2 m, m/s."""

    precipitation_mm: float
    """Precipitation for this hour, mm."""

    radiation_mj_m2: float
    """
    Solar/net radiation for this hour, MJ/m2.

    Unit note: Open-Meteo provides shortwave radiation in W/m2.
    The adapter converts: MJ/m2_per_hour = W_m2 * 3600 / 1e6.
    Layer 1 expects daily MJ/m2/day; T4-01 sums hourly slots.
    """

    et0_mm: Optional[float] = None
    """
    Reference evapotranspiration for this hour, mm.
    None if the provider does not supply an ET0 estimate.
    Layer 1 computes ET0 from scratch when this is None.
    """


# ---------------------------------------------------------------------------
# 24-hour forecast window — canonical response
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastAggregates:
    """
    Pre-computed 24-hour aggregates used by the XGBoost feature block.

    All fields correspond to the canonical feature names defined in
    docs/06_LAYER2_SPEC.docx §5.

    Units
    -----
    rainfall fields       : mm
    temperature fields    : deg C
    humidity field        : %
    wind field            : m/s
    radiation field       : MJ/m2
    et0 field             : mm
    """

    forecast_rain_0_6h: float
    """Cumulative precipitation in hours 0-6, mm."""

    forecast_rain_6_12h: float
    """Cumulative precipitation in hours 6-12, mm."""

    forecast_rain_12_24h: float
    """Cumulative precipitation in hours 12-24, mm."""

    forecast_temp_mean_24h: float
    """Mean 2m temperature over 24h, deg C."""

    forecast_temp_max_24h: float
    """Maximum 2m temperature over 24h, deg C."""

    forecast_rh_mean_24h: float
    """Mean relative humidity over 24h, %."""

    forecast_wind_mean_24h: float
    """Mean wind speed over 24h, m/s."""

    forecast_radiation_24h: float
    """Total solar/net radiation over 24h, MJ/m2."""

    forecast_et0_24h: float
    """Total reference ET0 over 24h, mm.  0.0 if no provider ET0."""


@dataclass(frozen=True)
class WeatherForecast:
    """
    Canonical 24-hour weather forecast response.

    The adapter populates this from the provider response.
    Downstream layers (physics forward, XGBoost features) consume this.

    Fields
    ------
    status       : ForecastStatus — AVAILABLE or UNAVAILABLE
    issued_at    : Optional[datetime] — UTC time when forecast was fetched
    latitude     : Optional[float]   — confirmed location
    longitude    : Optional[float]   — confirmed location
    provider     : str               — provider identifier, e.g. "open_meteo_v1"
    hourly_slots : list[HourlyForecastSlot] — 24 canonical hourly records
    aggregates   : Optional[ForecastAggregates] — pre-computed feature aggregates
    error_detail : Optional[str]     — human-readable reason for UNAVAILABLE

    Invariants
    ----------
    - When status == AVAILABLE:
        * hourly_slots contains >= 1 slot (V1 expects 24)
        * issued_at is not None
        * aggregates is not None
        * error_detail is None
    - When status == UNAVAILABLE:
        * hourly_slots is empty
        * aggregates is None
        * error_detail describes the failure
        * issued_at may be None
    """

    status: ForecastStatus
    """AVAILABLE or UNAVAILABLE."""

    provider: str = "open_meteo_v1"
    """Provider identifier string.  Informational only."""

    issued_at: Optional[datetime] = None
    """UTC datetime when the adapter fetched this forecast."""

    latitude: Optional[float] = None
    """Actual latitude used by the provider (may differ slightly from request)."""

    longitude: Optional[float] = None
    """Actual longitude used by the provider."""

    hourly_slots: list[HourlyForecastSlot] = field(default_factory=list)
    """
    Ordered list of hourly forecast slots starting from the fetch time.
    V1 expects exactly 24 slots (hours 0–23).
    """

    aggregates: Optional[ForecastAggregates] = None
    """
    Pre-computed 24-hour aggregates for XGBoost feature block.
    None when status == UNAVAILABLE.
    """

    error_detail: Optional[str] = None
    """
    Human-readable failure description when status == UNAVAILABLE.
    None when status == AVAILABLE.
    """

    @property
    def is_available(self) -> bool:
        """True when the forecast is available and usable."""
        return self.status == ForecastStatus.AVAILABLE

    def compute_aggregates(self) -> ForecastAggregates:
        """
        Compute canonical XGBoost feature aggregates from hourly_slots.

        This is called by the adapter after parsing the provider response.
        Downstream code should read the pre-computed aggregates field
        rather than calling this method again.

        Returns
        -------
        ForecastAggregates with values computed from hourly_slots.

        Raises
        ------
        ValueError if hourly_slots is empty.
        """
        if not self.hourly_slots:
            raise ValueError(
                "Cannot compute aggregates from an empty hourly_slots list."
            )

        slots = self.hourly_slots

        # Rainfall bands (hours 0-5, 6-11, 12-23 → 6h, 6h, 12h blocks)
        rain_0_6 = sum(s.precipitation_mm for s in slots[:6])
        rain_6_12 = sum(s.precipitation_mm for s in slots[6:12])
        rain_12_24 = sum(s.precipitation_mm for s in slots[12:24])

        temps = [s.temperature_c for s in slots]
        rhs = [s.relative_humidity_pct for s in slots]
        winds = [s.wind_speed_mps for s in slots]
        rads = [s.radiation_mj_m2 for s in slots]

        et0_vals = [s.et0_mm for s in slots if s.et0_mm is not None]
        total_et0 = sum(et0_vals) if et0_vals else 0.0

        return ForecastAggregates(
            forecast_rain_0_6h=rain_0_6,
            forecast_rain_6_12h=rain_6_12,
            forecast_rain_12_24h=rain_12_24,
            forecast_temp_mean_24h=sum(temps) / len(temps),
            forecast_temp_max_24h=max(temps),
            forecast_rh_mean_24h=sum(rhs) / len(rhs),
            forecast_wind_mean_24h=sum(winds) / len(winds),
            forecast_radiation_24h=sum(rads),
            forecast_et0_24h=total_et0,
        )


# ---------------------------------------------------------------------------
# Convenience constructor for the degraded/unavailable state
# ---------------------------------------------------------------------------


def make_unavailable_forecast(
    reason: str,
    provider: str = "open_meteo_v1",
    issued_at: Optional[datetime] = None,
) -> WeatherForecast:
    """
    Return an explicit UNAVAILABLE forecast.

    Use this in the adapter when:
      - the provider request fails (network error, timeout)
      - the response cannot be parsed
      - required fields are missing from the provider response

    Args:
        reason    : Human-readable explanation of why the forecast is unavailable.
        provider  : Provider identifier string.
        issued_at : Timestamp of the failed request attempt, if known.

    Returns:
        WeatherForecast with status=UNAVAILABLE, empty slots, and error_detail set.

    The caller MUST NOT substitute fabricated values.
    """
    return WeatherForecast(
        status=ForecastStatus.UNAVAILABLE,
        provider=provider,
        issued_at=issued_at,
        hourly_slots=[],
        aggregates=None,
        error_detail=reason,
    )
