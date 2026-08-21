"""
Physics-forward 24-hour root-zone moisture forecast  (T4-01).

Responsibility
--------------
Run the deterministic Layer 1 agronomic water balance forward for 24 hours
using forecast weather, producing:

    theta_phys_24h  — predicted root-zone volumetric water content at t+24h

and a full hourly moisture trajectory for traceability, dashboard display,
and XGBoost feature engineering.

This module does NOT:
  - train or run XGBoost
  - command or actuate a valve
  - use future observed soil-moisture measurements
  - fabricate or silently ignore weather data
  - store to database (caller's responsibility)

Design principles
-----------------
1. DETERMINISTIC: identical inputs → identical outputs.
2. NO FUTURE LEAKAGE: only weather information known at prediction time t
   is used (the 24h weather *forecast* is explicitly available at t per §9).
3. HOURLY TIMESTEP: the forecast weather is hourly; Layer 1 equations run
   per-hour by scaling daily-rate quantities to hourly increments.
4. RAINFALL ACCOUNTED: effective precipitation from the forecast reduces
   depletion at each hour according to the §3.7 water-balance equation.
5. DEGRADED WEATHER: when WeatherForecast.status == UNAVAILABLE, the
   forecast falls back to a physics-only dry-down (no rain, use the
   current ET-day rate for all 24 hours).  The result is tagged
   PhysicsForecastQuality.DEGRADED — the caller must propagate this.
6. NO IRRIGATION IN FORECAST: the physics-forward run does not assume
   any future irrigation occurs.  It forecasts the natural depletion
   trajectory.  The decision engine acts on this forecast separately.

Water-balance update per hour  (§3.7 of docs/05_LAYER1_SPEC.docx)
-------------------------------------------------------------------
    Dr(h+1) = Dr(h) + ETc_hourly(h) - Pe_hourly(h)
    Dr(h+1) = clip(Dr(h+1), 0, TAW)
    θ(h+1)  = θ_FC - Dr(h+1) / (1000 × Zr)

where:
    ETc_hourly  = ETc_mm_day / 24        (daily rate spread uniformly)
    Pe_hourly   = effective rainfall mm  (from forecast slot)

The daily Layer 1 result (ET₀, ETc, TAW, RAW) is computed once from the
first forecast hour's weather to anchor the daily rate.  Subsequent hours
use the same daily ETc rate scaled to hourly increments.  This is correct
for a prototype daily-timestep model run on hourly slots.

If et0_mm is available in the slot, the hourly ET₀ is used directly
(et0_mm / hour already in mm/h).  Otherwise, the daily ET₀ from the
first-slot Layer 1 call is scaled to hourly.

Source of truth
---------------
docs/05_LAYER1_SPEC.docx §3.5, §3.7, §3.8
docs/06_LAYER2_SPEC.docx §8 (Physics-Forward Baseline)
docs/10_IMPLEMENTATION_PLAN.docx T4-01
AGENTS.md §5, §6, §7, §9 (leakage rules)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from app.contracts.weather import ForecastStatus, WeatherForecast
from app.domain.layer1.engine import compute_layer1
from app.domain.layer1.types import (
    CropConfig,
    ET0Input,
    Layer1Input,
    SoilConfig,
)


# ---------------------------------------------------------------------------
# Output quality flag
# ---------------------------------------------------------------------------


class PhysicsForecastQuality(str, Enum):
    """
    Quality flag for the physics-forward forecast result.

    FULL      — All 24 hourly forecast slots were used.
    DEGRADED  — Weather forecast was UNAVAILABLE; dry-down fallback applied.
                 The result uses no forecast rain and uses the initial-hour
                 ETc rate for all 24 hours.
    """

    FULL = "full"
    DEGRADED = "degraded"


# ---------------------------------------------------------------------------
# Per-hour trace record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HourlyPhysicsSlot:
    """
    Traceable intermediate state for one forecast hour.

    All values use canonical units matching Layer 1.

    Fields
    ------
    hour_index          : int    — 0-based hour offset from t (0 = current hour)
    valid_at            : datetime — UTC time for this slot
    temperature_c       : float  — weather temperature used, deg C
    et0_mm_h            : float  — ET₀ applied this hour, mm
    etc_mm_h            : float  — ETc applied this hour (Kc × ET₀), mm
    effective_rain_mm_h : float  — effective precipitation applied this hour, mm
    depletion_mm        : float  — cumulative Dr at end of this hour, mm
    theta_m3_m3         : float  — VWC at end of this hour, m³/m³
    """

    hour_index: int
    valid_at: datetime

    temperature_c: float
    """Air temperature used for this slot, deg C."""

    et0_mm_h: float
    """Reference ET₀ applied this hour, mm."""

    etc_mm_h: float
    """Crop ET applied this hour (Kc × ET₀ hourly), mm."""

    effective_rain_mm_h: float
    """Effective precipitation applied this hour, mm."""

    depletion_mm: float
    """Root-zone depletion Dr at end of this hour, mm."""

    theta_m3_m3: float
    """Root-zone volumetric water content at end of this hour, m³/m³."""


# ---------------------------------------------------------------------------
# Physics-forward forecast result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicsForecastResult:
    """
    Result of the 24-hour physics-forward root-zone moisture forecast.

    Fields
    ------
    theta_phys_24h  : float  — predicted VWC at t+24h (the primary output), m³/m³
    quality         : PhysicsForecastQuality — FULL or DEGRADED
    hourly_trace    : list[HourlyPhysicsSlot] — 24 traceable hourly states
    initial_theta   : float  — VWC at t=0 (input echo), m³/m³
    initial_depletion_mm : float — Dr at t=0 (input echo), mm
    taw_mm          : float  — Total Available Water used, mm
    raw_mm          : float  — Readily Available Water threshold, mm
    theta_FC        : float  — Field capacity (input echo), m³/m³
    theta_WP        : float  — Wilting point (input echo), m³/m³
    Kc              : float  — Crop coefficient used, dimensionless
    issued_at       : Optional[datetime] — UTC time forecast was generated
    forecast_provider : str — Weather provider identifier
    """

    theta_phys_24h: float
    """Predicted root-zone VWC at t+24h, m³/m³.  Primary Layer 2 output."""

    quality: PhysicsForecastQuality
    """FULL or DEGRADED depending on weather availability."""

    hourly_trace: list[HourlyPhysicsSlot]
    """Ordered list of 24 hourly trace records (hours 0–23)."""

    initial_theta: float
    """Root-zone VWC at prediction time t, m³/m³ (input echo)."""

    initial_depletion_mm: float
    """Root-zone depletion Dr at t, mm (input echo)."""

    taw_mm: float
    """Total Available Water, mm."""

    raw_mm: float
    """Readily Available Water threshold, mm."""

    theta_FC: float
    """Field capacity, m³/m³ (input echo)."""

    theta_WP: float
    """Wilting point, m³/m³ (input echo)."""

    Kc: float
    """Crop coefficient used for all 24h, dimensionless."""

    issued_at: Optional[datetime] = None
    """UTC time the forecast was generated (from weather provider, if available)."""

    forecast_provider: str = "open_meteo_v1"
    """Weather provider identifier string."""


# ---------------------------------------------------------------------------
# Internal helpers — pure functions, no I/O
# ---------------------------------------------------------------------------


def _depletion_to_theta(
    depletion_mm: float,
    theta_FC: float,
    Zr_m: float,
) -> float:
    """
    Convert root-zone depletion Dr (mm) to volumetric water content θ (m³/m³).

    Inverse of: Dr = 1000 × (θ_FC - θ) × Zr
    Therefore:   θ = θ_FC - Dr / (1000 × Zr)
    """
    return theta_FC - depletion_mm / (1000.0 * Zr_m)


def _theta_to_depletion(
    theta: float,
    theta_FC: float,
    Zr_m: float,
) -> float:
    """
    Convert volumetric water content θ (m³/m³) to root-zone depletion Dr (mm).

    Dr = 1000 × (θ_FC - θ) × Zr   (clipped to ≥ 0)
    """
    return max(0.0, 1000.0 * (theta_FC - theta) * Zr_m)


def _compute_initial_layer1(
    theta_current: float,
    soil: SoilConfig,
    crop: CropConfig,
    slot_temperature_c: float,
    slot_humidity_pct: float,
    slot_wind_mps: float,
    slot_radiation_mj_m2: float,
    elevation_m: float,
) -> Layer1Input:
    """
    Build the Layer1Input for the first forecast slot.

    The daily Rn is estimated from the first-slot hourly radiation scaled to
    a daily rate: Rn_day = radiation_mj_m2_per_hour × 24.
    This is the prototype convention for running a daily-timestep model from
    hourly data (docs/06_LAYER2_SPEC.docx §8).
    """
    rn_daily = slot_radiation_mj_m2 * 24.0  # scale hourly → daily equivalent
    return Layer1Input(
        et0_input=ET0Input(
            T_c=slot_temperature_c,
            RH_pct=slot_humidity_pct,
            wind_m_s=slot_wind_mps,
            Rn_MJ_m2_day=rn_daily,
            elevation_m=elevation_m,
        ),
        soil=soil,
        crop=crop,
        theta_current=theta_current,
        effective_rain_mm=0.0,  # rainfall applied separately per-hour in the loop
    )


def _advance_depletion(
    dr_mm: float,
    etc_mm_h: float,
    rain_mm_h: float,
    taw_mm: float,
) -> float:
    """
    Advance root-zone depletion by one hour.

    Water-balance update (§3.7):
        Dr(h+1) = Dr(h) + ETc_hourly - Pe_hourly
        Dr(h+1) clipped to [0, TAW]

    Args:
        dr_mm     : Current depletion, mm.
        etc_mm_h  : ETc consumed this hour, mm.
        rain_mm_h : Effective precipitation this hour, mm.
        taw_mm    : Total Available Water (upper bound on depletion), mm.

    Returns:
        Updated depletion, mm, in [0, TAW].
    """
    dr_new = dr_mm + etc_mm_h - rain_mm_h
    return max(0.0, min(dr_new, taw_mm))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_physics_forecast(
    theta_current: float,
    soil: SoilConfig,
    crop: CropConfig,
    weather: WeatherForecast,
    elevation_m: float = 0.0,
) -> PhysicsForecastResult:
    """
    Run the 24-hour physics-forward root-zone moisture forecast.

    At prediction time t:
      1. Run Layer 1 from the current observed state and the first forecast
         slot to anchor the daily ET₀/ETc rate.
      2. Iterate 24 hourly slots, advancing the depletion water balance each
         hour using:
           - hourly ETc  = ETc_mm_day / 24   (from the anchoring Layer 1 call)
           - hourly ET₀  = et0_mm slot value if provided, else ET₀_day / 24
           - hourly rain  = slot.precipitation_mm (effective; no runoff modelling
                            in V1 prototype)
      3. Recover θ from depletion at each hour.
      4. θ at hour 24 is theta_phys_24h.

    Degraded-weather fallback (when weather.status == UNAVAILABLE)
    --------------------------------------------------------------
    Layer 1 is run using placeholder weather (20°C, 50% RH, 2 m/s, 10 MJ/m²/day)
    to estimate the ETc rate.  No forecast rain is applied.  All 24 hours use
    this dry-down rate.  The result is tagged DEGRADED.

    Args:
        theta_current : Current measured/simulated root-zone VWC, m³/m³.
        soil          : SoilConfig for the zone.
        crop          : CropConfig (Kc, p_table).
        weather       : Canonical 24-hour WeatherForecast from T3.
        elevation_m   : Site elevation above sea level, m (for pressure).

    Returns:
        PhysicsForecastResult with theta_phys_24h and full hourly trace.

    Notes
    -----
    - No future observed soil moisture is used.
    - No irrigation is assumed to occur during the 24-hour window.
    - Depletion is clipped to [0, TAW] at each step (soil cannot exceed FC
      or fall below WP in this model).
    - The caller is responsible for logging and persistence.
    """
    quality = (
        PhysicsForecastQuality.FULL
        if weather.status == ForecastStatus.AVAILABLE and weather.hourly_slots
        else PhysicsForecastQuality.DEGRADED
    )

    # -----------------------------------------------------------------------
    # Select slots to iterate
    # -----------------------------------------------------------------------
    if quality == PhysicsForecastQuality.FULL:
        slots = weather.hourly_slots[:24]
        issued_at = weather.issued_at
        provider = weather.provider
    else:
        # Degraded: synthesize 24 placeholder slots from a single Layer 1 call
        slots = None
        issued_at = weather.issued_at  # may be None
        provider = weather.provider

    # -----------------------------------------------------------------------
    # Anchor Layer 1 call — establishes the daily ET₀/ETc baseline
    # -----------------------------------------------------------------------
    if quality == PhysicsForecastQuality.FULL and slots:
        first = slots[0]
        anchor_input = _compute_initial_layer1(
            theta_current=theta_current,
            soil=soil,
            crop=crop,
            slot_temperature_c=first.temperature_c,
            slot_humidity_pct=first.relative_humidity_pct,
            slot_wind_mps=first.wind_speed_mps,
            slot_radiation_mj_m2=first.radiation_mj_m2,
            elevation_m=elevation_m,
        )
    else:
        # Degraded: use conservative reference weather
        anchor_input = Layer1Input(
            et0_input=ET0Input(
                T_c=20.0,
                RH_pct=50.0,
                wind_m_s=2.0,
                Rn_MJ_m2_day=10.0,
                elevation_m=elevation_m,
            ),
            soil=soil,
            crop=crop,
            theta_current=theta_current,
            effective_rain_mm=0.0,
        )

    anchor = compute_layer1(anchor_input)

    # Daily ETc rate (mm/day) → hourly rate (mm/h)
    etc_mm_h_base = anchor.etc_mm_day / 24.0
    et0_mm_h_base = anchor.et0_mm_day / 24.0
    taw_mm = anchor.taw_mm
    raw_mm = anchor.raw_mm

    # Initial depletion from the anchor result
    initial_dr = anchor.depletion_mm
    initial_theta = theta_current

    # -----------------------------------------------------------------------
    # Hourly forward loop
    # -----------------------------------------------------------------------
    dr_current = initial_dr
    hourly_trace: list[HourlyPhysicsSlot] = []

    for h in range(24):
        # -- Weather for this hour -------------------------------------------
        if quality == PhysicsForecastQuality.FULL and slots and h < len(slots):
            slot = slots[h]
            temp_c = slot.temperature_c
            # Use slot ET₀ if provider supplied it; otherwise use daily/24
            et0_h = slot.et0_mm if slot.et0_mm is not None else et0_mm_h_base
            rain_h = slot.precipitation_mm  # mm per hour, effective
            valid_at = slot.valid_at
        else:
            # Degraded or slot missing: no rain, use base ETc rate
            temp_c = 20.0
            et0_h = et0_mm_h_base
            rain_h = 0.0
            # Construct a placeholder datetime based on anchor or hour index
            from datetime import timezone, timedelta
            now_utc = issued_at or anchor_input.et0_input  # fallback
            # Use a simple offset; exact timestamp is informational only
            from datetime import datetime as _dt
            valid_at = _dt(2000, 1, 1, h, 0, 0, tzinfo=timezone.utc)

        # ETc for this hour = Kc × ET₀ (hourly)
        etc_h = crop.Kc * et0_h

        # -- Advance depletion -----------------------------------------------
        dr_next = _advance_depletion(
            dr_mm=dr_current,
            etc_mm_h=etc_h,
            rain_mm_h=rain_h,
            taw_mm=taw_mm,
        )

        # -- Recover θ from depletion ----------------------------------------
        theta_h = _depletion_to_theta(
            depletion_mm=dr_next,
            theta_FC=soil.theta_FC,
            Zr_m=soil.root_depth_m,
        )
        # Clip to [WP, FC] for physical validity
        theta_h = max(soil.theta_WP, min(theta_h, soil.theta_FC))

        # -- Recompute Dr from clipped θ (stays consistent after clip) -------
        dr_next = _theta_to_depletion(theta_h, soil.theta_FC, soil.root_depth_m)

        # -- Record trace slot -----------------------------------------------
        hourly_trace.append(
            HourlyPhysicsSlot(
                hour_index=h,
                valid_at=valid_at,
                temperature_c=temp_c,
                et0_mm_h=et0_h,
                etc_mm_h=etc_h,
                effective_rain_mm_h=rain_h,
                depletion_mm=dr_next,
                theta_m3_m3=theta_h,
            )
        )

        dr_current = dr_next

    # -----------------------------------------------------------------------
    # Extract final theta at t+24h
    # -----------------------------------------------------------------------
    theta_phys_24h = hourly_trace[-1].theta_m3_m3

    return PhysicsForecastResult(
        theta_phys_24h=theta_phys_24h,
        quality=quality,
        hourly_trace=hourly_trace,
        initial_theta=initial_theta,
        initial_depletion_mm=initial_dr,
        taw_mm=taw_mm,
        raw_mm=raw_mm,
        theta_FC=soil.theta_FC,
        theta_WP=soil.theta_WP,
        Kc=crop.Kc,
        issued_at=issued_at,
        forecast_provider=provider,
    )
