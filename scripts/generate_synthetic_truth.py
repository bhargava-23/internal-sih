"""
T5-01 — Structured-bias synthetic truth generator.

PURPOSE
-------
Generate deterministic synthetic "actual" root-zone moisture trajectories
that serve as training data for the XGBoost residual model.

The synthetic actual state is:

    theta_actual = theta_physics + structured_bias(features) + bounded_noise

where structured_bias depends on variables that ARE present in the XGBoost
feature set.  This ensures a learnable residual exists.

MANDATORY CLAIM (docs/06_LAYER2_SPEC.docx §9)
----------------------------------------------
Synthetic data is for pipeline development and methodology validation ONLY.
It must NEVER be presented as evidence of real-world field accuracy.
All outputs are labelled data_source = "synthetic".

THE FOUR LEARNABLE BIAS PATTERNS (satisfies T5-01 ≥3 requirement)
------------------------------------------------------------------
1. CROP-STAGE / HIGH-DEMAND BIAS
   During mid-season (Kc_mid) under high ETc (hot, dry, windy conditions),
   the physics model systematically under-predicts depletion because it
   assumes a fixed Kc. The actual root zone retains slightly more moisture
   than physics predicts (crop transpiration draws more readily from deeper
   water, increasing apparent storage efficiency).
   Signal: proportional to Kc × ETc_mm_day × (1 if mid-season else 0.3)

2. SOIL-CLASS / INFILTRATION BIAS
   Sandy soils drain faster than loam-based physics parameters assume;
   clay soils drain slower. This creates a systematic bias in how much of
   the forecast rainfall actually stays in the root zone vs percolates or runs off.
   Signal: soil_texture_factor × forecast_rain_sum; texture_factor ∈ {-0.4, 0, +0.3}
   for {sandy, loam, clay}

3. SENSOR-DRIFT BIAS
   Field sensors drift slowly over time. A sensor that has been deployed
   for many hours since calibration develops a slow additive bias.
   Signal: linear ramp ∝ hours_since_calibration (correlated with time index)

4. RESIDUAL WETTING EFFICIENCY
   After irrigation, water distributes non-uniformly; actual VWC is slightly
   lower in the first hours post-irrigation because soil macropores drain quickly.
   Signal: exponential decay ∝ exp(-time_since_irrigation / tau)

OUTPUTS
-------
data/synthetic/trajectories.csv — one row per zone-hour observation
Columns: timestamp, zone_id, scenario_id, crop_id, growth_stage,
         kc, soil_class, hours_since_calibration, time_since_irrigation_h,
         theta_rz, temp_c, rh_pct, wind_ms, rad_mj_m2, rain_mm,
         et0_mm, etc_mm, physics_theta_24h, theta_actual_24h, residual_24h,
         forecast_rain_0_6h, forecast_rain_6_12h, forecast_rain_12_24h,
         forecast_temp_mean_24h, forecast_rh_mean_24h, forecast_wind_mean_24h,
         forecast_radiation_24h, forecast_et0_24h, data_source

Source of truth:
  docs/06_LAYER2_SPEC.docx §9 (synthetic data strategy)
  docs/10_IMPLEMENTATION_PLAN.docx T5-01
  AGENTS.md §8 (XGBoost data rules), §9 (leakage rules)
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Path fix so this script can import from backend/app even when run
# from the repo root without an editable install.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))

import numpy as np
import pandas as pd

from app.domain.layer1.engine import compute_layer1
from app.domain.layer1.types import (
    CropConfig,
    ET0Input,
    Layer1Input,
    SoilConfig,
)
from app.domain.layer2.physics_forecast import (
    PhysicsForecastQuality,
    run_physics_forecast,
)
from app.contracts.weather import (
    ForecastStatus,
    HourlyForecastSlot,
    WeatherForecast,
    make_unavailable_forecast,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scenario definitions (drives demographic variety in training data)
# ---------------------------------------------------------------------------

SCENARIO_REGISTRY: list[dict] = [
    # SCN-001 Healthy — well-irrigated tomato, loam soil
    {
        "scenario_id": "SCN-001",
        "crop_id": "tomato",
        "growth_stage": "mid",
        "Kc": 1.15,
        "p_table": 0.40,
        "soil_class": "loam",
        "theta_FC": 0.30,
        "theta_WP": 0.12,
        "root_depth_m": 0.60,
        "theta_init": 0.28,
        "elevation_m": 920.0,
        "base_temp_c": 28.0,
        "base_rh_pct": 55.0,
        "base_wind_ms": 2.5,
        "base_rad_mj_m2": 1.5,
        "base_rain_mm_h": 0.0,
        "hours_since_calib_start": 0,
        "holdout": False,
    },
    # SCN-002 Drying — tomato initial, sandy soil, low moisture
    {
        "scenario_id": "SCN-002",
        "crop_id": "tomato",
        "growth_stage": "initial",
        "Kc": 0.60,
        "p_table": 0.35,
        "soil_class": "sandy",
        "theta_FC": 0.22,
        "theta_WP": 0.08,
        "root_depth_m": 0.40,
        "theta_init": 0.15,
        "elevation_m": 500.0,
        "base_temp_c": 34.0,
        "base_rh_pct": 35.0,
        "base_wind_ms": 3.5,
        "base_rad_mj_m2": 2.0,
        "base_rain_mm_h": 0.0,
        "hours_since_calib_start": 240,
        "holdout": False,
    },
    # SCN-003 Rain-incoming — wheat mid-season, clay soil
    {
        "scenario_id": "SCN-003",
        "crop_id": "wheat",
        "growth_stage": "mid",
        "Kc": 1.10,
        "p_table": 0.55,
        "soil_class": "clay",
        "theta_FC": 0.38,
        "theta_WP": 0.18,
        "root_depth_m": 0.80,
        "theta_init": 0.30,
        "elevation_m": 300.0,
        "base_temp_c": 25.0,
        "base_rh_pct": 65.0,
        "base_wind_ms": 2.0,
        "base_rad_mj_m2": 1.2,
        "base_rain_mm_h": 1.5,
        "hours_since_calib_start": 120,
        "holdout": False,
    },
    # SCN-004 High-ET — sugarcane late, loam, hot and dry
    {
        "scenario_id": "SCN-004",
        "crop_id": "sugarcane",
        "growth_stage": "late",
        "Kc": 0.85,
        "p_table": 0.65,
        "soil_class": "loam",
        "theta_FC": 0.30,
        "theta_WP": 0.12,
        "root_depth_m": 1.20,
        "theta_init": 0.24,
        "elevation_m": 200.0,
        "base_temp_c": 38.0,
        "base_rh_pct": 25.0,
        "base_wind_ms": 4.0,
        "base_rad_mj_m2": 2.5,
        "base_rain_mm_h": 0.0,
        "hours_since_calib_start": 500,
        "holdout": False,
    },
    # SCN-005 HOLDOUT — delivery anomaly test, tomato, loam, moderate conditions
    # This scenario is reserved exclusively for the test split.
    {
        "scenario_id": "SCN-005",
        "crop_id": "tomato",
        "growth_stage": "development",
        "Kc": 0.90,
        "p_table": 0.40,
        "soil_class": "loam",
        "theta_FC": 0.30,
        "theta_WP": 0.12,
        "root_depth_m": 0.60,
        "theta_init": 0.26,
        "elevation_m": 920.0,
        "base_temp_c": 30.0,
        "base_rh_pct": 50.0,
        "base_wind_ms": 2.0,
        "base_rad_mj_m2": 1.8,
        "base_rain_mm_h": 0.0,
        "hours_since_calib_start": 48,
        "holdout": True,
    },
]

# ---------------------------------------------------------------------------
# Soil texture factors (bias pattern 2)
# ---------------------------------------------------------------------------

_SOIL_TEXTURE_FACTOR: dict[str, float] = {
    "sandy": -0.40,  # drains faster → less rain retained → slightly drier actual
    "loam":   0.00,  # reference class; no bias
    "clay":  +0.30,  # drains slower → more rain retained → slightly wetter actual
}

# ---------------------------------------------------------------------------
# Structured bias functions — pure, deterministic, feature-dependent
# ---------------------------------------------------------------------------


def _bias_crop_stage_demand(
    Kc: float,
    etc_mm_day: float,
    growth_stage: str,
) -> float:
    """
    Bias pattern 1: Crop-stage / high-demand bias.

    Physics assumes a uniform FAO Kc. In reality, mid-season crops have
    higher root-system efficiency — they access deeper water, which means
    the root zone appears to retain slightly more moisture than physics predicts.

    This is a positive bias on theta_actual (slightly wetter than physics
    under high Kc/ETc demand mid-season).

    Returns bias in m³/m³.
    """
    stage_factor = 1.0 if growth_stage == "mid" else 0.3
    # Scales with demand: higher ETc × higher Kc → larger systematic bias
    raw = 0.008 * Kc * (etc_mm_day / 5.0) * stage_factor
    return float(np.clip(raw, -0.015, 0.015))


def _bias_soil_infiltration(
    soil_class: str,
    rain_sum_6h: float,
) -> float:
    """
    Bias pattern 2: Soil-class / infiltration bias.

    Sandy soils allow more runoff; clay soils hold more. Physics uses
    generic loam parameters. This creates a systematic deviation proportional
    to recent rain × a texture factor.

    Returns bias in m³/m³.
    """
    texture_factor = _SOIL_TEXTURE_FACTOR.get(soil_class, 0.0)
    raw = 0.004 * texture_factor * min(rain_sum_6h, 20.0)
    return float(np.clip(raw, -0.015, 0.015))


def _bias_sensor_drift(
    hours_since_calibration: float,
) -> float:
    """
    Bias pattern 3: Sensor drift.

    A soil-moisture sensor that has been in the field for a long time since
    calibration develops a slow positive bias (reads slightly high relative
    to true VWC). This makes apparent theta_actual slightly higher than physics.

    Returns bias in m³/m³.
    """
    # Drift: ~0.001 m³/m³ per 100 hours, capped at 0.02
    drift = 0.001 * (hours_since_calibration / 100.0)
    return float(np.clip(drift, 0.0, 0.020))


def _bias_post_irrigation_drainage(
    time_since_irrigation_h: float,
) -> float:
    """
    Bias pattern 4: Post-irrigation rapid drainage.

    Immediately after irrigation, macropore drainage causes the actual VWC
    to be slightly lower than the physics forecast (which assumes uniform
    storage). The effect decays exponentially over ~4 hours.

    Returns bias in m³/m³ (negative = actual is drier than physics).
    """
    if time_since_irrigation_h > 12.0:
        return 0.0
    tau = 4.0  # characteristic drainage timescale, hours
    magnitude = -0.010  # peak bias immediately post-irrigation
    return float(magnitude * math.exp(-time_since_irrigation_h / tau))


def _total_structured_bias(
    Kc: float,
    etc_mm_day: float,
    growth_stage: str,
    soil_class: str,
    rain_sum_6h: float,
    hours_since_calibration: float,
    time_since_irrigation_h: float,
) -> float:
    """
    Sum all four structured bias components.

    This is the deterministic (non-random) part of the synthetic residual.
    XGBoost should learn to predict this from the feature set.
    """
    b1 = _bias_crop_stage_demand(Kc, etc_mm_day, growth_stage)
    b2 = _bias_soil_infiltration(soil_class, rain_sum_6h)
    b3 = _bias_sensor_drift(hours_since_calibration)
    b4 = _bias_post_irrigation_drainage(time_since_irrigation_h)
    return b1 + b2 + b3 + b4


# ---------------------------------------------------------------------------
# Weather slot builder for one scenario-hour
# ---------------------------------------------------------------------------


def _make_hourly_weather_slot(
    hour_offset: int,
    base_temp_c: float,
    base_rh_pct: float,
    base_wind_ms: float,
    base_rad_mj_m2: float,
    base_rain_mm_h: float,
    rng: np.random.Generator,
    issued_at: datetime,
) -> HourlyForecastSlot:
    """Build one HourlyForecastSlot with small weather perturbations."""
    # Small realistic perturbations to add atmospheric variability
    temp = float(base_temp_c + rng.normal(0, 1.5))
    rh = float(np.clip(base_rh_pct + rng.normal(0, 5), 5, 95))
    wind = float(max(0.2, base_wind_ms + rng.normal(0, 0.5)))
    rad = float(max(0.0, base_rad_mj_m2 + rng.normal(0, 0.2)))
    rain = float(max(0.0, base_rain_mm_h + rng.normal(0, 0.3)))

    return HourlyForecastSlot(
        valid_at=issued_at + timedelta(hours=hour_offset),
        temperature_c=temp,
        relative_humidity_pct=rh,
        wind_speed_mps=wind,
        precipitation_mm=rain,
        radiation_mj_m2=rad,
        et0_mm=None,  # let Layer 1 compute ET₀
    )


def _make_forecast(
    issued_at: datetime,
    base_temp_c: float,
    base_rh_pct: float,
    base_wind_ms: float,
    base_rad_mj_m2: float,
    base_rain_mm_h: float,
    rng: np.random.Generator,
) -> WeatherForecast:
    """Build a full 24-slot WeatherForecast for one prediction timestamp."""
    import dataclasses as _dc
    slots = [
        _make_hourly_weather_slot(
            h, base_temp_c, base_rh_pct, base_wind_ms,
            base_rad_mj_m2, base_rain_mm_h, rng, issued_at,
        )
        for h in range(24)
    ]
    partial = WeatherForecast(
        status=ForecastStatus.AVAILABLE,
        issued_at=issued_at,
        latitude=12.9716,
        longitude=77.5946,
        hourly_slots=slots,
    )
    agg = partial.compute_aggregates()
    return _dc.replace(partial, aggregates=agg)


# ---------------------------------------------------------------------------
# Core trajectory generator
# ---------------------------------------------------------------------------


def generate_scenario_trajectory(
    scen: dict,
    n_hours: int,
    start_time: datetime,
    seed: int,
    noise_std: float = 0.002,
) -> pd.DataFrame:
    """
    Generate a synthetic hourly trajectory for one scenario.

    At each hour t:
    1. Build forecast weather (with small perturbations from seed).
    2. Run physics-forward 24h forecast to get theta_phys_24h.
    3. Apply the four structured bias functions using features known at t.
    4. Add bounded Gaussian noise (small, after structured signal).
    5. Clip theta_actual to [WP, FC].
    6. Compute residual_24h = theta_actual_24h - theta_phys_24h.

    Feature values (temperature, RH, rain, etc.) recorded at t are from the
    CURRENT hour weather slot (step t), not from t+24.

    Args:
        scen     : Scenario configuration dict.
        n_hours  : Number of hourly rows to generate.
        start_time : UTC timestamp for row 0.
        seed     : RNG seed (deterministic per scenario+seed).
        noise_std: Standard deviation of bounded Gaussian noise.

    Returns:
        pd.DataFrame with one row per hour.
    """
    rng = np.random.default_rng(seed)

    soil = SoilConfig(
        theta_FC=scen["theta_FC"],
        theta_WP=scen["theta_WP"],
        root_depth_m=scen["root_depth_m"],
        zone_area_m2=100.0,
        application_efficiency=0.90,
        flow_rate_l_min=20.0,
    )
    crop = CropConfig(Kc=scen["Kc"], p_table=scen["p_table"])
    elevation_m = scen["elevation_m"]
    theta_rz = scen["theta_init"]

    # Rolling history for lag features and bias computations
    theta_history: list[float] = []
    rain_history: list[float] = []  # per-hour rain mm
    irrigation_history: list[float] = []  # per-hour irrigation litres

    rows: list[dict] = []

    for h in range(n_hours):
        t = start_time + timedelta(hours=h)
        hours_since_calib = float(scen["hours_since_calib_start"] + h)

        # ----- Build current-hour weather (for Layer 1 features at t) -------
        current_slot = _make_hourly_weather_slot(
            hour_offset=0,
            base_temp_c=scen["base_temp_c"],
            base_rh_pct=scen["base_rh_pct"],
            base_wind_ms=scen["base_wind_ms"],
            base_rad_mj_m2=scen["base_rad_mj_m2"],
            base_rain_mm_h=scen["base_rain_mm_h"],
            rng=rng,
            issued_at=t,
        )

        # ----- Run one Layer 1 snapshot to get current-hour ETc --------------
        current_l1 = compute_layer1(
            Layer1Input(
                et0_input=ET0Input(
                    T_c=current_slot.temperature_c,
                    RH_pct=current_slot.relative_humidity_pct,
                    wind_m_s=current_slot.wind_speed_mps,
                    Rn_MJ_m2_day=current_slot.radiation_mj_m2 * 24.0,
                    elevation_m=elevation_m,
                ),
                soil=soil,
                crop=crop,
                theta_current=theta_rz,
                effective_rain_mm=current_slot.precipitation_mm,
            )
        )

        # ----- Build 24h forecast weather for physics-forward run -----------
        forecast = _make_forecast(
            issued_at=t,
            base_temp_c=scen["base_temp_c"],
            base_rh_pct=scen["base_rh_pct"],
            base_wind_ms=scen["base_wind_ms"],
            base_rad_mj_m2=scen["base_rad_mj_m2"],
            base_rain_mm_h=scen["base_rain_mm_h"],
            rng=rng,
        )

        # ----- Physics-forward 24h forecast ---------------------------------
        phys = run_physics_forecast(
            theta_current=theta_rz,
            soil=soil,
            crop=crop,
            weather=forecast,
            elevation_m=elevation_m,
        )

        # ----- Lag/rolling computations (all at or before t; no leakage) ---
        theta_history.append(theta_rz)
        rain_history.append(current_slot.precipitation_mm)
        irrigation_history.append(0.0)  # no simulated irrigation in base trajectory

        def _lag(arr: list[float], k: int) -> float:
            return arr[-k] if len(arr) >= k else arr[0]

        def _rolling_mean(arr: list[float], k: int) -> float:
            window = arr[-k:] if len(arr) >= k else arr
            return float(np.mean(window))

        def _rolling_sum(arr: list[float], k: int) -> float:
            window = arr[-k:] if len(arr) >= k else arr
            return float(np.sum(window))

        sm_lag_1h = _lag(theta_history, 1)
        sm_lag_3h = _lag(theta_history, 3)
        sm_lag_6h = _lag(theta_history, 6)
        sm_lag_12h = _lag(theta_history, 12)
        sm_lag_24h = _lag(theta_history, 24)

        sm_delta_6h = theta_rz - _lag(theta_history, 6)
        sm_delta_24h = theta_rz - _lag(theta_history, 24)
        sm_mean_3h = _rolling_mean(theta_history, 3)
        sm_mean_6h = _rolling_mean(theta_history, 6)
        sm_mean_24h = _rolling_mean(theta_history, 24)
        sm_std_24h = float(np.std(theta_history[-24:]) if len(theta_history) >= 2 else 0.0)

        rain_sum_6h = _rolling_sum(rain_history, 6)
        rain_sum_24h = _rolling_sum(rain_history, 24)
        rain_sum_72h = _rolling_sum(rain_history, 72)

        irrigation_sum_6h = _rolling_sum(irrigation_history, 6)
        irrigation_sum_24h = _rolling_sum(irrigation_history, 24)
        irrigation_sum_72h = _rolling_sum(irrigation_history, 72)

        # Time since last irrigation (hours); no irrigation in base trajectory
        time_since_irrigation_h = float(h + 1)  # monotonically increasing

        # ----- Bias components (all depend on features known at t) ----------
        structured_bias = _total_structured_bias(
            Kc=scen["Kc"],
            etc_mm_day=current_l1.etc_mm_day,
            growth_stage=scen["growth_stage"],
            soil_class=scen["soil_class"],
            rain_sum_6h=rain_sum_6h,
            hours_since_calibration=hours_since_calib,
            time_since_irrigation_h=time_since_irrigation_h,
        )

        # Bounded Gaussian noise — small relative to structured bias
        noise = float(rng.normal(0, noise_std))
        noise = float(np.clip(noise, -3 * noise_std, 3 * noise_std))

        # ----- Synthetic theta_actual at t+24 --------------------------------
        theta_actual_24h = phys.theta_phys_24h + structured_bias + noise
        theta_actual_24h = float(
            np.clip(theta_actual_24h, soil.theta_WP, soil.theta_FC)
        )

        # ----- Residual target -----------------------------------------------
        residual_24h = theta_actual_24h - phys.theta_phys_24h

        # ----- Forecast feature aggregates (from WeatherForecast.aggregates) -
        agg = forecast.aggregates
        if agg is not None:
            fc_rain_0_6 = agg.forecast_rain_0_6h
            fc_rain_6_12 = agg.forecast_rain_6_12h
            fc_rain_12_24 = agg.forecast_rain_12_24h
            fc_temp_mean = agg.forecast_temp_mean_24h
            fc_rh_mean = agg.forecast_rh_mean_24h
            fc_wind_mean = agg.forecast_wind_mean_24h
            fc_rad_total = agg.forecast_radiation_24h
            fc_et0_total = agg.forecast_et0_24h
        else:
            fc_rain_0_6 = sum(s.precipitation_mm for s in forecast.hourly_slots[:6])
            fc_rain_6_12 = sum(s.precipitation_mm for s in forecast.hourly_slots[6:12])
            fc_rain_12_24 = sum(s.precipitation_mm for s in forecast.hourly_slots[12:24])
            fc_temp_mean = current_slot.temperature_c
            fc_rh_mean = current_slot.relative_humidity_pct
            fc_wind_mean = current_slot.wind_speed_mps
            fc_rad_total = current_slot.radiation_mj_m2 * 24
            fc_et0_total = current_l1.et0_mm_day

        # ----- Advance physics state for next hour ---------------------------
        # Use Layer 1 water balance to evolve theta_rz for the next step.
        # rain from current slot is applied as effective precipitation.
        dr_current = max(
            0.0,
            1000.0 * (soil.theta_FC - theta_rz) * soil.root_depth_m,
        )
        etc_hourly = current_l1.etc_mm_day / 24.0
        rain_hourly = current_slot.precipitation_mm
        dr_next = max(0.0, min(dr_current + etc_hourly - rain_hourly, phys.taw_mm))
        theta_rz = float(np.clip(
            soil.theta_FC - dr_next / (1000.0 * soil.root_depth_m),
            soil.theta_WP,
            soil.theta_FC,
        ))

        # ----- Record row ----------------------------------------------------
        rows.append({
            # Identifiers
            "timestamp": t,
            "zone_id": scen["scenario_id"],
            "scenario_id": scen["scenario_id"],
            "crop_id": scen["crop_id"],
            "growth_stage": scen["growth_stage"],
            # Agronomic config (known at t)
            "kc": scen["Kc"],
            "soil_class": scen["soil_class"],
            "theta_FC": soil.theta_FC,
            "theta_WP": soil.theta_WP,
            "root_depth_m": soil.root_depth_m,
            # Sensor features
            "theta_rz": theta_history[-1],  # CURRENT theta (before update)
            "hours_since_calibration": hours_since_calib,
            "time_since_irrigation_h": time_since_irrigation_h,
            # Current weather features (observed at t)
            "temp_c": current_slot.temperature_c,
            "rh_pct": current_slot.relative_humidity_pct,
            "wind_ms": current_slot.wind_speed_mps,
            "rad_mj_m2": current_slot.radiation_mj_m2,
            "rain_mm": current_slot.precipitation_mm,
            # Layer 1 derived (at t)
            "et0_mm": current_l1.et0_mm_day,
            "etc_mm": current_l1.etc_mm_day,
            "depletion_mm": current_l1.depletion_mm,
            "taw_mm": current_l1.taw_mm,
            "raw_mm": current_l1.raw_mm,
            # Soil moisture lags (all <= t)
            "sm_lag_1h": sm_lag_1h,
            "sm_lag_3h": sm_lag_3h,
            "sm_lag_6h": sm_lag_6h,
            "sm_lag_12h": sm_lag_12h,
            "sm_lag_24h": sm_lag_24h,
            "sm_delta_6h": sm_delta_6h,
            "sm_delta_24h": sm_delta_24h,
            "sm_mean_3h": sm_mean_3h,
            "sm_mean_6h": sm_mean_6h,
            "sm_mean_24h": sm_mean_24h,
            "sm_std_24h": sm_std_24h,
            # Rainfall history (<= t)
            "rain_sum_6h": rain_sum_6h,
            "rain_sum_24h": rain_sum_24h,
            "rain_sum_72h": rain_sum_72h,
            # Irrigation history (<= t)
            "irrigation_sum_6h": irrigation_sum_6h,
            "irrigation_sum_24h": irrigation_sum_24h,
            "irrigation_sum_72h": irrigation_sum_72h,
            "time_since_irrigation_h": time_since_irrigation_h,
            # Forecast aggregates (available at t)
            "forecast_rain_0_6h": fc_rain_0_6,
            "forecast_rain_6_12h": fc_rain_6_12,
            "forecast_rain_12_24h": fc_rain_12_24,
            "forecast_temp_mean_24h": fc_temp_mean,
            "forecast_rh_mean_24h": fc_rh_mean,
            "forecast_wind_mean_24h": fc_wind_mean,
            "forecast_radiation_24h": fc_rad_total,
            "forecast_et0_24h": fc_et0_total,
            # Calendar features (known at t)
            "hour_of_day": t.hour,
            "day_of_year": t.timetuple().tm_yday,
            # Physics forecast at t+24
            "physics_theta_24h": phys.theta_phys_24h,
            "physics_quality": phys.quality.value,
            # Synthetic truth
            "theta_actual_24h": theta_actual_24h,
            "residual_24h": residual_24h,
            # Bias breakdown (for audit/debugging only; not XGBoost features)
            "_bias_crop_stage": _bias_crop_stage_demand(
                scen["Kc"], current_l1.etc_mm_day, scen["growth_stage"]
            ),
            "_bias_soil": _bias_soil_infiltration(scen["soil_class"], rain_sum_6h),
            "_bias_drift": _bias_sensor_drift(hours_since_calib),
            "_bias_drainage": _bias_post_irrigation_drainage(time_since_irrigation_h),
            "_noise": noise,
            # Provenance
            "data_source": "synthetic",
            "is_holdout": scen["holdout"],
        })

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main(
    n_hours: int = 720,  # 30 days × 24h default
    seed_base: int = 42,
    out_path: Path = Path("data/synthetic/trajectories.csv"),
) -> pd.DataFrame:
    """
    Generate all scenario trajectories and write to CSV.

    Each scenario gets a unique RNG seed derived from seed_base + scenario index
    to ensure reproducibility while keeping trajectories independent.

    Args:
        n_hours   : Hours per scenario trajectory.
        seed_base : Base random seed (deterministic).
        out_path  : Output CSV path.

    Returns:
        Combined DataFrame (all scenarios, chronologically merged).
    """
    # Start time: 2026-01-01 00:00 UTC (fixed; reproducible)
    start_time = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    all_frames: list[pd.DataFrame] = []

    for idx, scen in enumerate(SCENARIO_REGISTRY):
        seed = seed_base + idx * 1000
        logger.info("Generating %s (%d hours, seed=%d) ...", scen["scenario_id"], n_hours, seed)
        df = generate_scenario_trajectory(
            scen=scen,
            n_hours=n_hours,
            start_time=start_time,
            seed=seed,
        )
        all_frames.append(df)
        logger.info(
            "  %s: %d rows, theta range [%.4f, %.4f], residual range [%.4f, %.4f]",
            scen["scenario_id"],
            len(df),
            df["theta_rz"].min(),
            df["theta_rz"].max(),
            df["residual_24h"].min(),
            df["residual_24h"].max(),
        )

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.sort_values(["scenario_id", "timestamp"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    logger.info("Wrote %d rows to %s", len(combined), out_path)

    return combined


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    )
    parser = argparse.ArgumentParser(description="T5-01: Synthetic trajectory generator")
    parser.add_argument("--n-hours", type=int, default=720, help="Hours per scenario")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic/trajectories.csv"))
    args = parser.parse_args()
    main(n_hours=args.n_hours, seed_base=args.seed, out_path=args.out)
