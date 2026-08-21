"""
Tests for backend/app/domain/layer2/physics_forecast.py  (T4-01).

Verifies the 24-hour physics-forward root-zone moisture forecast is:
  - deterministic for identical inputs
  - produces exactly 24 hourly trace records
  - correctly accounts for rainfall
  - correctly accounts for high-ET conditions
  - bounds moisture within [WP, FC]
  - degrades gracefully when weather is UNAVAILABLE
  - uses no future observed soil measurements
  - produces traceable intermediate states

Source of truth:
  docs/05_LAYER1_SPEC.docx §3.5, §3.7
  docs/06_LAYER2_SPEC.docx §8
  AGENTS.md §9 (leakage rules), §20 (testing requirements)
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from app.contracts.weather import (
    ForecastStatus,
    HourlyForecastSlot,
    WeatherForecast,
    make_unavailable_forecast,
)
from app.domain.layer1.types import CropConfig, SoilConfig
from app.domain.layer2.physics_forecast import (
    PhysicsForecastQuality,
    PhysicsForecastResult,
    _advance_depletion,
    _depletion_to_theta,
    _theta_to_depletion,
    run_physics_forecast,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 8, 21, 6, 0, 0, tzinfo=timezone.utc)

# Representative loam-soil zone
_SOIL = SoilConfig(
    theta_FC=0.30,
    theta_WP=0.12,
    root_depth_m=0.60,
    zone_area_m2=100.0,
    application_efficiency=0.90,
    flow_rate_l_min=20.0,
)

# Tomato mid-season crop
_CROP = CropConfig(Kc=1.15, p_table=0.40)

# Moderate starting moisture (well above wilting, below field capacity)
_THETA_INIT = 0.26


def _make_slot(
    hour: int,
    temperature_c: float = 28.0,
    humidity_pct: float = 55.0,
    wind_mps: float = 2.5,
    precipitation_mm: float = 0.0,
    radiation_mj_m2: float = 1.5,
    et0_mm: float | None = None,
) -> HourlyForecastSlot:
    return HourlyForecastSlot(
        valid_at=_NOW + timedelta(hours=hour),
        temperature_c=temperature_c,
        relative_humidity_pct=humidity_pct,
        wind_speed_mps=wind_mps,
        precipitation_mm=precipitation_mm,
        radiation_mj_m2=radiation_mj_m2,
        et0_mm=et0_mm,
    )


def _make_weather(
    slots: list[HourlyForecastSlot] | None = None,
    **slot_kwargs,
) -> WeatherForecast:
    """Build a full AVAILABLE 24-slot forecast."""
    if slots is None:
        slots = [_make_slot(h, **slot_kwargs) for h in range(24)]
    agg_base = WeatherForecast(
        status=ForecastStatus.AVAILABLE,
        issued_at=_NOW,
        latitude=12.9716,
        longitude=77.5946,
        hourly_slots=slots,
    )
    agg = agg_base.compute_aggregates()
    return dataclasses.replace(agg_base, aggregates=agg)


def _run(weather: WeatherForecast | None = None, theta: float = _THETA_INIT) -> PhysicsForecastResult:
    """Run physics forecast with defaults unless overridden."""
    if weather is None:
        weather = _make_weather()
    return run_physics_forecast(
        theta_current=theta,
        soil=_SOIL,
        crop=_CROP,
        weather=weather,
        elevation_m=920.0,
    )


# ---------------------------------------------------------------------------
# 0. Unit helpers
# ---------------------------------------------------------------------------


class TestPureFunctions:
    """Pure internal helpers are correct."""

    def test_theta_to_depletion_at_fc(self) -> None:
        # At FC depletion should be 0
        dr = _theta_to_depletion(_SOIL.theta_FC, _SOIL.theta_FC, _SOIL.root_depth_m)
        assert dr == pytest.approx(0.0)

    def test_theta_to_depletion_at_wp(self) -> None:
        # At WP depletion should equal TAW = 1000*(FC-WP)*Zr
        taw = 1000.0 * (_SOIL.theta_FC - _SOIL.theta_WP) * _SOIL.root_depth_m
        dr = _theta_to_depletion(_SOIL.theta_WP, _SOIL.theta_FC, _SOIL.root_depth_m)
        assert dr == pytest.approx(taw)

    def test_depletion_to_theta_round_trip(self) -> None:
        dr = _theta_to_depletion(_THETA_INIT, _SOIL.theta_FC, _SOIL.root_depth_m)
        theta_back = _depletion_to_theta(dr, _SOIL.theta_FC, _SOIL.root_depth_m)
        assert theta_back == pytest.approx(_THETA_INIT)

    def test_advance_depletion_increases_with_etc(self) -> None:
        dr_start = 20.0
        taw = 108.0
        dr_end = _advance_depletion(dr_start, etc_mm_h=0.5, rain_mm_h=0.0, taw_mm=taw)
        assert dr_end > dr_start

    def test_advance_depletion_decreases_with_rain(self) -> None:
        dr_start = 40.0
        taw = 108.0
        dr_end = _advance_depletion(dr_start, etc_mm_h=0.0, rain_mm_h=5.0, taw_mm=taw)
        assert dr_end < dr_start

    def test_advance_depletion_clamps_to_zero(self) -> None:
        # Heavy rain → depletion cannot go negative
        dr_end = _advance_depletion(5.0, etc_mm_h=0.0, rain_mm_h=50.0, taw_mm=100.0)
        assert dr_end == pytest.approx(0.0)

    def test_advance_depletion_clamps_to_taw(self) -> None:
        # No rain, high ETc → depletion cannot exceed TAW
        taw = 50.0
        dr_end = _advance_depletion(48.0, etc_mm_h=10.0, rain_mm_h=0.0, taw_mm=taw)
        assert dr_end == pytest.approx(taw)


# ---------------------------------------------------------------------------
# 1. 24-hour horizon
# ---------------------------------------------------------------------------


class TestForecastHorizon:
    """The physics forecast produces exactly 24 hourly trace records."""

    def test_24_hourly_trace_slots(self) -> None:
        result = _run()
        assert len(result.hourly_trace) == 24

    def test_trace_hours_are_zero_indexed(self) -> None:
        result = _run()
        for i, slot in enumerate(result.hourly_trace):
            assert slot.hour_index == i

    def test_trace_timestamps_are_hourly(self) -> None:
        result = _run()
        for i in range(len(result.hourly_trace) - 1):
            delta = (
                result.hourly_trace[i + 1].valid_at
                - result.hourly_trace[i].valid_at
            )
            assert delta == timedelta(hours=1)

    def test_theta_phys_24h_is_last_trace_theta(self) -> None:
        result = _run()
        assert result.theta_phys_24h == pytest.approx(result.hourly_trace[-1].theta_m3_m3)


# ---------------------------------------------------------------------------
# 2. Deterministic repeatability
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Identical inputs produce identical outputs every time."""

    def test_same_weather_same_result(self) -> None:
        w = _make_weather()
        r1 = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, w, elevation_m=920.0)
        r2 = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, w, elevation_m=920.0)
        assert r1.theta_phys_24h == pytest.approx(r2.theta_phys_24h)

    def test_same_weather_same_hourly_trace(self) -> None:
        w = _make_weather()
        r1 = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, w, elevation_m=920.0)
        r2 = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, w, elevation_m=920.0)
        for s1, s2 in zip(r1.hourly_trace, r2.hourly_trace):
            assert s1.theta_m3_m3 == pytest.approx(s2.theta_m3_m3)
            assert s1.depletion_mm == pytest.approx(s2.depletion_mm)

    def test_different_initial_theta_different_result(self) -> None:
        w = _make_weather()
        r_wet = run_physics_forecast(0.28, _SOIL, _CROP, w, elevation_m=920.0)
        r_dry = run_physics_forecast(0.22, _SOIL, _CROP, w, elevation_m=920.0)
        assert r_wet.theta_phys_24h != pytest.approx(r_dry.theta_phys_24h)


# ---------------------------------------------------------------------------
# 3. Normal forecast — drying under evaporative demand
# ---------------------------------------------------------------------------


class TestNormalForecast:
    """Under typical conditions, moisture decreases monotonically."""

    def test_quality_is_full(self) -> None:
        result = _run()
        assert result.quality == PhysicsForecastQuality.FULL

    def test_forecast_is_lower_than_initial(self) -> None:
        # No rain → ETc depletes the root zone
        result = _run()
        assert result.theta_phys_24h < _THETA_INIT

    def test_moisture_decreases_over_time(self) -> None:
        result = _run()
        # With no rain, each hourly theta should be <= the previous
        for i in range(1, len(result.hourly_trace)):
            assert result.hourly_trace[i].theta_m3_m3 <= (
                result.hourly_trace[i - 1].theta_m3_m3 + 1e-9
            )

    def test_initial_echo_correct(self) -> None:
        result = _run()
        assert result.initial_theta == pytest.approx(_THETA_INIT)

    def test_soil_config_echoed(self) -> None:
        result = _run()
        assert result.theta_FC == pytest.approx(_SOIL.theta_FC)
        assert result.theta_WP == pytest.approx(_SOIL.theta_WP)

    def test_kc_echoed(self) -> None:
        result = _run()
        assert result.Kc == pytest.approx(_CROP.Kc)


# ---------------------------------------------------------------------------
# 4. Rain-ahead scenario — forecast rain slows depletion
# ---------------------------------------------------------------------------


class TestRainScenario:
    """Forecast rainfall reduces root-zone depletion relative to dry scenario."""

    def test_rain_slows_drying(self) -> None:
        dry_weather = _make_weather(precipitation_mm=0.0)
        rain_weather = _make_weather(precipitation_mm=3.0)  # 3 mm/h for all 24 hours

        r_dry = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, dry_weather, elevation_m=920.0)
        r_rain = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, rain_weather, elevation_m=920.0)

        # With rain, moisture at t+24h should be higher than without
        assert r_rain.theta_phys_24h > r_dry.theta_phys_24h

    def test_heavy_rain_bounded_by_fc(self) -> None:
        # Even with very heavy rain, θ cannot exceed FC
        rain_weather = _make_weather(precipitation_mm=50.0)  # extreme rain
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, rain_weather, elevation_m=920.0)
        for slot in result.hourly_trace:
            assert slot.theta_m3_m3 <= _SOIL.theta_FC + 1e-9

    def test_rain_slots_reflected_in_trace(self) -> None:
        # A single rain hour should increase next-hour moisture relative to dry
        slots_dry = [_make_slot(h, precipitation_mm=0.0) for h in range(24)]
        slots_rain = [
            _make_slot(h, precipitation_mm=(5.0 if h == 4 else 0.0))
            for h in range(24)
        ]
        r_dry = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, _make_weather(slots=slots_dry))
        r_rain = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, _make_weather(slots=slots_rain))

        # After hour 4, rain scenario should have less depletion
        assert r_rain.hourly_trace[5].depletion_mm < r_dry.hourly_trace[5].depletion_mm

    def test_rain_accumulates_in_effective_rain_field(self) -> None:
        rain_weather = _make_weather(precipitation_mm=2.0)
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, rain_weather)
        for slot in result.hourly_trace:
            assert slot.effective_rain_mm_h == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 5. High-ET scenario — hot, dry, windy conditions deplete faster
# ---------------------------------------------------------------------------


class TestHighETScenario:
    """High evaporative demand produces faster moisture decline."""

    def test_high_et_depletes_faster(self) -> None:
        normal = _make_weather(temperature_c=28.0, radiation_mj_m2=1.0)
        hot = _make_weather(temperature_c=40.0, radiation_mj_m2=3.0, humidity_pct=20.0)

        r_normal = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, normal, elevation_m=920.0)
        r_hot = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, hot, elevation_m=920.0)

        assert r_hot.theta_phys_24h < r_normal.theta_phys_24h

    def test_high_et_produces_higher_etc_in_trace(self) -> None:
        normal = _make_weather(temperature_c=25.0, radiation_mj_m2=1.0)
        hot = _make_weather(temperature_c=38.0, radiation_mj_m2=2.5, humidity_pct=25.0)

        r_normal = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, normal)
        r_hot = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, hot)

        avg_etc_normal = sum(s.etc_mm_h for s in r_normal.hourly_trace) / 24
        avg_etc_hot = sum(s.etc_mm_h for s in r_hot.hourly_trace) / 24

        assert avg_etc_hot > avg_etc_normal


# ---------------------------------------------------------------------------
# 6. Moisture bounds — cannot exceed FC or drop below WP
# ---------------------------------------------------------------------------


class TestMoistureBounds:
    """theta_m3_m3 always stays within [WP, FC] at every trace step."""

    def test_theta_never_exceeds_fc(self) -> None:
        result = _run()
        for slot in result.hourly_trace:
            assert slot.theta_m3_m3 <= _SOIL.theta_FC + 1e-9

    def test_theta_never_below_wp(self) -> None:
        result = _run(theta=_SOIL.theta_WP + 0.01)  # near-dry start
        for slot in result.hourly_trace:
            assert slot.theta_m3_m3 >= _SOIL.theta_WP - 1e-9

    def test_theta_bounded_with_extreme_et(self) -> None:
        hot = _make_weather(temperature_c=45.0, radiation_mj_m2=5.0, humidity_pct=10.0)
        result = run_physics_forecast(
            theta_current=_SOIL.theta_WP + 0.02,
            soil=_SOIL,
            crop=_CROP,
            weather=hot,
        )
        for slot in result.hourly_trace:
            assert slot.theta_m3_m3 >= _SOIL.theta_WP - 1e-9

    def test_heavy_rain_bounded_by_fc(self) -> None:
        rain = _make_weather(precipitation_mm=100.0)
        result = run_physics_forecast(
            theta_current=_SOIL.theta_FC,
            soil=_SOIL,
            crop=_CROP,
            weather=rain,
        )
        for slot in result.hourly_trace:
            assert slot.theta_m3_m3 <= _SOIL.theta_FC + 1e-9

    def test_depletion_never_negative(self) -> None:
        rain = _make_weather(precipitation_mm=50.0)
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, rain)
        for slot in result.hourly_trace:
            assert slot.depletion_mm >= -1e-9

    def test_depletion_never_exceeds_taw(self) -> None:
        result = _run()
        taw = result.taw_mm
        for slot in result.hourly_trace:
            assert slot.depletion_mm <= taw + 1e-9


# ---------------------------------------------------------------------------
# 7. Degraded-weather state
# ---------------------------------------------------------------------------


class TestDegradedWeather:
    """UNAVAILABLE weather produces DEGRADED quality, no fabrication."""

    def test_unavailable_weather_gives_degraded(self) -> None:
        bad = make_unavailable_forecast("network timeout")
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, bad)
        assert result.quality == PhysicsForecastQuality.DEGRADED

    def test_degraded_still_produces_24_slots(self) -> None:
        bad = make_unavailable_forecast("provider error")
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, bad)
        assert len(result.hourly_trace) == 24

    def test_degraded_still_produces_theta_phys_24h(self) -> None:
        bad = make_unavailable_forecast("timeout")
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, bad)
        assert result.theta_phys_24h > 0.0
        assert result.theta_phys_24h < _SOIL.theta_FC

    def test_degraded_has_no_rain(self) -> None:
        # Degraded fallback must not invent rain
        bad = make_unavailable_forecast("unavailable")
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, bad)
        for slot in result.hourly_trace:
            assert slot.effective_rain_mm_h == pytest.approx(0.0)

    def test_degraded_moisture_lower_than_full_with_rain(self) -> None:
        # Full forecast with rain → higher final moisture than degraded (no rain)
        rain_weather = _make_weather(precipitation_mm=3.0)
        bad_weather = make_unavailable_forecast("unavailable")

        r_full = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, rain_weather)
        r_degraded = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, bad_weather)

        # Rain scenario should hold more moisture
        assert r_full.theta_phys_24h > r_degraded.theta_phys_24h

    def test_degraded_bounds_still_respected(self) -> None:
        bad = make_unavailable_forecast("down")
        result = run_physics_forecast(_SOIL.theta_WP + 0.01, _SOIL, _CROP, bad)
        for slot in result.hourly_trace:
            assert slot.theta_m3_m3 >= _SOIL.theta_WP - 1e-9
            assert slot.theta_m3_m3 <= _SOIL.theta_FC + 1e-9


# ---------------------------------------------------------------------------
# 8. No future observed soil leakage
# ---------------------------------------------------------------------------


class TestNoFutureSoilLeakage:
    """
    The physics forward run must not receive future observed soil moisture.

    This is enforced structurally: run_physics_forecast() accepts only
    theta_current (the observation at t), weather forecast (known at t),
    and static soil/crop config.  There is no parameter for future theta.

    We verify the function signature has no future-soil parameter.
    """

    def test_no_future_theta_parameter(self) -> None:
        import inspect
        sig = inspect.signature(run_physics_forecast)
        param_names = set(sig.parameters.keys())
        # None of these future-observation names should exist
        forbidden = {
            "theta_future", "theta_24h", "theta_obs", "observed_theta",
            "future_soil", "future_moisture", "theta_t24",
        }
        leaked = forbidden & param_names
        assert not leaked, f"Future soil params leaked into signature: {leaked}"

    def test_result_does_not_embed_future_observation(self) -> None:
        """PhysicsForecastResult fields should not store a 'future observed' value."""
        import inspect
        result_fields = {f.name for f in dataclasses.fields(PhysicsForecastResult)}
        forbidden = {
            "theta_obs_24h", "observed_future", "actual_24h",
            "theta_actual", "measured_future",
        }
        leaked = forbidden & result_fields
        assert not leaked, f"Future observation fields leaked: {leaked}"


# ---------------------------------------------------------------------------
# 9. Traceability of intermediate states
# ---------------------------------------------------------------------------


class TestTraceability:
    """Hourly trace records expose all intermediate values for debugging."""

    def test_trace_has_etc(self) -> None:
        result = _run()
        for slot in result.hourly_trace:
            assert slot.etc_mm_h >= 0.0

    def test_trace_has_et0(self) -> None:
        result = _run()
        for slot in result.hourly_trace:
            assert slot.et0_mm_h >= 0.0

    def test_trace_etc_is_kc_times_et0(self) -> None:
        result = _run()
        for slot in result.hourly_trace:
            assert slot.etc_mm_h == pytest.approx(
                _CROP.Kc * slot.et0_mm_h, rel=1e-6
            )

    def test_initial_depletion_consistent_with_initial_theta(self) -> None:
        result = _run()
        expected_dr = _theta_to_depletion(_THETA_INIT, _SOIL.theta_FC, _SOIL.root_depth_m)
        assert result.initial_depletion_mm == pytest.approx(expected_dr, rel=0.01)

    def test_taw_is_positive(self) -> None:
        result = _run()
        assert result.taw_mm > 0.0

    def test_raw_less_than_taw(self) -> None:
        result = _run()
        assert result.raw_mm < result.taw_mm

    def test_trace_temperature_matches_slot(self) -> None:
        hot_slots = [_make_slot(h, temperature_c=38.0) for h in range(24)]
        weather = _make_weather(slots=hot_slots)
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, weather)
        for slot in result.hourly_trace:
            assert slot.temperature_c == pytest.approx(38.0)

    def test_trace_depletion_consistent_with_theta(self) -> None:
        result = _run()
        for slot in result.hourly_trace:
            expected_theta = _depletion_to_theta(
                slot.depletion_mm, _SOIL.theta_FC, _SOIL.root_depth_m
            )
            assert slot.theta_m3_m3 == pytest.approx(expected_theta, abs=1e-9)

    def test_quality_full_available_in_result(self) -> None:
        result = _run()
        assert result.quality == PhysicsForecastQuality.FULL

    def test_issued_at_propagated_from_weather(self) -> None:
        weather = _make_weather()
        result = run_physics_forecast(_THETA_INIT, _SOIL, _CROP, weather)
        assert result.issued_at == _NOW
