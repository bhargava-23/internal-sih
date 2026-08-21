"""
Tests for backend/app/contracts/weather.py  (T3-01).

Verifies the canonical weather forecast contract is:
  - provider-neutral (no Open-Meteo field names)
  - deterministic
  - correctly validates inputs
  - correctly represents the 24-hour forecast horizon
  - correctly represents degraded/unavailable state
  - correctly computes 24h aggregates

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §3.3, §6.3
  docs/06_LAYER2_SPEC.docx §5
  AGENTS.md §20
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest

from app.contracts.weather import (
    ForecastAggregates,
    ForecastRequest,
    ForecastStatus,
    HourlyForecastSlot,
    WeatherForecast,
    make_unavailable_forecast,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 8, 21, 10, 0, 0, tzinfo=timezone.utc)


def _make_slot(
    hour: int = 0,
    temperature_c: float = 30.0,
    relative_humidity_pct: float = 50.0,
    wind_speed_mps: float = 3.0,
    precipitation_mm: float = 0.0,
    radiation_mj_m2: float = 1.0,
    et0_mm: float | None = None,
) -> HourlyForecastSlot:
    from datetime import timedelta
    return HourlyForecastSlot(
        valid_at=_NOW + timedelta(hours=hour),
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_mps=wind_speed_mps,
        precipitation_mm=precipitation_mm,
        radiation_mj_m2=radiation_mj_m2,
        et0_mm=et0_mm,
    )


def _make_24_slots(**kwargs) -> list[HourlyForecastSlot]:
    return [_make_slot(hour=h, **kwargs) for h in range(24)]


def _make_available_forecast(slots: list[HourlyForecastSlot] | None = None) -> WeatherForecast:
    slots = slots or _make_24_slots()
    fc = WeatherForecast(
        status=ForecastStatus.AVAILABLE,
        issued_at=_NOW,
        latitude=12.9716,
        longitude=77.5946,
        hourly_slots=slots,
    )
    agg = fc.compute_aggregates()
    return dataclasses.replace(fc, aggregates=agg)


# ---------------------------------------------------------------------------
# 1. Canonical request construction
# ---------------------------------------------------------------------------


class TestForecastRequest:
    """ForecastRequest is provider-neutral and validates inputs."""

    def test_default_horizon_is_24(self) -> None:
        req = ForecastRequest(latitude=12.97, longitude=77.59)
        assert req.horizon_hours == 24

    def test_default_timezone_is_auto(self) -> None:
        req = ForecastRequest(latitude=12.97, longitude=77.59)
        assert req.timezone == "auto"

    def test_custom_timezone(self) -> None:
        req = ForecastRequest(latitude=12.97, longitude=77.59, timezone="Asia/Kolkata")
        assert req.timezone == "Asia/Kolkata"

    def test_latitude_bounds_valid(self) -> None:
        ForecastRequest(latitude=90.0, longitude=0.0)
        ForecastRequest(latitude=-90.0, longitude=0.0)
        ForecastRequest(latitude=0.0, longitude=0.0)

    def test_latitude_out_of_bounds(self) -> None:
        with pytest.raises(ValueError, match="latitude"):
            ForecastRequest(latitude=91.0, longitude=0.0)

    def test_longitude_out_of_bounds(self) -> None:
        with pytest.raises(ValueError, match="longitude"):
            ForecastRequest(latitude=0.0, longitude=181.0)

    def test_horizon_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="horizon_hours"):
            ForecastRequest(latitude=0.0, longitude=0.0, horizon_hours=0)

    def test_is_immutable(self) -> None:
        req = ForecastRequest(latitude=12.97, longitude=77.59)
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            req.latitude = 0.0  # type: ignore[misc]

    def test_no_provider_specific_fields(self) -> None:
        """ForecastRequest must not reference any Open-Meteo field names."""
        import inspect
        src = inspect.getsource(ForecastRequest)
        forbidden = ["hourly", "shortwave_radiation", "precipitation_sum",
                     "weathercode", "open_meteo"]
        for name in forbidden:
            assert name not in src, f"Provider-specific name leaked: {name}"


# ---------------------------------------------------------------------------
# 2. Canonical response construction
# ---------------------------------------------------------------------------


class TestWeatherForecast:
    """WeatherForecast constructs and validates correctly."""

    def test_available_forecast_is_available(self) -> None:
        fc = _make_available_forecast()
        assert fc.is_available is True
        assert fc.status == ForecastStatus.AVAILABLE

    def test_unavailable_forecast_is_not_available(self) -> None:
        fc = make_unavailable_forecast("test failure")
        assert fc.is_available is False
        assert fc.status == ForecastStatus.UNAVAILABLE

    def test_available_has_24_slots(self) -> None:
        fc = _make_available_forecast()
        assert len(fc.hourly_slots) == 24

    def test_available_has_aggregates(self) -> None:
        fc = _make_available_forecast()
        assert fc.aggregates is not None

    def test_available_has_no_error_detail(self) -> None:
        fc = _make_available_forecast()
        assert fc.error_detail is None

    def test_unavailable_has_empty_slots(self) -> None:
        fc = make_unavailable_forecast("network timeout")
        assert fc.hourly_slots == []

    def test_unavailable_has_no_aggregates(self) -> None:
        fc = make_unavailable_forecast("network timeout")
        assert fc.aggregates is None

    def test_unavailable_has_error_detail(self) -> None:
        fc = make_unavailable_forecast("network timeout")
        assert fc.error_detail == "network timeout"

    def test_provider_field_is_set(self) -> None:
        fc = _make_available_forecast()
        assert fc.provider == "open_meteo_v1"

    def test_issued_at_preserved(self) -> None:
        fc = _make_available_forecast()
        assert fc.issued_at == _NOW


# ---------------------------------------------------------------------------
# 3. Explicit units
# ---------------------------------------------------------------------------


class TestExplicitUnits:
    """All numeric fields have documented canonical units."""

    def test_temperature_in_degrees_c(self) -> None:
        slot = _make_slot(temperature_c=35.0)
        assert slot.temperature_c == 35.0

    def test_humidity_in_percent_0_to_100(self) -> None:
        slot = _make_slot(relative_humidity_pct=65.0)
        assert 0.0 <= slot.relative_humidity_pct <= 100.0

    def test_wind_in_m_per_s(self) -> None:
        slot = _make_slot(wind_speed_mps=4.5)
        assert slot.wind_speed_mps == 4.5

    def test_precipitation_in_mm(self) -> None:
        slot = _make_slot(precipitation_mm=2.3)
        assert slot.precipitation_mm == 2.3

    def test_radiation_in_mj_m2(self) -> None:
        slot = _make_slot(radiation_mj_m2=1.8)
        assert slot.radiation_mj_m2 == 1.8

    def test_et0_in_mm_when_present(self) -> None:
        slot = _make_slot(et0_mm=0.25)
        assert slot.et0_mm == 0.25

    def test_et0_none_when_not_available(self) -> None:
        slot = _make_slot()
        assert slot.et0_mm is None


# ---------------------------------------------------------------------------
# 4. Deterministic serialization
# ---------------------------------------------------------------------------


class TestDeterministicSerialization:
    """Same inputs produce identical outputs — no hidden state."""

    def test_same_slot_inputs_equal(self) -> None:
        s1 = _make_slot(hour=0, temperature_c=30.0)
        s2 = _make_slot(hour=0, temperature_c=30.0)
        assert s1 == s2

    def test_different_slot_temps_not_equal(self) -> None:
        s1 = _make_slot(temperature_c=30.0)
        s2 = _make_slot(temperature_c=31.0)
        assert s1 != s2

    def test_forecast_with_same_slots_equal(self) -> None:
        fc1 = _make_available_forecast()
        fc2 = _make_available_forecast()
        assert fc1 == fc2

    def test_aggregates_are_deterministic(self) -> None:
        slots = _make_24_slots(precipitation_mm=1.5, temperature_c=28.0)
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            latitude=12.97,
            longitude=77.59,
            hourly_slots=slots,
        )
        agg1 = fc.compute_aggregates()
        agg2 = fc.compute_aggregates()
        assert agg1 == agg2

    def test_slot_is_immutable(self) -> None:
        slot = _make_slot()
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            slot.temperature_c = 999.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 5. Provider-neutral field names
# ---------------------------------------------------------------------------


class TestProviderNeutralFieldNames:
    """No Open-Meteo-specific names must appear in the canonical contract."""

    def test_no_openmeteo_field_names_in_contract(self) -> None:
        import inspect
        import app.contracts.weather as module
        src = inspect.getsource(module)

        forbidden_names = [
            "shortwave_radiation",
            "weathercode",
            "windspeed_10m",
            "relativehumidity_2m",
            "precipitation_sum",
            "temperature_2m",
            "et0_fao_evapotranspiration",
            "hourly_units",
            "open-meteo",        # the URL/service name is OK in comments but not field names
        ]
        for name in forbidden_names:
            assert name not in src, (
                f"Provider-specific field name leaked into canonical contract: {name!r}"
            )

    def test_canonical_field_names_present(self) -> None:
        """Verify the canonical names exist in HourlyForecastSlot."""
        field_names = {f.name for f in dataclasses.fields(HourlyForecastSlot)}
        required = {
            "valid_at",
            "temperature_c",
            "relative_humidity_pct",
            "wind_speed_mps",
            "precipitation_mm",
            "radiation_mj_m2",
            "et0_mm",
        }
        assert required.issubset(field_names), (
            f"Missing canonical fields: {required - field_names}"
        )

    def test_forecast_aggregate_field_names(self) -> None:
        field_names = {f.name for f in dataclasses.fields(ForecastAggregates)}
        required = {
            "forecast_rain_0_6h",
            "forecast_rain_6_12h",
            "forecast_rain_12_24h",
            "forecast_temp_mean_24h",
            "forecast_temp_max_24h",
            "forecast_rh_mean_24h",
            "forecast_wind_mean_24h",
            "forecast_radiation_24h",
            "forecast_et0_24h",
        }
        assert required.issubset(field_names), (
            f"Missing aggregate fields: {required - field_names}"
        )


# ---------------------------------------------------------------------------
# 6. Valid 24-hour forecast horizon
# ---------------------------------------------------------------------------


class TestForecastHorizon:
    """The 24-hour forecast horizon is correctly represented."""

    def test_24_hourly_slots(self) -> None:
        fc = _make_available_forecast()
        assert len(fc.hourly_slots) == 24

    def test_slots_are_ordered_chronologically(self) -> None:
        fc = _make_available_forecast()
        for i in range(len(fc.hourly_slots) - 1):
            assert fc.hourly_slots[i].valid_at < fc.hourly_slots[i + 1].valid_at

    def test_first_slot_is_at_issued_time(self) -> None:
        fc = _make_available_forecast()
        assert fc.hourly_slots[0].valid_at == _NOW

    def test_last_slot_is_23h_after_issued(self) -> None:
        from datetime import timedelta
        fc = _make_available_forecast()
        assert fc.hourly_slots[-1].valid_at == _NOW + timedelta(hours=23)

    def test_request_horizon_is_24(self) -> None:
        req = ForecastRequest(latitude=12.97, longitude=77.59)
        assert req.horizon_hours == 24


# ---------------------------------------------------------------------------
# 7. Malformed / invalid canonical payload handling
# ---------------------------------------------------------------------------


class TestMalformedPayload:
    """Invalid inputs are rejected; no silent data corruption."""

    def test_request_invalid_latitude_north(self) -> None:
        with pytest.raises(ValueError):
            ForecastRequest(latitude=95.0, longitude=0.0)

    def test_request_invalid_latitude_south(self) -> None:
        with pytest.raises(ValueError):
            ForecastRequest(latitude=-91.0, longitude=0.0)

    def test_request_invalid_longitude_east(self) -> None:
        with pytest.raises(ValueError):
            ForecastRequest(latitude=0.0, longitude=181.0)

    def test_request_invalid_longitude_west(self) -> None:
        with pytest.raises(ValueError):
            ForecastRequest(latitude=0.0, longitude=-181.0)

    def test_request_zero_horizon(self) -> None:
        with pytest.raises(ValueError):
            ForecastRequest(latitude=0.0, longitude=0.0, horizon_hours=0)

    def test_aggregates_fail_on_empty_slots(self) -> None:
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            hourly_slots=[],
        )
        with pytest.raises(ValueError, match="empty"):
            fc.compute_aggregates()

    def test_make_unavailable_sets_error_detail(self) -> None:
        fc = make_unavailable_forecast("HTTP 503 from provider")
        assert fc.error_detail == "HTTP 503 from provider"
        assert fc.status == ForecastStatus.UNAVAILABLE
        assert not fc.is_available

    def test_make_unavailable_has_no_stale_values(self) -> None:
        fc = make_unavailable_forecast("timeout")
        assert fc.hourly_slots == []
        assert fc.aggregates is None
        assert fc.latitude is None
        assert fc.longitude is None


# ---------------------------------------------------------------------------
# 8. Aggregate computation correctness
# ---------------------------------------------------------------------------


class TestAggregateComputation:
    """compute_aggregates() produces correct values."""

    def test_rainfall_banding(self) -> None:
        from datetime import timedelta
        slots = []
        for h in range(24):
            slots.append(HourlyForecastSlot(
                valid_at=_NOW + timedelta(hours=h),
                temperature_c=25.0,
                relative_humidity_pct=50.0,
                wind_speed_mps=2.0,
                precipitation_mm=float(h),   # 0, 1, 2, ... mm each hour
                radiation_mj_m2=1.0,
            ))
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            hourly_slots=slots,
        )
        agg = fc.compute_aggregates()
        # hours 0-5: 0+1+2+3+4+5 = 15
        assert agg.forecast_rain_0_6h == pytest.approx(15.0)
        # hours 6-11: 6+7+8+9+10+11 = 51
        assert agg.forecast_rain_6_12h == pytest.approx(51.0)
        # hours 12-23: sum 12..23 = 210
        assert agg.forecast_rain_12_24h == pytest.approx(sum(range(12, 24)))

    def test_temperature_mean_and_max(self) -> None:
        slots = _make_24_slots(temperature_c=20.0)
        # Override one slot to have higher temp
        from datetime import timedelta
        hot_slot = HourlyForecastSlot(
            valid_at=_NOW + timedelta(hours=12),
            temperature_c=40.0,
            relative_humidity_pct=50.0,
            wind_speed_mps=2.0,
            precipitation_mm=0.0,
            radiation_mj_m2=1.0,
        )
        slots[12] = hot_slot
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            hourly_slots=slots,
        )
        agg = fc.compute_aggregates()
        assert agg.forecast_temp_max_24h == pytest.approx(40.0)
        expected_mean = (20.0 * 23 + 40.0) / 24
        assert agg.forecast_temp_mean_24h == pytest.approx(expected_mean)

    def test_et0_total_when_present(self) -> None:
        slots = _make_24_slots(et0_mm=0.5)
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            hourly_slots=slots,
        )
        agg = fc.compute_aggregates()
        assert agg.forecast_et0_24h == pytest.approx(0.5 * 24)

    def test_et0_zero_when_not_present(self) -> None:
        slots = _make_24_slots()  # et0_mm=None in all slots
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            hourly_slots=slots,
        )
        agg = fc.compute_aggregates()
        assert agg.forecast_et0_24h == pytest.approx(0.0)

    def test_radiation_total(self) -> None:
        slots = _make_24_slots(radiation_mj_m2=2.0)
        fc = WeatherForecast(
            status=ForecastStatus.AVAILABLE,
            issued_at=_NOW,
            hourly_slots=slots,
        )
        agg = fc.compute_aggregates()
        assert agg.forecast_radiation_24h == pytest.approx(2.0 * 24)
