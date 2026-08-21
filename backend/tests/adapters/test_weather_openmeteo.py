"""
Tests for backend/app/adapters/weather_openmeteo.py  (T3-02).

All tests use deterministic fixture responses.
No live internet access is required or used.

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §3.3
  docs/06_LAYER2_SPEC.docx §5
  AGENTS.md §20, §21, §23
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.adapters.weather_openmeteo import (
    _kmh_to_mps,
    _normalize_slot,
    _parse_provider_response,
    _wm2_to_mj_m2_per_hour,
    fetch_forecast,
)
from app.contracts.weather import ForecastRequest, ForecastStatus


# ---------------------------------------------------------------------------
# Fixture factory — builds a realistic Open-Meteo-like response dict
# ---------------------------------------------------------------------------

_ISSUED_AT = datetime(2026, 8, 21, 4, 30, 0, tzinfo=timezone.utc)

# 24-entry arrays matching Open-Meteo hourly format
_24H_TIMES = [f"2026-08-21T{h:02d}:00" for h in range(24)]


def _make_om_response(
    n_hours: int = 24,
    temperature: float = 30.0,
    humidity: float = 55.0,
    windspeed_kmh: float = 10.8,        # 3.0 m/s
    precipitation: float = 0.0,
    shortwave_wm2: float = 500.0,       # → 1.8 MJ/m2
    et0: float = 0.25,
    lat: float = 12.9716,
    lon: float = 77.5946,
) -> dict[str, Any]:
    """Return a minimal Open-Meteo-shaped response dict with n_hours slots."""
    times = [f"2026-08-21T{h:02d}:00" for h in range(n_hours)]
    return {
        "latitude": lat,
        "longitude": lon,
        "timezone": "UTC",
        "hourly": {
            "time": times,
            "temperature_2m": [temperature] * n_hours,
            "relativehumidity_2m": [humidity] * n_hours,
            "windspeed_10m": [windspeed_kmh] * n_hours,
            "precipitation": [precipitation] * n_hours,
            "shortwave_radiation": [shortwave_wm2] * n_hours,
            "et0_fao_evapotranspiration": [et0] * n_hours,
        },
    }


# ---------------------------------------------------------------------------
# 0. Unit conversion helpers (pure functions)
# ---------------------------------------------------------------------------


class TestUnitConversions:
    """Verify unit conversions are correct and deterministic."""

    def test_kmh_to_mps_known_value(self) -> None:
        # 36 km/h == 10 m/s
        assert _kmh_to_mps(36.0) == pytest.approx(10.0)

    def test_kmh_to_mps_zero(self) -> None:
        assert _kmh_to_mps(0.0) == pytest.approx(0.0)

    def test_kmh_to_mps_10_8(self) -> None:
        # 10.8 km/h == 3.0 m/s
        assert _kmh_to_mps(10.8) == pytest.approx(3.0)

    def test_wm2_to_mj_m2_zero(self) -> None:
        assert _wm2_to_mj_m2_per_hour(0.0) == pytest.approx(0.0)

    def test_wm2_to_mj_m2_known_value(self) -> None:
        # 500 W/m2 × 3600 s / 1e6 = 1.8 MJ/m2
        assert _wm2_to_mj_m2_per_hour(500.0) == pytest.approx(1.8)

    def test_wm2_to_mj_m2_is_deterministic(self) -> None:
        assert _wm2_to_mj_m2_per_hour(200.0) == _wm2_to_mj_m2_per_hour(200.0)


# ---------------------------------------------------------------------------
# 1. Valid fixture parsing
# ---------------------------------------------------------------------------


class TestValidFixtureParsing:
    """_parse_provider_response succeeds with a well-formed fixture."""

    def test_status_is_available(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.AVAILABLE

    def test_is_available_property(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.is_available is True

    def test_no_error_detail(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.error_detail is None

    def test_provider_identifier(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.provider == "open_meteo_v1"

    def test_issued_at_preserved(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.issued_at == _ISSUED_AT

    def test_latitude_longitude_preserved(self) -> None:
        raw = _make_om_response(lat=12.9716, lon=77.5946)
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.latitude == pytest.approx(12.9716)
        assert fc.longitude == pytest.approx(77.5946)

    def test_aggregates_not_none(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.aggregates is not None


# ---------------------------------------------------------------------------
# 2. 24-hour horizon
# ---------------------------------------------------------------------------


class TestForecastHorizon:
    """The adapter extracts exactly 24 hourly slots regardless of provider extras."""

    def test_exactly_24_slots_from_24h_response(self) -> None:
        raw = _make_om_response(n_hours=24)
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert len(fc.hourly_slots) == 24

    def test_caps_at_24_slots_from_48h_response(self) -> None:
        # Provider may return 48h; adapter must use only first 24
        raw = _make_om_response(n_hours=48)
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert len(fc.hourly_slots) == 24

    def test_slots_are_chronologically_ordered(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        for i in range(len(fc.hourly_slots) - 1):
            assert fc.hourly_slots[i].valid_at < fc.hourly_slots[i + 1].valid_at


# ---------------------------------------------------------------------------
# 3. Canonical field mapping (provider → canonical)
# ---------------------------------------------------------------------------


class TestCanonicalFieldMapping:
    """Provider-specific fields map to canonical field names with correct units."""

    def _slot_0(self) -> Any:
        raw = _make_om_response(
            temperature=31.5,
            humidity=62.0,
            windspeed_kmh=10.8,         # 3.0 m/s
            precipitation=1.5,
            shortwave_wm2=500.0,        # 1.8 MJ/m2
            et0=0.3,
        )
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        return fc.hourly_slots[0]

    def test_temperature_c_maps_correctly(self) -> None:
        slot = self._slot_0()
        assert slot.temperature_c == pytest.approx(31.5)

    def test_relative_humidity_pct_maps_correctly(self) -> None:
        slot = self._slot_0()
        assert slot.relative_humidity_pct == pytest.approx(62.0)

    def test_wind_speed_converted_to_mps(self) -> None:
        slot = self._slot_0()
        assert slot.wind_speed_mps == pytest.approx(3.0)

    def test_precipitation_mm_maps_correctly(self) -> None:
        slot = self._slot_0()
        assert slot.precipitation_mm == pytest.approx(1.5)

    def test_radiation_converted_to_mj_m2(self) -> None:
        slot = self._slot_0()
        assert slot.radiation_mj_m2 == pytest.approx(1.8)

    def test_et0_mm_maps_correctly(self) -> None:
        slot = self._slot_0()
        assert slot.et0_mm == pytest.approx(0.3)

    def test_no_provider_field_names_in_canonical_slot(self) -> None:
        """No Open-Meteo field name must appear as a slot attribute."""
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        slot = fc.hourly_slots[0]
        forbidden = [
            "temperature_2m", "relativehumidity_2m", "windspeed_10m",
            "shortwave_radiation", "et0_fao_evapotranspiration",
            "precipitation_sum",
        ]
        slot_attrs = vars(slot) if hasattr(slot, "__dict__") else {}
        import dataclasses
        slot_fields = {f.name for f in dataclasses.fields(slot)}
        for name in forbidden:
            assert name not in slot_fields, (
                f"Provider-specific field '{name}' leaked into canonical slot"
            )


# ---------------------------------------------------------------------------
# 4. Unit normalization
# ---------------------------------------------------------------------------


class TestUnitNormalization:
    """Canonical units are always applied regardless of provider input."""

    def test_wind_is_in_mps_not_kmh(self) -> None:
        raw = _make_om_response(windspeed_kmh=36.0)
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        # 36 km/h → 10 m/s; never 36 m/s
        assert fc.hourly_slots[0].wind_speed_mps == pytest.approx(10.0)
        assert fc.hourly_slots[0].wind_speed_mps != pytest.approx(36.0)

    def test_radiation_is_in_mj_not_watts(self) -> None:
        raw = _make_om_response(shortwave_wm2=1_000_000.0 / 3600.0)  # exactly 1 MJ/m2
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.hourly_slots[0].radiation_mj_m2 == pytest.approx(1.0)

    def test_zero_wind_stays_zero(self) -> None:
        raw = _make_om_response(windspeed_kmh=0.0)
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.hourly_slots[0].wind_speed_mps == pytest.approx(0.0)

    def test_zero_radiation_stays_zero(self) -> None:
        raw = _make_om_response(shortwave_wm2=0.0)
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.hourly_slots[0].radiation_mj_m2 == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 5. Timestamp handling
# ---------------------------------------------------------------------------


class TestTimestampHandling:
    """Timestamps are parsed correctly and are UTC-aware."""

    def test_slot_valid_at_is_timezone_aware(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        for slot in fc.hourly_slots:
            assert slot.valid_at.tzinfo is not None

    def test_first_slot_timestamp_matches_time_array(self) -> None:
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        # time[0] = "2026-08-21T00:00" → naive UTC → 2026-08-21T00:00:00+00:00
        expected = datetime(2026, 8, 21, 0, 0, 0, tzinfo=timezone.utc)
        assert fc.hourly_slots[0].valid_at == expected

    def test_slots_advance_by_one_hour(self) -> None:
        from datetime import timedelta
        raw = _make_om_response()
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        for i in range(len(fc.hourly_slots) - 1):
            delta = fc.hourly_slots[i + 1].valid_at - fc.hourly_slots[i].valid_at
            assert delta == timedelta(hours=1)


# ---------------------------------------------------------------------------
# 6. Malformed provider response
# ---------------------------------------------------------------------------


class TestMalformedProviderResponse:
    """Invalid provider responses produce UNAVAILABLE, never partial data."""

    def test_missing_hourly_block(self) -> None:
        raw: dict[str, Any] = {"latitude": 12.97, "longitude": 77.59}
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.UNAVAILABLE
        assert "hourly" in (fc.error_detail or "").lower()

    def test_empty_time_array(self) -> None:
        raw = _make_om_response()
        raw["hourly"]["time"] = []
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.UNAVAILABLE

    def test_non_dict_hourly(self) -> None:
        raw: dict[str, Any] = {
            "latitude": 12.97,
            "longitude": 77.59,
            "hourly": "not-a-dict",
        }
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.UNAVAILABLE

    def test_completely_empty_response(self) -> None:
        fc = _parse_provider_response({}, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.UNAVAILABLE


# ---------------------------------------------------------------------------
# 7. Missing required provider field
# ---------------------------------------------------------------------------


class TestMissingRequiredField:
    """A missing required field must produce UNAVAILABLE, not a KeyError."""

    @pytest.mark.parametrize("field_name", [
        "temperature_2m",
        "relativehumidity_2m",
        "windspeed_10m",
        "precipitation",
        "shortwave_radiation",
        "et0_fao_evapotranspiration",
    ])
    def test_missing_field_produces_unavailable(self, field_name: str) -> None:
        raw = _make_om_response()
        del raw["hourly"][field_name]
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.UNAVAILABLE
        assert field_name in (fc.error_detail or "")


# ---------------------------------------------------------------------------
# 8. None value in required field
# ---------------------------------------------------------------------------


class TestNoneInRequiredField:
    """Provider returning None for a required numeric field is rejected."""

    @pytest.mark.parametrize("field_name", [
        "temperature_2m",
        "relativehumidity_2m",
        "windspeed_10m",
        "precipitation",
        "shortwave_radiation",
    ])
    def test_none_required_value_produces_unavailable(self, field_name: str) -> None:
        raw = _make_om_response()
        raw["hourly"][field_name][0] = None
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.UNAVAILABLE
        assert "None" in (fc.error_detail or "") or "fabricate" in (fc.error_detail or "")

    def test_none_et0_is_acceptable(self) -> None:
        """et0 is optional — None is a valid provider value."""
        raw = _make_om_response()
        raw["hourly"]["et0_fao_evapotranspiration"] = [None] * 24
        fc = _parse_provider_response(raw, issued_at=_ISSUED_AT)
        assert fc.status == ForecastStatus.AVAILABLE
        assert fc.hourly_slots[0].et0_mm is None


# ---------------------------------------------------------------------------
# 9 + 10. Network/provider failure → explicit UNAVAILABLE; no stale values
# ---------------------------------------------------------------------------


class TestNetworkFailure:
    """
    fetch_forecast() handles network errors and returns UNAVAILABLE explicitly.

    Uses unittest.mock to avoid any real HTTP calls.
    """

    @pytest.mark.asyncio
    async def test_timeout_returns_unavailable(self) -> None:
        import httpx
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("timeout"))
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        assert fc.status == ForecastStatus.UNAVAILABLE
        assert "timed out" in (fc.error_detail or "").lower()

    @pytest.mark.asyncio
    async def test_network_error_returns_unavailable(self) -> None:
        import httpx
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        assert fc.status == ForecastStatus.UNAVAILABLE
        assert fc.hourly_slots == []
        assert fc.aggregates is None

    @pytest.mark.asyncio
    async def test_http_503_returns_unavailable(self) -> None:
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_response = MagicMock()
            mock_response.status_code = 503
            mock_response.text = "Service Unavailable"

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        assert fc.status == ForecastStatus.UNAVAILABLE
        assert "503" in (fc.error_detail or "")

    @pytest.mark.asyncio
    async def test_http_429_returns_unavailable(self) -> None:
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_response = MagicMock()
            mock_response.status_code = 429
            mock_response.text = "Too Many Requests"

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        assert fc.status == ForecastStatus.UNAVAILABLE

    @pytest.mark.asyncio
    async def test_invalid_json_returns_unavailable(self) -> None:
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json = MagicMock(side_effect=json.JSONDecodeError("bad", "", 0))
            mock_response.text = "not-json"

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        assert fc.status == ForecastStatus.UNAVAILABLE
        assert fc.hourly_slots == []

    @pytest.mark.asyncio
    async def test_no_stale_fallback_values_on_failure(self) -> None:
        """On failure, no numeric forecast data is invented or returned."""
        import httpx
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("timeout"))
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        # Must have NO fabricated slots and NO fabricated aggregates
        assert fc.hourly_slots == []
        assert fc.aggregates is None
        assert fc.latitude is None
        assert fc.longitude is None


# ---------------------------------------------------------------------------
# 11. Successful async fetch integration (fixture response injected)
# ---------------------------------------------------------------------------


class TestSuccessfulFetch:
    """fetch_forecast() returns AVAILABLE when the provider responds correctly."""

    @pytest.mark.asyncio
    async def test_successful_fetch_returns_available(self) -> None:
        raw = _make_om_response()
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json = MagicMock(return_value=raw)

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        assert fc.status == ForecastStatus.AVAILABLE
        assert len(fc.hourly_slots) == 24
        assert fc.aggregates is not None

    @pytest.mark.asyncio
    async def test_successful_fetch_canonical_units(self) -> None:
        raw = _make_om_response(windspeed_kmh=36.0, shortwave_wm2=500.0)
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json = MagicMock(return_value=raw)

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        # 36 km/h → 10.0 m/s
        assert fc.hourly_slots[0].wind_speed_mps == pytest.approx(10.0)
        # 500 W/m2 → 1.8 MJ/m2
        assert fc.hourly_slots[0].radiation_mj_m2 == pytest.approx(1.8)

    @pytest.mark.asyncio
    async def test_no_provider_fields_in_canonical_output(self) -> None:
        """Canonical slots must not contain Open-Meteo field names."""
        import dataclasses
        raw = _make_om_response()
        with patch("app.adapters.weather_openmeteo.httpx.AsyncClient") as mock_cls:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json = MagicMock(return_value=raw)

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_client

            req = ForecastRequest(latitude=12.97, longitude=77.59)
            fc = await fetch_forecast(req)

        forbidden = {
            "temperature_2m", "relativehumidity_2m", "windspeed_10m",
            "shortwave_radiation", "et0_fao_evapotranspiration",
            "precipitation_sum", "weathercode",
        }
        slot_fields = {f.name for f in dataclasses.fields(fc.hourly_slots[0])}
        leaked = forbidden & slot_fields
        assert not leaked, f"Provider fields leaked into canonical slot: {leaked}"
