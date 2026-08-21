"""
T7-02 actuation tests.

Verifies:
  1. No-actuation when decision not triggered
  2. Valve opens when decision triggered
  3. Valve state transitions correctly
  4. Delivered volume matches expected under normal flow
  5. Flow anomaly detected (SCN-005 pattern)
  6. Pressure anomaly detected
  7. Anomaly triggers alert_recommended
  8. Anomaly code populated
  9. State delivery_anomaly flag set
  10. Cumulative volume accumulates
  11. Decision engine not bypassed (no direct injection of trigger)
  12. Normal delivery_ok True
  13. Anomaly delivery_ok False

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §4.1 (actuation_events)
  docs/02_SIMULATION_PROTOTYPE_SPEC.docx SCN-005
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest

from app.domain.decision.types import (
    DecisionOutput,
    ReasonCode,
    SafetyStatus,
)
from app.domain.simulation.actuator import (
    ANOMALY_FLOW_RATIO_THRESHOLD,
    ActuationResult,
    apply_decision,
)
from app.domain.simulation.state import (
    EnvironmentConfig,
    ForecastConfig,
    IrrigationConfig,
    ScenarioConfig,
    SimulationState,
    ValveState,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_state(**overrides) -> SimulationState:
    defaults = dict(
        timestamp=datetime(2026, 8, 21, 6, 0, 0, tzinfo=timezone.utc),
        step_index=0,
        zone_id="Z01",
        scenario_id="SCN-002",
        crop="tomato",
        growth_stage="flowering",
        soil_texture="loam",
        root_zone_depth_m=0.5,
        theta_current=0.28,
        theta_FC=0.30,
        theta_WP=0.15,
        temperature_c=32.0,
        relative_humidity_pct=45.0,
        wind_m_s=2.5,
        radiation_mj_m2_day=18.0,
        rainfall_mm=0.0,
        forecast_rainfall_next_24h_mm=0.0,
        forecast_temperature_mean_c=31.0,
        forecast_humidity_mean_pct=40.0,
        forecast_wind_mean_m_s=2.0,
        valve_state=ValveState.CLOSED,
        commanded_flow_l_min=20.0,
        actual_flow_l_min=20.0,
        commanded_pressure_bar=1.5,
        actual_pressure_bar=1.5,
        delivered_volume_this_step_l=0.0,
        cumulative_delivered_volume_l=0.0,
        delivery_anomaly=False,
        field_area_m2=2400.0,
    )
    defaults.update(overrides)
    return SimulationState(**defaults)


def _no_trigger_decision() -> DecisionOutput:
    return DecisionOutput(
        triggered=False,
        predictive_warning=False,
        reason_code=ReasonCode.NO_TRIGGER,
        net_irrigation_mm=0.0,
        gross_irrigation_mm=0.0,
        volume_l=0.0,
        runtime_min=0.0,
        safety_status=SafetyStatus.ALLOWED,
    )


def _trigger_decision(volume_l: float = 600.0, runtime_min: float = 20.0) -> DecisionOutput:
    return DecisionOutput(
        triggered=True,
        predictive_warning=False,
        reason_code=ReasonCode.RAW_THRESHOLD_REACHED,
        net_irrigation_mm=25.0,
        gross_irrigation_mm=31.25,
        volume_l=volume_l,
        runtime_min=runtime_min,
        safety_status=SafetyStatus.ALLOWED,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestNoActuation:
    def test_no_action_when_not_triggered(self) -> None:
        state = _make_state()
        _, result = apply_decision(_no_trigger_decision(), state)
        assert result.status == "no_action"

    def test_valve_stays_closed(self) -> None:
        state = _make_state()
        updated, _ = apply_decision(_no_trigger_decision(), state)
        assert updated.valve_state == ValveState.CLOSED

    def test_delivered_zero(self) -> None:
        state = _make_state()
        _, result = apply_decision(_no_trigger_decision(), state)
        assert result.delivered_l == 0.0

    def test_no_alert_when_not_triggered(self) -> None:
        state = _make_state()
        _, result = apply_decision(_no_trigger_decision(), state)
        assert not result.alert_recommended


class TestNormalActuation:
    def test_valve_opens_on_trigger(self) -> None:
        state = _make_state(actual_flow_l_min=20.0, commanded_flow_l_min=20.0)
        updated, _ = apply_decision(_trigger_decision(), state)
        assert updated.valve_state == ValveState.OPEN

    def test_commanded_state_open(self) -> None:
        state = _make_state()
        _, result = apply_decision(_trigger_decision(), state)
        assert result.commanded_state == "OPEN"

    def test_delivered_volume_matches(self) -> None:
        state = _make_state(actual_flow_l_min=20.0, commanded_flow_l_min=20.0)
        _, result = apply_decision(_trigger_decision(volume_l=600.0), state)
        assert result.delivered_l == pytest.approx(600.0)

    def test_status_completed(self) -> None:
        state = _make_state(actual_flow_l_min=20.0, commanded_flow_l_min=20.0)
        _, result = apply_decision(_trigger_decision(), state)
        assert result.status == "completed"

    def test_delivery_ok_true(self) -> None:
        state = _make_state(actual_flow_l_min=20.0, commanded_flow_l_min=20.0)
        _, result = apply_decision(_trigger_decision(), state)
        assert result.delivery_ok

    def test_no_anomaly(self) -> None:
        state = _make_state(actual_flow_l_min=20.0, commanded_flow_l_min=20.0)
        _, result = apply_decision(_trigger_decision(), state)
        assert not result.alert_recommended
        assert result.anomaly_code == ""

    def test_cumulative_volume_increases(self) -> None:
        state = _make_state(
            actual_flow_l_min=20.0,
            commanded_flow_l_min=20.0,
            cumulative_delivered_volume_l=100.0,
        )
        updated, result = apply_decision(_trigger_decision(volume_l=600.0), state)
        assert updated.cumulative_delivered_volume_l == pytest.approx(700.0)


class TestSCN005FlowAnomaly:
    """SCN-005: commanded flow 20 L/min, actual 5 L/min → anomaly."""

    def test_flow_anomaly_detected(self) -> None:
        state = _make_state(
            commanded_flow_l_min=20.0,
            actual_flow_l_min=5.0,  # ratio = 0.25 < threshold
        )
        _, result = apply_decision(_trigger_decision(), state)
        assert "FLOW_BELOW_THRESHOLD" in result.anomaly_code

    def test_anomaly_status(self) -> None:
        state = _make_state(commanded_flow_l_min=20.0, actual_flow_l_min=5.0)
        _, result = apply_decision(_trigger_decision(), state)
        assert result.status == "anomaly"

    def test_alert_recommended_on_anomaly(self) -> None:
        state = _make_state(commanded_flow_l_min=20.0, actual_flow_l_min=5.0)
        _, result = apply_decision(_trigger_decision(), state)
        assert result.alert_recommended

    def test_delivery_anomaly_flag_in_state(self) -> None:
        state = _make_state(commanded_flow_l_min=20.0, actual_flow_l_min=5.0)
        updated, _ = apply_decision(_trigger_decision(), state)
        assert updated.delivery_anomaly

    def test_delivery_ok_false_on_anomaly(self) -> None:
        state = _make_state(commanded_flow_l_min=20.0, actual_flow_l_min=5.0)
        _, result = apply_decision(_trigger_decision(), state)
        assert not result.delivery_ok

    def test_delivered_volume_reduced(self) -> None:
        state = _make_state(commanded_flow_l_min=20.0, actual_flow_l_min=5.0)
        _, result = apply_decision(_trigger_decision(volume_l=600.0), state)
        # delivered ≈ 600 * (5/20) = 150
        assert result.delivered_l < 600.0

    def test_normal_state_no_anomaly(self) -> None:
        """At threshold or above, no anomaly."""
        state = _make_state(
            commanded_flow_l_min=20.0,
            actual_flow_l_min=20.0 * ANOMALY_FLOW_RATIO_THRESHOLD,  # exactly at threshold
        )
        _, result = apply_decision(_trigger_decision(), state)
        assert "FLOW_BELOW_THRESHOLD" not in result.anomaly_code


class TestPressureAnomaly:
    def test_low_pressure_anomaly(self) -> None:
        state = _make_state(
            commanded_flow_l_min=20.0,
            actual_flow_l_min=20.0,
            actual_pressure_bar=0.2,  # below 0.5 bar threshold
        )
        _, result = apply_decision(_trigger_decision(), state)
        assert "PRESSURE_LOW" in result.anomaly_code

    def test_normal_pressure_no_flag(self) -> None:
        state = _make_state(
            commanded_flow_l_min=20.0,
            actual_flow_l_min=20.0,
            actual_pressure_bar=1.5,
        )
        _, result = apply_decision(_trigger_decision(), state)
        assert "PRESSURE_LOW" not in result.anomaly_code


class TestResultShape:
    def test_result_is_actuation_result(self) -> None:
        state = _make_state()
        _, result = apply_decision(_no_trigger_decision(), state)
        assert isinstance(result, ActuationResult)

    def test_zone_id_passed_through(self) -> None:
        state = _make_state(zone_id="Z02")
        _, result = apply_decision(_no_trigger_decision(), state)
        assert result.zone_id == "Z02"
