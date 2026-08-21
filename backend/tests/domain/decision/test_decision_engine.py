"""
T7-01 decision engine tests.

Verifies:
  1. No-irrigation case (depletion < RAW)
  2. Irrigation required (depletion >= RAW)
  3. Boundary: depletion == RAW exactly triggers
  4. Predictive warning when corrected forecast < critical_moisture
  5. Warning without current trigger
  6. Manual override triggers irrigation
  7. Safety gate blocks negative volume
  8. Safety gate blocks bad efficiency
  9. Safety gate blocks inverted theta_fc/theta_wp
  10. Deterministic output (same input → same output)
  11. XGBoost never directly sets triggered via corrected_theta_24h alone
  12. Runtime calculation correctness
  13. Runtime capped at _MAX_RUNTIME_MIN
  14. Degraded mode when model unavailable but trigger fires
  15. No actuator object referenced

Source of truth:
  AGENTS.md §7 (Layer 2 rules — XGBoost never directly opens valve)
  docs/05_LAYER1_SPEC.docx §4 (Dr >= RAW trigger)
"""

from __future__ import annotations

import pytest

from app.domain.decision.engine import evaluate_decision, _MAX_RUNTIME_MIN
from app.domain.decision.types import (
    DecisionInput,
    DecisionOutput,
    ReasonCode,
    SafetyStatus,
)


# ---------------------------------------------------------------------------
# Shared factory
# ---------------------------------------------------------------------------

def _make_input(**overrides) -> DecisionInput:
    """Return a valid DecisionInput with sensible defaults."""
    defaults = dict(
        zone_id="Z01",
        theta_rz=0.28,
        depletion_mm=20.0,    # below raw_mm=40 by default → no trigger
        raw_mm=40.0,
        net_irrigation_mm=30.0,
        gross_irrigation_mm=37.5,
        volume_l=900.0,
        expected_flow_l_min=30.0,
        area_m2=2400.0,
        irrigation_efficiency=0.8,
        physics_theta_24h=0.27,
        theta_wp=0.12,
        theta_fc=0.36,
        critical_moisture=0.20,
        corrected_theta_24h=None,
        manual_override=0,
        model_available=True,
    )
    defaults.update(overrides)
    return DecisionInput(**defaults)


# ---------------------------------------------------------------------------
# T7-01 Tests
# ---------------------------------------------------------------------------


class TestNoIrrigation:
    def test_no_trigger_below_raw(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=15.0, raw_mm=40.0))
        assert not out.triggered

    def test_reason_no_trigger(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=15.0, raw_mm=40.0))
        assert out.reason_code == ReasonCode.NO_TRIGGER

    def test_no_irrigation_volume_zero(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=15.0, raw_mm=40.0))
        assert out.volume_l == 0.0
        assert out.runtime_min == 0.0
        assert out.net_irrigation_mm == 0.0

    def test_safety_allowed_when_no_trigger(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=15.0, raw_mm=40.0))
        assert out.safety_status == SafetyStatus.ALLOWED


class TestIrrigationRequired:
    def test_trigger_at_raw(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=40.0, raw_mm=40.0))
        assert out.triggered

    def test_trigger_above_raw(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=55.0, raw_mm=40.0))
        assert out.triggered

    def test_reason_raw_threshold(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert out.reason_code == ReasonCode.RAW_THRESHOLD_REACHED

    def test_volume_positive(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert out.volume_l > 0.0

    def test_runtime_positive(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert out.runtime_min > 0.0

    def test_runtime_calculation(self) -> None:
        # runtime_min = volume_l / flow_l_min
        out = evaluate_decision(_make_input(
            depletion_mm=50.0, raw_mm=40.0,
            volume_l=300.0, expected_flow_l_min=30.0
        ))
        assert out.runtime_min == pytest.approx(10.0)

    def test_net_gross_positive(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert out.net_irrigation_mm > 0.0
        assert out.gross_irrigation_mm > 0.0


class TestBoundary:
    def test_exactly_at_raw_triggers(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=40.0, raw_mm=40.0))
        assert out.triggered

    def test_one_below_raw_no_trigger(self) -> None:
        out = evaluate_decision(_make_input(depletion_mm=39.99, raw_mm=40.0))
        assert not out.triggered


class TestPredictiveWarning:
    def test_warning_when_corrected_below_critical(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=10.0, raw_mm=40.0,
            corrected_theta_24h=0.18, critical_moisture=0.20,
        ))
        assert out.predictive_warning

    def test_warning_reason_predicted_depletion(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=10.0, raw_mm=40.0,
            corrected_theta_24h=0.18, critical_moisture=0.20,
        ))
        assert out.reason_code == ReasonCode.PREDICTED_DEPLETION

    def test_warning_does_not_trigger_irrigation(self) -> None:
        """XGBoost warning alone must NOT open the valve."""
        out = evaluate_decision(_make_input(
            depletion_mm=10.0, raw_mm=40.0,  # not at threshold
            corrected_theta_24h=0.18, critical_moisture=0.20,
        ))
        assert not out.triggered
        assert out.volume_l == 0.0

    def test_no_warning_when_corrected_above_critical(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=10.0, raw_mm=40.0,
            corrected_theta_24h=0.25, critical_moisture=0.20,
        ))
        assert not out.predictive_warning

    def test_corrected_used_flag(self) -> None:
        out = evaluate_decision(_make_input(corrected_theta_24h=0.25))
        assert out.corrected_used

    def test_corrected_none_not_used(self) -> None:
        out = evaluate_decision(_make_input(corrected_theta_24h=None))
        assert not out.corrected_used

    def test_trigger_plus_warning_both_set(self) -> None:
        """When current trigger fires AND corrected is below critical."""
        out = evaluate_decision(_make_input(
            depletion_mm=50.0, raw_mm=40.0,
            corrected_theta_24h=0.18, critical_moisture=0.20,
        ))
        assert out.triggered
        assert out.predictive_warning


class TestManualOverride:
    def test_manual_override_triggers_when_not_at_threshold(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=5.0, raw_mm=40.0,
            manual_override=1
        ))
        assert out.triggered

    def test_manual_override_reason(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=5.0, raw_mm=40.0,
            manual_override=1
        ))
        assert out.reason_code == ReasonCode.MANUAL_OVERRIDE

    def test_no_override_when_zero(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=5.0, raw_mm=40.0,
            manual_override=0
        ))
        assert not out.triggered


class TestSafetyGate:
    def test_negative_volume_blocked(self) -> None:
        out = evaluate_decision(_make_input(volume_l=-10.0, depletion_mm=50.0))
        assert out.safety_status == SafetyStatus.BLOCKED
        assert not out.triggered

    def test_negative_net_mm_blocked(self) -> None:
        out = evaluate_decision(_make_input(net_irrigation_mm=-5.0, depletion_mm=50.0))
        assert out.safety_status == SafetyStatus.BLOCKED

    def test_zero_raw_blocked(self) -> None:
        out = evaluate_decision(_make_input(raw_mm=0.0))
        assert out.safety_status == SafetyStatus.BLOCKED

    def test_bad_efficiency_blocked(self) -> None:
        out = evaluate_decision(_make_input(irrigation_efficiency=0.0))
        assert out.safety_status == SafetyStatus.BLOCKED

    def test_inverted_wp_fc_blocked(self) -> None:
        out = evaluate_decision(_make_input(theta_wp=0.38, theta_fc=0.36))
        assert out.safety_status == SafetyStatus.BLOCKED

    def test_safety_blocked_reason(self) -> None:
        out = evaluate_decision(_make_input(raw_mm=0.0))
        assert out.reason_code == ReasonCode.SAFETY_BLOCKED


class TestDeterminism:
    def test_same_input_same_output(self) -> None:
        inp = _make_input(depletion_mm=50.0, raw_mm=40.0)
        out1 = evaluate_decision(inp)
        out2 = evaluate_decision(inp)
        assert out1 == out2

    def test_different_depletion_different_output(self) -> None:
        no_trig = evaluate_decision(_make_input(depletion_mm=10.0, raw_mm=40.0))
        trig = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert no_trig.triggered != trig.triggered


class TestRuntimeCap:
    def test_runtime_capped(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=50.0, raw_mm=40.0,
            volume_l=100_000.0,  # very large
            expected_flow_l_min=1.0,
        ))
        assert out.runtime_min <= _MAX_RUNTIME_MIN

    def test_low_flow_runtime_zero(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=50.0, raw_mm=40.0,
            expected_flow_l_min=0.001,  # below minimum
        ))
        assert out.runtime_min == 0.0


class TestDegradedMode:
    def test_degraded_when_model_unavailable(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=50.0, raw_mm=40.0,
            model_available=False,
        ))
        # Still triggered — Layer 1 is authoritative
        assert out.triggered
        assert out.safety_status == SafetyStatus.DEGRADED

    def test_not_degraded_when_model_available(self) -> None:
        out = evaluate_decision(_make_input(
            depletion_mm=50.0, raw_mm=40.0,
            model_available=True,
        ))
        assert out.safety_status == SafetyStatus.ALLOWED


class TestNoActuatorAccess:
    def test_output_is_dataclass(self) -> None:
        """Decision output is a pure data structure, not an actuator."""
        out = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert isinstance(out, DecisionOutput)

    def test_no_valve_attribute(self) -> None:
        """Output does not contain any actuator reference."""
        out = evaluate_decision(_make_input(depletion_mm=50.0, raw_mm=40.0))
        assert not hasattr(out, "valve")
        assert not hasattr(out, "actuator")
