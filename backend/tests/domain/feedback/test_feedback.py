"""
T7-03 feedback logging tests.

Verifies:
  - PredictionLog.create() produces valid records
  - prediction_id is unique per call
  - final_prediction = physics_prediction + predicted_residual
  - unresolved log has resolved=False
  - resolve() correctly links actual outcome and computes error metrics
  - error = actual - predicted (signed)
  - abs_error and squared_error are correct
  - resolving an already-resolved record raises AlreadyResolvedException
  - impossible actual_moisture raises ValueError (physical bounds)
  - rolling metrics require non-empty resolved records
  - unresolved records must NOT contribute to rolling metrics
  - rolling MAE/RMSE/bias/R2 are mathematically correct
  - source label follows AGENTS.md §22 (no false accuracy claims)
  - simulation source → "Simulation Validation" label
  - real_field source → "Field Validation" label
  - mixed sources → "Mixed Validation" label

Source of truth:
  docs/07_FEEDBACK_SPEC.docx §2, §5, §6
  docs/04_BACKEND_SCHEMA.docx §4.2
  AGENTS.md §10, §22
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from app.domain.feedback.logger import PredictionLog
from app.domain.feedback.resolver import (
    AlreadyResolvedException,
    FeedbackRecord,
    resolve,
)
from app.domain.feedback.metrics import RollingMetrics, compute_rolling_metrics


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 8, 21, 6, 0, 0, tzinfo=timezone.utc)
_TARGET = _NOW + timedelta(hours=24)


def _make_log(**overrides) -> PredictionLog:
    defaults = dict(
        zone_id="Z01",
        target_time=_TARGET,
        model_version="v1.0.test",
        physics_prediction=0.240,
        predicted_residual=0.006,
        feature_snapshot={"depletion_mm": 25.0, "theta_rz": 0.265},
        source="simulation",
        quality="ok",
        created_at=_NOW,
    )
    defaults.update(overrides)
    return PredictionLog.create(**defaults)


# ---------------------------------------------------------------------------
# T7-03 A — Prediction log creation
# ---------------------------------------------------------------------------


class TestPredictionLogCreation:
    def test_creates_valid_record(self) -> None:
        log = _make_log()
        assert isinstance(log, PredictionLog)

    def test_prediction_id_is_string(self) -> None:
        log = _make_log()
        assert isinstance(log.prediction_id, str)
        assert len(log.prediction_id) > 0

    def test_unique_ids_per_call(self) -> None:
        id1 = _make_log().prediction_id
        id2 = _make_log().prediction_id
        assert id1 != id2

    def test_final_prediction_is_sum(self) -> None:
        log = _make_log(physics_prediction=0.240, predicted_residual=0.006)
        assert log.final_prediction == pytest.approx(0.246)

    def test_final_prediction_negative_residual(self) -> None:
        log = _make_log(physics_prediction=0.250, predicted_residual=-0.010)
        assert log.final_prediction == pytest.approx(0.240)

    def test_unresolved_by_default(self) -> None:
        log = _make_log()
        assert log.resolved is False

    def test_zone_id_stored(self) -> None:
        log = _make_log(zone_id="Z02")
        assert log.zone_id == "Z02"

    def test_target_time_stored(self) -> None:
        log = _make_log()
        assert log.target_time == _TARGET

    def test_model_version_stored(self) -> None:
        log = _make_log(model_version="v1.0.test")
        assert log.model_version == "v1.0.test"

    def test_source_stored(self) -> None:
        log = _make_log(source="simulation")
        assert log.source == "simulation"

    def test_feature_snapshot_stored(self) -> None:
        snap = {"depletion_mm": 30.0}
        log = _make_log(feature_snapshot=snap)
        assert log.feature_snapshot["depletion_mm"] == 30.0

    def test_created_at_defaults_to_now(self) -> None:
        log = PredictionLog.create(
            zone_id="Z01",
            target_time=_TARGET,
            model_version="v1",
            physics_prediction=0.24,
            predicted_residual=0.0,
            feature_snapshot={},
        )
        assert log.created_at is not None
        # Should be very recent
        now = datetime.now(tz=timezone.utc)
        delta = abs((now - log.created_at).total_seconds())
        assert delta < 5.0


# ---------------------------------------------------------------------------
# T7-03 B — Resolution (outcome linkage)
# ---------------------------------------------------------------------------


class TestResolution:
    def test_resolve_returns_tuple(self) -> None:
        log = _make_log()
        resolved_log, record = resolve(log, actual_moisture=0.250)
        assert isinstance(resolved_log, PredictionLog)
        assert isinstance(record, FeedbackRecord)

    def test_resolved_flag_becomes_true(self) -> None:
        log = _make_log()
        resolved_log, _ = resolve(log, actual_moisture=0.250)
        assert resolved_log.resolved is True

    def test_original_log_unmodified(self) -> None:
        """resolve() must not mutate the input log."""
        log = _make_log()
        resolve(log, actual_moisture=0.250)
        assert log.resolved is False

    def test_prediction_id_linked(self) -> None:
        log = _make_log()
        _, record = resolve(log, actual_moisture=0.250)
        assert record.prediction_id == log.prediction_id

    def test_error_calculation_positive(self) -> None:
        log = _make_log(physics_prediction=0.240, predicted_residual=0.006)
        # final = 0.246, actual = 0.250 → error = 0.004
        _, record = resolve(log, actual_moisture=0.250)
        assert record.error == pytest.approx(0.004)

    def test_error_calculation_negative(self) -> None:
        log = _make_log(physics_prediction=0.240, predicted_residual=0.006)
        # final = 0.246, actual = 0.230 → error = -0.016
        _, record = resolve(log, actual_moisture=0.230)
        assert record.error == pytest.approx(-0.016)

    def test_abs_error(self) -> None:
        log = _make_log(physics_prediction=0.240, predicted_residual=0.006)
        _, record = resolve(log, actual_moisture=0.230)
        assert record.abs_error == pytest.approx(0.016)

    def test_squared_error(self) -> None:
        log = _make_log(physics_prediction=0.240, predicted_residual=0.006)
        _, record = resolve(log, actual_moisture=0.230)
        assert record.squared_error == pytest.approx(0.016 ** 2)

    def test_source_preserved(self) -> None:
        log = _make_log(source="simulation")
        _, record = resolve(log, actual_moisture=0.250)
        assert record.source == "simulation"

    def test_zone_id_preserved(self) -> None:
        log = _make_log(zone_id="Z03")
        _, record = resolve(log, actual_moisture=0.250)
        assert record.zone_id == "Z03"

    def test_evaluated_at_defaults(self) -> None:
        log = _make_log()
        _, record = resolve(log, actual_moisture=0.250)
        now = datetime.now(tz=timezone.utc)
        assert abs((now - record.evaluated_at).total_seconds()) < 5.0

    def test_evaluated_at_explicit(self) -> None:
        log = _make_log()
        ev = datetime(2026, 8, 22, 6, 0, 0, tzinfo=timezone.utc)
        _, record = resolve(log, actual_moisture=0.250, evaluated_at=ev)
        assert record.evaluated_at == ev


# ---------------------------------------------------------------------------
# T7-03 C — Duplicate resolution protection
# ---------------------------------------------------------------------------


class TestDuplicateProtection:
    def test_double_resolve_raises(self) -> None:
        log = _make_log()
        resolved_log, _ = resolve(log, actual_moisture=0.250)
        with pytest.raises(AlreadyResolvedException):
            resolve(resolved_log, actual_moisture=0.260)

    def test_already_resolved_message_has_id(self) -> None:
        log = _make_log()
        resolved_log, _ = resolve(log, actual_moisture=0.250)
        with pytest.raises(AlreadyResolvedException) as exc:
            resolve(resolved_log, actual_moisture=0.260)
        assert log.prediction_id in str(exc.value)


# ---------------------------------------------------------------------------
# T7-03 D — Physical bounds on actual moisture
# ---------------------------------------------------------------------------


class TestPhysicalBounds:
    def test_negative_moisture_rejected(self) -> None:
        log = _make_log()
        with pytest.raises(ValueError):
            resolve(log, actual_moisture=-0.01)

    def test_greater_than_one_rejected(self) -> None:
        log = _make_log()
        with pytest.raises(ValueError):
            resolve(log, actual_moisture=1.01)

    def test_zero_moisture_accepted(self) -> None:
        log = _make_log()
        _, record = resolve(log, actual_moisture=0.0)
        assert record.actual == 0.0

    def test_one_moisture_accepted(self) -> None:
        log = _make_log()
        _, record = resolve(log, actual_moisture=1.0)
        assert record.actual == 1.0


# ---------------------------------------------------------------------------
# T7-03 E — Rolling metrics (only resolved records)
# ---------------------------------------------------------------------------


def _make_record(predicted: float, actual: float, source: str = "simulation") -> FeedbackRecord:
    """Helper: build a resolved FeedbackRecord directly."""
    error = actual - predicted
    return FeedbackRecord(
        feedback_id="fb-test",
        prediction_id="pred-test",
        zone_id="Z01",
        target_time=_TARGET,
        predicted=predicted,
        actual=actual,
        error=error,
        abs_error=abs(error),
        squared_error=error ** 2,
        source=source,
        evaluated_at=_NOW,
    )


class TestRollingMetrics:
    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_rolling_metrics([])

    def test_single_record(self) -> None:
        rec = _make_record(0.240, 0.250)
        m = compute_rolling_metrics([rec])
        assert m.count == 1
        assert m.mae == pytest.approx(0.010)

    def test_mae_correct(self) -> None:
        records = [
            _make_record(0.240, 0.250),   # abs_error = 0.010
            _make_record(0.250, 0.230),   # abs_error = 0.020
        ]
        m = compute_rolling_metrics(records)
        assert m.mae == pytest.approx(0.015)

    def test_rmse_correct(self) -> None:
        records = [
            _make_record(0.240, 0.250),   # sq = 0.0001
            _make_record(0.250, 0.230),   # sq = 0.0004
        ]
        m = compute_rolling_metrics(records)
        expected_rmse = math.sqrt((0.0001 + 0.0004) / 2)
        assert m.rmse == pytest.approx(expected_rmse)

    def test_bias_signed(self) -> None:
        records = [
            _make_record(0.240, 0.250),  # error = +0.010
            _make_record(0.250, 0.230),  # error = -0.020
        ]
        m = compute_rolling_metrics(records)
        assert m.bias == pytest.approx(-0.005)  # mean of +0.01, -0.02

    def test_r2_none_for_single(self) -> None:
        rec = _make_record(0.240, 0.250)
        m = compute_rolling_metrics([rec])
        assert m.r2 is None

    def test_r2_computed_for_two(self) -> None:
        records = [
            _make_record(0.240, 0.250),
            _make_record(0.250, 0.260),
        ]
        m = compute_rolling_metrics(records)
        assert m.r2 is not None

    def test_simulation_label(self) -> None:
        rec = _make_record(0.240, 0.250, source="simulation")
        m = compute_rolling_metrics([rec])
        assert m.source == "simulation"
        assert "Simulation" in m.label

    def test_real_field_label(self) -> None:
        rec = _make_record(0.240, 0.250, source="real_field")
        m = compute_rolling_metrics([rec])
        assert "Field" in m.label

    def test_mixed_source_label(self) -> None:
        records = [
            _make_record(0.240, 0.250, source="simulation"),
            _make_record(0.240, 0.250, source="real_field"),
        ]
        m = compute_rolling_metrics(records)
        assert m.source == "mixed"
        assert "Mixed" in m.label

    def test_count_correct(self) -> None:
        records = [_make_record(0.24, 0.25) for _ in range(10)]
        m = compute_rolling_metrics(records)
        assert m.count == 10


class TestUnresolvedExclusion:
    """Verify unresolved predictions cannot pollute metrics."""

    def test_unresolved_log_not_a_feedback_record(self) -> None:
        """
        PredictionLog and FeedbackRecord are different types.
        The API requires callers to pass FeedbackRecord (from resolve()).
        An unresolved PredictionLog is not a FeedbackRecord.
        """
        log = _make_log()
        assert not isinstance(log, FeedbackRecord)

    def test_compute_metrics_rejects_non_feedback_record(self) -> None:
        """compute_rolling_metrics only works on FeedbackRecord, not PredictionLog."""
        log = _make_log()
        with pytest.raises((TypeError, AttributeError)):
            compute_rolling_metrics([log])  # type: ignore

    def test_resolve_produces_feedback_record(self) -> None:
        """Only resolving produces a FeedbackRecord that can enter metrics."""
        log = _make_log()
        _, record = resolve(log, actual_moisture=0.250)
        m = compute_rolling_metrics([record])
        assert m.count == 1
