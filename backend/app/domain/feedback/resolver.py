"""
Feedback resolver — T7-03.

Joins the actual observed root-zone moisture at t+24h to a previously
logged PredictionLog, producing a FeedbackRecord with error metrics.

RULES (docs/07_FEEDBACK_SPEC.docx §4)
--------------------------------------
- Only UNRESOLVED predictions can be resolved.
- Resolving an already-resolved prediction raises an error.
- Error = actual - predicted (signed; positive = model under-predicted).
- abs_error = |error|
- squared_error = error²
- No model mutation here. No online retraining.

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §4.2 (feedback_records table)
  docs/07_FEEDBACK_SPEC.docx §5 (feedback log schema)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from app.domain.feedback.logger import PredictionLog


# ---------------------------------------------------------------------------
# Resolved feedback record
# ---------------------------------------------------------------------------


@dataclass
class FeedbackRecord:
    """
    Resolved feedback entry — one-to-one with a PredictionLog.

    Maps directly to the feedback_records table columns
    (docs/04_BACKEND_SCHEMA.docx §4.2).
    """

    feedback_id: str
    """prediction_id of the linked PredictionLog."""

    prediction_id: str
    """FK → PredictionLog.prediction_id."""

    zone_id: str
    target_time: datetime

    predicted: float
    """final_prediction from PredictionLog (m³/m³)."""

    actual: float
    """Observed/simulated root-zone moisture at target_time (m³/m³)."""

    error: float
    """actual - predicted (signed, m³/m³)."""

    abs_error: float
    """| actual - predicted | (m³/m³)."""

    squared_error: float
    """(actual - predicted)² (m³/m³)²."""

    source: str
    """'simulation' or 'real_field'."""

    evaluated_at: datetime
    """UTC timestamp when the outcome was recorded."""


class AlreadyResolvedException(Exception):
    """Raised when attempting to resolve an already-resolved PredictionLog."""


def resolve(
    log: PredictionLog,
    actual_moisture: float,
    evaluated_at: Optional[datetime] = None,
) -> tuple[PredictionLog, FeedbackRecord]:
    """
    Resolve a PredictionLog by recording the actual outcome.

    Args:
        log             : An unresolved PredictionLog.
        actual_moisture : Actual root-zone moisture at target_time (m³/m³).
        evaluated_at    : UTC now if not provided.

    Returns:
        (resolved_log, feedback_record) — resolved_log has resolved=True.

    Raises:
        AlreadyResolvedException : If log.resolved is already True.
        ValueError               : If actual_moisture is not finite or is
                                   physically impossible (< 0 or > 1).
    """
    if log.resolved:
        raise AlreadyResolvedException(
            f"Prediction {log.prediction_id} is already resolved."
        )

    # Basic physical bounds check (AGENTS.md §23)
    if not (0.0 <= actual_moisture <= 1.0):
        raise ValueError(
            f"actual_moisture={actual_moisture:.4f} is outside physical range [0, 1]."
        )

    if evaluated_at is None:
        evaluated_at = datetime.now(tz=timezone.utc)

    error = actual_moisture - log.final_prediction
    abs_error = abs(error)
    squared_error = error ** 2

    # Mark the log as resolved (create a new instance since it may be frozen)
    import dataclasses
    resolved_log = dataclasses.replace(log, resolved=True)

    record = FeedbackRecord(
        feedback_id=log.prediction_id,
        prediction_id=log.prediction_id,
        zone_id=log.zone_id,
        target_time=log.target_time,
        predicted=log.final_prediction,
        actual=actual_moisture,
        error=error,
        abs_error=abs_error,
        squared_error=squared_error,
        source=log.source,
        evaluated_at=evaluated_at,
    )

    return resolved_log, record
