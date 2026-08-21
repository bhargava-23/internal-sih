"""
Feedback logger — T7-03.

Creates an in-memory prediction log record before the actual outcome
is known. This is the first half of the V1 feedback loop.

LIFECYCLE
---------
1. At prediction time (t):
     log = PredictionLog.create(...)
     store log.prediction_id → await outcome at t+24h

2. At outcome time (t+24h):
     resolve(log, actual_moisture) → FeedbackRecord (with error metrics)

3. Periodically offline:
     collect resolved FeedbackRecords → retrain XGBoost

RULES (docs/07_FEEDBACK_SPEC.docx, AGENTS.md §10)
--------------------------------------------------
- No online retraining.
- No model mutation on every simulation tick.
- Unresolved predictions must not contribute to error metrics.
- One prediction → one linked outcome; no duplicate resolution.
- Data source label must be accurate (synthetic vs. real_field).

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §4.2 (feedback_records table)
  docs/07_FEEDBACK_SPEC.docx §2 (frozen V1 architecture)
  AGENTS.md §10 (Feedback V1 Rules)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# Prediction log (before outcome is known)
# ---------------------------------------------------------------------------


@dataclass
class PredictionLog:
    """
    Immutable-after-creation record for a single 24-hour prediction.

    Created at prediction time (t). Resolved later at t+24h when
    the actual root-zone moisture becomes available.

    Maps to the predictions table (docs/04_BACKEND_SCHEMA.docx §3.4)
    and the feedback_records table (§4.2).
    """

    prediction_id: str
    """Unique identifier for this prediction. UUID-based."""

    zone_id: str
    """Zone this prediction covers."""

    created_at: datetime
    """UTC timestamp when the prediction was made."""

    target_time: datetime
    """UTC timestamp this prediction is valid for (t+24h)."""

    model_version: str
    """XGBoost artifact version, or 'physics_only' if model unavailable."""

    physics_prediction: float
    """Layer 1 physics-forward predicted root-zone moisture at t+24h (m³/m³)."""

    predicted_residual: float
    """XGBoost residual correction (0.0 if model unavailable)."""

    final_prediction: float
    """physics_prediction + predicted_residual (m³/m³)."""

    feature_snapshot: dict
    """Exact feature values used for this inference (for traceability)."""

    source: str
    """'simulation' or 'real_field'."""

    quality: str
    """'ok', 'degraded', or 'physics_only'."""

    resolved: bool = False
    """True once the actual outcome has been recorded."""

    @classmethod
    def create(
        cls,
        zone_id: str,
        target_time: datetime,
        model_version: str,
        physics_prediction: float,
        predicted_residual: float,
        feature_snapshot: dict,
        source: str = "simulation",
        quality: str = "ok",
        created_at: Optional[datetime] = None,
    ) -> "PredictionLog":
        """
        Factory method — creates a new PredictionLog with a generated UUID.

        Args:
            zone_id          : Zone identifier.
            target_time      : When this prediction is for (t+24h).
            model_version    : XGBoost artifact version.
            physics_prediction: Layer 1 forecast (m³/m³).
            predicted_residual: XGBoost correction (m³/m³).
            feature_snapshot  : Dict of all feature values used.
            source           : 'simulation' or 'real_field'.
            quality          : 'ok' / 'degraded' / 'physics_only'.
            created_at       : UTC now if not provided.

        Returns:
            A new PredictionLog.
        """
        if created_at is None:
            created_at = datetime.now(tz=timezone.utc)
        return cls(
            prediction_id=str(uuid.uuid4()),
            zone_id=zone_id,
            created_at=created_at,
            target_time=target_time,
            model_version=model_version,
            physics_prediction=physics_prediction,
            predicted_residual=predicted_residual,
            final_prediction=physics_prediction + predicted_residual,
            feature_snapshot=feature_snapshot,
            source=source,
            quality=quality,
            resolved=False,
        )
