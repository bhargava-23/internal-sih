"""
Feedback metrics — T7-03.

Computes rolling performance metrics over a window of FeedbackRecords.

RULES (docs/07_FEEDBACK_SPEC.docx §6)
--------------------------------------
- Only RESOLVED records contribute to metrics.
- Unresolved records must NOT be included.
- No model mutation occurs here.
- Labels must correctly identify simulation vs. real_field data.
- Metrics are labeled "Simulation Validation" for simulation records.

Metrics produced:
  - count      : Number of resolved observations
  - mae        : Mean Absolute Error
  - rmse       : Root Mean Squared Error
  - bias       : Mean Signed Error (actual - predicted)
  - r2         : R² (if count >= 2)

Source of truth:
  docs/07_FEEDBACK_SPEC.docx §6 (error metrics)
  docs/04_BACKEND_SCHEMA.docx §4.3 (model_runs table metrics)
  AGENTS.md §22 (Model Claim Rules)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from app.domain.feedback.resolver import FeedbackRecord


@dataclass(frozen=True)
class RollingMetrics:
    """
    Rolling performance metrics over a set of FeedbackRecords.

    Attributes
    ----------
    count    : Number of resolved records included.
    mae      : Mean Absolute Error (m³/m³).
    rmse     : Root Mean Squared Error (m³/m³).
    bias     : Mean Signed Error, actual − predicted (m³/m³).
    r2       : R² coefficient of determination. None if count < 2.
    source   : 'simulation' / 'real_field' / 'mixed'.
    label    : Human-readable validation label (AGENTS.md §22).
    """
    count: int
    mae: float
    rmse: float
    bias: float
    r2: Optional[float]
    source: str
    label: str


_LABEL_MAP = {
    "simulation": "Simulation Validation",
    "real_field": "Field Validation",
    "mixed": "Mixed Validation — interpret with caution",
}


def compute_rolling_metrics(records: list[FeedbackRecord]) -> RollingMetrics:
    """
    Compute rolling metrics from a list of resolved FeedbackRecords.

    Unresolved records must be filtered out before calling this function.
    The FeedbackRecord itself has no 'resolved' field — the caller (resolver)
    is responsible for only passing resolved records here.

    Args:
        records : List of FeedbackRecord; must be non-empty.

    Returns:
        RollingMetrics with all computed statistics.

    Raises:
        ValueError: If records is empty.
    """
    if not records:
        raise ValueError("Cannot compute metrics over an empty record list.")

    n = len(records)
    errors = [r.error for r in records]
    abs_errors = [r.abs_error for r in records]
    squared_errors = [r.squared_error for r in records]
    actuals = [r.actual for r in records]

    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(squared_errors) / n)
    bias = sum(errors) / n

    # R² = 1 - SS_res / SS_tot
    r2: Optional[float] = None
    if n >= 2:
        mean_actual = sum(actuals) / n
        ss_tot = sum((a - mean_actual) ** 2 for a in actuals)
        ss_res = sum(se for se in squared_errors)
        if ss_tot > 0:
            r2 = 1.0 - ss_res / ss_tot
        else:
            r2 = float("nan")

    # Source label
    sources = set(r.source for r in records)
    if len(sources) == 1:
        source = sources.pop()
    else:
        source = "mixed"

    label = _LABEL_MAP.get(source, f"Unknown source: {source}")

    return RollingMetrics(
        count=n,
        mae=mae,
        rmse=rmse,
        bias=bias,
        r2=r2,
        source=source,
        label=label,
    )
