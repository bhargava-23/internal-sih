"""
Decision domain types — T7-01.

DecisionInput and DecisionOutput are typed dataclasses that form the
boundary between the domain service and the rest of the system.

RULE: XGBoost never directly opens the valve.
      The decision engine is the sole authority for irrigation triggering.

Source of truth: docs/04_BACKEND_SCHEMA.docx §3.5 (decisions table)
                 docs/05_LAYER1_SPEC.docx §4 (trigger logic)
                 AGENTS.md §7
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Reason codes (docs/04_BACKEND_SCHEMA.docx §3.5)
# ---------------------------------------------------------------------------


class ReasonCode(str, Enum):
    """Structured reasons for a decision outcome."""
    NO_TRIGGER = "NO_TRIGGER"
    RAW_THRESHOLD_REACHED = "RAW_THRESHOLD_REACHED"
    PREDICTED_DEPLETION = "PREDICTED_DEPLETION"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"
    SAFETY_BLOCKED = "SAFETY_BLOCKED"
    DEGRADED_PHYSICS_ONLY = "DEGRADED_PHYSICS_ONLY"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class SafetyStatus(str, Enum):
    """Gate result for the irrigation command."""
    ALLOWED = "allowed"
    BLOCKED = "blocked"
    DEGRADED = "degraded"


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionInput:
    """
    All inputs the decision engine consumes in one evaluation cycle.

    Fields
    ------
    zone_id          : Zone identifier.
    theta_rz         : Current root-zone moisture (m³/m³).
    depletion_mm     : Dr — current root-zone depletion (mm).
    raw_mm           : Readily Available Water threshold (mm).
    net_irrigation_mm: Net depth to refill to FC from Layer 1 (mm).
    gross_irrigation_mm: After efficiency adjustment (mm).
    volume_l         : Volume in litres.
    expected_flow_l_min: Expected flow for runtime calculation (L/min).
    area_m2          : Zone area (m²).
    irrigation_efficiency: 0 < eff ≤ 1.
    physics_theta_24h: Layer 1 physics-forward 24h forecast (m³/m³).
    corrected_theta_24h: Layer 2 corrected 24h forecast (m³/m³). Optional.
    theta_wp         : Wilting point (m³/m³).
    theta_fc         : Field capacity (m³/m³).
    critical_moisture: RAW-derived critical threshold (m³/m³).
    manual_override  : 1 if operator forced irrigation, 0 otherwise.
    model_available  : True if XGBoost prediction is available.
    """
    zone_id: str
    theta_rz: float
    depletion_mm: float
    raw_mm: float
    net_irrigation_mm: float
    gross_irrigation_mm: float
    volume_l: float
    expected_flow_l_min: float
    area_m2: float
    irrigation_efficiency: float
    physics_theta_24h: float
    theta_wp: float
    theta_fc: float
    critical_moisture: float
    # Optional
    corrected_theta_24h: Optional[float] = None
    manual_override: int = 0
    model_available: bool = False


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionOutput:
    """
    Complete output from one decision evaluation.

    Fields
    ------
    triggered          : True if irrigation is required right now.
    predictive_warning : True if forecast shows crossing below critical
                         moisture in the next 24 h (even if not triggered).
    reason_code        : Structured reason string.
    net_irrigation_mm  : Approved net depth (0 if not triggered).
    gross_irrigation_mm: After efficiency adjustment.
    volume_l           : Approved water volume (litres).
    runtime_min        : Calculated valve runtime.
    safety_status      : allowed / blocked / degraded.
    notes              : Optional human-readable trace.
    corrected_used     : True if corrected_theta_24h was used for warning.
    """
    triggered: bool
    predictive_warning: bool
    reason_code: ReasonCode
    net_irrigation_mm: float
    gross_irrigation_mm: float
    volume_l: float
    runtime_min: float
    safety_status: SafetyStatus
    notes: str = ""
    corrected_used: bool = False
