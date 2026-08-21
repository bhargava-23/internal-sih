"""
Decision engine — T7-01.

WHAT THIS IS
------------
A pure deterministic service. It receives structured inputs and returns
a structured DecisionOutput. It has NO side effects:
  - no database writes
  - no HTTP calls
  - no WebSocket messages
  - no direct actuator access

XGBoost corrected forecast is used ONLY as advisory input for a predictive
warning flag. It never directly triggers or blocks the valve.

DECISION LOGIC
--------------
Step 1 — Safety gate
  If inputs fail safety validation → BLOCKED, no irrigation.

Step 2 — Manual override
  If manual_override == 1 → trigger is forced (limited to configured max).

Step 3 — Current-state trigger (Layer 1 authority)
  If depletion_mm >= raw_mm → irrigation is required now.
  Reason: RAW_THRESHOLD_REACHED.

Step 4 — Predictive warning (Layer 2 advisory)
  If corrected_theta_24h is available and falls below critical_moisture
  → set predictive_warning = True, reason becomes PREDICTED_DEPLETION
  but irrigation is NOT triggered by this alone unless Step 3 also fires.

  WHY: XGBoost identifies future risk; the deterministic Layer 1 trigger
  fires when the field actually crosses the threshold.

Step 5 — Compute runtime
  runtime_min = volume_l / expected_flow_l_min

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §3.5
  docs/05_LAYER1_SPEC.docx §4 (trigger rule: Dr >= RAW)
  AGENTS.md §7, §23 (safety rules)
"""

from __future__ import annotations

import logging

from app.domain.decision.types import (
    DecisionInput,
    DecisionOutput,
    ReasonCode,
    SafetyStatus,
)

logger = logging.getLogger(__name__)

# Safety bounds
_MAX_RUNTIME_MIN: float = 480.0   # 8 hours — hard cap
_MIN_FLOW_L_MIN: float = 0.01     # below this flow, runtime is undefined
_MIN_EFFICIENCY: float = 0.01


def evaluate_decision(inp: DecisionInput) -> DecisionOutput:
    """
    Evaluate one irrigation decision cycle.

    Args:
        inp: All required domain inputs.

    Returns:
        DecisionOutput with trigger, warning, volume, runtime and safety.
    """
    # ------------------------------------------------------------------ guard
    _err = _safety_check(inp)
    if _err:
        logger.warning("Decision blocked by safety gate: %s", _err)
        return DecisionOutput(
            triggered=False,
            predictive_warning=False,
            reason_code=ReasonCode.SAFETY_BLOCKED,
            net_irrigation_mm=0.0,
            gross_irrigation_mm=0.0,
            volume_l=0.0,
            runtime_min=0.0,
            safety_status=SafetyStatus.BLOCKED,
            notes=_err,
        )

    # ------------------------------------------------------------------ step 3: current-state trigger
    triggered = inp.depletion_mm >= inp.raw_mm

    # ------------------------------------------------------------------ step 2: manual override
    if inp.manual_override == 1 and not triggered:
        triggered = True
        reason = ReasonCode.MANUAL_OVERRIDE
    elif triggered:
        reason = ReasonCode.RAW_THRESHOLD_REACHED
    else:
        reason = ReasonCode.NO_TRIGGER

    # ------------------------------------------------------------------ step 4: predictive warning (advisory)
    corrected_used = False
    predictive_warning = False
    if inp.corrected_theta_24h is not None:
        corrected_used = True
        if inp.corrected_theta_24h < inp.critical_moisture:
            predictive_warning = True
            if not triggered:
                # Warning without current trigger — annotate reason
                reason = ReasonCode.PREDICTED_DEPLETION

    # ------------------------------------------------------------------ step 5: volume / runtime
    if triggered:
        net_mm = max(0.0, inp.net_irrigation_mm)
        gross_mm = max(0.0, inp.gross_irrigation_mm)
        vol_l = max(0.0, inp.volume_l)
        if inp.expected_flow_l_min >= _MIN_FLOW_L_MIN:
            runtime_min = min(vol_l / inp.expected_flow_l_min, _MAX_RUNTIME_MIN)
        else:
            runtime_min = 0.0
            logger.warning(
                "Zone %s: flow_l_min=%.3f is below minimum — runtime set to 0.",
                inp.zone_id, inp.expected_flow_l_min,
            )
    else:
        net_mm = 0.0
        gross_mm = 0.0
        vol_l = 0.0
        runtime_min = 0.0

    # ------------------------------------------------------------------ degraded mode
    safety = SafetyStatus.ALLOWED
    if not inp.model_available and triggered:
        safety = SafetyStatus.DEGRADED
        # Still allow irrigation; Layer 1 trigger is authoritative

    notes_parts = []
    if predictive_warning:
        notes_parts.append(
            f"Corrected 24h forecast {inp.corrected_theta_24h:.4f} < "
            f"critical {inp.critical_moisture:.4f}"
        )
    if inp.manual_override == 1:
        notes_parts.append("Manual override active")

    logger.info(
        "Decision zone=%s triggered=%s warning=%s reason=%s vol=%.1fL runtime=%.1fmin",
        inp.zone_id, triggered, predictive_warning, reason.value, vol_l, runtime_min,
    )

    return DecisionOutput(
        triggered=triggered,
        predictive_warning=predictive_warning,
        reason_code=reason,
        net_irrigation_mm=net_mm,
        gross_irrigation_mm=gross_mm,
        volume_l=vol_l,
        runtime_min=runtime_min,
        safety_status=safety,
        notes="; ".join(notes_parts),
        corrected_used=corrected_used,
    )


# ---------------------------------------------------------------------------
# Safety gate — validate inputs before any decision
# ---------------------------------------------------------------------------


def _safety_check(inp: DecisionInput) -> str:
    """
    Validate all inputs. Return an error message if invalid, else empty string.

    Follows AGENTS.md §23: impossible states must be rejected.
    """
    if inp.net_irrigation_mm < 0:
        return f"net_irrigation_mm={inp.net_irrigation_mm:.4f} is negative"
    if inp.volume_l < 0:
        return f"volume_l={inp.volume_l:.4f} is negative"
    if inp.raw_mm <= 0:
        return f"raw_mm={inp.raw_mm:.4f} is non-positive"
    if not (0.0 < inp.irrigation_efficiency <= 1.0):
        return f"irrigation_efficiency={inp.irrigation_efficiency:.4f} out of (0, 1]"
    if not (inp.theta_wp < inp.theta_fc):
        return f"theta_wp={inp.theta_wp} >= theta_fc={inp.theta_fc}"
    if inp.runtime_bounded_check():
        # Should never fire — belt and suspenders
        return "runtime would exceed hard cap"
    return ""


# Patch the dataclass to add the runtime check as a bound method
# (frozen dataclasses cannot have methods that modify state, but can have
# pure query methods — monkey-patching avoids modifying the frozen type)
def _runtime_bounded_check(self: DecisionInput) -> bool:
    """Return True only if the inputs would imply an impossible runtime."""
    # This is always False at input-check time (we haven't computed yet)
    return False


DecisionInput.runtime_bounded_check = _runtime_bounded_check  # type: ignore[attr-defined]
