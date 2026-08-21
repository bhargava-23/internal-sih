"""
Simulated actuator — T7-02.

Receives a DecisionOutput and applies the irrigation command to the
existing SimulationState, producing an ActuationResult.

DESIGN RULES
------------
- Does NOT bypass the decision engine.
- Does NOT create a second actuator model; operates only on existing
  SimulationState valve/flow/pressure fields.
- Interprets flow deviation to produce delivery anomaly flags.
- Uses the SCN-005 actual_flow_l_min from state when valve is already
  showing an anomaly.
- A hydraulic deviation MUST be logged (anomaly_code populated).

DEVIATION DETECTION
-------------------
If actual_flow / commanded_flow < ANOMALY_FLOW_RATIO_THRESHOLD:
  → delivery_anomaly = True
  → anomaly_code = "FLOW_BELOW_THRESHOLD"
  → status = "anomaly"
  → alert recommended

If pressure drops below ANOMALY_PRESSURE_MIN_BAR:
  → additional flag in anomaly_code

STATUS VALUES (align with docs/04_BACKEND_SCHEMA.docx §4.1)
  completed  — valve opened and closed normally
  aborted    — safe stop before target volume reached
  anomaly    — delivery deviation detected; event still written
  no_action  — decision.triggered is False; nothing opened

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §4.1 (actuation_events table)
  docs/02_SIMULATION_PROTOTYPE_SPEC.docx §SCN-005
  AGENTS.md §14 (simulation rules), §23 (safety)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.domain.decision.types import DecisionOutput
from app.domain.simulation.state import IrrigationCommand, SimulationState, ValveState

logger = logging.getLogger(__name__)

# Deviation threshold: actual_flow / commanded < this → anomaly
ANOMALY_FLOW_RATIO_THRESHOLD: float = 0.85
# Pressure below this bar → flag
ANOMALY_PRESSURE_MIN_BAR: float = 0.5


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class ActuationResult:
    """
    Result from the simulated actuator for one irrigation event.

    Maps directly to the actuation_events table columns
    (docs/04_BACKEND_SCHEMA.docx §4.1).

    Fields
    ------
    zone_id           : Zone that was actuated.
    commanded_state   : "OPEN" or "CLOSE" (what the decision asked for).
    commanded_flow    : Target flow rate (L/min).
    actual_flow       : Simulated actual flow rate (L/min).
    commanded_pressure: Target pressure (bar).
    actual_pressure   : Simulated actual pressure (bar).
    delivered_l       : Volume actually delivered this actuation step.
    runtime_commanded_min : Decision-requested runtime.
    status            : completed / aborted / anomaly / no_action.
    anomaly_code      : Structured code when status == "anomaly"; else "".
    delivery_ok       : True when delivered volume matches expected within tolerance.
    alert_recommended : True when anomaly detected — caller should broadcast alert.
    notes             : Human-readable trace.
    """
    zone_id: str
    commanded_state: str            # "OPEN" / "CLOSE"
    commanded_flow: float           # L/min
    actual_flow: float              # L/min
    commanded_pressure: float       # bar
    actual_pressure: float          # bar
    delivered_l: float              # litres
    runtime_commanded_min: float    # minutes
    status: str                     # completed / aborted / anomaly / no_action
    anomaly_code: str               # "" or structured code
    delivery_ok: bool
    alert_recommended: bool
    notes: str = ""


# ---------------------------------------------------------------------------
# Actuator
# ---------------------------------------------------------------------------


def apply_decision(
    decision: DecisionOutput,
    state: SimulationState,
) -> tuple[SimulationState, ActuationResult]:
    """
    Apply a DecisionOutput to the current SimulationState.

    Args:
        decision : Output from the decision engine.
        state    : Current simulation state (used for actual flow/pressure).

    Returns:
        (updated_state, actuation_result)

    The returned state has its valve, flow, pressure, and delivery
    fields updated to reflect the actuation outcome.

    IMPORTANT: This function does NOT call the decision engine. It only
    executes what the decision already determined. No agronomic equations
    are replicated here.
    """
    zone_id = state.zone_id

    # ------------------------------------------------------------------ no action
    if not decision.triggered:
        updated = _close_valve(state)
        result = ActuationResult(
            zone_id=zone_id,
            commanded_state="CLOSE",
            commanded_flow=0.0,
            actual_flow=0.0,
            commanded_pressure=0.0,
            actual_pressure=0.0,
            delivered_l=0.0,
            runtime_commanded_min=0.0,
            status="no_action",
            anomaly_code="",
            delivery_ok=True,
            alert_recommended=False,
            notes="Decision not triggered; valve stays closed.",
        )
        return updated, result

    # ------------------------------------------------------------------ command valve open
    commanded_flow = state.commanded_flow_l_min if state.commanded_flow_l_min > 0 else 20.0
    commanded_pressure = state.commanded_pressure_bar if state.commanded_pressure_bar > 0 else 1.5

    # Use actual flow from state (SCN-005 has actual_flow < commanded_flow)
    actual_flow = state.actual_flow_l_min
    actual_pressure = state.actual_pressure_bar

    # Delivered volume this step from the decision engine's volume target
    # Prorated by actual/commanded ratio if there is an anomaly
    if commanded_flow > 0 and actual_flow >= 0:
        flow_ratio = actual_flow / commanded_flow
    else:
        flow_ratio = 1.0

    delivered_l = decision.volume_l * min(flow_ratio, 1.0)

    # ------------------------------------------------------------------ deviation detection
    anomaly_parts = []
    if commanded_flow > 0 and actual_flow / commanded_flow < ANOMALY_FLOW_RATIO_THRESHOLD:
        anomaly_parts.append("FLOW_BELOW_THRESHOLD")
    if actual_pressure < ANOMALY_PRESSURE_MIN_BAR:
        anomaly_parts.append("PRESSURE_LOW")

    anomaly_code = "|".join(anomaly_parts)
    is_anomaly = bool(anomaly_parts)

    delivery_ok = not is_anomaly and abs(delivered_l - decision.volume_l) / max(decision.volume_l, 0.001) < 0.15

    if is_anomaly:
        status = "anomaly"
    else:
        status = "completed"

    logger.info(
        "Actuator zone=%s state=OPEN flow=%.1f actual=%.1f delivered=%.1fL status=%s",
        zone_id, commanded_flow, actual_flow, delivered_l, status,
    )
    if is_anomaly:
        logger.warning(
            "Actuation anomaly zone=%s code=%s flow_ratio=%.2f pressure=%.2f",
            zone_id, anomaly_code, flow_ratio, actual_pressure,
        )

    # ------------------------------------------------------------------ update state
    import dataclasses
    updated = dataclasses.replace(
        state,
        valve_state=ValveState.OPEN,
        commanded_flow_l_min=commanded_flow,
        actual_flow_l_min=actual_flow,
        commanded_pressure_bar=commanded_pressure,
        actual_pressure_bar=actual_pressure,
        delivered_volume_this_step_l=delivered_l,
        cumulative_delivered_volume_l=state.cumulative_delivered_volume_l + delivered_l,
        delivery_anomaly=is_anomaly,
    )

    result = ActuationResult(
        zone_id=zone_id,
        commanded_state="OPEN",
        commanded_flow=commanded_flow,
        actual_flow=actual_flow,
        commanded_pressure=commanded_pressure,
        actual_pressure=actual_pressure,
        delivered_l=delivered_l,
        runtime_commanded_min=decision.runtime_min,
        status=status,
        anomaly_code=anomaly_code,
        delivery_ok=delivery_ok,
        alert_recommended=is_anomaly,
        notes=(
            f"anomaly_code={anomaly_code}" if is_anomaly
            else f"delivered={delivered_l:.1f}L of {decision.volume_l:.1f}L commanded"
        ),
    )

    return updated, result


def _close_valve(state: SimulationState) -> SimulationState:
    """Return state with valve closed and flow/pressure zeroed."""
    import dataclasses
    return dataclasses.replace(
        state,
        valve_state=ValveState.CLOSED,
        commanded_flow_l_min=0.0,
        actual_flow_l_min=0.0,
        commanded_pressure_bar=0.0,
        actual_pressure_bar=0.0,
        delivered_volume_this_step_l=0.0,
        delivery_anomaly=False,
    )
