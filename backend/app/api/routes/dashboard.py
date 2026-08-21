"""
Dashboard API routes — T8-02.

Exposes the state required by the frontend:
  GET /api/v1/dashboard/summary     — KPIs for the active zone
  GET /api/v1/dashboard/zone/{id}   — Current zone state
  GET /api/v1/dashboard/decision    — Latest decision
  GET /api/v1/dashboard/history     — Recent telemetry/decision history

RULES:
  - No agronomic equations in this file.
  - Read from SimulationService and domain state only.
  - Missing/idle state returns 200 with degraded payload, not 500.

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §8 (API contracts)
  docs/08_APP_FLOW.docx (dashboard screen)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter

from app.services.simulation_service import simulation_service
from app.domain.simulation.state import ValveState

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/dashboard", tags=["dashboard"])


def _degraded(reason: str) -> dict[str, Any]:
    return {"status": "degraded", "reason": reason, "data": None}


@router.get("/summary", summary="Dashboard KPIs for the active zone")
def get_summary() -> dict[str, Any]:
    """
    Return high-level KPIs for the active simulation zone.

    Returns degraded payload when simulation is IDLE or no state is available.
    """
    svc_status = simulation_service.get_status()
    state = simulation_service.current_state

    if state is None:
        return _degraded("Simulation not running. Start a scenario to see live data.")

    # Current Layer 1-derived metrics are carried in SimulationService
    # after the orchestrator updates last_layer1_result each step.
    layer1 = simulation_service.last_layer1_result

    return {
        "status": "ok",
        "sim_status": svc_status["status"],
        "scenario": svc_status["scenario"],
        "run_id": svc_status["run_id"],
        "step_count": svc_status["step_count"],
        "sim_time": svc_status["sim_time"],
        "data": {
            "zone_id": state.zone_id,
            "theta_current": round(state.theta_current, 4),
            "theta_fc": round(state.theta_FC, 4),
            "theta_wp": round(state.theta_WP, 4),
            "valve_state": state.valve_state.value,
            "delivered_volume_this_step_l": round(state.delivered_volume_this_step_l, 2),
            "cumulative_delivered_volume_l": round(state.cumulative_delivered_volume_l, 2),
            "delivery_anomaly": state.delivery_anomaly,
            "rainfall_mm": round(state.rainfall_mm, 2),
            "temperature_c": round(state.temperature_c, 1),
            "relative_humidity_pct": round(state.relative_humidity_pct, 1),
            # Layer 1 outputs (None if first step hasn't completed yet)
            "depletion_mm": round(layer1.depletion_mm, 2) if layer1 else None,
            "raw_mm": round(layer1.raw_mm, 2) if layer1 else None,
            "et0_mm_day": round(layer1.et0_mm_day, 3) if layer1 else None,
            "kc": round(layer1.Kc, 3) if layer1 else None,
            "etc_mm_day": round(layer1.etc_mm_day, 3) if layer1 else None,
        },
    }


@router.get("/zone/{zone_id}", summary="Current state for a specific zone")
def get_zone_state(zone_id: str) -> dict[str, Any]:
    """Return full simulated sensor state for the requested zone."""
    state = simulation_service.current_state
    if state is None:
        return _degraded("Simulation not running.")
    if state.zone_id != zone_id:
        return _degraded(f"Zone {zone_id!r} is not the active zone ({state.zone_id!r}).")

    return {
        "status": "ok",
        "zone_id": state.zone_id,
        "sim_time": state.timestamp.isoformat(),
        "step_index": state.step_index,
        "scenario_id": state.scenario_id,
        "soil": {
            "theta_current": round(state.theta_current, 4),
            "theta_fc": round(state.theta_FC, 4),
            "theta_wp": round(state.theta_WP, 4),
            "root_zone_depth_m": round(state.root_zone_depth_m, 2),
        },
        "environment": {
            "temperature_c": round(state.temperature_c, 1),
            "relative_humidity_pct": round(state.relative_humidity_pct, 1),
            "wind_m_s": round(state.wind_m_s, 2),
            "radiation_mj_m2_day": round(state.radiation_mj_m2_day, 2),
            "rainfall_mm": round(state.rainfall_mm, 2),
        },
        "forecast": {
            "rainfall_next_24h_mm": round(state.forecast_rainfall_next_24h_mm, 2),
            "temperature_mean_c": round(state.forecast_temperature_mean_c, 1),
            "humidity_mean_pct": round(state.forecast_humidity_mean_pct, 1),
            "wind_mean_m_s": round(state.forecast_wind_mean_m_s, 2),
        },
        "hydraulic": {
            "valve_state": state.valve_state.value,
            "commanded_flow_l_min": round(state.commanded_flow_l_min, 2),
            "actual_flow_l_min": round(state.actual_flow_l_min, 2),
            "commanded_pressure_bar": round(state.commanded_pressure_bar, 2),
            "actual_pressure_bar": round(state.actual_pressure_bar, 2),
            "delivered_volume_this_step_l": round(state.delivered_volume_this_step_l, 2),
            "cumulative_delivered_volume_l": round(state.cumulative_delivered_volume_l, 2),
            "delivery_anomaly": state.delivery_anomaly,
        },
    }


@router.get("/decision", summary="Latest irrigation decision")
def get_latest_decision() -> dict[str, Any]:
    """Return the most recent decision from the simulation engine."""
    decision = simulation_service.last_decision
    if decision is None:
        return _degraded("No decision has been evaluated yet. Advance the simulation.")

    return {
        "status": "ok",
        "decision": {
            "triggered": decision.triggered,
            "predictive_warning": decision.predictive_warning,
            "reason_code": decision.reason_code.value,
            "net_irrigation_mm": round(decision.net_irrigation_mm, 3),
            "gross_irrigation_mm": round(decision.gross_irrigation_mm, 3),
            "volume_l": round(decision.volume_l, 2),
            "runtime_min": round(decision.runtime_min, 2),
            "safety_status": decision.safety_status.value,
            "corrected_used": decision.corrected_used,
        },
    }


@router.get("/history", summary="Recent state history")
def get_history(limit: int = 24) -> dict[str, Any]:
    """Return up to `limit` most recent simulation step states."""
    history = simulation_service.history
    records = []
    for entry in history[-max(1, min(limit, 500)):]:
        records.append({
            "step_index": entry.get("step_index"),
            "sim_time": entry.get("sim_time"),
            "theta_current": entry.get("theta_current"),
            "valve_state": entry.get("valve_state"),
            "delivery_anomaly": entry.get("delivery_anomaly"),
            "rainfall_mm": entry.get("rainfall_mm"),
            "depletion_mm": entry.get("depletion_mm"),
        })

    return {
        "status": "ok",
        "count": len(records),
        "history": records,
    }
