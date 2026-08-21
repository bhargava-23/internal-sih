"""
Simulation control API routes — T8-03.

  POST /api/v1/simulation/start      — Start/restart scenario
  POST /api/v1/simulation/pause      — Pause
  POST /api/v1/simulation/resume     — Resume
  POST /api/v1/simulation/step       — Advance N hours
  POST /api/v1/simulation/reset      — Reset to IDLE
  GET  /api/v1/simulation/status     — Current status
  GET  /api/v1/simulation/scenarios  — Available scenarios

RULES:
  - No simulation domain logic in handlers.
  - All state changes go through SimulationService.
  - State transitions that are invalid return 422.

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §8.3
  docs/02_SIMULATION_PROTOTYPE_SPEC.docx (scenarios)
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.event_bus import event_bus
from app.services.simulation_service import simulation_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/simulation", tags=["simulation"])

# Approved scenario names (from spec §SCN-001 through SCN-005)
VALID_SCENARIOS = {"SCN-001", "SCN-002", "SCN-003", "SCN-004", "SCN-005"}


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class StartRequest(BaseModel):
    scenario: str = Field(..., description="Scenario name (SCN-001 to SCN-005)")
    seed: int = Field(42, description="RNG seed for reproducible simulation")


class StepRequest(BaseModel):
    hours: int = Field(1, ge=1, le=168, description="Number of 1-hour timesteps to advance")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/start", summary="Start or restart a simulation scenario")
async def start_simulation(req: StartRequest) -> dict:
    """
    Load a scenario and start the simulation.

    If the same scenario is already running, it is restarted.
    If a different scenario is running, returns an error (reset first).
    """
    if req.scenario not in VALID_SCENARIOS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown scenario {req.scenario!r}. Valid: {sorted(VALID_SCENARIOS)}",
        )
    result = simulation_service.start(req.scenario, seed=req.seed)
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=result.get("error"))
    await event_bus.publish("simulation.started", {
        "run_id": result.get("run_id"),
        "scenario": req.scenario,
        "sim_time": result.get("sim_time"),
    })
    return result


@router.post("/pause", summary="Pause the running simulation")
def pause_simulation() -> dict:
    result = simulation_service.pause()
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=result.get("error"))
    return result


@router.post("/resume", summary="Resume a paused simulation")
def resume_simulation() -> dict:
    result = simulation_service.resume()
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=result.get("error"))
    return result


@router.post("/step", summary="Advance simulation by N timesteps")
async def step_simulation(req: StepRequest) -> dict:
    """Advance the simulation by `hours` 1-hour timesteps and broadcast WebSocket event."""
    result = simulation_service.step(hours=req.hours)
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=result.get("error"))
    # Broadcast the last step's event payload to all WebSocket subscribers
    payload = result.pop("event_payload", {})
    if payload:
        await event_bus.publish("simulation.tick", payload)
    return result


@router.post("/reset", summary="Reset simulation to IDLE")
def reset_simulation() -> dict:
    """Stop the simulation and clear all runtime state."""
    return simulation_service.reset()


@router.get("/status", summary="Current simulation status")
def get_simulation_status() -> dict:
    return simulation_service.get_status()


@router.get("/scenarios", summary="List all available demo scenarios")
def list_scenarios() -> dict:
    """Return metadata for all five approved V1 demo scenarios."""
    return {
        "count": 5,
        "scenarios": [
            {
                "id": "SCN-001",
                "title": "Healthy Zone",
                "description": "Root zone sufficiently wet. Expected: no irrigation.",
                "seed": 1001,
            },
            {
                "id": "SCN-002",
                "title": "Drying Zone",
                "description": "Low moisture + high evaporative demand. Expected: valve opens.",
                "seed": 1002,
            },
            {
                "id": "SCN-003",
                "title": "Rain Incoming",
                "description": "Moderately dry + forecast rainfall. Expected: irrigation deferred.",
                "seed": 1003,
            },
            {
                "id": "SCN-004",
                "title": "High ET",
                "description": "High temperature + low humidity. Expected: ET₀/ETc increase.",
                "seed": 1004,
            },
            {
                "id": "SCN-005",
                "title": "Delivery Anomaly",
                "description": "Valve commanded but flow below expected. Expected: anomaly logged.",
                "seed": 1005,
            },
        ],
    }
