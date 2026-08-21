"""
Simulation service — in-memory simulation state manager.

Owns the backend simulation state machine and coordinates calls to the
existing SimulationRunner. Routes call this service; routes contain no
simulation logic.

State machine (docs/04_BACKEND_SCHEMA.docx §12):
  IDLE → RUNNING → PAUSED → RUNNING → RESET → IDLE

RULES:
  - All domain calculations (Layer 1, Layer 2, decision) happen in domain modules.
  - This service only orchestrates existing domain objects.
  - No agronomic equations here.
  - No direct database writes (persistence is handled by route/repository layer).

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §12 (state machine)
  docs/02_SIMULATION_PROTOTYPE_SPEC.docx (scenarios)
  AGENTS.md §14
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Optional

from app.domain.simulation.engine import SimulationRunner
from app.domain.simulation.scenarios import get_scenario
from app.domain.simulation.state import SimulationState

logger = logging.getLogger(__name__)


class SimulationStatus:
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


class SimulationService:
    """
    Thread-safe simulation state manager.

    Only one scenario runs at a time. This is a V1 prototype constraint.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._status: str = SimulationStatus.IDLE
        self._engine: Optional[SimulationRunner] = None
        self._scenario_name: Optional[str] = None
        self._seed: int = 42
        self._run_id: Optional[str] = None
        self._current_state: Optional[SimulationState] = None
        self._step_count: int = 0
        self._started_at: Optional[datetime] = None
        # Optional read-only attributes set by the orchestrator after each step
        self.last_layer1_result = None
        self.last_decision = None
        self.last_prediction: Optional[dict] = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ props

    @property
    def status(self) -> str:
        return self._status

    @property
    def scenario_name(self) -> Optional[str]:
        return self._scenario_name

    @property
    def current_state(self) -> Optional[SimulationState]:
        return self._current_state

    @property
    def step_count(self) -> int:
        return self._step_count

    # ------------------------------------------------------------------ actions

    def start(self, scenario_name: str, seed: int = 42) -> dict:
        """
        Load a scenario and start the simulation.

        Allowed from: IDLE, PAUSED (resume), RUNNING (restart same scenario).
        A different scenario while RUNNING requires reset() first.
        """
        with self._lock:
            if self._status == SimulationStatus.RUNNING and self._scenario_name != scenario_name:
                return {
                    "ok": False,
                    "error": f"Simulation already running scenario {self._scenario_name!r}. "
                             f"Call /reset first to switch scenarios.",
                }

            try:
                scenario = get_scenario(scenario_name)
            except (KeyError, ValueError) as e:
                return {"ok": False, "error": str(e)}

            self._engine = SimulationRunner(config=scenario)
            self._scenario_name = scenario_name
            self._seed = seed
            self._status = SimulationStatus.RUNNING
            self._step_count = 0
            self._started_at = datetime.now(tz=timezone.utc)
            self._run_id = f"sim-{self._started_at.strftime('%Y%m%dT%H%M%SZ')}"
            self.last_layer1_result = None
            self.last_decision = None
            self.last_prediction = None
            self.history = []
            self._current_state = self._engine.current_state

            logger.info("Simulation started: scenario=%s seed=%d run_id=%s",
                        scenario_name, seed, self._run_id)
            return {
                "ok": True,
                "run_id": self._run_id,
                "scenario": scenario_name,
                "sim_time": self._current_state.timestamp.isoformat(),
                "status": self._status,
            }

    def pause(self) -> dict:
        with self._lock:
            if self._status != SimulationStatus.RUNNING:
                return {"ok": False, "error": f"Cannot pause from state {self._status!r}"}
            self._status = SimulationStatus.PAUSED
            logger.info("Simulation paused at step %d", self._step_count)
            return {"ok": True, "status": self._status, "step_count": self._step_count}

    def resume(self) -> dict:
        with self._lock:
            if self._status != SimulationStatus.PAUSED:
                return {"ok": False, "error": f"Cannot resume from state {self._status!r}"}
            self._status = SimulationStatus.RUNNING
            logger.info("Simulation resumed at step %d", self._step_count)
            return {"ok": True, "status": self._status}

    def step(self, hours: int = 1) -> dict:
        """Advance the simulation by `hours` timesteps."""
        with self._lock:
            if self._status not in (SimulationStatus.RUNNING, SimulationStatus.PAUSED):
                return {"ok": False, "error": f"Cannot step from state {self._status!r}"}
            if self._engine is None:
                return {"ok": False, "error": "No simulation loaded"}

            results = []
            for _ in range(max(1, hours)):
                # Pass None command → valve stays closed this step
                state = self._engine.step(command=None)
                self._current_state = state
                self._step_count += 1
                entry = {
                    "step_index": state.step_index,
                    "sim_time": state.timestamp.isoformat(),
                    "theta_current": state.theta_current,
                    "valve_state": state.valve_state.value,
                    "delivery_anomaly": state.delivery_anomaly,
                    "rainfall_mm": state.rainfall_mm,
                    "depletion_mm": None,  # populated by orchestrator when Layer 1 runs
                }
                self.history.append(entry)
                results.append(entry)

            return {
                "ok": True,
                "sim_time": self._current_state.timestamp.isoformat(),
                "zone_updates": results,
                "step_count": self._step_count,
            }

    def reset(self) -> dict:
        with self._lock:
            self._status = SimulationStatus.IDLE
            self._engine = None
            self._scenario_name = None
            self._run_id = None
            self._current_state = None
            self._step_count = 0
            self._started_at = None
            self.last_layer1_result = None
            self.last_decision = None
            self.last_prediction = None
            self.history = []
            logger.info("Simulation reset to IDLE")
            return {"ok": True, "status": self._status}

    def get_status(self) -> dict:
        with self._lock:
            return {
                "status": self._status,
                "scenario": self._scenario_name,
                "run_id": self._run_id,
                "step_count": self._step_count,
                "started_at": self._started_at.isoformat() if self._started_at else None,
                "sim_time": (
                    self._current_state.timestamp.isoformat()
                    if self._current_state else None
                ),
            }


# Global singleton — shared across all request handlers
simulation_service = SimulationService()
