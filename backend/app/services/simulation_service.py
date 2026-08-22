"""
Simulation service — in-memory simulation state manager.

Owns the backend simulation state machine and runs the full end-to-end
pipeline on every step:

    SimulationRunner.current_state
        ↓
    run_layer1_for_state()              (Layer 1 agronomic engine)
        ↓
    _build_scenario_weather_forecast()  (24h synthetic forecast from scenario)
        ↓
    run_physics_forecast()              (T4-01 physics-forward 24h baseline)
        ↓
    _try_xgb_prediction()               (XGBoost residual correction if available)
        ↓
    evaluate_decision()                 (T7-01 decision engine)
        ↓
    apply_decision()                    (T7-02 actuator)
        ↓
    engine.step(command)                (advance simulator with valve command)
        ↓
    history + last_* update
        ↓
    event_bus publish payload           (T8-05 WebSocket — caller awaits)

State machine (docs/04_BACKEND_SCHEMA.docx §12):
  IDLE → RUNNING → PAUSED → RUNNING → RESET → IDLE

RULES:
  - All domain calculations (Layer 1, Layer 2, decision) happen in domain modules.
  - This service only orchestrates existing domain objects.
  - No agronomic equations here.
  - No direct database writes (persistence is handled by route/repository layer).
  - XGBoost model is optional — degraded path used if artifact is missing.
  - Crop/zone config uses locked prototype constants (all 5 V1 scenarios are
    tomato/flowering/loam; these values come from the same table used by T6).

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §12 (state machine)
  docs/02_SIMULATION_PROTOTYPE_SPEC.docx (scenarios)
  AGENTS.md §5, §14
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from app.contracts.weather import (
    ForecastStatus,
    HourlyForecastSlot,
    WeatherForecast,
)
from app.domain.decision.engine import evaluate_decision
from app.domain.decision.types import DecisionInput
from app.domain.layer2.physics_forecast import run_physics_forecast
from app.domain.simulation.actuator import apply_decision
from app.domain.simulation.engine import SimulationRunner
from app.domain.simulation.layer1_adapter import ZoneConfig, run_layer1_for_state
from app.domain.simulation.scenarios import get_scenario
from app.domain.simulation.state import SimulationState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prototype constants — all five V1 scenarios use tomato/flowering/loam
# Source: scripts/generate_synthetic_truth.py SCENARIO_REGISTRY,
#         backend/tests/domain/layer2/test_physics_forecast.py
# ---------------------------------------------------------------------------

_ZONE_CONFIG = ZoneConfig(
    Kc=1.15,                    # tomato mid/flowering — FAO-56 Table 12
    p_table=0.40,               # tomato allowable depletion fraction
    elevation_m=0.0,            # prototype default; no GPS elevation in scenario
    application_efficiency=0.90,
    flow_rate_l_min=20.0,
)

# ---------------------------------------------------------------------------
# T6 model artifact paths
# The canonical model directory is <repo_root>/models/.
# `latest_model.txt` contains the filename of the current best model.
# `latest_metadata.json` carries feature_columns, model_version, metrics.
# The service never copies artifacts; it reads from models/ at step time.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent.parent.parent  # backend/ → repo root
_MODELS_DIR = _REPO_ROOT / "models"
_LATEST_MODEL_PTR = _MODELS_DIR / "latest_model.txt"    # contains filename
_LATEST_METADATA = _MODELS_DIR / "latest_metadata.json"


class SimulationStatus:
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Pure helper — build synthetic 24h WeatherForecast from scenario values
# ---------------------------------------------------------------------------


def _build_scenario_weather_forecast(state: SimulationState) -> WeatherForecast:
    """
    Construct a synthetic 24-hour WeatherForecast from the scenario's embedded
    mean forecast values in SimulationState.

    WHY SYNTHETIC:
      The V1 prototype uses scenario fixture forecasts, not live Open-Meteo data
      for the simulation decision loop.  The four mean values (temperature,
      humidity, wind, rainfall_next_24h) are spread uniformly across 24 hourly
      slots.  This is the correct prototype convention — it avoids network calls
      during simulation steps, uses values already available at prediction time
      (no leakage), and produces a consistent physics-forward result.

    Rainfall is spread evenly: rain_per_slot = forecast_rainfall_next_24h_mm / 24.
    Radiation is derived from temperature as a rough proxy (scenario fixtures
    do not carry hourly radiation; the physics forecast scales it to a daily rate).

    Args:
        state: Current SimulationState carrying forecast_* fields.

    Returns:
        WeatherForecast with 24 HourlyForecastSlot entries, status=AVAILABLE.
    """
    rain_per_slot = max(0.0, state.forecast_rainfall_next_24h_mm / 24.0)
    # Approximate hourly radiation from daily: use current state's daily value
    # scaled to hourly (MJ/m²/h).  T4-01 will re-scale back to daily internally.
    radiation_per_slot = max(0.0, state.radiation_mj_m2_day / 24.0)

    base_time = state.timestamp

    slots = [
        HourlyForecastSlot(
            valid_at=base_time + timedelta(hours=h),
            temperature_c=state.forecast_temperature_mean_c,
            relative_humidity_pct=state.forecast_humidity_mean_pct,
            wind_speed_mps=state.forecast_wind_mean_m_s,
            precipitation_mm=rain_per_slot,
            radiation_mj_m2=radiation_per_slot,
            et0_mm=None,  # let physics_forecast compute ET₀ from weather
        )
        for h in range(24)
    ]

    return WeatherForecast(
        status=ForecastStatus.AVAILABLE,
        issued_at=base_time,
        provider="scenario_fixture_v1",
        hourly_slots=slots,
    )


# ---------------------------------------------------------------------------
# Pure helper — attempt XGBoost residual prediction
# ---------------------------------------------------------------------------


def _try_xgb_prediction(
    state: SimulationState,
    layer1_result,
    phys_result,
) -> dict:
    """
    Load the T6 XGBoost Booster from models/ and produce a corrected 24h
    moisture forecast.

    Model format: XGBoost .ubj (binary JSON) — loaded with xgb.Booster().
    Artifact location: <repo_root>/models/  (never backend/data/).
    Feature contract: 48 columns listed in latest_metadata.json under
      'feature_columns' (NOT 'feature_names').
    Inference: xgb.DMatrix with named pandas DataFrame — required by the
      Booster because feature names are embedded in the .ubj artifact.

    On any failure (model missing, feature mismatch, inference error):
      - Returns the physics-only result tagged 'degraded'.
      - Logs a warning — never raises.
      - Never fabricates a model result.

    Returns dict with keys:
      physics_theta_24h  : float
      residual_correction: float   (0.0 if model unavailable)
      final_theta_24h    : float
      model_version      : str | None
      quality            : 'full' | 'degraded'
    """
    physics_theta_24h = phys_result.theta_phys_24h

    def _degraded(reason: str, model_version: str | None = None) -> dict:
        logger.debug("XGBoost degraded: %s", reason)
        return {
            "physics_theta_24h": physics_theta_24h,
            "residual_correction": 0.0,
            "final_theta_24h": physics_theta_24h,
            "model_version": model_version,
            "quality": "degraded",
        }

    # 1. Check artifact pointer exists
    if not _LATEST_MODEL_PTR.exists():
        return _degraded(f"Model pointer not found: {_LATEST_MODEL_PTR}")

    model_filename = _LATEST_MODEL_PTR.read_text(encoding="utf-8").strip()
    model_path = _MODELS_DIR / model_filename

    if not model_path.exists():
        return _degraded(f"Model file not found: {model_path}")

    # 2. Load metadata
    if not _LATEST_METADATA.exists():
        return _degraded(f"Metadata not found: {_LATEST_METADATA}")

    try:
        import json
        import pandas as pd
        import xgboost as xgb

        meta: dict = json.loads(_LATEST_METADATA.read_text(encoding="utf-8"))
        model_version: str | None = meta.get("model_version")
        # Canonical key in T6 metadata is 'feature_columns'
        feature_columns: list[str] = meta.get("feature_columns", [])

        if not feature_columns:
            return _degraded("Metadata missing 'feature_columns'", model_version)

        # 3. Load the Booster (.ubj format)
        bst = xgb.Booster()
        bst.load_model(str(model_path))

        # 4. Build feature row — must use named DataFrame (Booster validates feature names)
        feature_map = _build_feature_map(state, layer1_result, phys_result)

        # Log any missing features (default to 0.0; lag/rolling features are
        # unavailable for a single-step inference — this is expected and documented)
        missing = [f for f in feature_columns if f not in feature_map]
        if missing:
            logger.debug(
                "XGBoost: %d feature(s) defaulting to 0.0 (lag/rolling not available "
                "from single-step inference): %s",
                len(missing), missing,
            )

        row_dict = {f: feature_map.get(f, 0.0) for f in feature_columns}
        df = pd.DataFrame([row_dict], columns=feature_columns)
        dm = xgb.DMatrix(df, enable_categorical=False)

        residual = float(bst.predict(dm)[0])

        # 5. Final forecast = physics + residual, clamped to [WP, FC]
        final_theta = float(
            max(state.theta_WP, min(state.theta_FC, physics_theta_24h + residual))
        )

        logger.info(
            "XGBoost prediction: physics=%.4f residual=%+.5f final=%.4f version=%s",
            physics_theta_24h, residual, final_theta, model_version,
        )
        return {
            "physics_theta_24h": physics_theta_24h,
            "residual_correction": residual,
            "final_theta_24h": final_theta,
            "model_version": model_version,
            "quality": "full",
        }

    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "XGBoost prediction failed (%s: %s) — falling back to physics-only.",
            type(exc).__name__, exc,
        )
        return _degraded(str(exc))


def _build_feature_map(state: SimulationState, layer1_result, phys_result) -> dict:
    """
    Build {feature_name: value} mapping from current pipeline outputs.

    Uses the CANONICAL feature names from the T6 model artifact
    (models/latest_metadata.json → 'feature_columns').

    Lag/rolling features (sm_lag_*, sm_delta_*, sm_mean_*, rain_sum_*,
    irrigation_sum_*, time_since_irrigation_h, hours_since_calibration)
    default to 0.0 for single-step live inference — the simulation does not
    accumulate a rolling window history at this stage. This is expected and
    documented in the degraded-inference notes.

    Categorical features (crop_id, growth_stage, soil_class) are integer-
    encoded using the same mapping as T5-02:
      crop_id:      tomato=0
      growth_stage: mid=0  (all V1 scenarios)
      soil_class:   loam=0
    """
    l1 = layer1_result
    ph = phys_result

    # Forecast aggregates from the 24h scenario forecast
    # forecast_rain_0_6h, 6_12h, 12_24h split from daily total evenly
    rain_per_6h = max(0.0, state.forecast_rainfall_next_24h_mm / 4.0)

    return {
        # --- Core agronomic state (match T5-02 canonical names exactly) ---
        "theta_rz":             state.theta_current,
        "depletion_mm":         l1.depletion_mm,
        "taw_mm":               l1.taw_mm,
        "raw_mm":               l1.raw_mm,
        "kc":                   l1.Kc,
        "theta_FC":             state.theta_FC,
        "theta_WP":             state.theta_WP,
        "root_depth_m":         state.root_zone_depth_m,
        "et0_mm":               l1.et0_mm_day,
        "etc_mm":               l1.etc_mm_day,
        # --- Environmental sensors ---
        "temp_c":               state.temperature_c,
        "rh_pct":               state.relative_humidity_pct,
        "wind_ms":              state.wind_m_s,
        "rad_mj_m2":            state.radiation_mj_m2_day,
        "rain_mm":              state.rainfall_mm,
        # --- Lag/rolling features — default 0.0 (no history buffer yet) ---
        "sm_lag_1h":            0.0,
        "sm_lag_3h":            0.0,
        "sm_lag_6h":            0.0,
        "sm_lag_12h":           0.0,
        "sm_lag_24h":           0.0,
        "sm_delta_6h":          0.0,
        "sm_delta_24h":         0.0,
        "sm_mean_3h":           state.theta_current,   # best single-step estimate
        "sm_mean_6h":           state.theta_current,
        "sm_mean_24h":          state.theta_current,
        "sm_std_24h":           0.0,
        "rain_sum_6h":          0.0,
        "rain_sum_24h":         state.rainfall_mm,     # current step best estimate
        "rain_sum_72h":         0.0,
        "irrigation_sum_6h":    0.0,
        "irrigation_sum_24h":   0.0,
        "irrigation_sum_72h":   0.0,
        "time_since_irrigation_h": 0.0,
        # --- Forecast aggregates ---
        "forecast_rain_0_6h":   rain_per_6h,
        "forecast_rain_6_12h":  rain_per_6h,
        "forecast_rain_12_24h": rain_per_6h * 2.0,    # last 12h gets remainder
        "forecast_temp_mean_24h":  state.forecast_temperature_mean_c,
        "forecast_rh_mean_24h":    state.forecast_humidity_mean_pct,
        "forecast_wind_mean_24h":  state.forecast_wind_mean_m_s,
        "forecast_radiation_24h":  state.radiation_mj_m2_day,  # proxy
        "forecast_et0_24h":        l1.et0_mm_day,               # proxy
        # --- Time features ---
        "hour_of_day":          float(state.timestamp.hour),
        "day_of_year":          float(state.timestamp.timetuple().tm_yday),
        # --- Physics forecast ---
        "physics_theta_24h":    ph.theta_phys_24h,
        # --- Calibration recency (unknown in live sim; use 0) ---
        "hours_since_calibration": 0.0,
        # --- Categorical (integer-encoded, same as T5-02) ---
        "crop_id":              0,   # tomato
        "growth_stage":         0,   # mid
        "soil_class":           0,   # loam
    }


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class SimulationService:
    """
    Thread-safe simulation state manager.

    Runs the full AquaSence AI pipeline on every step call:
      Layer 1 → Physics Forecast → XGBoost → Decision → Actuator → Simulator

    Only one scenario runs at a time (V1 prototype constraint).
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
        # Pipeline results — populated after each step; read by API routes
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

            logger.info(
                "Simulation started: scenario=%s seed=%d run_id=%s",
                scenario_name, seed, self._run_id,
            )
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
        """
        Advance the simulation by `hours` timesteps.

        Each timestep runs the full pipeline:
          1. Layer 1 (agronomic engine) — from current state
          2. Physics-forward 24h forecast — from Layer 1 + scenario forecast
          3. XGBoost residual correction — if model artifact exists
          4. Decision engine — Layer 1 + corrected forecast → trigger decision
          5. Actuator — apply decision to current state → valve command
          6. SimulationRunner.step(command) — advance field simulator with command
          7. Update service state + history

        Returns a step summary dict for the caller. The caller (route handler)
        is responsible for calling `await event_bus.publish(event_payload)` with
        the returned `event_payload` key — this keeps step() synchronous while
        allowing async WebSocket broadcast.
        """
        with self._lock:
            if self._status not in (SimulationStatus.RUNNING, SimulationStatus.PAUSED):
                return {"ok": False, "error": f"Cannot step from state {self._status!r}"}
            if self._engine is None:
                return {"ok": False, "error": "No simulation loaded"}

            results = []
            last_event_payload: dict = {}

            for _ in range(max(1, hours)):
                # ------------------------------------------------------------------
                # Pre-step: read current state before advancing the simulator
                # ------------------------------------------------------------------
                current = self._engine.current_state

                # ------------------------------------------------------------------
                # Step 1 — Layer 1 (deterministic agronomic engine)
                # ------------------------------------------------------------------
                try:
                    sim_l1 = run_layer1_for_state(current, _ZONE_CONFIG)
                    l1 = sim_l1.layer1_result
                except Exception as exc:  # noqa: BLE001
                    logger.error("Layer 1 failed at step %d: %s", self._step_count, exc)
                    l1 = None

                # ------------------------------------------------------------------
                # Step 2 — Physics-forward 24h forecast (T4-01)
                # ------------------------------------------------------------------
                phys = None
                if l1 is not None:
                    try:
                        forecast = _build_scenario_weather_forecast(current)
                        from app.domain.layer1.types import CropConfig, SoilConfig
                        phys = run_physics_forecast(
                            theta_current=current.theta_current,
                            soil=SoilConfig(
                                theta_FC=current.theta_FC,
                                theta_WP=current.theta_WP,
                                root_depth_m=current.root_zone_depth_m,
                                zone_area_m2=current.field_area_m2,
                                application_efficiency=_ZONE_CONFIG.application_efficiency,
                                flow_rate_l_min=_ZONE_CONFIG.flow_rate_l_min,
                            ),
                            crop=CropConfig(
                                Kc=_ZONE_CONFIG.Kc,
                                p_table=_ZONE_CONFIG.p_table,
                            ),
                            weather=forecast,
                            elevation_m=_ZONE_CONFIG.elevation_m,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Physics forecast failed at step %d: %s", self._step_count, exc)
                        phys = None

                # ------------------------------------------------------------------
                # Step 3 — XGBoost residual prediction
                # ------------------------------------------------------------------
                pred: dict
                if l1 is not None and phys is not None:
                    pred = _try_xgb_prediction(current, l1, phys)
                else:
                    # Full degraded — no Layer 1 or no physics forecast
                    pred = {
                        "physics_theta_24h": current.theta_current,
                        "residual_correction": 0.0,
                        "final_theta_24h": current.theta_current,
                        "model_version": None,
                        "quality": "degraded",
                    }

                # ------------------------------------------------------------------
                # Step 4 — Decision engine (T7-01)
                # ------------------------------------------------------------------
                decision = None
                if l1 is not None:
                    try:
                        d_input = DecisionInput(
                            zone_id=current.zone_id,
                            theta_rz=current.theta_current,
                            depletion_mm=l1.depletion_mm,
                            raw_mm=l1.raw_mm,
                            net_irrigation_mm=l1.net_irrigation_mm,
                            gross_irrigation_mm=l1.gross_irrigation_mm,
                            volume_l=l1.water_volume_litres,
                            expected_flow_l_min=_ZONE_CONFIG.flow_rate_l_min,
                            area_m2=current.field_area_m2,
                            irrigation_efficiency=_ZONE_CONFIG.application_efficiency,
                            physics_theta_24h=pred["physics_theta_24h"],
                            corrected_theta_24h=pred["final_theta_24h"],
                            theta_wp=current.theta_WP,
                            theta_fc=current.theta_FC,
                            critical_moisture=l1.theta_critical_m3_m3,
                            model_available=pred["quality"] == "full",
                        )
                        decision = evaluate_decision(d_input)
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Decision engine failed at step %d: %s", self._step_count, exc)
                        decision = None

                # ------------------------------------------------------------------
                # Step 5 — Actuator (T7-02) + Step 6 — Simulator advance
                # ------------------------------------------------------------------
                if decision is not None:
                    try:
                        # apply_decision may update valve state on current before step
                        _, actuation_result = apply_decision(decision, current)
                        if decision.triggered:
                            from app.domain.simulation.state import IrrigationCommand
                            command = IrrigationCommand(
                                open_valve=True,
                                commanded_flow_l_min=_ZONE_CONFIG.flow_rate_l_min,
                                commanded_pressure_bar=1.5,
                                target_volume_l=decision.volume_l,
                            )
                        else:
                            command = None
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Actuator failed at step %d: %s", self._step_count, exc)
                        command = None
                        actuation_result = None
                else:
                    command = None
                    actuation_result = None

                # Advance the simulator (single call with decided command)
                new_state = self._engine.step(command=command)
                self._current_state = new_state
                self._step_count += 1

                # ------------------------------------------------------------------
                # Step 7 — Update service state and history
                # ------------------------------------------------------------------
                self.last_layer1_result = l1
                self.last_decision = decision
                self.last_prediction = pred

                entry = {
                    "step_index": new_state.step_index,
                    "sim_time": new_state.timestamp.isoformat(),
                    "theta_current": new_state.theta_current,
                    "valve_state": new_state.valve_state.value,
                    "delivery_anomaly": new_state.delivery_anomaly,
                    "rainfall_mm": new_state.rainfall_mm,
                    "depletion_mm": l1.depletion_mm if l1 is not None else None,
                    "et0_mm_day": l1.et0_mm_day if l1 is not None else None,
                    "etc_mm_day": l1.etc_mm_day if l1 is not None else None,
                    "irrigation_triggered": (
                        decision.triggered if decision is not None else False
                    ),
                }
                self.history.append(entry)
                results.append(entry)

                # Build WebSocket event payload (caller awaits event_bus.publish)
                last_event_payload = {
                    "run_id": self._run_id,
                    "step_index": new_state.step_index,
                    "sim_time": new_state.timestamp.isoformat(),
                    "theta_current": round(new_state.theta_current, 4),
                    "theta_fc": round(new_state.theta_FC, 4),
                    "theta_wp": round(new_state.theta_WP, 4),
                    "valve_state": new_state.valve_state.value,
                    "delivery_anomaly": new_state.delivery_anomaly,
                    "rainfall_mm": round(new_state.rainfall_mm, 2),
                    "depletion_mm": round(l1.depletion_mm, 2) if l1 else None,
                    "et0_mm_day": round(l1.et0_mm_day, 3) if l1 else None,
                    "etc_mm_day": round(l1.etc_mm_day, 3) if l1 else None,
                    "irrigation_triggered": (
                        decision.triggered if decision is not None else False
                    ),
                    "predictive_warning": (
                        decision.predictive_warning if decision is not None else False
                    ),
                    "reason_code": (
                        decision.reason_code.value if decision is not None else "INSUFFICIENT_DATA"
                    ),
                    "physics_theta_24h": round(pred["physics_theta_24h"], 4),
                    "final_theta_24h": round(pred["final_theta_24h"], 4),
                    "model_quality": pred["quality"],
                    "alert": (
                        actuation_result.alert_recommended
                        if actuation_result is not None
                        else False
                    ),
                }

                logger.info(
                    "Step %d complete: θ=%.4f depletion=%.1fmm triggered=%s quality=%s",
                    self._step_count,
                    new_state.theta_current,
                    l1.depletion_mm if l1 else float("nan"),
                    decision.triggered if decision else "?",
                    pred["quality"],
                )

            return {
                "ok": True,
                "sim_time": self._current_state.timestamp.isoformat(),
                "zone_updates": results,
                "step_count": self._step_count,
                "event_payload": last_event_payload,  # caller awaits event_bus.publish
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
