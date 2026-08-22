# AquaSence AI — Quick Start

**Team Rocket · SIH 2026 · Problem Statement SIH260220**

V1 simulation-driven prototype. All field values are simulated. Not field-validated.

---

## Prerequisites

- Python 3.13 (via `py -3.13`)
- `uv` (installed automatically via `py -3.13 -m uv`)
- Node.js ≥ 18 with npm

---

## Start the Backend

```cmd
cd backend
py -3.13 -m uv run uvicorn app.main:app --reload
```

Backend starts at **http://localhost:8000**

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/api/v1/health
- Scenarios: http://localhost:8000/api/v1/simulation/scenarios

> **Model artifact** is automatically discovered from `models/latest_model.txt`.
> No manual model path configuration needed.

> **Database** auto-bootstraps at `backend/aquasence.db` on first run.

---

## Start the Frontend

In a second terminal:

```cmd
cd frontend
npm install   # first time only
npm run dev
```

Frontend starts at **http://localhost:5173**

- Vite proxies all `/api/v1/*` and `/ws` requests to the backend.
- WebSocket reconnects automatically.

---

## Run the Demo (Judge Flow)

1. Open http://localhost:5173
2. Navigate to **Zone Overview** (auto-redirect)
3. In **Scenario Controls**, select a scenario:
   - **SCN-001 Healthy Zone** — baseline, no irrigation expected
   - **SCN-002 Drying Zone** — valve opens, irrigation triggered
   - **SCN-003 Rain Incoming** — deferred irrigation (forecast rain)
   - **SCN-004 High ET** — high ET₀/ETc, demand increases
   - **SCN-005 Delivery Anomaly** — flow below threshold, alert shown
4. Click **Step +1h** to advance one simulation hour
5. Observe: root-zone moisture, ET₀/ETc, 24h prediction, irrigation decision, valve state
6. Navigate to the zone card → **View 24h forecast** to see physics vs XGBoost correction
7. Navigate to **Engineering** to see model metrics (Simulation Validation label)
8. Click **Reset** and select a different scenario

---

## End-to-End Validation

```cmd
py -3.13 -m uv run --project backend python scripts/e2e_validate.py
```

Expected: ALL 5 SCENARIOS PASSED (reproducible with fixed seeds)

---

## Full Backend Test Suite

```cmd
py -3.13 -m uv run --project backend python -m pytest backend/tests/ -q --tb=short
```

Expected: 946 passed

---

## Model Artifact

| File | Description |
|------|-------------|
| `models/latest_model.txt` | Pointer to current model filename |
| `models/latest_metadata.json` | Version, feature list, val metrics |
| `models/xgb_residual_v1.0.*.ubj` | XGBoost Booster binary |
| `models/feature_importance.json` | Feature importance scores |

Model version: **v1.0.20260821T031835Z**  
Val MAE: 0.001750 · RMSE: 0.002241 · R²: 0.927  
Label: **Simulation Validation** — synthetic data only

> **Retrain** (not required for demo):
> ```cmd
> py -3.13 -m uv run --project backend python ml/train.py
> ```

---

## Architecture

```
Simulated Inputs
      ↓
Layer 1 Agronomic Engine  (deterministic, FAO-compatible)
      ↓
Physics Forward Forecast  (+24h root-zone moisture)
      ↓
XGBoost Residual Model    (corrects physics systematic error)
      ↓
Decision Engine           (sole authority for irrigation trigger)
      ↓
Simulated Valve           (actuator with flow/pressure verification)
      ↓
Feedback Logging
```

**Rules (AGENTS.md):**
- XGBoost never directly controls the valve.
- Decision engine is the sole irrigation authority.
- No agronomic equations computed in the browser.
- All simulation metrics labeled "Simulation Validation".

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Frontend shows "Backend unavailable" | Start the FastAPI backend first |
| Model shows "unavailable" | Check `models/latest_model.txt` exists |
| WebSocket "—" (disconnected) | Reload page; backend must be running |
| Scenarios show empty list | Backend not running or route not registered |
| Reset doesn't clear data | Click Reset, then refresh the page |
