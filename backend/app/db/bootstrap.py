"""
Database bootstrap — T8-01.

Creates all SQLAlchemy tables and seeds the five approved V1 scenarios
and a default Zone Z01.

RULES:
  - Idempotent: calling bootstrap() multiple times is safe.
  - Only approved data from scenario spec is seeded.
  - No faker/placeholder data.

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §3, §4
  docs/02_SIMULATION_PROTOTYPE_SPEC.docx (scenario identifiers)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from sqlalchemy import inspect

from app.db.session import Base, engine, SessionLocal
from app.db.models import ScenarioRecord, Zone

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------

_DEFAULT_ZONE = {
    "id": "Z01",
    "name": "Demonstration Zone — Tomato",
    "crop": "tomato",
    "growth_stage": "flowering",
    "soil_type": "loam",
    "area_m2": 2400.0,
    "root_depth_m": 0.5,
    "theta_fc": 0.30,
    "theta_wp": 0.15,
    "irrigation_efficiency": 0.80,
    "p_table": 0.40,
    "enabled": 1,
}

_SCENARIOS = [
    {
        "name": "SCN-001",
        "description": "Healthy: root zone sufficiently wet. Expected: no irrigation, monitoring continues.",
        "seed": 1001,
        "config_json": json.dumps({"initial_moisture_fraction": 0.95}),
    },
    {
        "name": "SCN-002",
        "description": "Drying: low moisture + high evaporative demand. Expected: Layer 1 triggers, XGBoost predicts depletion, valve opens.",
        "seed": 1002,
        "config_json": json.dumps({"initial_moisture_fraction": 0.50, "temperature_c": 35.0}),
    },
    {
        "name": "SCN-003",
        "description": "Rain incoming: moderately dry + forecast rainfall. Expected: forecast defers/reduces irrigation.",
        "seed": 1003,
        "config_json": json.dumps({"initial_moisture_fraction": 0.60, "forecast_rain_mm": 15.0}),
    },
    {
        "name": "SCN-004",
        "description": "High ET: high temperature + low humidity + strong radiation. Expected: ET0/ETc increase, irrigation demand rises.",
        "seed": 1004,
        "config_json": json.dumps({"temperature_c": 40.0, "humidity_pct": 20.0, "radiation_mj": 25.0}),
    },
    {
        "name": "SCN-005",
        "description": "Delivery anomaly: valve commanded but simulated flow is below expected. Expected: deviation logged, alert shown.",
        "seed": 1005,
        "config_json": json.dumps({"flow_anomaly": True, "actual_flow_fraction": 0.25}),
    },
]


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def bootstrap() -> None:
    """
    Create all database tables and seed initial data.

    Safe to call multiple times (idempotent).
    Uses create_all (checkfirst=True internally in SQLAlchemy).
    """
    logger.info("Running database bootstrap ...")
    Base.metadata.create_all(bind=engine)
    logger.info("Tables created.")
    _seed_scenarios()
    _seed_default_zone()
    logger.info("Bootstrap complete.")


def _seed_scenarios() -> None:
    """Insert the five approved scenarios if they don't already exist."""
    with SessionLocal() as session:
        now = datetime.now(tz=timezone.utc)
        for s in _SCENARIOS:
            exists = session.query(ScenarioRecord).filter_by(name=s["name"]).first()
            if exists is None:
                session.add(ScenarioRecord(
                    name=s["name"],
                    description=s["description"],
                    seed=s["seed"],
                    config_json=s["config_json"],
                    created_at=now,
                    enabled=1,
                ))
        session.commit()
    logger.info("Scenarios seeded.")


def _seed_default_zone() -> None:
    """Insert Zone Z01 if it does not already exist."""
    with SessionLocal() as session:
        exists = session.query(Zone).filter_by(id="Z01").first()
        if exists is None:
            now = datetime.now(tz=timezone.utc)
            session.add(Zone(
                **_DEFAULT_ZONE,
                created_at=now,
                updated_at=now,
            ))
            session.commit()
    logger.info("Default zone Z01 seeded.")


def table_names() -> list[str]:
    """Return list of all table names in the database."""
    inspector = inspect(engine)
    return inspector.get_table_names()
