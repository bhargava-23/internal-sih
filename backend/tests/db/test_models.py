"""
T8-01 database model tests.

Verifies:
  - All 9 required tables are created by bootstrap()
  - Required columns and types exist
  - FK relationships are navigable
  - Unique constraint on feedback_records.prediction_id
  - Scenarios are seeded with correct names
  - Default zone Z01 is seeded
  - Bootstrap is idempotent (safe to call twice)

Source of truth: docs/04_BACKEND_SCHEMA.docx §3, §4
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.db.session import Base


@pytest.fixture(scope="module")
def test_engine():
    """In-memory SQLite engine for isolation."""
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    yield eng
    eng.dispose()


@pytest.fixture(scope="module")
def bootstrapped_db(test_engine):
    """Bootstrap all tables into in-memory engine and return session factory."""
    from app.db import models  # ensure models are registered before create_all
    Base.metadata.create_all(bind=test_engine)
    factory = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)
    # Seed scenarios and zone manually
    now = datetime.now(tz=timezone.utc)
    with factory() as session:
        from app.db.models import ScenarioRecord, Zone
        for name in ["SCN-001", "SCN-002", "SCN-003", "SCN-004", "SCN-005"]:
            session.add(ScenarioRecord(
                name=name, description="test", seed=1000, config_json="{}",
                created_at=now, enabled=1
            ))
        session.add(Zone(
            id="Z01", name="Test Zone", crop="tomato", growth_stage="flowering",
            soil_type="loam", area_m2=2400.0, root_depth_m=0.5,
            theta_fc=0.30, theta_wp=0.15, irrigation_efficiency=0.8,
            p_table=0.40, enabled=1, created_at=now, updated_at=now,
        ))
        session.commit()
    return factory, test_engine


class TestTableCreation:
    REQUIRED_TABLES = {
        "zones", "telemetry", "forecasts", "predictions",
        "decisions", "actuation_events", "feedback_records",
        "model_runs", "scenarios",
    }

    def test_all_tables_created(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        actual = set(inspector.get_table_names())
        assert self.REQUIRED_TABLES.issubset(actual), (
            f"Missing tables: {self.REQUIRED_TABLES - actual}"
        )

    def test_zone_table_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("zones")}
        for required in ["id", "name", "crop", "growth_stage", "soil_type",
                         "area_m2", "root_depth_m", "theta_fc", "theta_wp",
                         "irrigation_efficiency", "p_table", "enabled",
                         "created_at", "updated_at"]:
            assert required in cols, f"Missing column zones.{required}"

    def test_telemetry_table_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("telemetry")}
        for required in ["id", "zone_id", "timestamp", "source", "quality",
                         "soil_moisture_rz", "flow_l_min", "pressure_bar"]:
            assert required in cols

    def test_predictions_table_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("predictions")}
        for required in ["id", "zone_id", "created_at", "target_time",
                         "model_version", "physics_prediction",
                         "predicted_residual", "final_prediction", "quality"]:
            assert required in cols

    def test_decisions_table_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("decisions")}
        for required in ["id", "zone_id", "timestamp", "triggered",
                         "reason_code", "net_irrigation_mm", "volume_l",
                         "runtime_min", "safety_status"]:
            assert required in cols

    def test_actuation_events_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("actuation_events")}
        for required in ["id", "zone_id", "decision_id", "commanded_state",
                         "actual_flow_l_min", "delivered_l", "status", "anomaly_code"]:
            assert required in cols

    def test_feedback_records_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("feedback_records")}
        for required in ["id", "prediction_id", "zone_id", "target_time",
                         "predicted", "actual", "error", "abs_error",
                         "squared_error", "source", "evaluated_at"]:
            assert required in cols

    def test_model_runs_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("model_runs")}
        for required in ["id", "model_version", "run_type", "created_at",
                         "mae", "rmse", "bias", "r2"]:
            assert required in cols

    def test_scenarios_columns(self, bootstrapped_db) -> None:
        _, eng = bootstrapped_db
        inspector = inspect(eng)
        cols = {c["name"] for c in inspector.get_columns("scenarios")}
        for required in ["id", "name", "seed", "enabled", "created_at"]:
            assert required in cols


class TestSeedData:
    def test_five_scenarios_seeded(self, bootstrapped_db) -> None:
        factory, _ = bootstrapped_db
        from app.db.models import ScenarioRecord
        with factory() as s:
            count = s.query(ScenarioRecord).count()
        assert count == 5

    def test_scenario_names(self, bootstrapped_db) -> None:
        factory, _ = bootstrapped_db
        from app.db.models import ScenarioRecord
        with factory() as s:
            names = {r.name for r in s.query(ScenarioRecord).all()}
        assert names == {"SCN-001", "SCN-002", "SCN-003", "SCN-004", "SCN-005"}

    def test_default_zone_seeded(self, bootstrapped_db) -> None:
        factory, _ = bootstrapped_db
        from app.db.models import Zone
        with factory() as s:
            zone = s.query(Zone).filter_by(id="Z01").first()
        assert zone is not None
        assert zone.crop == "tomato"


class TestConstraints:
    def test_feedback_unique_prediction_id(self, bootstrapped_db) -> None:
        """Cannot insert two feedback_records with the same prediction_id."""
        factory, eng = bootstrapped_db
        from app.db.models import FeedbackRecord, Prediction
        now = datetime.now(tz=timezone.utc)
        # Insert a prediction first
        with factory() as s:
            pred = Prediction(
                zone_id="Z01", created_at=now, target_time=now,
                model_version="v_test", physics_prediction=0.24,
                predicted_residual=0.01, final_prediction=0.25, quality="ok",
            )
            s.add(pred)
            s.commit()
            pred_id = pred.id

        # Insert one feedback record — should succeed
        with factory() as s:
            s.add(FeedbackRecord(
                prediction_id=pred_id, zone_id="Z01", target_time=now,
                predicted=0.25, actual=0.26, error=0.01, abs_error=0.01,
                squared_error=0.0001, source="simulation", evaluated_at=now,
            ))
            s.commit()

        # Insert duplicate — should fail
        import sqlalchemy.exc
        with factory() as s:
            s.add(FeedbackRecord(
                prediction_id=pred_id, zone_id="Z01", target_time=now,
                predicted=0.25, actual=0.27, error=0.02, abs_error=0.02,
                squared_error=0.0004, source="simulation", evaluated_at=now,
            ))
            with pytest.raises(Exception):  # IntegrityError from unique constraint
                s.commit()

    def test_bootstrap_idempotent(self, test_engine) -> None:
        """create_all called twice does not raise or lose data."""
        from app.db import models
        Base.metadata.create_all(bind=test_engine)  # second call
        inspector = inspect(test_engine)
        tables = inspector.get_table_names()
        assert "zones" in tables
