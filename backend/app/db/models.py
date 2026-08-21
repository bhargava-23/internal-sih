"""
SQLAlchemy ORM models — T8-01.

Implements all approved tables from docs/04_BACKEND_SCHEMA.docx §3–§4:
  - zones
  - telemetry
  - forecasts
  - predictions
  - decisions
  - actuation_events
  - feedback_records
  - model_runs
  - scenarios

RULES:
  - No PostgreSQL, Redis, or new infrastructure.
  - SQLite only via existing engine.
  - Primary keys and FK relationships match the spec exactly.
  - No extra tables, no schema changes.

Source of truth: docs/04_BACKEND_SCHEMA.docx §3, §4
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


# ---------------------------------------------------------------------------
# zones
# ---------------------------------------------------------------------------


class Zone(Base):
    """
    Static configuration for each irrigation zone.
    One row = one simulated field zone.
    docs/04_BACKEND_SCHEMA.docx §3.1
    """
    __tablename__ = "zones"

    id: Mapped[str] = mapped_column(String, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    crop: Mapped[str] = mapped_column(String, nullable=False)
    growth_stage: Mapped[str] = mapped_column(String, nullable=False)
    soil_type: Mapped[str] = mapped_column(String, nullable=False)
    area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    root_depth_m: Mapped[float] = mapped_column(Float, nullable=False)
    theta_fc: Mapped[float] = mapped_column(Float, nullable=False)
    theta_wp: Mapped[float] = mapped_column(Float, nullable=False)
    irrigation_efficiency: Mapped[float] = mapped_column(Float, nullable=False)
    p_table: Mapped[float] = mapped_column(Float, nullable=False)
    enabled: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    # Relationships
    telemetry_records: Mapped[list["Telemetry"]] = relationship(
        "Telemetry", back_populates="zone", lazy="select"
    )
    predictions: Mapped[list["Prediction"]] = relationship(
        "Prediction", back_populates="zone", lazy="select"
    )
    decisions: Mapped[list["Decision"]] = relationship(
        "Decision", back_populates="zone", lazy="select"
    )


# ---------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------


class Telemetry(Base):
    """
    Observed or simulated sensor/environment records. Append-only.
    docs/04_BACKEND_SCHEMA.docx §3.2
    """
    __tablename__ = "telemetry"
    __table_args__ = (
        Index("ix_telemetry_zone_timestamp", "zone_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String, ForeignKey("zones.id"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False)          # simulation_v1 / hardware_mqtt_future
    quality: Mapped[str] = mapped_column(String, nullable=False)         # valid / filtered / rejected / stale
    temperature_c: Mapped[float | None] = mapped_column(Float)
    relative_humidity_pct: Mapped[float | None] = mapped_column(Float)
    wind_speed_mps: Mapped[float | None] = mapped_column(Float)
    solar_radiation_mj_m2_day: Mapped[float | None] = mapped_column(Float)
    rainfall_mm: Mapped[float | None] = mapped_column(Float)
    soil_moisture_rz: Mapped[float | None] = mapped_column(Float)
    flow_l_min: Mapped[float | None] = mapped_column(Float)
    pressure_bar: Mapped[float | None] = mapped_column(Float)
    irrigation_volume_l: Mapped[float | None] = mapped_column(Float)
    metadata_json: Mapped[str | None] = mapped_column(Text)

    zone: Mapped["Zone"] = relationship("Zone", back_populates="telemetry_records")


# ---------------------------------------------------------------------------
# forecasts
# ---------------------------------------------------------------------------


class Forecast(Base):
    """
    Weather forecast records fetched from Open-Meteo.
    docs/04_BACKEND_SCHEMA.docx §3.3
    """
    __tablename__ = "forecasts"
    __table_args__ = (
        Index("ix_forecasts_issued_valid", "issued_at", "valid_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issued_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    valid_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    provider: Mapped[str] = mapped_column(String, nullable=False)        # open_meteo_v1
    temperature_c: Mapped[float | None] = mapped_column(Float)
    relative_humidity_pct: Mapped[float | None] = mapped_column(Float)
    wind_speed_mps: Mapped[float | None] = mapped_column(Float)
    precipitation_mm: Mapped[float | None] = mapped_column(Float)
    solar_radiation_mj_m2_day: Mapped[float | None] = mapped_column(Float)
    et0_mm_day: Mapped[float | None] = mapped_column(Float)
    raw_json: Mapped[str | None] = mapped_column(Text)


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------


class Prediction(Base):
    """
    Layer 2 XGBoost residual predictions.
    docs/04_BACKEND_SCHEMA.docx §3.4
    """
    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_zone_created", "zone_id", "created_at"),
        Index("ix_predictions_target_time", "target_time"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String, ForeignKey("zones.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    target_time: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    physics_prediction: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_residual: Mapped[float] = mapped_column(Float, nullable=False)
    final_prediction: Mapped[float] = mapped_column(Float, nullable=False)
    feature_snapshot_json: Mapped[str | None] = mapped_column(Text)
    forecast_snapshot_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("forecasts.id"))
    quality: Mapped[str] = mapped_column(String, nullable=False, default="ok")  # ok / degraded / physics_only
    notes: Mapped[str | None] = mapped_column(Text)

    zone: Mapped["Zone"] = relationship("Zone", back_populates="predictions")
    decisions: Mapped[list["Decision"]] = relationship("Decision", back_populates="prediction")
    feedback: Mapped[list["FeedbackRecord"]] = relationship("FeedbackRecord", back_populates="prediction")


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------


class Decision(Base):
    """
    Irrigation decision records.
    docs/04_BACKEND_SCHEMA.docx §3.5
    """
    __tablename__ = "decisions"
    __table_args__ = (
        Index("ix_decisions_zone_timestamp", "zone_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String, ForeignKey("zones.id"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    triggered: Mapped[int] = mapped_column(Integer, nullable=False, default=0)  # 0/1
    predictive_warning: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reason_code: Mapped[str] = mapped_column(String, nullable=False)
    net_irrigation_mm: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    gross_irrigation_mm: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    volume_l: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    runtime_min: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    safety_status: Mapped[str] = mapped_column(String, nullable=False)
    manual_override: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prediction_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("predictions.id"))

    zone: Mapped["Zone"] = relationship("Zone", back_populates="decisions")
    prediction: Mapped["Prediction | None"] = relationship("Prediction", back_populates="decisions")
    actuation_events: Mapped[list["ActuationEvent"]] = relationship(
        "ActuationEvent", back_populates="decision"
    )


# ---------------------------------------------------------------------------
# actuation_events
# ---------------------------------------------------------------------------


class ActuationEvent(Base):
    """
    Valve actuation records.
    docs/04_BACKEND_SCHEMA.docx §4.1
    """
    __tablename__ = "actuation_events"
    __table_args__ = (
        Index("ix_actuation_zone_started", "zone_id", "started_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String, ForeignKey("zones.id"), nullable=False)
    decision_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("decisions.id"))
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    commanded_state: Mapped[str] = mapped_column(String, nullable=False)     # OPEN / CLOSE
    expected_flow_l_min: Mapped[float | None] = mapped_column(Float)
    actual_flow_l_min: Mapped[float | None] = mapped_column(Float)
    pressure_bar: Mapped[float | None] = mapped_column(Float)
    delivered_l: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String, nullable=False)              # completed / aborted / anomaly
    anomaly_code: Mapped[str | None] = mapped_column(String)

    decision: Mapped["Decision | None"] = relationship("Decision", back_populates="actuation_events")


# ---------------------------------------------------------------------------
# feedback_records
# ---------------------------------------------------------------------------


class FeedbackRecord(Base):
    """
    Resolved prediction vs. actual outcome records.
    docs/04_BACKEND_SCHEMA.docx §4.2
    """
    __tablename__ = "feedback_records"
    __table_args__ = (
        UniqueConstraint("prediction_id", name="uq_feedback_prediction"),
        Index("ix_feedback_zone_target", "zone_id", "target_time"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(Integer, ForeignKey("predictions.id"), nullable=False)
    zone_id: Mapped[str] = mapped_column(String, ForeignKey("zones.id"), nullable=False)
    target_time: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    predicted: Mapped[float] = mapped_column(Float, nullable=False)
    actual: Mapped[float] = mapped_column(Float, nullable=False)
    error: Mapped[float] = mapped_column(Float, nullable=False)
    abs_error: Mapped[float] = mapped_column(Float, nullable=False)
    squared_error: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    prediction: Mapped["Prediction"] = relationship("Prediction", back_populates="feedback")


# ---------------------------------------------------------------------------
# model_runs
# ---------------------------------------------------------------------------


class ModelRun(Base):
    """
    XGBoost training/evaluation run metadata.
    docs/04_BACKEND_SCHEMA.docx §4.3
    """
    __tablename__ = "model_runs"
    __table_args__ = (
        Index("ix_model_runs_version", "model_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    run_type: Mapped[str] = mapped_column(String, nullable=False)   # train / evaluate / backtest / baseline
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    dataset_hash: Mapped[str | None] = mapped_column(String)
    train_start: Mapped[datetime | None] = mapped_column(DateTime)
    train_end: Mapped[datetime | None] = mapped_column(DateTime)
    val_start: Mapped[datetime | None] = mapped_column(DateTime)
    val_end: Mapped[datetime | None] = mapped_column(DateTime)
    test_start: Mapped[datetime | None] = mapped_column(DateTime)
    test_end: Mapped[datetime | None] = mapped_column(DateTime)
    mae: Mapped[float | None] = mapped_column(Float)
    rmse: Mapped[float | None] = mapped_column(Float)
    bias: Mapped[float | None] = mapped_column(Float)
    r2: Mapped[float | None] = mapped_column(Float)
    nrmse: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str | None] = mapped_column(Text)


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------


class ScenarioRecord(Base):
    """
    Demo scenario configuration records.
    docs/04_BACKEND_SCHEMA.docx §4.4
    """
    __tablename__ = "scenarios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    config_json: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    enabled: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
