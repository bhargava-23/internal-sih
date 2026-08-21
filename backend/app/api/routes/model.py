"""
Model and prediction API routes — T8-04.

  GET /api/v1/model/status       — Current XGBoost model status
  GET /api/v1/model/metrics      — Training/eval metrics from T6 artifacts
  GET /api/v1/model/features     — Feature importance from T6 artifacts
  GET /api/v1/model/prediction   — Latest 24h prediction

RULES:
  - Read T6 artifacts from disk; never fabricate metrics.
  - Metrics are labeled "Simulation Validation" per AGENTS.md §22.
  - Response includes model version and artifact path.
  - Missing artifact returns 200 with status "unavailable", not 500.

Source of truth:
  docs/04_BACKEND_SCHEMA.docx §8.4
  docs/06_LAYER2_SPEC.docx §7 (evaluation metrics)
  AGENTS.md §22 (Model Claim Rules), §26 (Model Artifacts)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/model", tags=["model"])

# Paths to T6 artifacts (relative to backend/data/)
_ARTIFACTS_DIR = Path(__file__).parent.parent.parent.parent / "data"
_METRICS_FILE = _ARTIFACTS_DIR / "xgb_metrics.json"
_FEATURES_FILE = _ARTIFACTS_DIR / "feature_importance.json"
_MODEL_FILE = _ARTIFACTS_DIR / "xgb_residual_model.pkl"
_METADATA_FILE = _ARTIFACTS_DIR / "model_metadata.json"


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("Model artifact not found or invalid: %s — %s", path, e)
        return None


@router.get("/status", summary="XGBoost model status")
def get_model_status() -> dict[str, Any]:
    """
    Return model availability and version.

    Reads model_metadata.json produced during T6 training.
    Returns status='unavailable' if the artifact is missing.
    """
    meta = _load_json(_METADATA_FILE)
    if meta is None:
        return {
            "status": "unavailable",
            "reason": "Model artifact not found. Run the training pipeline (ml/train.py).",
            "model_version": None,
        }

    return {
        "status": "available",
        "model_version": meta.get("model_version"),
        "trained_at": meta.get("trained_at"),
        "n_features": meta.get("n_features"),
        "feature_names": meta.get("feature_names"),
        "validation_label": "Simulation Validation",  # AGENTS.md §22
        "artifact_path": str(_MODEL_FILE.relative_to(_ARTIFACTS_DIR.parent)),
    }


@router.get("/metrics", summary="Model training and evaluation metrics")
def get_metrics() -> dict[str, Any]:
    """
    Return training, validation, and test metrics from T6.

    All metrics are labeled 'Simulation Validation'.
    Never presents simulation accuracy as field-validated accuracy.
    """
    metrics = _load_json(_METRICS_FILE)
    if metrics is None:
        return {
            "status": "unavailable",
            "validation_label": "Simulation Validation",
            "metrics": None,
        }

    return {
        "status": "ok",
        "validation_label": "Simulation Validation",  # AGENTS.md §22 — never claim field accuracy
        "metrics": {
            "train": metrics.get("train"),
            "validation": metrics.get("validation"),
            "test": metrics.get("test"),
        },
        "model_version": metrics.get("model_version"),
    }


@router.get("/features", summary="Feature importance from trained XGBoost model")
def get_feature_importance() -> dict[str, Any]:
    """Return feature importance scores from the T6-trained model."""
    features = _load_json(_FEATURES_FILE)
    if features is None:
        return {
            "status": "unavailable",
            "features": None,
        }

    return {
        "status": "ok",
        "model_version": features.get("model_version"),
        "validation_label": "Simulation Validation",
        "importance_type": features.get("importance_type", "gain"),
        "features": features.get("features"),  # list of {name, score} sorted descending
    }


@router.get("/prediction", summary="Latest 24h XGBoost prediction")
def get_latest_prediction() -> dict[str, Any]:
    """
    Return the most recent physics-forward + XGBoost corrected 24h prediction.
    Reads from simulation engine's last prediction, not from the database.
    """
    from app.services.simulation_service import simulation_service
    pred = simulation_service.last_prediction
    if pred is None:
        return {
            "status": "unavailable",
            "reason": "No prediction generated yet. Advance the simulation.",
            "prediction": None,
        }

    return {
        "status": "ok",
        "prediction": {
            "physics_theta_24h": round(pred.get("physics_theta_24h", 0.0), 4),
            "residual_correction": round(pred.get("residual_correction", 0.0), 5),
            "final_theta_24h": round(pred.get("final_theta_24h", 0.0), 4),
            "model_version": pred.get("model_version"),
            "quality": pred.get("quality", "ok"),
        },
        "validation_label": "Simulation Validation",
    }
