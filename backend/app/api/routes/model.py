"""
Model and prediction API routes — T8-04.

  GET /api/v1/model/status       — Current XGBoost model status
  GET /api/v1/model/metrics      — Training/eval metrics from T6 artifacts
  GET /api/v1/model/features     — Feature importance from T6 artifacts
  GET /api/v1/model/prediction   — Latest 24h prediction

RULES:
  - Read T6 artifacts from models/ (canonical repo-root location).
  - Never fabricate metrics.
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

# ---------------------------------------------------------------------------
# T6 artifact paths — canonical location is <repo_root>/models/
# The model.py file lives at backend/app/api/routes/model.py
# → 4 parents up = repo root
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).parent.parent.parent.parent.parent  # repo root
_MODELS_DIR = _REPO_ROOT / "models"
_METADATA_FILE = _MODELS_DIR / "latest_metadata.json"
_MODEL_PTR = _MODELS_DIR / "latest_model.txt"
_FEATURES_FILE = _MODELS_DIR / "feature_importance.json"


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("Model artifact not found or invalid: %s — %s", path, e)
        return None


def _model_filename() -> str | None:
    """Read the canonical model filename from the pointer file."""
    if not _MODEL_PTR.exists():
        return None
    return _MODEL_PTR.read_text(encoding="utf-8").strip()


@router.get("/status", summary="XGBoost model status")
def get_model_status() -> dict[str, Any]:
    """
    Return model availability and version.

    Reads latest_metadata.json from models/ (produced by ml/train.py — T6).
    Returns status='unavailable' if the artifact is missing.
    """
    meta = _load_json(_METADATA_FILE)
    model_file = _model_filename()

    if meta is None or model_file is None:
        return {
            "status": "unavailable",
            "reason": "Model artifact not found. Run: py -3.13 -m uv run --project backend python ml/train.py",
            "model_version": None,
        }

    model_path = _MODELS_DIR / model_file
    if not model_path.exists():
        return {
            "status": "unavailable",
            "reason": f"Model file '{model_file}' listed in latest_model.txt but not found.",
            "model_version": meta.get("model_version"),
        }

    return {
        "status": "available",
        "model_version": meta.get("model_version"),
        "trained_at": meta.get("trained_at"),
        "n_features": meta.get("feature_count"),
        "feature_names": meta.get("feature_columns"),
        "validation_label": "Simulation Validation",  # AGENTS.md §22
        "artifact_path": str(model_path.relative_to(_REPO_ROOT)),
        "val_metrics": meta.get("val_metrics"),
        "best_iteration": meta.get("best_iteration"),
        "train_rows": meta.get("train_rows"),
        "val_rows": meta.get("val_rows"),
        "data_source_label": meta.get("data_source_label"),
        "validation_claim": meta.get("validation_claim"),
    }


@router.get("/metrics", summary="Model training and evaluation metrics")
def get_metrics() -> dict[str, Any]:
    """
    Return validation metrics from T6.

    All metrics are labeled 'Simulation Validation'.
    Never presents simulation accuracy as field-validated accuracy.
    """
    meta = _load_json(_METADATA_FILE)
    if meta is None:
        return {
            "status": "unavailable",
            "validation_label": "Simulation Validation",
            "metrics": None,
        }

    val = meta.get("val_metrics", {})
    return {
        "status": "ok",
        "validation_label": "Simulation Validation",  # AGENTS.md §22
        "model_version": meta.get("model_version"),
        "metrics": {
            # T6 only produces val_metrics from the chronological split.
            # Train/test splits are not separately stored in metadata.
            "validation": {
                "mae": val.get("mae"),
                "rmse": val.get("rmse"),
                "r2": val.get("r2"),
                "bias": val.get("bias"),
            },
        },
        "best_iteration": meta.get("best_iteration"),
        "train_rows": meta.get("train_rows"),
        "val_rows": meta.get("val_rows"),
        "training_window": meta.get("training_window"),
        "validation_claim": meta.get("validation_claim"),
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
            "quality": pred.get("quality", "degraded"),
        },
        "validation_label": "Simulation Validation",
    }
