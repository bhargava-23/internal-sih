"""
T6-01 — XGBoost residual model trainer.

WHAT THIS TRAINS
----------------
XGBoost regression on:

    residual_target = theta_actual_24h - theta_phys_24h

(The corrected forecast = theta_phys_24h + predicted_residual)

DATA CONTRACT
-------------
- Train ONLY on train.csv
- Validation ONLY on validation.csv (early stopping)
- test.csv is NEVER touched during training or tuning
- Feature columns must match the canonical T5 contract exactly

ARTIFACT GATE (docs/10_IMPLEMENTATION_PLAN.docx T6-01)
------------------------------------------------------
Saved alongside the model:
  model_version      : semver string derived from timestamp
  feature_columns    : ordered list used at train time
  parameters         : full XGBoost config dict
  dataset_hash       : SHA-256 of the combined train+val CSV content
  training_window    : {min_timestamp, max_timestamp}
  val_metrics        : {mae, rmse, r2, bias}
  best_iteration     : XGBoost best_ntree_limit from early stopping
  trained_at         : ISO-8601 UTC timestamp

CONSERVATIVE V1 PARAMETERS (docs/06_LAYER2_SPEC.docx §12)
----------------------------------------------------------
  objective        : reg:squarederror
  tree_method      : hist
  learning_rate    : 0.05
  max_depth        : 4
  min_child_weight : 2
  subsample        : 0.80
  colsample_bytree : 0.80
  reg_alpha        : 0.1
  reg_lambda       : 1.0
  n_estimators     : 1000 (capped by early stopping)
  early_stopping_rounds: 30
  seed             : 42 (deterministic)

Source of truth:
  docs/06_LAYER2_SPEC.docx §12, §10
  docs/10_IMPLEMENTATION_PLAN.docx T6-01
  AGENTS.md §7, §26
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import the canonical feature list from T5-02 (single source of truth)
from scripts.build_xgb_dataset import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Approved V1 XGBoost configuration (docs/06_LAYER2_SPEC.docx §12)
# ---------------------------------------------------------------------------

XGB_PARAMS: dict = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 2,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "seed": 42,
    "verbosity": 0,
}

N_ESTIMATORS = 1000
EARLY_STOPPING_ROUNDS = 30

# All feature columns presented to XGBoost in this exact order
ALL_FEATURE_COLUMNS: list[str] = FEATURE_COLUMNS + CATEGORICAL_COLUMNS


# ---------------------------------------------------------------------------
# Dataset hash — identifies the exact training data version
# ---------------------------------------------------------------------------


def _compute_dataset_hash(train_path: Path, val_path: Path) -> str:
    """SHA-256 of the concatenated sorted train + val CSVs (deterministic)."""
    h = hashlib.sha256()
    for path in sorted([train_path, val_path]):
        h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Load and validate split
# ---------------------------------------------------------------------------


def _load_split(
    path: Path,
    feature_cols: list[str],
    target_col: str,
    split_name: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load one CSV split and validate required columns exist."""
    if not path.exists():
        raise FileNotFoundError(
            f"{split_name} split not found: {path}\n"
            "Run scripts/split_dataset.py first."
        )
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{split_name}: missing feature columns: {missing}")
    if target_col not in df.columns:
        raise ValueError(f"{split_name}: missing target column '{target_col}'")

    X = df[feature_cols].astype(float)
    y = df[target_col].astype(float)
    return X, y


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))  # mean error (signed)
    return {"mae": mae, "rmse": rmse, "r2": r2, "bias": bias}


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------


def train(
    train_path: Path = Path("data/synthetic/train.csv"),
    val_path: Path = Path("data/synthetic/validation.csv"),
    model_dir: Path = Path("models"),
) -> dict:
    """
    Train the XGBoost residual model and save all artifacts.

    Args:
        train_path : Path to train.csv (from T5-03).
        val_path   : Path to validation.csv (from T5-03).
        model_dir  : Output directory for model artifacts.

    Returns:
        Metadata dict (same as written to metadata.json).
    """
    feature_cols = ALL_FEATURE_COLUMNS

    # ------------------------------------------------------------------ Load
    logger.info("Loading train split: %s", train_path)
    X_train, y_train = _load_split(train_path, feature_cols, TARGET_COLUMN, "train")
    logger.info("Loading validation split: %s", val_path)
    X_val, y_val = _load_split(val_path, feature_cols, TARGET_COLUMN, "validation")

    logger.info(
        "Train: %d rows | Val: %d rows | Features: %d",
        len(X_train), len(X_val), len(feature_cols),
    )

    # Sanity: no NaN in features
    assert not X_train.isnull().any().any(), "NaN in train features"
    assert not X_val.isnull().any().any(), "NaN in val features"

    # ------------------------------------------------------ Dataset hash
    dataset_hash = _compute_dataset_hash(train_path, val_path)
    logger.info("Dataset hash: %s", dataset_hash[:16] + "...")

    # ------------------------------------------------------ Training window
    train_df_raw = pd.read_csv(train_path, parse_dates=["timestamp"])
    train_df_raw["timestamp"] = pd.to_datetime(train_df_raw["timestamp"], utc=True)
    training_window = {
        "min_timestamp": str(train_df_raw["timestamp"].min()),
        "max_timestamp": str(train_df_raw["timestamp"].max()),
    }

    # ------------------------------------------------------ Build DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)

    # ------------------------------------------------------ Train
    logger.info("Training XGBoost (n_estimators=%d, early_stop=%d) ...",
                N_ESTIMATORS, EARLY_STOPPING_ROUNDS)

    evals_result: dict = {}
    model = xgb.train(
        params=XGB_PARAMS,
        dtrain=dtrain,
        num_boost_round=N_ESTIMATORS,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        evals_result=evals_result,
        verbose_eval=False,
    )

    best_iteration = int(model.best_iteration)
    logger.info("Training complete. Best iteration: %d", best_iteration)

    # ------------------------------------------------------ Validation metrics
    val_pred = model.predict(dval, iteration_range=(0, best_iteration + 1))
    val_metrics = _compute_metrics(y_val.values, val_pred)
    logger.info(
        "Val metrics: MAE=%.6f RMSE=%.6f R2=%.4f Bias=%.6f",
        val_metrics["mae"], val_metrics["rmse"], val_metrics["r2"], val_metrics["bias"],
    )

    # ------------------------------------------------------ Model version
    now_utc = datetime.now(timezone.utc)
    model_version = now_utc.strftime("v1.0.%Y%m%dT%H%M%SZ")

    # ------------------------------------------------------ Save artifacts
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"xgb_residual_{model_version}.ubj"
    model.save_model(str(model_path))
    logger.info("Model saved: %s", model_path)

    # Symlink / copy as "latest" for easy loading
    latest_path = model_dir / "xgb_residual_latest.ubj"
    if latest_path.exists():
        latest_path.unlink()
    # Write a tiny pointer file instead of OS symlink (cross-platform)
    pointer_path = model_dir / "latest_model.txt"
    pointer_path.write_text(model_path.name)

    metadata = {
        "model_version": model_version,
        "model_filename": model_path.name,
        "feature_columns": feature_cols,
        "feature_count": len(feature_cols),
        "parameters": XGB_PARAMS,
        "n_estimators_limit": N_ESTIMATORS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "best_iteration": best_iteration,
        "dataset_hash": dataset_hash,
        "training_window": training_window,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "val_metrics": val_metrics,
        "trained_at": now_utc.isoformat(),
        "data_source_label": "synthetic",
        "validation_claim": (
            "Simulation Validation — metrics computed on synthetic data only. "
            "Not representative of real-world field accuracy."
        ),
    }

    meta_path = model_dir / f"metadata_{model_version}.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Metadata saved: %s", meta_path)

    # Also write latest metadata pointer
    latest_meta_path = model_dir / "latest_metadata.json"
    with open(latest_meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # ------------------------------------------------------ Artifact gate
    logger.info("Running artifact gate verification ...")
    _verify_artifact(model_path, metadata)
    logger.info("Artifact gate: PASSED")

    print("\n" + "=" * 60)
    print("T6-01 TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model version : {model_version}")
    print(f"Artifact      : {model_path}")
    print(f"Best iteration: {best_iteration}")
    print(f"Train rows    : {len(X_train)}")
    print(f"Val rows      : {len(X_val)}")
    print(f"Features      : {len(feature_cols)}")
    print(f"Dataset hash  : {dataset_hash[:16]}...")
    print(f"Val MAE       : {val_metrics['mae']:.6f} m3/m3")
    print(f"Val RMSE      : {val_metrics['rmse']:.6f} m3/m3")
    print(f"Val R2        : {val_metrics['r2']:.4f}")
    print(f"Val Bias      : {val_metrics['bias']:.6f} m3/m3")
    print("=" * 60 + "\n")

    return metadata


# ---------------------------------------------------------------------------
# Artifact gate
# ---------------------------------------------------------------------------


def _verify_artifact(model_path: Path, metadata: dict) -> None:
    """Load the saved model and verify it produces finite predictions."""
    loaded = xgb.Booster()
    loaded.load_model(str(model_path))

    # Verify feature list round-trips
    assert loaded.feature_names == metadata["feature_columns"], (
        "Feature list mismatch after reload"
    )

    # Produce a dummy prediction to verify the model is functional
    dummy = pd.DataFrame(
        np.zeros((1, len(metadata["feature_columns"]))),
        columns=metadata["feature_columns"],
    )
    d_dummy = xgb.DMatrix(dummy, feature_names=metadata["feature_columns"])
    pred = loaded.predict(d_dummy)
    assert np.isfinite(pred).all(), "Model produces non-finite predictions"

    # Verify required metadata keys
    required = [
        "model_version", "feature_columns", "parameters",
        "dataset_hash", "training_window", "val_metrics",
        "best_iteration", "trained_at",
    ]
    for k in required:
        assert k in metadata, f"Missing metadata key: {k}"


def load_latest_model(model_dir: Path = Path("models")) -> tuple[xgb.Booster, dict]:
    """
    Load the latest saved model and its metadata.

    Returns:
        (booster, metadata_dict)
    """
    pointer_path = model_dir / "latest_model.txt"
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"No model pointer found in {model_dir}. "
            "Run scripts/train_xgb.py first."
        )
    model_filename = pointer_path.read_text().strip()
    model_path = model_dir / model_filename

    booster = xgb.Booster()
    booster.load_model(str(model_path))

    meta_path = model_dir / "latest_metadata.json"
    with open(meta_path) as f:
        metadata = json.load(f)

    return booster, metadata


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    )
    parser = argparse.ArgumentParser(description="T6-01: XGBoost residual model trainer")
    parser.add_argument("--train", type=Path, default=Path("data/synthetic/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/synthetic/validation.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    train(train_path=args.train, val_path=args.val, model_dir=args.model_dir)
