"""
T6-02 — XGBoost held-out evaluation.

Compares three forecasting methods on test.csv ONLY:
  1. Persistence baseline
  2. Physics-only 24h forecast (theta_phys_24h from Layer 1)
  3. Physics + XGBoost residual correction (corrected forecast)

Metrics (docs/06_LAYER2_SPEC.docx §13):
  - MAE       : Mean Absolute Error
  - RMSE      : Root Mean Squared Error
  - R²        : Coefficient of determination
  - Bias (ME) : Mean signed error (positive = over-prediction)
  - NSE       : Nash-Sutcliffe Efficiency (hydrologic skill)
  - Threshold error : fraction of rows where |error| > RAW trigger threshold

Irrigation-relevant metrics:
  - Threshold MAE : MAE restricted to rows where actual moisture < RAW
                    (the decision-critical zone)
  - Post-rain MAE : MAE for rows with rain_mm > 1.0
  - High-ET MAE   : MAE for rows with et0_mm > 5.0 (high demand)

IMPORTANT:
  - test.csv is read-only; never modify it here
  - evaluation uses best_iteration from training metadata
  - all metrics are on held-out data; no post-hoc tuning

Source of truth:
  docs/06_LAYER2_SPEC.docx §13
  docs/10_IMPLEMENTATION_PLAN.docx T6-02
  AGENTS.md §22 (Model Claim Rules)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scripts.train_xgb import ALL_FEATURE_COLUMNS, load_latest_model

logger = logging.getLogger(__name__)

# Threshold below which irrigation is relevant (proxy: fraction of RAW)
# RAW varies per scenario; we use a fixed approximate threshold for aggregate analysis
_MOISTURE_THRESHOLD_PROXY = 0.15  # m3/m3 — close to typical RAW trigger


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency. 1 = perfect. 0 = climatology. <0 = worse."""
    numerator = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator == 0:
        return float("nan")
    return float(1.0 - numerator / denominator)


def _compute_full_metrics(y_true: np.ndarray, y_pred: np.ndarray, name: str = "") -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    nse = _nse(y_true, y_pred)
    return {
        "method": name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias": bias,
        "nse": nse,
    }


def _irrigation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    df: pd.DataFrame,
    method_name: str,
) -> dict:
    """Compute irrigation-relevant subset metrics."""
    results: dict = {}

    # Threshold (near-RAW) rows — where actual moisture is low
    if "theta_rz" in df.columns:
        near_raw_mask = df["theta_rz"].values < _MOISTURE_THRESHOLD_PROXY
        if near_raw_mask.sum() > 0:
            results["threshold_mae"] = float(
                mean_absolute_error(y_true[near_raw_mask], y_pred[near_raw_mask])
            )
            results["threshold_rows"] = int(near_raw_mask.sum())
        else:
            results["threshold_mae"] = None
            results["threshold_rows"] = 0

    # Post-rain rows
    if "rain_mm" in df.columns:
        rain_mask = df["rain_mm"].values > 1.0
        if rain_mask.sum() > 0:
            results["post_rain_mae"] = float(
                mean_absolute_error(y_true[rain_mask], y_pred[rain_mask])
            )
            results["post_rain_rows"] = int(rain_mask.sum())
        else:
            results["post_rain_mae"] = None
            results["post_rain_rows"] = 0

    # High-ET rows
    if "et0_mm" in df.columns:
        high_et_mask = df["et0_mm"].values > 5.0
        if high_et_mask.sum() > 0:
            results["high_et_mae"] = float(
                mean_absolute_error(y_true[high_et_mask], y_pred[high_et_mask])
            )
            results["high_et_rows"] = int(high_et_mask.sum())
        else:
            results["high_et_mae"] = None
            results["high_et_rows"] = 0

    # Threshold crossing error: fraction where |error| exceeds 0.005 m3/m3
    error = np.abs(y_pred - y_true)
    results["pct_error_gt_5mm"] = float(np.mean(error > 0.005))

    return results


# ---------------------------------------------------------------------------
# Persistence baseline
# ---------------------------------------------------------------------------

def _persistence_baseline(df: pd.DataFrame) -> np.ndarray:
    """
    Persistence: predict current theta_rz as the 24h-ahead moisture.
    This is the naive 'nothing changes' baseline.
    """
    return df["theta_rz"].values.copy()


# ---------------------------------------------------------------------------
# Evaluation entry point
# ---------------------------------------------------------------------------


def evaluate(
    test_path: Path = Path("data/synthetic/test.csv"),
    model_dir: Path = Path("models"),
    report_dir: Path = Path("reports"),
) -> dict:
    """
    Evaluate all three methods on the held-out test set.

    Returns:
        Evaluation results dict (same as written to report JSON).
    """
    if not test_path.exists():
        raise FileNotFoundError(
            f"Test split not found: {test_path}\n"
            "Run scripts/split_dataset.py first."
        )

    # ------------------------------------------------------------------ Load
    logger.info("Loading test split: %s", test_path)
    df = pd.read_csv(test_path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    if "residual_target" not in df.columns:
        raise ValueError("residual_target column missing from test split")

    # True 24h moisture = physics + residual_target
    # (theta_actual_24h was intentionally stripped by T5-02; reconstruct here)
    y_true_residual = df["residual_target"].values
    y_phys = df["physics_theta_24h"].values
    y_true_moisture = y_phys + y_true_residual

    # ------------------------------------------------------------------ Load model
    logger.info("Loading latest model from %s ...", model_dir)
    booster, metadata = load_latest_model(model_dir)
    feature_cols = metadata["feature_columns"]
    best_iteration = metadata["best_iteration"]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Test set missing feature columns: {missing}")

    X_test = df[feature_cols].astype(float)
    d_test = xgb.DMatrix(X_test, feature_names=feature_cols)

    # ------------------------------------------------------------------ Predictions
    # 1. Persistence baseline
    y_persist = _persistence_baseline(df)
    y_persist_moisture = y_persist  # persistence predicts future moisture directly

    # 2. Physics-only forecast
    y_phys_moisture = y_phys  # theta_phys_24h

    # 3. Physics + XGBoost residual
    pred_residual = booster.predict(d_test, iteration_range=(0, best_iteration + 1))
    y_corrected_moisture = y_phys + pred_residual

    # ------------------------------------------------------------------ Metrics
    logger.info("Computing evaluation metrics ...")

    results_persistence = _compute_full_metrics(y_true_moisture, y_persist_moisture, "Persistence")
    results_physics = _compute_full_metrics(y_true_moisture, y_phys_moisture, "Physics-only")
    results_corrected = _compute_full_metrics(y_true_moisture, y_corrected_moisture, "Physics+XGBoost")

    # Also evaluate residual prediction quality
    results_residual_pred = _compute_full_metrics(y_true_residual, pred_residual, "Residual (XGB)")

    # Irrigation-relevant metrics
    irr_persist = _irrigation_metrics(y_true_moisture, y_persist_moisture, df, "Persistence")
    irr_physics = _irrigation_metrics(y_true_moisture, y_phys_moisture, df, "Physics-only")
    irr_corrected = _irrigation_metrics(y_true_moisture, y_corrected_moisture, df, "Physics+XGBoost")

    # ------------------------------------------------------------------ Determine best
    # Primary: MAE on corrected moisture forecast
    best_mae = min(
        results_persistence["mae"],
        results_physics["mae"],
        results_corrected["mae"],
    )
    if best_mae == results_corrected["mae"]:
        best_method = "Physics+XGBoost"
    elif best_mae == results_physics["mae"]:
        best_method = "Physics-only"
    else:
        best_method = "Persistence"

    logger.info("Best method by MAE: %s (%.6f m3/m3)", best_method, best_mae)

    # ------------------------------------------------------------------ Holdout subset
    if "is_holdout" in df.columns:
        holdout_df = df[df["is_holdout"]].copy()
        if len(holdout_df) > 0:
            y_true_h = holdout_df["physics_theta_24h"].values + holdout_df["residual_target"].values
            y_phys_h = holdout_df["physics_theta_24h"].values
            X_h = holdout_df[feature_cols].astype(float)
            d_h = xgb.DMatrix(X_h, feature_names=feature_cols)
            pred_h = booster.predict(d_h, iteration_range=(0, best_iteration + 1))
            y_corr_h = y_phys_h + pred_h
            holdout_corrected_mae = float(mean_absolute_error(y_true_h, y_corr_h))
            holdout_physics_mae = float(mean_absolute_error(y_true_h, y_phys_h))
        else:
            holdout_corrected_mae = None
            holdout_physics_mae = None
    else:
        holdout_corrected_mae = None
        holdout_physics_mae = None

    # ------------------------------------------------------------------ Residual distribution
    residual_dist = {
        "mean": float(np.mean(pred_residual)),
        "std": float(np.std(pred_residual)),
        "min": float(np.min(pred_residual)),
        "max": float(np.max(pred_residual)),
        "p5": float(np.percentile(pred_residual, 5)),
        "p25": float(np.percentile(pred_residual, 25)),
        "p50": float(np.median(pred_residual)),
        "p75": float(np.percentile(pred_residual, 75)),
        "p95": float(np.percentile(pred_residual, 95)),
    }

    # ------------------------------------------------------------------ Build report
    report = {
        "model_version": metadata["model_version"],
        "dataset_hash": metadata["dataset_hash"],
        "test_rows": int(len(df)),
        "holdout_rows": int((df["is_holdout"]).sum()) if "is_holdout" in df.columns else None,
        "best_method": best_method,
        "results": {
            "persistence": {**results_persistence, "irrigation_metrics": irr_persist},
            "physics_only": {**results_physics, "irrigation_metrics": irr_physics},
            "physics_xgb_corrected": {**results_corrected, "irrigation_metrics": irr_corrected},
            "residual_prediction": results_residual_pred,
        },
        "holdout_only": {
            "corrected_mae": holdout_corrected_mae,
            "physics_mae": holdout_physics_mae,
        },
        "residual_prediction_distribution": residual_dist,
        "corrected_forecast_range": {
            "min": float(np.min(y_corrected_moisture)),
            "max": float(np.max(y_corrected_moisture)),
        },
        "data_source_label": "synthetic",
        "validation_claim": (
            "Simulation Validation — all results from synthetic data only. "
            "Metrics do NOT represent real-world field accuracy."
        ),
    }

    # ------------------------------------------------------------------ Save report
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"evaluation_{metadata['model_version']}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    latest_report_path = report_dir / "latest_evaluation.json"
    with open(latest_report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Evaluation report saved: %s", report_path)

    # ------------------------------------------------------------------ Print table
    _print_evaluation_table(results_persistence, results_physics, results_corrected,
                            irr_persist, irr_physics, irr_corrected, best_method)

    return report


def _print_evaluation_table(rp, rph, rc, ip, iph, ic, best_method: str) -> None:
    print("\n" + "=" * 75)
    print("T6-02 HELD-OUT EVALUATION REPORT  [Simulation Validation]")
    print("=" * 75)
    print(f"{'Method':<25} {'MAE':>10} {'RMSE':>10} {'R2':>8} {'Bias':>10} {'NSE':>8}")
    print("-" * 75)
    for r in [rp, rph, rc]:
        marker = " <-- BEST" if r["method"] == best_method else ""
        print(
            f"{r['method']:<25} "
            f"{r['mae']:>10.6f} "
            f"{r['rmse']:>10.6f} "
            f"{r['r2']:>8.4f} "
            f"{r['bias']:>10.6f} "
            f"{r['nse']:>8.4f}"
            f"{marker}"
        )
    print("-" * 75)
    print(f"\n{'Method':<25} {'Threshold MAE':>14} {'Post-rain MAE':>14} {'High-ET MAE':>12}")
    print("-" * 70)
    for r, ir in [(rp, ip), (rph, iph), (rc, ic)]:
        tmae = f"{ir['threshold_mae']:.6f}" if ir.get("threshold_mae") is not None else "  N/A  "
        prmae = f"{ir['post_rain_mae']:.6f}" if ir.get("post_rain_mae") is not None else "  N/A  "
        hemae = f"{ir['high_et_mae']:.6f}" if ir.get("high_et_mae") is not None else "  N/A  "
        print(f"{r['method']:<25} {tmae:>14} {prmae:>14} {hemae:>12}")
    print("=" * 75)
    print("NOTE: All metrics are Simulation Validation only.")
    print("      Do not claim real-world accuracy based on these numbers.\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
    )
    parser = argparse.ArgumentParser(description="T6-02: XGBoost held-out evaluation")
    parser.add_argument("--test", type=Path, default=Path("data/synthetic/test.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    evaluate(test_path=args.test, model_dir=args.model_dir, report_dir=args.report_dir)
