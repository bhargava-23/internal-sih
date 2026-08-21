"""
T5-02 — Residual dataset builder.

PURPOSE
-------
From the synthetic trajectories produced by T5-01, build the final
XGBoost training dataset with:
  - All engineered feature columns
  - residual_target = theta_actual_24h - physics_theta_24h
  - No future leakage (features always at or before t; target at t+24)
  - Full provenance metadata per row

WHAT THIS SCRIPT DOES
----------------------
1. Loads data/synthetic/trajectories.csv (from T5-01).
2. Validates schema and timestamps.
3. Verifies the leakage contract (no column uses future data).
4. Selects the canonical XGBoost feature columns.
5. Renames residual_24h to residual_target for clarity.
6. Adds a row-level data_hash for audit traceability.
7. Writes data/synthetic/xgb_dataset.csv.
8. Prints a dataset audit report.

LEAKAGE CONTRACT
----------------
At prediction time t, a feature is allowed only if:
  - It is observed at t (theta_rz, current weather)
  - It is derived from data at or before t (lags, rolling stats)
  - It is a weather FORECAST available at t (forecast_*)
  - It is static configuration (Kc, soil params, crop)
  - It is a calendar feature (hour_of_day, day_of_year)
  - It is the physics forward forecast (physics_theta_24h) which is
    computed at t using only the above

PROHIBITED: future observed soil moisture (theta at t+1, t+2, ..., t+24),
future actual rainfall, future actual irrigation, future sensor readings.

The target (residual_target) is labelled with target_timestamp = t+24h.
The feature row is labelled with timestamp = t.
They are never mixed in the same temporal window.

Source of truth:
  docs/06_LAYER2_SPEC.docx §4, §6, §7 (feature contract, dataset design)
  docs/10_IMPLEMENTATION_PLAN.docx T5-02
  AGENTS.md §9 (leakage rules)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical XGBoost feature columns
# (All must be known at or before prediction time t)
# ---------------------------------------------------------------------------

# Features are organised into groups matching docs/06_LAYER2_SPEC.docx §4
FEATURE_COLUMNS: list[str] = [
    # --- Current field state (observed at t) ---
    "theta_rz",               # Current root-zone VWC, m³/m³
    "depletion_mm",           # Current depletion Dr, mm
    "taw_mm",                 # Total Available Water, mm
    "raw_mm",                 # Readily Available Water, mm

    # --- Agronomic config (known at t) ---
    "kc",                     # Crop coefficient
    "theta_FC",               # Field capacity, m³/m³
    "theta_WP",               # Wilting point, m³/m³
    "root_depth_m",           # Effective root-zone depth, m

    # --- Layer 1 derived (at t) ---
    "et0_mm",                 # ET₀ at t, mm/day
    "etc_mm",                 # ETc at t, mm/day

    # --- Current weather (observed at t) ---
    "temp_c",
    "rh_pct",
    "wind_ms",
    "rad_mj_m2",
    "rain_mm",

    # --- Soil moisture lags (all <= t) ---
    "sm_lag_1h",
    "sm_lag_3h",
    "sm_lag_6h",
    "sm_lag_12h",
    "sm_lag_24h",
    "sm_delta_6h",
    "sm_delta_24h",
    "sm_mean_3h",
    "sm_mean_6h",
    "sm_mean_24h",
    "sm_std_24h",

    # --- Rainfall history (<= t) ---
    "rain_sum_6h",
    "rain_sum_24h",
    "rain_sum_72h",

    # --- Irrigation history (<= t) ---
    "irrigation_sum_6h",
    "irrigation_sum_24h",
    "irrigation_sum_72h",
    "time_since_irrigation_h",

    # --- Forecast aggregates (available at t from weather provider) ---
    "forecast_rain_0_6h",
    "forecast_rain_6_12h",
    "forecast_rain_12_24h",
    "forecast_temp_mean_24h",
    "forecast_rh_mean_24h",
    "forecast_wind_mean_24h",
    "forecast_radiation_24h",
    "forecast_et0_24h",

    # --- Calendar (known at t) ---
    "hour_of_day",
    "day_of_year",

    # --- Physics baseline (computed at t from current state + forecast) ---
    "physics_theta_24h",      # Layer 1 24h forward forecast

    # --- Sensor calibration (known at t) ---
    "hours_since_calibration",
]

# Categorical columns (will be label-encoded)
CATEGORICAL_COLUMNS: list[str] = [
    "crop_id",
    "growth_stage",
    "soil_class",
]

# The prediction target
TARGET_COLUMN = "residual_target"

# Columns to carry through for traceability (not XGBoost features)
METADATA_COLUMNS: list[str] = [
    "timestamp",
    "target_timestamp",
    "zone_id",
    "scenario_id",
    "data_source",
    "is_holdout",
    "physics_quality",
    "row_hash",
]

# Known-future / prohibited columns (never allowed in features)
_PROHIBITED_COLUMNS: set[str] = {
    "theta_actual_24h",          # future observed theta
    "_bias_crop_stage",          # internal audit column
    "_bias_soil",
    "_bias_drift",
    "_bias_drainage",
    "_noise",
    "residual_24h",              # raw name (will be renamed to target)
}


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------


def audit_leakage(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """
    Verify that no feature column uses a prohibited future-observation name.

    Returns a dict with:
      - passed: bool
      - violations: list of column names that violate the leakage contract
      - checked_features: int
    """
    violations = []
    for col in feature_cols:
        if col in _PROHIBITED_COLUMNS:
            violations.append(col)

    # Also check that timestamp < target_timestamp for all rows
    if "timestamp" in df.columns and "target_timestamp" in df.columns:
        bad_time = (df["target_timestamp"] <= df["timestamp"]).sum()
    else:
        bad_time = 0

    return {
        "passed": len(violations) == 0 and bad_time == 0,
        "violations": violations,
        "timestamp_ordering_violations": int(bad_time),
        "checked_features": len(feature_cols),
    }


# ---------------------------------------------------------------------------
# Dataset audit report
# ---------------------------------------------------------------------------


def print_audit_report(df: pd.DataFrame, feature_cols: list[str], leakage: dict) -> None:
    """Print a structured dataset audit report to stdout."""
    print("\n" + "=" * 60)
    print("DATASET AUDIT REPORT  (T5-02)")
    print("=" * 60)
    print(f"Total rows        : {len(df):,}")
    print(f"Feature count     : {len(feature_cols)}")
    print(f"Categorical count : {len(CATEGORICAL_COLUMNS)}")
    print(f"Target column     : {TARGET_COLUMN}")
    print()

    print("--- SCENARIOS ---")
    for scen_id, grp in df.groupby("scenario_id"):
        is_hold = grp["is_holdout"].iloc[0]
        tag = " [HOLDOUT]" if is_hold else ""
        print(f"  {scen_id}{tag}: {len(grp):,} rows, "
              f"timestamp [{grp['timestamp'].min()} to {grp['timestamp'].max()}]")

    print()
    print("--- TARGET STATS ---")
    t = df[TARGET_COLUMN]
    print(f"  mean  = {t.mean():.6f} m³/m³")
    print(f"  std   = {t.std():.6f} m³/m³")
    print(f"  min   = {t.min():.6f} m³/m³")
    print(f"  max   = {t.max():.6f} m³/m³")
    print(f"  zeros = {(t == 0).sum()} rows")

    print()
    print("--- MISSINGNESS ---")
    missing = df[feature_cols + CATEGORICAL_COLUMNS].isnull().sum()
    has_missing = missing[missing > 0]
    if len(has_missing) == 0:
        print("  No missing values in feature set.")
    else:
        for col, cnt in has_missing.items():
            print(f"  {col}: {cnt} missing")

    print()
    print("--- FEATURE DTYPES ---")
    for col in feature_cols[:5]:
        print(f"  {col}: {df[col].dtype}")
    print(f"  ... ({len(feature_cols)} total numeric features)")
    for col in CATEGORICAL_COLUMNS:
        print(f"  {col}: {df[col].dtype} (categorical)")

    print()
    print("--- LEAKAGE AUDIT ---")
    if leakage["passed"]:
        print("  PASSED — No future-observation leakage detected.")
    else:
        print("  FAILED!")
        for v in leakage["violations"]:
            print(f"    VIOLATION: {v}")
        if leakage["timestamp_ordering_violations"] > 0:
            print(f"    TIMESTAMP ORDER VIOLATIONS: {leakage['timestamp_ordering_violations']}")
    print(f"  Checked {leakage['checked_features']} feature columns.")

    print()
    print("--- FEATURE RANGES (sample) ---")
    for col in ["theta_rz", "residual_target", "physics_theta_24h", "et0_mm", "rain_sum_24h"]:
        if col in df.columns:
            print(f"  {col}: [{df[col].min():.4f}, {df[col].max():.4f}]")

    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Row hash for audit traceability
# ---------------------------------------------------------------------------


def _row_hash(row: pd.Series, feature_cols: list[str]) -> str:
    """Deterministic MD5 hash of key feature values for one row."""
    key = "|".join([
        str(row.get("timestamp", "")),
        str(row.get("scenario_id", "")),
        f"{row.get('theta_rz', 0.0):.6f}",
        f"{row.get('physics_theta_24h', 0.0):.6f}",
        f"{row.get(TARGET_COLUMN, 0.0):.6f}",
    ])
    return hashlib.md5(key.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------


def encode_categoricals(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Label-encode categorical columns deterministically.

    Encoding is done by sorted unique values → integer label.
    This is reproducible across runs.
    """
    df = df.copy()
    for col in cols:
        if col in df.columns:
            uniques = sorted(df[col].dropna().unique())
            mapping = {v: i for i, v in enumerate(uniques)}
            df[col] = df[col].map(mapping)
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def build_dataset(
    trajectories_path: Path = Path("data/synthetic/trajectories.csv"),
    out_path: Path = Path("data/synthetic/xgb_dataset.csv"),
) -> pd.DataFrame:
    """
    Build the XGBoost training dataset from synthetic trajectories.

    Args:
        trajectories_path: Path to T5-01 output CSV.
        out_path         : Path for the final dataset CSV.

    Returns:
        Processed DataFrame ready for chronological splitting.
    """
    # ------------------------------------------------------------------ Load
    if not trajectories_path.exists():
        raise FileNotFoundError(
            f"Trajectories not found: {trajectories_path}\n"
            "Run scripts/generate_synthetic_truth.py first."
        )

    logger.info("Loading %s ...", trajectories_path)
    raw = pd.read_csv(trajectories_path, parse_dates=["timestamp"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    logger.info("Loaded %d rows from %d scenarios.", len(raw), raw["scenario_id"].nunique())

    # ----------------------------------------------------------- Add target
    # residual_target = theta_actual_24h - physics_theta_24h
    # This is already computed in T5-01 as residual_24h.
    raw[TARGET_COLUMN] = raw["residual_24h"]

    # Add target_timestamp = t + 24h (for temporal audit)
    raw["target_timestamp"] = raw["timestamp"] + pd.Timedelta(hours=24)

    # --------------------------------------------------- Validate feature set
    missing_features = [f for f in FEATURE_COLUMNS if f not in raw.columns]
    if missing_features:
        raise ValueError(
            f"Trajectories CSV is missing required feature columns:\n"
            f"  {missing_features}\n"
            "Re-run generate_synthetic_truth.py to regenerate."
        )

    # --------------------------------------------------- Leakage audit
    leakage = audit_leakage(raw, FEATURE_COLUMNS)
    if not leakage["passed"]:
        raise RuntimeError(
            "LEAKAGE AUDIT FAILED — aborting dataset build.\n"
            f"Violations: {leakage['violations']}\n"
            f"Timestamp ordering violations: {leakage['timestamp_ordering_violations']}"
        )
    logger.info("Leakage audit PASSED.")

    # ---------------------------------------- Encode categoricals
    df = encode_categoricals(raw, CATEGORICAL_COLUMNS)

    # ---------------------------------------- Compute row hash
    df["row_hash"] = df.apply(lambda r: _row_hash(r, FEATURE_COLUMNS), axis=1)

    # ---------------------------------------- Select final columns
    output_cols = (
        METADATA_COLUMNS
        + FEATURE_COLUMNS
        + CATEGORICAL_COLUMNS
        + [TARGET_COLUMN]
    )
    # Only keep columns that actually exist
    output_cols = [c for c in output_cols if c in df.columns]
    df = df[output_cols].copy()

    # ---------------------------------------- Sort chronologically
    df = df.sort_values(["timestamp", "scenario_id"]).reset_index(drop=True)

    # ---------------------------------------- Audit report
    all_feature_and_cat = [c for c in FEATURE_COLUMNS + CATEGORICAL_COLUMNS if c in df.columns]
    print_audit_report(df, [c for c in FEATURE_COLUMNS if c in df.columns], leakage)

    # ---------------------------------------- Write output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows × %d columns to %s", len(df), len(df.columns), out_path)

    return df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    )
    parser = argparse.ArgumentParser(description="T5-02: Residual dataset builder")
    parser.add_argument("--in", dest="inp", type=Path,
                        default=Path("data/synthetic/trajectories.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("data/synthetic/xgb_dataset.csv"))
    args = parser.parse_args()
    build_dataset(trajectories_path=args.inp, out_path=args.out)
