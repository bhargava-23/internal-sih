"""
T5-03 — Chronological train/validation/test split with scenario holdout.

PURPOSE
-------
Produce three non-overlapping, temporally ordered splits of the XGBoost
dataset (T5-02 output):

    Train      : Earliest chronological block (70% of non-holdout rows)
    Validation : Next block (15% of non-holdout rows)
    Test       : Final block (15% of non-holdout rows) + ALL holdout scenario rows

SPLITTING RULES
---------------
1. CHRONOLOGICAL ONLY — never random-shuffle the time series.
   train < validation < test in timestamp order.

2. SCENARIO HOLDOUT — all rows from scenarios marked is_holdout=True
   go exclusively into the test set, regardless of their timestamp.
   This tests generalisation to an unseen scenario.

3. NO TIMESTAMP OVERLAP — max(train.timestamp) < min(validation.timestamp)
   and max(validation.timestamp) < min(test.timestamp) for the non-holdout rows.

4. EDGE PROTECTION — the first 24 rows of any scenario are excluded from
   ALL training (they contain lag features computed from fewer than 24 prior
   hours and may have bootstrap artifacts).  They are included in the dataset
   only for lag computation purposes; the _valid flag marks them.

OUTPUTS
-------
data/synthetic/train.csv
data/synthetic/validation.csv
data/synthetic/test.csv
data/synthetic/split_metadata.json

Source of truth:
  docs/06_LAYER2_SPEC.docx §10 (training and validation protocol)
  docs/10_IMPLEMENTATION_PLAN.docx T5-03
  AGENTS.md §9 (leakage rules)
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

logger = logging.getLogger(__name__)

_TRAIN_FRAC = 0.70
_VAL_FRAC = 0.15
# Test gets the remaining 15% + holdout scenarios


def _timestamp_leakage_check(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    """
    Verify no temporal overlap between splits (non-holdout rows only).

    Returns a dict with passed: bool and details.
    """
    # Only non-holdout rows participate in the ordering check
    tr_nh = train[~train["is_holdout"]] if "is_holdout" in train.columns else train
    vl_nh = val[~val["is_holdout"]] if "is_holdout" in val.columns else val
    te_nh = test[~test["is_holdout"]] if "is_holdout" in test.columns else test

    violations = []

    if len(tr_nh) > 0 and len(vl_nh) > 0:
        max_train = tr_nh["timestamp"].max()
        min_val = vl_nh["timestamp"].min()
        if max_train > min_val:
            violations.append(
                f"Train/Val overlap: max_train={max_train}, min_val={min_val}"
            )

    if len(vl_nh) > 0 and len(te_nh) > 0:
        max_val = vl_nh["timestamp"].max()
        min_test = te_nh["timestamp"].min()
        if max_val > min_test:
            violations.append(
                f"Val/Test overlap: max_val={max_val}, min_test={min_test}"
            )

    if len(tr_nh) > 0 and len(te_nh) > 0:
        max_train = tr_nh["timestamp"].max()
        min_test = te_nh["timestamp"].min()
        if max_train > min_test:
            violations.append(
                f"Train/Test overlap: max_train={max_train}, min_test={min_test}"
            )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "train_non_holdout": len(tr_nh),
        "val_non_holdout": len(vl_nh),
        "test_non_holdout": len(te_nh),
    }


def split_dataset(
    dataset_path: Path = Path("data/synthetic/xgb_dataset.csv"),
    out_dir: Path = Path("data/synthetic"),
    train_frac: float = _TRAIN_FRAC,
    val_frac: float = _VAL_FRAC,
    warm_up_rows: int = 24,
) -> dict:
    """
    Perform the chronological train/validation/test split.

    Args:
        dataset_path : Path to T5-02 output xgb_dataset.csv.
        out_dir      : Directory for split output files.
        train_frac   : Fraction of non-holdout rows for training.
        val_frac     : Fraction of non-holdout rows for validation.
        warm_up_rows : Per-scenario warm-up rows to exclude from training
                       (lag features may be unreliable for the first N rows).

    Returns:
        Dict with split metadata including leakage check results.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Run scripts/build_xgb_dataset.py first."
        )

    logger.info("Loading %s ...", dataset_path)
    df = pd.read_csv(dataset_path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if "target_timestamp" in df.columns:
        df["target_timestamp"] = pd.to_datetime(df["target_timestamp"], utc=True)
    if "is_holdout" not in df.columns:
        df["is_holdout"] = False
    df["is_holdout"] = df["is_holdout"].astype(bool)

    logger.info("Loaded %d rows from %d scenarios.", len(df), df["scenario_id"].nunique())

    # ------------------------------------------------------------------
    # 1. Mark warm-up rows per scenario (exclude from training)
    # ------------------------------------------------------------------
    df = df.sort_values(["scenario_id", "timestamp"]).reset_index(drop=True)
    df["_row_in_scenario"] = df.groupby("scenario_id").cumcount()
    df["_warm_up"] = df["_row_in_scenario"] < warm_up_rows

    # ------------------------------------------------------------------
    # 2. Separate holdout scenarios
    # ------------------------------------------------------------------
    holdout_df = df[df["is_holdout"]].copy()
    non_holdout_df = df[~df["is_holdout"] & ~df["_warm_up"]].copy()

    logger.info(
        "Non-holdout eligible rows: %d | Holdout rows: %d",
        len(non_holdout_df),
        len(holdout_df),
    )

    # ------------------------------------------------------------------
    # 3. Chronological split of non-holdout rows
    # ------------------------------------------------------------------
    # Sort by timestamp globally (not per scenario) for chronological split
    non_holdout_df = non_holdout_df.sort_values("timestamp").reset_index(drop=True)

    n = len(non_holdout_df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_df = non_holdout_df.iloc[:n_train].copy()
    val_df = non_holdout_df.iloc[n_train: n_train + n_val].copy()
    test_df = non_holdout_df.iloc[n_train + n_val:].copy()

    # ------------------------------------------------------------------
    # 4. Merge holdout rows into test split
    # ------------------------------------------------------------------
    test_df = pd.concat([test_df, holdout_df], ignore_index=True)
    test_df = test_df.sort_values("timestamp").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. Leakage/overlap check
    # ------------------------------------------------------------------
    leakage = _timestamp_leakage_check(train_df, val_df, test_df)
    if not leakage["passed"]:
        raise RuntimeError(
            "TEMPORAL LEAKAGE DETECTED in split:\n" +
            "\n".join(leakage["violations"])
        )
    logger.info("Temporal overlap check PASSED.")

    # ------------------------------------------------------------------
    # 6. Write outputs
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.csv"
    val_path = out_dir / "validation.csv"
    test_path = out_dir / "test.csv"

    # Drop internal columns before writing
    _drop = ["_row_in_scenario", "_warm_up"]
    for split_df, path in [(train_df, train_path), (val_df, val_path), (test_df, test_path)]:
        split_df.drop(columns=[c for c in _drop if c in split_df.columns], errors="ignore") \
                .to_csv(path, index=False)

    # ------------------------------------------------------------------
    # 7. Metadata
    # ------------------------------------------------------------------
    def _ts_range(d: pd.DataFrame) -> dict:
        if len(d) == 0:
            return {"min": None, "max": None}
        return {
            "min": str(d["timestamp"].min()),
            "max": str(d["timestamp"].max()),
        }

    metadata = {
        "split_strategy": "chronological_with_scenario_holdout",
        "train_frac": train_frac,
        "val_frac": val_frac,
        "warm_up_rows_excluded_per_scenario": warm_up_rows,
        "total_rows": len(df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "holdout_rows_in_test": len(holdout_df),
        "train_timestamp_range": _ts_range(train_df),
        "val_timestamp_range": _ts_range(val_df),
        "test_timestamp_range": _ts_range(test_df),
        "leakage_check": leakage,
        "scenarios_in_train": sorted(train_df["scenario_id"].unique().tolist()),
        "scenarios_in_val": sorted(val_df["scenario_id"].unique().tolist()),
        "scenarios_in_test": sorted(test_df["scenario_id"].unique().tolist()),
    }

    meta_path = out_dir / "split_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # 8. Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SPLIT REPORT  (T5-03)")
    print("=" * 60)
    print(f"Total rows        : {len(df):,}")
    print(f"Warm-up excluded  : {df['_warm_up'].sum():,} rows ({warm_up_rows}/scenario)")
    print(f"Non-holdout eligible: {len(non_holdout_df):,}")
    print()
    print(f"TRAIN     : {len(train_df):,} rows  [{train_df['timestamp'].min()} to {train_df['timestamp'].max()}]")
    print(f"VALIDATE  : {len(val_df):,} rows  [{val_df['timestamp'].min()} to {val_df['timestamp'].max()}]")
    print(f"TEST      : {len(test_df):,} rows  (includes {len(holdout_df)} holdout rows)")
    print()
    print(f"Scenarios in train : {metadata['scenarios_in_train']}")
    print(f"Scenarios in val   : {metadata['scenarios_in_val']}")
    print(f"Scenarios in test  : {metadata['scenarios_in_test']}")
    print()
    if leakage["passed"]:
        print("Temporal leakage check: PASSED")
    else:
        print("Temporal leakage check: FAILED")
    print(f"Metadata written to: {meta_path}")
    print("=" * 60 + "\n")

    logger.info(
        "Split: train=%d val=%d test=%d (holdout=%d)",
        len(train_df), len(val_df), len(test_df), len(holdout_df),
    )
    return metadata


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    )
    parser = argparse.ArgumentParser(description="T5-03: Chronological dataset split")
    parser.add_argument("--in", dest="inp", type=Path,
                        default=Path("data/synthetic/xgb_dataset.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--train-frac", type=float, default=_TRAIN_FRAC)
    parser.add_argument("--val-frac", type=float, default=_VAL_FRAC)
    parser.add_argument("--warm-up", type=int, default=24,
                        help="Per-scenario warm-up rows to exclude from training")
    args = parser.parse_args()
    split_dataset(
        dataset_path=args.inp,
        out_dir=args.out_dir,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        warm_up_rows=args.warm_up,
    )
