"""
T6-03 — Feature importance report.

Generates an interpretable feature importance view from the trained XGBoost
residual model. Tied to the exact model version via metadata.

Methods:
  - weight   : number of times a feature appears in a tree split
  - gain     : average information gain per split (most informative)
  - cover    : average sample coverage per split

The 'gain' importance is preferred for understanding which features
actually improve prediction quality.

Output artifact: reports/feature_importance_{model_version}.json
                 reports/latest_feature_importance.json

Source of truth:
  docs/10_IMPLEMENTATION_PLAN.docx T6-03
  docs/06_LAYER2_SPEC.docx §12
  AGENTS.md §26 (Model Artifacts)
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

from scripts.train_xgb import load_latest_model

logger = logging.getLogger(__name__)


def generate_feature_report(
    model_dir: Path = Path("models"),
    report_dir: Path = Path("reports"),
) -> dict:
    """
    Generate feature importance artifact for the latest trained model.

    Args:
        model_dir  : Directory containing the model artifacts.
        report_dir : Directory to write the feature importance JSON.

    Returns:
        Feature importance dict (same as written to JSON).
    """
    logger.info("Loading latest model from %s ...", model_dir)
    booster, metadata = load_latest_model(model_dir)
    model_version = metadata["model_version"]

    # ------------------------------------------------------------------ Scores
    scores_weight = booster.get_score(importance_type="weight")
    scores_gain = booster.get_score(importance_type="gain")
    scores_cover = booster.get_score(importance_type="cover")

    feature_cols = metadata["feature_columns"]

    # Build unified per-feature table
    features = []
    for feat in feature_cols:
        entry = {
            "feature": feat,
            "weight": int(scores_weight.get(feat, 0)),
            "gain": float(scores_gain.get(feat, 0.0)),
            "cover": float(scores_cover.get(feat, 0.0)),
        }
        features.append(entry)

    # Sort by gain descending (most informative first)
    features_by_gain = sorted(features, key=lambda x: x["gain"], reverse=True)

    # Top features (non-zero gain)
    top_features = [f for f in features_by_gain if f["gain"] > 0]

    # Rank
    for i, f in enumerate(features_by_gain):
        f["rank_by_gain"] = i + 1

    report = {
        "model_version": model_version,
        "dataset_hash": metadata["dataset_hash"],
        "total_features": len(feature_cols),
        "features_with_nonzero_gain": len(top_features),
        "importance_method_primary": "gain",
        "importance_note": (
            "gain = average information gain per split. "
            "Higher gain = more informative split. "
            "Features with zero gain were never selected for a split."
        ),
        "feature_importance": features_by_gain,
        "top_10_by_gain": features_by_gain[:10],
        "data_source_label": "synthetic",
        "validation_claim": (
            "Simulation Validation — importance computed on synthetic training data. "
            "Real-field importance may differ."
        ),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"feature_importance_{model_version}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    latest_path = report_dir / "latest_feature_importance.json"
    with open(latest_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("Feature importance report saved: %s", report_path)

    # ------------------------------------------------------------------ Print
    print("\n" + "=" * 65)
    print("T6-03 FEATURE IMPORTANCE  [Simulation Validation]")
    print(f"Model version: {model_version}")
    print("=" * 65)
    print(f"{'Rank':<6} {'Feature':<35} {'Gain':>12} {'Weight':>8}")
    print("-" * 65)
    for f in features_by_gain[:20]:
        print(
            f"{f['rank_by_gain']:<6} {f['feature']:<35} "
            f"{f['gain']:>12.6f} {f['weight']:>8}"
        )
    if len(features_by_gain) > 20:
        print(f"  ... ({len(features_by_gain) - 20} more features)")
    print("=" * 65 + "\n")

    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
    )
    parser = argparse.ArgumentParser(description="T6-03: Feature importance report")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    generate_feature_report(model_dir=args.model_dir, report_dir=args.report_dir)
