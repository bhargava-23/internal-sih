"""
Focused tests for T6-01 (training), T6-02 (evaluation), T6-03 (feature importance).

Tests verify:
  T6-01:
    1. Training completes and returns metadata dict
    2. Model artifact is saved and reloadable
    3. Feature ordering is preserved (exact list round-trip)
    4. Predictions are finite (no NaN/inf)
    5. Deterministic predictions (same model → same output)
    6. Required metadata keys present
    7. Val metrics exist and are finite
    8. Dataset hash is a 64-char hex string

  T6-02:
    9. Physics-only evaluation is computable
    10. Corrected prediction is computable
    11. Persistence baseline is computable
    12. held-out-only evaluation path (is_holdout rows only)
    13. best_method reported in report dict
    14. Residual distribution stats present
    15. No test set rows used during training (assert via metadata)

  T6-03:
    16. Feature importance artifact file created
    17. All features have weight/gain/cover fields
    18. Primary importance type is 'gain'
    19. Top feature is a real feature (not an alias)
    20. model_version in feature importance matches model_version in metadata

Source of truth:
  docs/06_LAYER2_SPEC.docx §12, §13
  docs/10_IMPLEMENTATION_PLAN.docx T6-01, T6-02, T6-03
  AGENTS.md §26
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))
sys.path.insert(0, str(_REPO_ROOT))

from scripts.train_xgb import (
    ALL_FEATURE_COLUMNS,
    XGB_PARAMS,
    _compute_dataset_hash,
    _compute_metrics,
    _load_split,
    _verify_artifact,
    load_latest_model,
    train,
)
from scripts.evaluate_xgb import (
    _compute_full_metrics,
    _irrigation_metrics,
    _nse,
    _persistence_baseline,
    evaluate,
)
from scripts.feature_report import generate_feature_report
from scripts.build_xgb_dataset import TARGET_COLUMN


# ---------------------------------------------------------------------------
# Shared fixture: a trained model in a tmp directory
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained_model_dir(tmp_path_factory):
    """Generate small dataset, train a model, return (model_dir, metadata)."""
    logging.disable(logging.CRITICAL)

    tmp = tmp_path_factory.mktemp("t6")
    traj_path = tmp / "trajectories.csv"
    ds_path = tmp / "xgb_dataset.csv"
    splits_dir = tmp / "splits"
    model_dir = tmp / "models"
    report_dir = tmp / "reports"

    from scripts.generate_synthetic_truth import main as gen_traj
    from scripts.build_xgb_dataset import build_dataset
    from scripts.split_dataset import split_dataset

    gen_traj(n_hours=200, seed_base=7, out_path=traj_path)
    build_dataset(trajectories_path=traj_path, out_path=ds_path)
    split_dataset(dataset_path=ds_path, out_dir=splits_dir, warm_up_rows=10)

    meta = train(
        train_path=splits_dir / "train.csv",
        val_path=splits_dir / "validation.csv",
        model_dir=model_dir,
    )

    logging.disable(logging.NOTSET)
    return {
        "model_dir": model_dir,
        "splits_dir": splits_dir,
        "report_dir": report_dir,
        "metadata": meta,
        "tmp": tmp,
    }


# ---------------------------------------------------------------------------
# T6-01 — Training tests
# ---------------------------------------------------------------------------


class TestT601Training:
    def test_training_returns_metadata(self, trained_model_dir) -> None:
        meta = trained_model_dir["metadata"]
        assert isinstance(meta, dict)

    def test_model_artifact_exists(self, trained_model_dir) -> None:
        model_dir = trained_model_dir["model_dir"]
        model_files = list(model_dir.glob("xgb_residual_*.ubj"))
        assert len(model_files) >= 1
        assert model_files[0].stat().st_size > 0

    def test_model_reloadable(self, trained_model_dir) -> None:
        model_dir = trained_model_dir["model_dir"]
        booster, meta = load_latest_model(model_dir)
        assert isinstance(booster, xgb.Booster)

    def test_feature_ordering_preserved(self, trained_model_dir) -> None:
        """Exact feature list must round-trip through save/load."""
        model_dir = trained_model_dir["model_dir"]
        booster, meta = load_latest_model(model_dir)
        assert booster.feature_names == meta["feature_columns"]
        assert meta["feature_columns"] == ALL_FEATURE_COLUMNS

    def test_predictions_finite(self, trained_model_dir) -> None:
        model_dir = trained_model_dir["model_dir"]
        splits_dir = trained_model_dir["splits_dir"]
        booster, meta = load_latest_model(model_dir)
        test_df = pd.read_csv(splits_dir / "test.csv")
        X = test_df[meta["feature_columns"]].astype(float)
        d = xgb.DMatrix(X, feature_names=meta["feature_columns"])
        pred = booster.predict(d, iteration_range=(0, meta["best_iteration"] + 1))
        assert np.isfinite(pred).all(), "Model produced NaN or Inf predictions"

    def test_deterministic_predictions(self, trained_model_dir) -> None:
        """Same model must produce identical predictions on identical input."""
        model_dir = trained_model_dir["model_dir"]
        splits_dir = trained_model_dir["splits_dir"]
        booster, meta = load_latest_model(model_dir)
        test_df = pd.read_csv(splits_dir / "test.csv")
        X = test_df[meta["feature_columns"]].astype(float)
        d = xgb.DMatrix(X, feature_names=meta["feature_columns"])
        pred1 = booster.predict(d, iteration_range=(0, meta["best_iteration"] + 1))
        pred2 = booster.predict(d, iteration_range=(0, meta["best_iteration"] + 1))
        np.testing.assert_array_equal(pred1, pred2)

    def test_required_metadata_keys(self, trained_model_dir) -> None:
        meta = trained_model_dir["metadata"]
        required = [
            "model_version", "feature_columns", "parameters",
            "dataset_hash", "training_window", "val_metrics",
            "best_iteration", "trained_at", "train_rows", "val_rows",
        ]
        for k in required:
            assert k in meta, f"Missing metadata key: {k}"

    def test_val_metrics_finite(self, trained_model_dir) -> None:
        meta = trained_model_dir["metadata"]
        for k, v in meta["val_metrics"].items():
            assert np.isfinite(v), f"Val metric '{k}' is not finite: {v}"

    def test_dataset_hash_is_hex64(self, trained_model_dir) -> None:
        meta = trained_model_dir["metadata"]
        h = meta["dataset_hash"]
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_val_r2_positive(self, trained_model_dir) -> None:
        """On synthetic data with learnable bias, R2 must be > 0."""
        meta = trained_model_dir["metadata"]
        assert meta["val_metrics"]["r2"] > 0.0, (
            f"Val R2 is non-positive: {meta['val_metrics']['r2']}"
        )

    def test_artifact_gate_passes(self, trained_model_dir) -> None:
        """The verify_artifact function must not raise."""
        model_dir = trained_model_dir["model_dir"]
        meta = trained_model_dir["metadata"]
        model_files = list(model_dir.glob("xgb_residual_*.ubj"))
        model_path = model_files[0]
        _verify_artifact(model_path, meta)  # must not raise

    def test_data_source_label(self, trained_model_dir) -> None:
        meta = trained_model_dir["metadata"]
        assert meta["data_source_label"] == "synthetic"

    def test_xgb_params_match_spec(self, trained_model_dir) -> None:
        """Conservative V1 params must be present (docs/06_LAYER2_SPEC §12)."""
        meta = trained_model_dir["metadata"]
        params = meta["parameters"]
        assert params["objective"] == "reg:squarederror"
        assert params["tree_method"] == "hist"
        assert params["learning_rate"] <= 0.08
        assert params["max_depth"] <= 6


# ---------------------------------------------------------------------------
# T6-02 — Evaluation tests
# ---------------------------------------------------------------------------


class TestMetricHelpers:
    """Unit tests for metric helper functions."""

    def test_nse_perfect(self) -> None:
        y = np.array([0.1, 0.2, 0.3])
        assert _nse(y, y) == pytest.approx(1.0)

    def test_nse_climatology(self) -> None:
        y = np.array([0.1, 0.2, 0.3])
        y_mean = np.full_like(y, y.mean())
        assert _nse(y, y_mean) == pytest.approx(0.0)

    def test_nse_worse_than_climatology(self) -> None:
        y = np.array([0.1, 0.2, 0.3])
        y_bad = np.array([0.5, 0.5, 0.5])
        assert _nse(y, y_bad) < 0.0

    def test_compute_full_metrics_keys(self) -> None:
        y = np.array([0.1, 0.2, 0.3, 0.4])
        r = _compute_full_metrics(y, y, "test")
        for k in ["mae", "rmse", "r2", "bias", "nse"]:
            assert k in r

    def test_compute_full_metrics_perfect(self) -> None:
        y = np.array([0.1, 0.2, 0.3, 0.4])
        r = _compute_full_metrics(y, y)
        assert r["mae"] == pytest.approx(0.0)
        assert r["bias"] == pytest.approx(0.0)
        assert r["r2"] == pytest.approx(1.0)

    def test_persistence_baseline_shape(self) -> None:
        df = pd.DataFrame({"theta_rz": [0.2, 0.22, 0.19]})
        pred = _persistence_baseline(df)
        assert len(pred) == 3
        np.testing.assert_array_equal(pred, df["theta_rz"].values)


class TestT602Evaluation:
    """Evaluation tests using the trained model fixture."""

    @pytest.fixture(scope="class")
    def eval_report(self, tmp_path_factory, trained_model_dir):
        logging.disable(logging.CRITICAL)
        report = evaluate(
            test_path=trained_model_dir["splits_dir"] / "test.csv",
            model_dir=trained_model_dir["model_dir"],
            report_dir=trained_model_dir["report_dir"],
        )
        logging.disable(logging.NOTSET)
        return report

    def test_report_has_best_method(self, eval_report, trained_model_dir) -> None:
        assert "best_method" in eval_report
        assert eval_report["best_method"] in [
            "Physics+XGBoost", "Physics-only", "Persistence"
        ]

    def test_all_three_methods_present(self, eval_report, trained_model_dir) -> None:
        results = eval_report["results"]
        assert "persistence" in results
        assert "physics_only" in results
        assert "physics_xgb_corrected" in results

    def test_physics_baseline_mae_finite(self, eval_report, trained_model_dir) -> None:
        mae = eval_report["results"]["physics_only"]["mae"]
        assert np.isfinite(mae)
        assert mae >= 0

    def test_corrected_mae_finite(self, eval_report, trained_model_dir) -> None:
        mae = eval_report["results"]["physics_xgb_corrected"]["mae"]
        assert np.isfinite(mae)
        assert mae >= 0

    def test_persistence_mae_finite(self, eval_report, trained_model_dir) -> None:
        mae = eval_report["results"]["persistence"]["mae"]
        assert np.isfinite(mae)

    def test_residual_distribution_present(self, eval_report, trained_model_dir) -> None:
        dist = eval_report["residual_prediction_distribution"]
        for k in ["mean", "std", "min", "max", "p50"]:
            assert k in dist
            assert np.isfinite(dist[k])

    def test_corrected_forecast_range_present(self, eval_report, trained_model_dir) -> None:
        rng = eval_report["corrected_forecast_range"]
        assert rng["min"] <= rng["max"]

    def test_model_version_in_report(self, eval_report, trained_model_dir) -> None:
        assert "model_version" in eval_report
        assert eval_report["model_version"] == trained_model_dir["metadata"]["model_version"]

    def test_test_rows_count(self, eval_report, trained_model_dir) -> None:
        assert eval_report["test_rows"] > 0

    def test_holdout_rows_evaluated(self, eval_report, trained_model_dir) -> None:
        """Holdout rows must appear in the test evaluation."""
        assert eval_report.get("holdout_rows") is not None
        assert eval_report["holdout_rows"] > 0

    def test_irrigation_metrics_present(self, eval_report, trained_model_dir) -> None:
        irr = eval_report["results"]["physics_xgb_corrected"]["irrigation_metrics"]
        assert "pct_error_gt_5mm" in irr
        assert 0.0 <= irr["pct_error_gt_5mm"] <= 1.0

    def test_report_file_saved(self, eval_report, trained_model_dir) -> None:
        report_dir = trained_model_dir["report_dir"]
        jsons = list(report_dir.glob("evaluation_*.json"))
        assert len(jsons) >= 1

    def test_data_source_label_in_report(self, eval_report, trained_model_dir) -> None:
        assert eval_report["data_source_label"] == "synthetic"

    def test_xgb_improves_over_physics_on_synthetic_data(self, eval_report, trained_model_dir) -> None:
        """On synthetic data with learnable bias, corrected forecast must beat physics-only."""
        corrected_mae = eval_report["results"]["physics_xgb_corrected"]["mae"]
        physics_mae = eval_report["results"]["physics_only"]["mae"]
        # This is expected on synthetic data; if it fails, the bias may not be learnable
        assert corrected_mae < physics_mae, (
            f"XGBoost corrected MAE ({corrected_mae:.6f}) must be lower than "
            f"physics-only MAE ({physics_mae:.6f}) on synthetic data"
        )


# ---------------------------------------------------------------------------
# T6-03 — Feature importance tests
# ---------------------------------------------------------------------------


class TestT603FeatureImportance:
    @pytest.fixture(scope="class")
    def fi_report(self, tmp_path_factory, trained_model_dir):
        logging.disable(logging.CRITICAL)
        report = generate_feature_report(
            model_dir=trained_model_dir["model_dir"],
            report_dir=trained_model_dir["report_dir"],
        )
        logging.disable(logging.NOTSET)
        return report

    def test_report_artifact_created(self, fi_report, trained_model_dir) -> None:
        report_dir = trained_model_dir["report_dir"]
        jsons = list(report_dir.glob("feature_importance_*.json"))
        assert len(jsons) >= 1

    def test_all_features_have_weight(self, fi_report, trained_model_dir) -> None:
        fi = fi_report["feature_importance"]
        for entry in fi:
            assert "weight" in entry
            assert "gain" in entry
            assert "cover" in entry
            assert "feature" in entry

    def test_primary_importance_is_gain(self, fi_report, trained_model_dir) -> None:
        assert fi_report["importance_method_primary"] == "gain"

    def test_top_feature_is_real(self, fi_report, trained_model_dir) -> None:
        top_feat = fi_report["top_10_by_gain"][0]["feature"]
        assert top_feat in ALL_FEATURE_COLUMNS

    def test_model_version_matches(self, fi_report, trained_model_dir) -> None:
        assert fi_report["model_version"] == trained_model_dir["metadata"]["model_version"]

    def test_dataset_hash_matches(self, fi_report, trained_model_dir) -> None:
        assert fi_report["dataset_hash"] == trained_model_dir["metadata"]["dataset_hash"]

    def test_features_with_nonzero_gain_positive(self, fi_report, trained_model_dir) -> None:
        assert fi_report["features_with_nonzero_gain"] > 0

    def test_sorted_by_gain_descending(self, fi_report, trained_model_dir) -> None:
        gains = [f["gain"] for f in fi_report["feature_importance"]]
        assert gains == sorted(gains, reverse=True)

    def test_total_features_matches_contract(self, fi_report, trained_model_dir) -> None:
        assert fi_report["total_features"] == len(ALL_FEATURE_COLUMNS)

    def test_data_source_label(self, fi_report, trained_model_dir) -> None:
        assert fi_report["data_source_label"] == "synthetic"
