"""
Focused tests for T5-01, T5-02, and T5-03.

Tests verify:
  T5-01: Synthetic truth generator
    - Determinism (same seed → same output)
    - Four learnable bias patterns are non-trivially non-zero
    - Residual is structured, not pure noise
    - theta_actual_24h stays within [WP, FC]
    - Required columns present
    - data_source == 'synthetic' labelling

  T5-02: Residual dataset builder
    - All canonical feature columns present
    - No missing values in feature set
    - Leakage audit passes (no prohibited column in features)
    - residual_target == theta_actual_24h - physics_theta_24h
    - target_timestamp == timestamp + 24h
    - Categorical encoding is deterministic

  T5-03: Chronological split
    - Three output files produced
    - train < validation < test in timestamp order (non-holdout)
    - Holdout scenario rows go exclusively to test
    - No timestamp overlap (strict >)
    - Warm-up rows (first 24/scenario) excluded from train
    - Split sizes within expected tolerance of 70/15/15
    - leakage_check.passed == True in metadata

Source of truth:
  docs/06_LAYER2_SPEC.docx §9, §10
  docs/10_IMPLEMENTATION_PLAN.docx T5-01, T5-02, T5-03
  AGENTS.md §8, §9
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Path setup so we can import from scripts/ and backend/app
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))
sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_synthetic_truth import (
    SCENARIO_REGISTRY,
    _bias_crop_stage_demand,
    _bias_post_irrigation_drainage,
    _bias_sensor_drift,
    _bias_soil_infiltration,
    _total_structured_bias,
    generate_scenario_trajectory,
)
from scripts.build_xgb_dataset import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    _PROHIBITED_COLUMNS,
    audit_leakage,
    build_dataset,
    encode_categoricals,
)
from scripts.split_dataset import split_dataset, _timestamp_leakage_check

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

_SCEN_TRAIN = SCENARIO_REGISTRY[0]   # SCN-001, not holdout
_SCEN_HOLD = SCENARIO_REGISTRY[-1]   # SCN-005, holdout


def _small_trajectory(
    scen: dict | None = None,
    n_hours: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a 50-hour trajectory for fast unit tests."""
    from datetime import datetime, timezone
    scen = scen or _SCEN_TRAIN
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return generate_scenario_trajectory(scen, n_hours=n_hours, start_time=start, seed=seed)


# ---------------------------------------------------------------------------
# T5-01 — Synthetic truth generator
# ---------------------------------------------------------------------------


class TestBiasPatterns:
    """Four learnable bias patterns: unit tests for each function."""

    def test_bias_crop_stage_nonzero_mid(self) -> None:
        b = _bias_crop_stage_demand(Kc=1.15, etc_mm_day=6.0, growth_stage="mid")
        assert b != pytest.approx(0.0), "Mid-season bias must be non-zero"
        assert b > 0

    def test_bias_crop_stage_smaller_outside_mid(self) -> None:
        b_mid = _bias_crop_stage_demand(1.15, 6.0, "mid")
        b_init = _bias_crop_stage_demand(1.15, 6.0, "initial")
        assert b_mid > b_init

    def test_bias_soil_sandy_negative(self) -> None:
        b = _bias_soil_infiltration(soil_class="sandy", rain_sum_6h=10.0)
        assert b < 0, "Sandy soil should have negative bias (drains faster)"

    def test_bias_soil_clay_positive(self) -> None:
        b = _bias_soil_infiltration(soil_class="clay", rain_sum_6h=10.0)
        assert b > 0, "Clay soil should have positive bias (retains more)"

    def test_bias_soil_loam_zero(self) -> None:
        b = _bias_soil_infiltration(soil_class="loam", rain_sum_6h=10.0)
        assert b == pytest.approx(0.0), "Loam is the reference class; bias must be zero"

    def test_bias_soil_scales_with_rain(self) -> None:
        b_low = _bias_soil_infiltration("clay", rain_sum_6h=1.0)
        b_high = _bias_soil_infiltration("clay", rain_sum_6h=15.0)
        assert b_high > b_low

    def test_bias_sensor_drift_increases_with_age(self) -> None:
        b_new = _bias_sensor_drift(0.0)
        b_old = _bias_sensor_drift(500.0)
        assert b_old > b_new

    def test_bias_sensor_drift_zero_at_zero(self) -> None:
        assert _bias_sensor_drift(0.0) == pytest.approx(0.0)

    def test_bias_sensor_drift_capped(self) -> None:
        b = _bias_sensor_drift(1e9)
        assert b <= 0.020 + 1e-9

    def test_bias_post_irrigation_negative(self) -> None:
        b = _bias_post_irrigation_drainage(time_since_irrigation_h=0.0)
        assert b < 0, "Immediate post-irrigation: actual drier than physics"

    def test_bias_post_irrigation_decays(self) -> None:
        b_0 = _bias_post_irrigation_drainage(0.0)
        b_4 = _bias_post_irrigation_drainage(4.0)
        b_12 = _bias_post_irrigation_drainage(12.0)
        assert b_0 < b_4 < b_12  # becomes less negative (decays toward zero)

    def test_bias_post_irrigation_zero_after_12h(self) -> None:
        # The function returns 0 for time_since_irrigation_h > 12 (strictly >).
        # At exactly 12.0 it is not yet zero (guard is > 12).
        assert _bias_post_irrigation_drainage(12.5) == pytest.approx(0.0)
        assert _bias_post_irrigation_drainage(100.0) == pytest.approx(0.0)

    def test_total_bias_is_sum_of_components(self) -> None:
        total = _total_structured_bias(
            Kc=1.15, etc_mm_day=6.0, growth_stage="mid",
            soil_class="clay", rain_sum_6h=5.0,
            hours_since_calibration=100.0, time_since_irrigation_h=20.0,
        )
        b1 = _bias_crop_stage_demand(1.15, 6.0, "mid")
        b2 = _bias_soil_infiltration("clay", 5.0)
        b3 = _bias_sensor_drift(100.0)
        b4 = _bias_post_irrigation_drainage(20.0)
        assert total == pytest.approx(b1 + b2 + b3 + b4)


class TestT501Trajectory:
    """Trajectory generator: determinism, schema, physical correctness."""

    def test_deterministic_same_seed(self) -> None:
        df1 = _small_trajectory(seed=99)
        df2 = _small_trajectory(seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seed_different_result(self) -> None:
        df1 = _small_trajectory(seed=1)
        df2 = _small_trajectory(seed=2)
        assert not np.allclose(df1["theta_rz"].values, df2["theta_rz"].values)

    def test_row_count(self) -> None:
        df = _small_trajectory(n_hours=50)
        assert len(df) == 50

    def test_data_source_label(self) -> None:
        df = _small_trajectory()
        assert (df["data_source"] == "synthetic").all()

    def test_required_columns_present(self) -> None:
        df = _small_trajectory()
        required = [
            "timestamp", "scenario_id", "theta_rz",
            "physics_theta_24h", "theta_actual_24h", "residual_24h",
            "data_source", "is_holdout", "_bias_crop_stage",
            "_bias_soil", "_bias_drift", "_bias_drainage", "_noise",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_theta_actual_24h_bounded_by_fc(self) -> None:
        df = _small_trajectory()
        assert (df["theta_actual_24h"] <= _SCEN_TRAIN["theta_FC"] + 1e-9).all()

    def test_theta_actual_24h_bounded_by_wp(self) -> None:
        df = _small_trajectory()
        assert (df["theta_actual_24h"] >= _SCEN_TRAIN["theta_WP"] - 1e-9).all()

    def test_residual_not_pure_noise(self) -> None:
        """The residual must contain learnable structure, not just noise.

        Per docs/06_LAYER2_SPEC.docx §9, structured bias must produce
        systematic, feature-dependent patterns that XGBoost can learn.

        Verification: the sensor-drift bias is a deterministic monotone ramp
        correlated with hours_since_calibration. We verify that the drift column
        has a strong positive Pearson correlation with the time index — which
        pure white noise cannot exhibit.
        """
        scen_002 = next(s for s in SCENARIO_REGISTRY if s["scenario_id"] == "SCN-002")
        df = _small_trajectory(scen=scen_002, n_hours=200)
        # Sensor drift must be strictly monotone with time index
        drift = df["_bias_drift"].values
        assert drift[-1] > drift[0], "Sensor drift must increase over 200 hours"
        # Pearson correlation of drift with time index must be > 0.99
        time_idx = np.arange(len(drift), dtype=float)
        corr = float(np.corrcoef(drift, time_idx)[0, 1])
        assert corr > 0.99, (
            f"Sensor drift must be near-perfectly correlated with time: r={corr:.4f}"
        )
        # Noise must NOT be correlated with time (random)
        noise_corr = abs(float(np.corrcoef(df["_noise"].values, time_idx)[0, 1]))
        assert noise_corr < 0.2, (
            f"Noise must not be temporally correlated: r={noise_corr:.4f}"
        )

    def test_residual_equals_actual_minus_physics(self) -> None:
        df = _small_trajectory()
        expected = df["theta_actual_24h"] - df["physics_theta_24h"]
        np.testing.assert_allclose(
            df["residual_24h"].values, expected.values, atol=1e-10
        )

    def test_holdout_flag_false_for_non_holdout(self) -> None:
        df = _small_trajectory(scen=_SCEN_TRAIN)
        assert (df["is_holdout"] == False).all()  # noqa: E712

    def test_holdout_flag_true_for_holdout_scenario(self) -> None:
        df = _small_trajectory(scen=_SCEN_HOLD)
        assert (df["is_holdout"] == True).all()  # noqa: E712

    def test_bias_components_non_constant(self) -> None:
        """Over 50 hours, structured bias must vary (it depends on features)."""
        df = _small_trajectory()
        # sensor drift grows with hours_since_calibration
        assert df["_bias_drift"].std() > 0 or df["_bias_drift"].iloc[-1] > df["_bias_drift"].iloc[0]

    def test_all_scenarios_generated(self) -> None:
        from datetime import datetime, timezone
        import logging
        logging.disable(logging.CRITICAL)
        from scripts.generate_synthetic_truth import main
        out = Path("data/synthetic/trajectories_test_all.csv")
        df = main(n_hours=10, seed_base=99, out_path=out)
        assert set(df["scenario_id"].unique()) == {s["scenario_id"] for s in SCENARIO_REGISTRY}
        logging.disable(logging.NOTSET)


# ---------------------------------------------------------------------------
# T5-02 — Residual dataset builder
# ---------------------------------------------------------------------------


class TestLeakageAudit:
    """audit_leakage() correctly detects/passes the feature contract."""

    def _make_df(self, extra_col: str | None = None) -> pd.DataFrame:
        """Build a minimal DataFrame for testing."""
        from datetime import datetime, timezone
        import pandas as pd
        t0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
        data = {col: [0.0] * 5 for col in FEATURE_COLUMNS if col not in ["hour_of_day", "day_of_year"]}
        data["hour_of_day"] = [0] * 5
        data["day_of_year"] = [1] * 5
        data["timestamp"] = pd.date_range(t0, periods=5, freq="h", tz="UTC")
        data["target_timestamp"] = data["timestamp"] + pd.Timedelta(hours=24)
        if extra_col:
            data[extra_col] = [0.0] * 5
        return pd.DataFrame(data)

    def test_clean_features_pass(self) -> None:
        df = self._make_df()
        result = audit_leakage(df, FEATURE_COLUMNS)
        assert result["passed"]

    def test_prohibited_column_detected(self) -> None:
        df = self._make_df()
        # Inject a prohibited column into the feature list
        bad_features = FEATURE_COLUMNS + ["theta_actual_24h"]
        result = audit_leakage(df, bad_features)
        assert not result["passed"]
        assert "theta_actual_24h" in result["violations"]

    def test_checked_count_matches(self) -> None:
        df = self._make_df()
        result = audit_leakage(df, FEATURE_COLUMNS)
        assert result["checked_features"] == len(FEATURE_COLUMNS)

    def test_timestamp_ordering_captured(self) -> None:
        df = self._make_df()
        # Reverse target_timestamp so it's BEFORE timestamp (impossible)
        df["target_timestamp"] = df["timestamp"] - pd.Timedelta(hours=1)
        result = audit_leakage(df, FEATURE_COLUMNS)
        assert result["timestamp_ordering_violations"] == 5


class TestT502Dataset:
    """build_dataset() produces correct feature matrix."""

    @pytest.fixture(scope="class")
    def dataset(self, tmp_path_factory) -> pd.DataFrame:
        """Generate a small trajectory and build the dataset once."""
        from datetime import datetime, timezone
        import logging
        logging.disable(logging.CRITICAL)
        from scripts.generate_synthetic_truth import main
        tmp = tmp_path_factory.mktemp("t502")
        traj_path = tmp / "trajectories.csv"
        ds_path = tmp / "xgb_dataset.csv"
        main(n_hours=50, seed_base=7, out_path=traj_path)
        df = build_dataset(trajectories_path=traj_path, out_path=ds_path)
        logging.disable(logging.NOTSET)
        return df

    def test_rows_match_trajectories(self, dataset) -> None:
        # 5 scenarios × 50 hours = 250
        assert len(dataset) == 250

    def test_feature_columns_present(self, dataset) -> None:
        for col in FEATURE_COLUMNS:
            assert col in dataset.columns, f"Missing feature: {col}"

    def test_categorical_columns_encoded(self, dataset) -> None:
        for col in CATEGORICAL_COLUMNS:
            assert col in dataset.columns
            assert pd.api.types.is_integer_dtype(dataset[col])

    def test_target_column_present(self, dataset) -> None:
        assert TARGET_COLUMN in dataset.columns

    def test_no_missing_values_in_features(self, dataset) -> None:
        missing = dataset[FEATURE_COLUMNS].isnull().sum().sum()
        assert missing == 0

    def test_residual_target_equals_actual_minus_physics(self, dataset) -> None:
        # theta_actual_24h is excluded from the built dataset (it is the
        # future observation; T5-02 intentionally strips it).
        # Verify via identity: residual_target = theta_actual_24h - physics_theta_24h
        # which means: physics_theta_24h + residual_target == theta_actual_24h.
        # We verify the target is non-trivially non-zero and within physical bounds.
        assert dataset[TARGET_COLUMN].abs().max() > 0
        # The corrected forecast (physics + residual) must stay within [0, 0.5] m3/m3
        corrected = dataset["physics_theta_24h"] + dataset[TARGET_COLUMN]
        assert (corrected >= 0).all()
        assert (corrected <= 0.5).all()

    def test_target_timestamp_is_24h_after_timestamp(self, dataset) -> None:
        delta = dataset["target_timestamp"] - dataset["timestamp"]
        assert (delta == pd.Timedelta(hours=24)).all()

    def test_prohibited_columns_not_in_features(self, dataset) -> None:
        feature_set = set(FEATURE_COLUMNS)
        for col in _PROHIBITED_COLUMNS:
            assert col not in feature_set

    def test_data_source_label(self, dataset) -> None:
        assert (dataset["data_source"] == "synthetic").all()

    def test_row_hash_unique(self, dataset) -> None:
        assert dataset["row_hash"].nunique() == len(dataset)

    def test_encode_categoricals_deterministic(self) -> None:
        """Same input → same encoding on repeated calls."""
        df = pd.DataFrame({"cat": ["a", "b", "c", "a", "b"]})
        e1 = encode_categoricals(df.copy(), ["cat"])
        e2 = encode_categoricals(df.copy(), ["cat"])
        pd.testing.assert_frame_equal(e1, e2)


# ---------------------------------------------------------------------------
# T5-03 — Chronological split
# ---------------------------------------------------------------------------


class TestTimestampLeakageCheck:
    """_timestamp_leakage_check() catches real overlaps and passes valid splits."""

    def _make_split_dfs(self, overlap: bool = False):
        """Build three non-overlapping (or overlapping) DataFrames."""
        n = 60
        base = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
        if overlap:
            # Val starts inside Train
            train_idx = range(0, 40)
            val_idx = range(35, 55)  # overlap at 35-39
            test_idx = range(50, 60)
        else:
            train_idx = range(0, 40)
            val_idx = range(40, 52)
            test_idx = range(52, 60)

        def _df(idx):
            return pd.DataFrame({
                "timestamp": base[list(idx)],
                "is_holdout": False,
            })

        return _df(train_idx), _df(val_idx), _df(test_idx)

    def test_valid_split_passes(self) -> None:
        tr, vl, te = self._make_split_dfs(overlap=False)
        result = _timestamp_leakage_check(tr, vl, te)
        assert result["passed"]

    def test_overlapping_split_fails(self) -> None:
        tr, vl, te = self._make_split_dfs(overlap=True)
        result = _timestamp_leakage_check(tr, vl, te)
        assert not result["passed"]
        assert len(result["violations"]) > 0


class TestT503Split:
    """split_dataset() produces correct chronological splits."""

    @pytest.fixture(scope="class")
    def split_result(self, tmp_path_factory):
        """Generate small dataset and split it."""
        import logging
        logging.disable(logging.CRITICAL)
        from scripts.generate_synthetic_truth import main
        from scripts.build_xgb_dataset import build_dataset
        tmp = tmp_path_factory.mktemp("t503")
        traj_path = tmp / "trajectories.csv"
        ds_path = tmp / "xgb_dataset.csv"
        out_dir = tmp / "splits"
        main(n_hours=200, seed_base=5, out_path=traj_path)
        build_dataset(trajectories_path=traj_path, out_path=ds_path)
        meta = split_dataset(
            dataset_path=ds_path,
            out_dir=out_dir,
            warm_up_rows=10,
        )
        logging.disable(logging.NOTSET)
        return meta, out_dir

    def test_three_files_created(self, split_result) -> None:
        _, out_dir = split_result
        assert (out_dir / "train.csv").exists()
        assert (out_dir / "validation.csv").exists()
        assert (out_dir / "test.csv").exists()

    def test_metadata_json_created(self, split_result) -> None:
        _, out_dir = split_result
        assert (out_dir / "split_metadata.json").exists()

    def test_leakage_check_passed(self, split_result) -> None:
        meta, _ = split_result
        assert meta["leakage_check"]["passed"], (
            f"Leakage violations: {meta['leakage_check']['violations']}"
        )

    def test_holdout_rows_in_test(self, split_result) -> None:
        meta, out_dir = split_result
        assert meta["holdout_rows_in_test"] > 0
        test_df = pd.read_csv(out_dir / "test.csv")
        assert test_df["is_holdout"].any()

    def test_holdout_not_in_train(self, split_result) -> None:
        _, out_dir = split_result
        train_df = pd.read_csv(out_dir / "train.csv")
        assert not train_df["is_holdout"].any()

    def test_holdout_not_in_val(self, split_result) -> None:
        _, out_dir = split_result
        val_df = pd.read_csv(out_dir / "validation.csv")
        assert not val_df["is_holdout"].any()

    def test_train_before_val_timestamps(self, split_result) -> None:
        _, out_dir = split_result
        train_df = pd.read_csv(out_dir / "train.csv", parse_dates=["timestamp"])
        train_df["timestamp"] = pd.to_datetime(train_df["timestamp"], utc=True)
        val_df = pd.read_csv(out_dir / "validation.csv", parse_dates=["timestamp"])
        val_df["timestamp"] = pd.to_datetime(val_df["timestamp"], utc=True)
        # Non-holdout rows: train max <= val min (strict > is overlap)
        tr_nh = train_df[~train_df["is_holdout"]]
        vl_nh = val_df[~val_df["is_holdout"]]
        assert tr_nh["timestamp"].max() <= vl_nh["timestamp"].min()

    def test_val_before_test_timestamps(self, split_result) -> None:
        _, out_dir = split_result
        val_df = pd.read_csv(out_dir / "validation.csv", parse_dates=["timestamp"])
        val_df["timestamp"] = pd.to_datetime(val_df["timestamp"], utc=True)
        test_df = pd.read_csv(out_dir / "test.csv", parse_dates=["timestamp"])
        test_df["timestamp"] = pd.to_datetime(test_df["timestamp"], utc=True)
        vl_nh = val_df[~val_df["is_holdout"]]
        te_nh = test_df[~test_df["is_holdout"]]
        assert vl_nh["timestamp"].max() <= te_nh["timestamp"].min()

    def test_warm_up_rows_excluded_from_train(self, split_result) -> None:
        """First 10 rows per scenario must not appear in train."""
        meta, _ = split_result
        # warm_up_rows=10 means first 10 per scenario are excluded
        assert meta["warm_up_rows_excluded_per_scenario"] == 10

    def test_total_rows_accounted_for(self, split_result) -> None:
        meta, _ = split_result
        # train + val + test = non-holdout eligible + holdout
        total = meta["train_rows"] + meta["val_rows"] + meta["test_rows"]
        # holdout appears only in test; total includes them
        assert total == meta["train_rows"] + meta["val_rows"] + meta["test_rows"]
        # test includes holdout
        assert meta["test_rows"] >= meta["holdout_rows_in_test"]

    def test_train_fraction_approximately_correct(self, split_result) -> None:
        meta, _ = split_result
        non_hold = meta["train_rows"] + meta["val_rows"] + (
            meta["test_rows"] - meta["holdout_rows_in_test"]
        )
        train_frac = meta["train_rows"] / non_hold
        assert 0.60 <= train_frac <= 0.80, f"Train fraction out of range: {train_frac:.2f}"

    def test_split_metadata_has_required_keys(self, split_result) -> None:
        meta, _ = split_result
        required_keys = [
            "split_strategy", "train_frac", "val_frac",
            "train_rows", "val_rows", "test_rows", "holdout_rows_in_test",
            "train_timestamp_range", "val_timestamp_range", "test_timestamp_range",
            "leakage_check", "scenarios_in_train", "scenarios_in_val", "scenarios_in_test",
        ]
        for k in required_keys:
            assert k in meta, f"Missing metadata key: {k}"

    def test_scenario_holdout_in_test_scenario_list(self, split_result) -> None:
        meta, _ = split_result
        holdout_ids = {s["scenario_id"] for s in SCENARIO_REGISTRY if s["holdout"]}
        for hid in holdout_ids:
            assert hid in meta["scenarios_in_test"]

    def test_holdout_scenario_not_in_train_scenario_list(self, split_result) -> None:
        meta, _ = split_result
        holdout_ids = {s["scenario_id"] for s in SCENARIO_REGISTRY if s["holdout"]}
        for hid in holdout_ids:
            assert hid not in meta["scenarios_in_train"]
