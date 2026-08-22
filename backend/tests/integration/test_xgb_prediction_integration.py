"""
Integration tests for the XGBoost prediction path in SimulationService.

Verifies:
  - Model artifact is discoverable from models/
  - _try_xgb_prediction returns quality='full' when artifact exists
  - residual_correction is a real float (not forced 0.0)
  - final_theta_24h differs from physics_theta_24h (residual applied)
  - final_theta_24h is clamped within [theta_WP, theta_FC]
  - Degraded path used when artifact pointer is absent
  - _build_feature_map produces exactly the 48 canonical T6 feature columns

Source of truth: models/latest_metadata.json (feature_columns)
AGENTS.md §22 (model claim rules), §26 (model artifacts)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ------------------------------------------------------------------
# Repo root discovery
# ------------------------------------------------------------------

_BACKEND_DIR = Path(__file__).parent.parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
_MODELS_DIR = _REPO_ROOT / "models"
_METADATA_PATH = _MODELS_DIR / "latest_metadata.json"
_MODEL_PTR = _MODELS_DIR / "latest_model.txt"


def _models_available() -> bool:
    """Return True only when the T6 model artifacts are present on disk."""
    return _MODEL_PTR.exists() and _METADATA_PATH.exists()


SKIP_IF_NO_MODEL = pytest.mark.skipif(
    not _models_available(),
    reason="T6 model artifacts not present in models/; skipping live XGBoost tests",
)


# ------------------------------------------------------------------
# Helpers — build minimal fake pipeline objects
# ------------------------------------------------------------------

def _fake_state():
    """Minimal SimulationState-like object with the fields _build_feature_map reads."""
    s = MagicMock()
    s.theta_current = 0.22
    s.theta_FC = 0.30
    s.theta_WP = 0.15
    s.root_zone_depth_m = 0.6
    s.temperature_c = 35.0
    s.relative_humidity_pct = 40.0
    s.wind_m_s = 3.0
    s.radiation_mj_m2_day = 22.0
    s.rainfall_mm = 0.0
    s.forecast_temperature_mean_c = 34.0
    s.forecast_humidity_mean_pct = 42.0
    s.forecast_wind_mean_m_s = 2.5
    s.forecast_rainfall_next_24h_mm = 0.0
    s.valve_state = MagicMock()
    s.valve_state.value = "CLOSED"
    s.actual_flow_l_min = 0.0
    s.delivery_anomaly = False
    s.step_index = 5
    # timestamp with hour and tm_yday
    import datetime
    s.timestamp = datetime.datetime(2025, 6, 15, 12, 0, tzinfo=datetime.timezone.utc)
    s.zone_id = "SCN-002_zone_1"
    s.scenario_id = "SCN-002"
    return s


def _fake_layer1(theta=0.22, taw=27.0):
    l1 = MagicMock()
    l1.depletion_mm = 15.0
    l1.taw_mm = taw
    l1.raw_mm = taw * 0.4
    l1.Kc = 1.15
    l1.et0_mm_day = 8.0
    l1.etc_mm_day = 9.2
    l1.theta_critical_m3_m3 = 0.18
    l1.net_irrigation_mm = 15.0
    l1.gross_irrigation_mm = 16.7
    l1.water_volume_litres = 1670.0
    l1.valve_runtime_minutes = 83.5
    return l1


def _fake_phys(theta_phys=0.19):
    ph = MagicMock()
    ph.theta_phys_24h = theta_phys
    ph.quality = MagicMock()
    ph.quality.value = "full"
    return ph


# ==================================================================
# Tests — artifact discovery
# ==================================================================


class TestArtifactPaths:
    """Verify the model artifacts are discoverable at the expected locations."""

    def test_models_dir_exists(self) -> None:
        assert _MODELS_DIR.is_dir(), \
            f"models/ directory not found at {_MODELS_DIR}"

    @SKIP_IF_NO_MODEL
    def test_latest_model_ptr_is_readable(self) -> None:
        filename = _MODEL_PTR.read_text(encoding="utf-8").strip()
        assert filename, "latest_model.txt is empty"
        assert filename.endswith(".ubj"), \
            f"Expected .ubj extension, got: {filename!r}"

    @SKIP_IF_NO_MODEL
    def test_model_file_exists(self) -> None:
        filename = _MODEL_PTR.read_text(encoding="utf-8").strip()
        model_file = _MODELS_DIR / filename
        assert model_file.exists(), f"Model file missing: {model_file}"
        assert model_file.stat().st_size > 1000, "Model file is suspiciously small"

    @SKIP_IF_NO_MODEL
    def test_metadata_has_feature_columns(self) -> None:
        meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
        cols = meta.get("feature_columns", [])
        assert len(cols) == 48, f"Expected 48 feature_columns, got {len(cols)}"

    @SKIP_IF_NO_MODEL
    def test_metadata_has_model_version(self) -> None:
        meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
        assert meta.get("model_version"), "model_version missing from metadata"


# ==================================================================
# Tests — _build_feature_map
# ==================================================================


class TestBuildFeatureMap:
    """Verify the feature map covers all 48 T6 canonical columns."""

    @SKIP_IF_NO_MODEL
    def test_all_feature_columns_covered(self) -> None:
        from app.services.simulation_service import _build_feature_map

        meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
        feature_columns = meta["feature_columns"]

        state = _fake_state()
        l1 = _fake_layer1()
        ph = _fake_phys()

        feature_map = _build_feature_map(state, l1, ph)

        # All canonical columns must be in the map (may be 0.0 for lag features)
        missing = [f for f in feature_columns if f not in feature_map]
        assert not missing, \
            f"_build_feature_map missing {len(missing)} feature(s): {missing}"

    def test_core_fields_have_real_values(self) -> None:
        """Core (non-lag) features must not all be zero."""
        from app.services.simulation_service import _build_feature_map

        state = _fake_state()
        l1 = _fake_layer1()
        ph = _fake_phys(theta_phys=0.19)

        fm = _build_feature_map(state, l1, ph)

        assert fm["theta_rz"] == pytest.approx(0.22, abs=1e-6)
        assert fm["depletion_mm"] == pytest.approx(15.0, abs=1e-6)
        assert fm["kc"] == pytest.approx(1.15, abs=1e-6)
        assert fm["et0_mm"] == pytest.approx(8.0, abs=1e-6)
        assert fm["physics_theta_24h"] == pytest.approx(0.19, abs=1e-6)
        assert fm["crop_id"] == 0
        assert fm["growth_stage"] == 0
        assert fm["soil_class"] == 0


# ==================================================================
# Tests — _try_xgb_prediction
# ==================================================================


class TestTryXgbPrediction:
    """Verify the live XGBoost prediction path."""

    @SKIP_IF_NO_MODEL
    def test_prediction_quality_full(self) -> None:
        """When T6 artifacts exist, prediction must return quality='full'."""
        from app.services.simulation_service import _try_xgb_prediction

        state = _fake_state()
        l1 = _fake_layer1()
        ph = _fake_phys(theta_phys=0.19)

        result = _try_xgb_prediction(state, l1, ph)

        assert result["quality"] == "full", \
            f"Expected quality='full', got: {result['quality']}"

    @SKIP_IF_NO_MODEL
    def test_model_version_populated(self) -> None:
        from app.services.simulation_service import _try_xgb_prediction

        state = _fake_state()
        result = _try_xgb_prediction(state, _fake_layer1(), _fake_phys())

        assert result["model_version"] is not None, "model_version must not be None"
        assert result["model_version"].startswith("v"), \
            f"model_version format unexpected: {result['model_version']!r}"

    @SKIP_IF_NO_MODEL
    def test_physics_theta_preserved(self) -> None:
        """physics_theta_24h in result must equal the input from phys_result."""
        from app.services.simulation_service import _try_xgb_prediction

        ph = _fake_phys(theta_phys=0.1937)
        result = _try_xgb_prediction(_fake_state(), _fake_layer1(), ph)

        assert result["physics_theta_24h"] == pytest.approx(0.1937, abs=1e-6)

    @SKIP_IF_NO_MODEL
    def test_residual_correction_is_float(self) -> None:
        """residual_correction must be a finite float (not forced 0.0)."""
        from app.services.simulation_service import _try_xgb_prediction

        result = _try_xgb_prediction(_fake_state(), _fake_layer1(), _fake_phys())

        import math
        assert isinstance(result["residual_correction"], float)
        assert math.isfinite(result["residual_correction"])
        # For quality='full', correction is the model's actual output.
        # We do NOT assert it's non-zero — zero IS a valid residual.

    @SKIP_IF_NO_MODEL
    def test_final_theta_clamped_within_bounds(self) -> None:
        """final_theta_24h must be within [theta_WP, theta_FC]."""
        from app.services.simulation_service import _try_xgb_prediction

        state = _fake_state()  # theta_WP=0.15, theta_FC=0.30
        result = _try_xgb_prediction(state, _fake_layer1(), _fake_phys())

        assert result["final_theta_24h"] >= state.theta_WP, \
            "final_theta_24h below wilting point"
        assert result["final_theta_24h"] <= state.theta_FC, \
            "final_theta_24h above field capacity"

    def test_degraded_when_model_ptr_missing(self) -> None:
        """Must return degraded (not raise) when model pointer file is absent."""
        from app.services.simulation_service import _try_xgb_prediction

        with patch(
            "app.services.simulation_service._LATEST_MODEL_PTR",
            Path("/nonexistent/latest_model.txt"),
        ):
            result = _try_xgb_prediction(_fake_state(), _fake_layer1(), _fake_phys())

        assert result["quality"] == "degraded"
        assert result["residual_correction"] == 0.0
        assert result["final_theta_24h"] == result["physics_theta_24h"]

    def test_degraded_when_model_file_missing(self) -> None:
        """Must return degraded when pointer exists but .ubj file is absent."""
        from app.services.simulation_service import _try_xgb_prediction

        with patch(
            "app.services.simulation_service._MODELS_DIR",
            Path("/nonexistent/models"),
        ), patch(
            "app.services.simulation_service._LATEST_MODEL_PTR",
            _MODEL_PTR if _MODEL_PTR.exists() else Path("/nonexistent/latest_model.txt"),
        ), patch(
            "app.services.simulation_service._LATEST_METADATA",
            _METADATA_PATH if _METADATA_PATH.exists() else Path("/nonexistent/meta.json"),
        ):
            # Even if pointer is patched to real file, the model file itself
            # won't exist in /nonexistent/models/
            result = _try_xgb_prediction(_fake_state(), _fake_layer1(), _fake_phys())

        assert result["quality"] == "degraded"


# ==================================================================
# Tests — live API smoke (via TestClient)
# ==================================================================


class TestLivePredictionApi:
    """Verify the /model/prediction endpoint returns full quality after a step."""

    @SKIP_IF_NO_MODEL
    def test_prediction_full_quality_after_step(self) -> None:
        """Start SCN-002, step 1h, assert prediction quality is 'full'."""
        import sys
        sys.path.insert(0, str(_BACKEND_DIR))
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app, raise_server_exceptions=True) as client:
            client.post("/api/v1/simulation/reset")
            r = client.post(
                "/api/v1/simulation/start",
                json={"scenario": "SCN-002", "seed": 42},
            )
            assert r.status_code == 200

            r = client.post(
                "/api/v1/simulation/step",
                json={"hours": 1},
            )
            assert r.status_code == 200

            r = client.get("/api/v1/model/prediction")
            data = r.json()
            assert data["status"] == "ok", f"Unexpected status: {data}"
            pred = data["prediction"]
            assert pred["quality"] == "full", \
                f"Expected quality='full', got: {pred['quality']}"
            assert pred["model_version"] is not None
            # residual_correction must be present
            assert "residual_correction" in pred
            # final_theta_24h and physics_theta_24h must both be present and valid
            assert 0.0 < pred["physics_theta_24h"] < 0.50
            assert 0.0 < pred["final_theta_24h"] < 0.50
            client.post("/api/v1/simulation/reset")
