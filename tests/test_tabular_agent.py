"""Unit tests for M4 tabular training & agent (`train_tabular_model.py`, `tabular_agent.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from backend.agents import tabular_agent
from backend.core.state import TabularOutput, create_initial_state
from backend.scripts.prepare_tabular_data import DEFAULT_OUTPUT_DIR, FEATURE_COLUMNS
from backend.scripts.train_tabular_model import (
    DEFAULT_MODEL_DIR,
    MODEL_FILENAME,
    compute_qwk,
)


def test_compute_qwk_perfect_and_ordinal_penalty() -> None:
    y_true = np.array([0, 1, 2, 3, 4])
    assert compute_qwk(y_true, y_true) == pytest.approx(1.0)

    # Off-by-1 error should score strictly higher than off-by-3 error under quadratic weights
    near_miss = np.array([0, 1, 2, 2, 4])
    far_miss = np.array([0, 1, 2, 0, 4])
    assert compute_qwk(y_true, near_miss) > compute_qwk(y_true, far_miss)


def test_normalize_patient_features_aliases_and_imputation_warning() -> None:
    medians = {
        "Age": 77.0,
        "EDUC": 15.0,
        "SES": 2.0,
        "MMSE": 29.0,
        "eTIV": 1475.0,
        "nWBV": 0.733,
        "ASF": 1.19,
    }
    raw = {
        "age": 74,
        "sex": "F",
        "education": 16,
        "mmse": 25,
        "etiv": 1420,
        "nwbv": 0.71,
        "asf": 1.22,
        # SES omitted intentionally
    }
    ordered, warnings = tabular_agent.normalize_patient_features(raw, medians)

    assert list(ordered.keys()) == list(FEATURE_COLUMNS)
    assert ordered["sex_male"] == 0.0
    assert ordered["SES"] == 2.0
    assert ordered["SES_missing"] == 1.0
    assert len(warnings) == 1
    assert "SES=2.0" in warnings[0]


def test_normalize_patient_features_rejects_invalid_or_sparse_input() -> None:
    medians = {"Age": 77.0, "EDUC": 15.0, "SES": 2.0, "MMSE": 29.0, "eTIV": 1475.0, "nWBV": 0.733, "ASF": 1.19}

    with pytest.raises(ValueError, match="sex"):
        tabular_agent.normalize_patient_features({"age": 70, "mmse": 28, "sex": "unknown"}, medians)

    with pytest.raises(ValueError, match="numeric"):
        tabular_agent.normalize_patient_features(
            {"age": "not_a_num", "sex": "M", "mmse": 28, "educ": 12, "etiv": 1500},
            medians,
        )

    with pytest.raises(ValueError, match="Insufficient clinical features"):
        tabular_agent.normalize_patient_features({"sex": "M", "educ": 12}, medians)


def test_predict_cdr_with_synthetic_trained_booster(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame(
        {
            "Age": rng.uniform(65, 90, n),
            "sex_male": rng.integers(0, 2, n).astype(float),
            "EDUC": rng.uniform(8, 20, n),
            "SES": rng.uniform(1, 5, n),
            "MMSE": rng.uniform(15, 30, n),
            "eTIV": rng.uniform(1200, 1800, n),
            "nWBV": rng.uniform(0.65, 0.80, n),
            "ASF": rng.uniform(0.95, 1.40, n),
            "SES_missing": np.zeros(n),
        }
    )
    # Construct 4 ordinal classes strongly correlated with MMSE
    y = np.where(X["MMSE"] > 27, 0, np.where(X["MMSE"] > 23, 1, np.where(X["MMSE"] > 19, 2, 3)))

    dtrain = xgb.DMatrix(X, label=y, feature_names=list(FEATURE_COLUMNS))
    booster = xgb.train(
        {"objective": "multi:softprob", "num_class": 4, "max_depth": 2, "seed": 42},
        dtrain,
        num_boost_round=15,
    )
    model_path = tmp_path / "xgb.json"
    booster.save_model(model_path)

    imp_path = tmp_path / "imp.json"
    imp_path.write_text(
        json.dumps({"medians": {"Age": 77.0, "EDUC": 14.0, "SES": 2.0, "MMSE": 28.0, "eTIV": 1500.0, "nWBV": 0.73, "ASF": 1.15}}),
        encoding="utf-8",
    )

    out, warnings = tabular_agent.predict_cdr(
        {"age": 79, "M/F": "M", "EDUC": 12, "MMSE": 17, "eTIV": 1450, "nWBV": 0.68, "ASF": 1.2},
        model_path=model_path,
        imputation_path=imp_path,
    )

    assert set(out.keys()) == {"predicted_cdr", "class_probabilities", "top_features"}
    assert out["predicted_cdr"] in {0.0, 0.5, 1.0, 2.0, 3.0}
    assert set(out["class_probabilities"].keys()) == {"0.0", "0.5", "1.0", "2.0", "3.0"}
    assert out["class_probabilities"]["3.0"] == 0.0
    assert sum(out["class_probabilities"].values()) == pytest.approx(1.0, abs=0.01)
    assert len(out["top_features"]) == 5
    assert any("SES=2.0" in w for w in warnings)
    assert any("OASIS-2" in w for w in warnings)


def test_tabular_node_success_missing_data_and_graceful_degradation(monkeypatch) -> None:
    # 1. Missing tabular_data -> failed + warning, partial keys only
    missing_res = tabular_agent.tabular_node(create_initial_state("P001"))
    assert set(missing_res.keys()) == {"tabular_output", "tabular_status", "agent_warnings"}
    assert missing_res["tabular_status"] == "failed"
    assert missing_res["tabular_output"] is None
    assert len(missing_res["agent_warnings"]) == 1

    # 2. Success path -> partial keys only
    fake_out = TabularOutput(
        predicted_cdr=0.5,
        class_probabilities={"0.0": 0.2, "0.5": 0.65, "1.0": 0.15, "2.0": 0.0, "3.0": 0.0},
        top_features=["MMSE=25 (+0.85)"],
    )
    monkeypatch.setattr(tabular_agent, "predict_cdr", lambda tabular_data: (fake_out, ["note"]))
    ok_res = tabular_agent.tabular_node(create_initial_state("P002", tabular_data={"age": 75}))
    assert set(ok_res.keys()) == {"tabular_output", "tabular_status", "agent_warnings"}
    assert ok_res["tabular_status"] == "success"
    assert ok_res["tabular_output"] == fake_out

    # 3. Exception inside predict_cdr -> graceful degradation
    def _boom(tabular_data):
        raise RuntimeError("Corrupt model file")

    monkeypatch.setattr(tabular_agent, "predict_cdr", _boom)
    err_res = tabular_agent.tabular_node(create_initial_state("P003", tabular_data={"age": 75}))
    assert err_res["tabular_status"] == "failed"
    assert err_res["tabular_output"] is None
    assert "Corrupt model file" in err_res["agent_warnings"][0]


def test_predict_cdr_on_real_trained_artifact() -> None:
    model_path = DEFAULT_MODEL_DIR / MODEL_FILENAME
    test_csv = DEFAULT_OUTPUT_DIR / "test.csv"
    if not model_path.exists() or not test_csv.exists():
        pytest.skip("Real trained XGBoost artifact or test.csv not present yet")

    row = pd.read_csv(test_csv).iloc[0]
    patient = {col: float(row[col]) for col in FEATURE_COLUMNS}
    res = tabular_agent.tabular_node(create_initial_state("TEST_0", tabular_data=patient))
    assert res["tabular_status"] == "success"
    assert res["tabular_output"]["predicted_cdr"] in {0.0, 0.5, 1.0, 2.0}
    assert len(res["tabular_output"]["top_features"]) == 5
