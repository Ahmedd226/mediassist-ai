"""Tabular CDR staging agent and LangGraph node (Module M4).

Loads the trained CPU XGBoost booster (`models/tabular_xgb/xgb_cdr_model.json`)
and M3's training-only imputation medians, validates/normalizes patient tabular
features with transparent imputation warnings, predicts 5-stage CDR probabilities
and native TreeSHAP (`pred_contribs=True`) top feature drivers, and degrades
gracefully inside `tabular_node(state)`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from backend.core.config import settings
from backend.core.state import MedicalAssistantState, TabularOutput
from backend.scripts.prepare_tabular_data import (
    CLASS_TO_CDR,
    DEFAULT_OUTPUT_DIR,
    FEATURE_COLUMNS,
)
from backend.scripts.train_tabular_model import DEFAULT_MODEL_DIR, MODEL_FILENAME

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / MODEL_FILENAME
DEFAULT_IMPUTATION_PATH = DEFAULT_OUTPUT_DIR / "imputation_stats.json"
CLINICAL_CDR_STAGES = ("0.0", "0.5", "1.0", "2.0", "3.0")
TOP_K_FEATURES = 5

_NUMERIC_ALIASES: dict[str, tuple[str, ...]] = {
    "Age": ("age",),
    "EDUC": ("educ", "education", "years_of_education"),
    "SES": ("ses", "socioeconomic_status"),
    "MMSE": ("mmse",),
    "eTIV": ("etiv",),
    "nWBV": ("nwbv",),
    "ASF": ("asf",),
}
_SEX_ALIASES = ("sex_male", "m/f", "sex", "gender")


def load_imputation_medians(
    imputation_path: Path = DEFAULT_IMPUTATION_PATH,
) -> dict[str, float]:
    """Load training-only numeric imputation medians generated in M3."""
    if not imputation_path.exists():
        raise FileNotFoundError(f"Imputation stats not found: {imputation_path}")
    payload = json.loads(imputation_path.read_text(encoding="utf-8"))
    medians = payload.get("medians")
    if not isinstance(medians, dict):
        raise ValueError(f"Invalid imputation stats schema in {imputation_path}")
    return {str(k): float(v) for k, v in medians.items()}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip() == "" or val.strip().lower() in {"na", "nan", "none", "null"}
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _parse_sex_male(lowered_map: dict[str, Any]) -> float:
    raw_sex = None
    for alias in _SEX_ALIASES:
        if alias in lowered_map and not _is_missing(lowered_map[alias]):
            raw_sex = lowered_map[alias]
            break

    if raw_sex is None:
        raise ValueError("Missing required sex/gender field ('M/F', 'sex', or 'sex_male').")

    if isinstance(raw_sex, bool):
        raise ValueError(f"Invalid boolean value for sex: {raw_sex!r}")

    if isinstance(raw_sex, (int, float)):
        if float(raw_sex) in (0.0, 1.0):
            return float(raw_sex)
        raise ValueError(f"Numeric sex_male must be 0 or 1, got {raw_sex!r}")

    text = str(raw_sex).strip().lower()
    if text in {"m", "male", "1", "1.0"}:
        return 1.0
    if text in {"f", "female", "0", "0.0"}:
        return 0.0
    raise ValueError(f"Unrecognized sex value: {raw_sex!r}")


def normalize_patient_features(
    raw_data: dict[str, Any],
    medians: dict[str, float],
) -> tuple[dict[str, float], list[str]]:
    """Normalize arbitrary-cased patient features into M3's exact feature order.

    Imputes missing numeric fields via M3 training medians and logs every
    imputed field in `warnings`. Fails fast on missing core fields (`sex` or
    both `Age` and `MMSE`) or non-numeric entries.
    """
    if not isinstance(raw_data, dict) or not raw_data:
        raise ValueError("tabular_data must be a non-empty dictionary.")

    lowered = {str(k).strip().lower(): v for k, v in raw_data.items()}
    sex_male = _parse_sex_male(lowered)

    parsed_numeric: dict[str, float] = {}
    imputed_notes: list[str] = []
    ses_was_missing = False

    for canonical, aliases in _NUMERIC_ALIASES.items():
        val = None
        for key in aliases:
            if key in lowered:
                val = lowered[key]
                break

        if _is_missing(val):
            if canonical == "SES":
                ses_was_missing = True
            if canonical not in medians:
                raise ValueError(f"Missing feature '{canonical}' and no median fallback available.")
            parsed_numeric[canonical] = float(medians[canonical])
            imputed_notes.append(f"{canonical}={medians[canonical]}")
        else:
            if isinstance(val, bool):
                raise ValueError(f"Feature '{canonical}' must be numeric, got bool {val!r}")
            try:
                num = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{canonical}' must be numeric, got {val!r}") from exc
            if math.isnan(num) or math.isinf(num):
                raise ValueError(f"Feature '{canonical}' cannot be NaN or Inf.")
            parsed_numeric[canonical] = num

    provided_count = len(_NUMERIC_ALIASES) - len(imputed_notes)
    if provided_count < 3 or any(
        f"{core}=" in note for core in ("Age", "MMSE") for note in imputed_notes
    ):
        # Allow missing Age or MMSE only if not BOTH missing and >= 3 features given;
        # raise if both Age and MMSE are missing or < 3 numeric fields supplied.
        both_core_missing = any("Age=" in n for n in imputed_notes) and any(
            "MMSE=" in n for n in imputed_notes
        )
        if provided_count < 3 or both_core_missing:
            raise ValueError(
                "Insufficient clinical features: provide at least 3 numeric features and Age or MMSE."
            )

    if "ses_missing" in lowered and not _is_missing(lowered["ses_missing"]):
        ses_missing_flag = float(int(float(lowered["ses_missing"]) != 0.0))
    else:
        ses_missing_flag = 1.0 if ses_was_missing else 0.0

    ordered: dict[str, float] = {
        "Age": parsed_numeric["Age"],
        "sex_male": sex_male,
        "EDUC": parsed_numeric["EDUC"],
        "SES": parsed_numeric["SES"],
        "MMSE": parsed_numeric["MMSE"],
        "eTIV": parsed_numeric["eTIV"],
        "nWBV": parsed_numeric["nWBV"],
        "ASF": parsed_numeric["ASF"],
        "SES_missing": ses_missing_flag,
    }

    warnings: list[str] = []
    if imputed_notes:
        warnings.append(
            "Tabular agent imputed missing fields using M3 train medians: "
            + ", ".join(imputed_notes)
        )
    return ordered, warnings


def extract_top_shap_features(
    booster: xgb.Booster,
    dmatrix: xgb.DMatrix,
    feature_values: dict[str, float],
    predicted_class_idx: int,
    top_k: int = TOP_K_FEATURES,
) -> list[str]:
    """Extract top-k per-patient TreeSHAP drivers via XGBoost `pred_contribs=True`."""
    contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True))
    n_features = len(FEATURE_COLUMNS)
    if contribs.ndim == 3:
        row_contribs = contribs[0, predicted_class_idx, :n_features]
    else:
        row_contribs = contribs[0, :n_features]

    ranked = sorted(
        zip(FEATURE_COLUMNS, row_contribs),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )
    formatted: list[str] = []
    for name, shap_val in ranked[:top_k]:
        val = feature_values[name]
        val_str = f"{val:.3f}" if name in {"nWBV", "ASF"} else f"{val:g}"
        formatted.append(f"{name}={val_str} ({float(shap_val):+.2f})")
    return formatted


def predict_cdr(
    tabular_data: dict[str, Any],
    model_path: Path = DEFAULT_MODEL_PATH,
    imputation_path: Path = DEFAULT_IMPUTATION_PATH,
) -> tuple[TabularOutput, list[str]]:
    """Predict CDR stage, 5-stage probabilities, and TreeSHAP drivers on CPU (0 MB VRAM)."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained XGBoost model not found: {model_path}")

    medians = load_imputation_medians(imputation_path)
    features, warnings = normalize_patient_features(tabular_data, medians)

    booster = xgb.Booster()
    booster.load_model(model_path)

    row_df = pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=list(FEATURE_COLUMNS))
    dmatrix = xgb.DMatrix(row_df, feature_names=list(FEATURE_COLUMNS))

    raw_probs = np.asarray(booster.predict(dmatrix)[0], dtype=float)
    pred_class_idx = int(np.argmax(raw_probs))
    predicted_cdr = float(CLASS_TO_CDR[pred_class_idx])

    class_probabilities: dict[str, float] = {}
    for idx, stage_key in enumerate(CLINICAL_CDR_STAGES):
        prob = float(raw_probs[idx]) if idx < len(raw_probs) else 0.0
        class_probabilities[stage_key] = round(prob, 4)

    top_features = extract_top_shap_features(
        booster=booster,
        dmatrix=dmatrix,
        feature_values=features,
        predicted_class_idx=pred_class_idx,
    )

    warnings.append(
        "Tabular model trained on OASIS-2 (CDR 0-2 only; CDR=3.0 has 0 training samples so P(CDR=3.0)=0.0)."
    )
    output = TabularOutput(
        predicted_cdr=predicted_cdr,
        class_probabilities=class_probabilities,
        top_features=top_features,
    )
    return output, warnings


def tabular_node(state: MedicalAssistantState) -> dict[str, Any]:
    """LangGraph node: runs tabular CDR staging with graceful degradation."""
    tabular_data = state.get("tabular_data")
    if not isinstance(tabular_data, dict) or not tabular_data:
        return {
            "tabular_output": None,
            "tabular_status": "failed",
            "agent_warnings": ["Tabular agent skipped: no tabular_data provided."],
        }

    try:
        output, warnings = predict_cdr(tabular_data=tabular_data)
        return {
            "tabular_output": output,
            "tabular_status": "success",
            "agent_warnings": warnings,
        }
    except Exception as exc:
        logger.exception("Tabular node failed: %s", exc)
        return {
            "tabular_output": None,
            "tabular_status": "failed",
            "agent_warnings": [f"Tabular agent failed: {exc}"],
        }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MediAssist AI tabular CDR agent.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient-json", type=str, help="JSON string of patient features.")
    group.add_argument("--test-row", type=int, help="Row index from data/processed/tabular/test.csv.")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()

    true_cdr = None
    if args.patient_json:
        patient_dict = json.loads(args.patient_json)
    else:
        test_df = pd.read_csv(DEFAULT_OUTPUT_DIR / "test.csv")
        row = test_df.iloc[args.test_row]
        true_cdr = float(row["CDR"])
        patient_dict = {col: float(row[col]) for col in FEATURE_COLUMNS}

    output, warnings = predict_cdr(patient_dict)
    print("\n=== Tabular Agent Prediction ===")
    if true_cdr is not None:
        print("True CDR           :", true_cdr)
    print("Predicted CDR      :", output["predicted_cdr"])
    print("Class probabilities:", output["class_probabilities"])
    print("Top SHAP features  :", output["top_features"])
    print("Warnings           :", warnings)


if __name__ == "__main__":
    main()
