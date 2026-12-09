"""Offline XGBoost CDR training and evaluation pipeline (Module M4).

Trains a regularized multi-class XGBoost model on M3's subject-level OASIS-2
splits (`data/processed/tabular/`), compares unweighted vs. inverse-frequency
balanced sample weights via 5-fold StratifiedGroupKFold (grouped by Subject ID)
optimizing Quadratic Weighted Kappa (QWK), evaluates on `val.csv` and untouched
`test.csv`, audits overfitting and gain feature importances, and exports
portable XGBoost JSON artifacts into `models/tabular_xgb/`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from backend.core.config import settings
from backend.scripts.prepare_tabular_data import (
    CLASS_TO_CDR,
    DEFAULT_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_CLASS_COLUMN,
)

logger = logging.getLogger(__name__)

NUM_OBSERVED_CLASSES = 4  # OASIS-2 contains CDR {0.0, 0.5, 1.0, 2.0} -> classes {0, 1, 2, 3}
ALL_STAGE_LABELS = [0, 1, 2, 3, 4]
OBSERVED_STAGE_LABELS = [0, 1, 2, 3]
DEFAULT_MODEL_DIR = settings.models_dir / "tabular_xgb"
MODEL_FILENAME = "xgb_cdr_model.json"
METADATA_FILENAME = "model_metadata.json"


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Quadratic Weighted Kappa across the 5 ordinal CDR stages (0..4)."""
    score = cohen_kappa_score(
        y_true,
        y_pred,
        labels=ALL_STAGE_LABELS,
        weights="quadratic",
    )
    if np.isnan(score):
        return 0.0
    return float(score)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute QWK, accuracy, macro-F1, and confusion matrix from class probabilities."""
    y_pred = np.argmax(probs, axis=1)
    qwk = compute_qwk(y_true, y_pred)
    acc = float(accuracy_score(y_true, y_pred))
    present_labels = sorted({int(v) for v in y_true} | {int(v) for v in y_pred})
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=OBSERVED_STAGE_LABELS).tolist()
    return {
        "qwk": round(qwk, 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix_labels_0_to_3": [str(CLASS_TO_CDR[i]) for i in OBSERVED_STAGE_LABELS],
        "confusion_matrix": cm,
        "support": {str(CLASS_TO_CDR[i]): int(np.sum(y_true == i)) for i in OBSERVED_STAGE_LABELS},
    }


def _build_xgb_params(
    max_depth: int,
    eta: float,
    min_child_weight: int,
    seed: int = 42,
) -> dict[str, Any]:
    return {
        "objective": "multi:softprob",
        "num_class": NUM_OBSERVED_CLASSES,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": "cpu",
        "max_depth": max_depth,
        "eta": eta,
        "min_child_weight": min_child_weight,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "reg_alpha": 0.1,
        "seed": seed,
    }


def run_subject_grouped_cv(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    num_boost_round: int,
    use_balanced_weights: bool,
    n_splits: int = 5,
) -> dict[str, float]:
    """Run subject-grouped stratified CV inside `train_df` optimizing QWK."""
    X = train_df[list(FEATURE_COLUMNS)]
    y = train_df[TARGET_CLASS_COLUMN].to_numpy(dtype=int)
    groups = train_df["Subject ID"].to_numpy()
    strat_y = np.minimum(y, 2)  # group rare CDR=2.0 with CDR=1.0 so every fold is valid

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros((len(train_df), NUM_OBSERVED_CLASSES), dtype=float)
    fold_qwks: list[float] = []

    for tr_idx, va_idx in sgkf.split(X, strat_y, groups):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        sample_w = (
            compute_sample_weight("balanced", y_tr) if use_balanced_weights else None
        )
        dtrain = xgb.DMatrix(
            X_tr,
            label=y_tr,
            weight=sample_w,
            feature_names=list(FEATURE_COLUMNS),
        )
        dval = xgb.DMatrix(X_va, feature_names=list(FEATURE_COLUMNS))

        booster = xgb.train(params, dtrain, num_boost_round=num_boost_round)
        va_probs = booster.predict(dval)
        oof_probs[va_idx] = va_probs
        fold_qwks.append(compute_qwk(y_va, np.argmax(va_probs, axis=1)))

    oof_pred = np.argmax(oof_probs, axis=1)
    oof_qwk = compute_qwk(y, oof_pred)
    return {
        "cv_qwk_mean": round(float(np.mean(fold_qwks)), 4),
        "cv_qwk_std": round(float(np.std(fold_qwks)), 4),
        "oof_qwk": round(oof_qwk, 4),
    }


def _train_full_booster(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    num_boost_round: int,
    use_balanced_weights: bool,
) -> xgb.Booster:
    X_tr = train_df[list(FEATURE_COLUMNS)]
    y_tr = train_df[TARGET_CLASS_COLUMN].to_numpy(dtype=int)
    sample_w = compute_sample_weight("balanced", y_tr) if use_balanced_weights else None
    dtrain = xgb.DMatrix(
        X_tr,
        label=y_tr,
        weight=sample_w,
        feature_names=list(FEATURE_COLUMNS),
    )
    return xgb.train(params, dtrain, num_boost_round=num_boost_round)


def select_and_train_model(
    data_dir: Path = DEFAULT_OUTPUT_DIR,
    model_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Grid-search unweighted vs. balanced XGBoost via grouped CV, evaluate, and save."""
    out_model_dir = model_dir or DEFAULT_MODEL_DIR
    out_model_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    grid = list(
        itertools.product(
            [False, True],      # use_balanced_weights
            [2, 3, 4],          # max_depth
            [0.03, 0.05, 0.1],  # eta
            [2, 5],             # min_child_weight
            [60, 120, 200],     # num_boost_round
        )
    )

    candidates: list[dict[str, Any]] = []
    for balanced, max_depth, eta, min_child_weight, num_rounds in grid:
        params = _build_xgb_params(
            max_depth=max_depth,
            eta=eta,
            min_child_weight=min_child_weight,
            seed=seed,
        )
        cv_res = run_subject_grouped_cv(
            train_df=train_df,
            params=params,
            num_boost_round=num_rounds,
            use_balanced_weights=balanced,
            n_splits=5,
        )
        candidates.append(
            {
                "use_balanced_weights": balanced,
                "max_depth": max_depth,
                "eta": eta,
                "min_child_weight": min_child_weight,
                "num_boost_round": num_rounds,
                **cv_res,
            }
        )

    def _rank_key(item: dict[str, Any]) -> tuple[float, int, int, int]:
        # Higher oof_qwk wins; tie-break toward simpler, unweighted models
        return (
            item["oof_qwk"],
            -item["max_depth"],
            -item["num_boost_round"],
            0 if not item["use_balanced_weights"] else -1,
        )

    best_unweighted = max(
        (c for c in candidates if not c["use_balanced_weights"]), key=_rank_key
    )
    best_balanced = max(
        (c for c in candidates if c["use_balanced_weights"]), key=_rank_key
    )
    winner = max([best_unweighted, best_balanced], key=_rank_key)

    win_params = _build_xgb_params(
        max_depth=winner["max_depth"],
        eta=winner["eta"],
        min_child_weight=winner["min_child_weight"],
        seed=seed,
    )
    booster = _train_full_booster(
        train_df=train_df,
        params=win_params,
        num_boost_round=winner["num_boost_round"],
        use_balanced_weights=winner["use_balanced_weights"],
    )

    eval_results: dict[str, Any] = {}
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        dmat = xgb.DMatrix(split_df[list(FEATURE_COLUMNS)], feature_names=list(FEATURE_COLUMNS))
        probs = booster.predict(dmat)
        y_true = split_df[TARGET_CLASS_COLUMN].to_numpy(dtype=int)
        eval_results[split_name] = evaluate_predictions(y_true, probs)

    # Also evaluate runner-up (balanced vs unweighted) on val only for transparent comparison
    runner_up = best_balanced if not winner["use_balanced_weights"] else best_unweighted
    runner_params = _build_xgb_params(
        max_depth=runner_up["max_depth"],
        eta=runner_up["eta"],
        min_child_weight=runner_up["min_child_weight"],
        seed=seed,
    )
    runner_booster = _train_full_booster(
        train_df=train_df,
        params=runner_params,
        num_boost_round=runner_up["num_boost_round"],
        use_balanced_weights=runner_up["use_balanced_weights"],
    )
    dval_only = xgb.DMatrix(val_df[list(FEATURE_COLUMNS)], feature_names=list(FEATURE_COLUMNS))
    runner_val_eval = evaluate_predictions(
        val_df[TARGET_CLASS_COLUMN].to_numpy(dtype=int),
        runner_booster.predict(dval_only),
    )

    train_qwk = eval_results["train"]["qwk"]
    val_qwk = eval_results["val"]["qwk"]
    test_qwk = eval_results["test"]["qwk"]
    overfit_warnings: list[str] = [
        "OASIS-2 covers CDR {0.0, 0.5, 1.0, 2.0} only; CDR=3.0 has 0 samples so P(CDR=3.0)=0.0."
    ]
    if train_qwk - val_qwk > 0.15:
        overfit_warnings.append(
            f"Overfitting risk: train_qwk ({train_qwk:.4f}) exceeds val_qwk ({val_qwk:.4f}) by {train_qwk - val_qwk:.4f} > 0.15."
        )
    if train_qwk - test_qwk > 0.15:
        overfit_warnings.append(
            f"Overfitting risk: train_qwk ({train_qwk:.4f}) exceeds test_qwk ({test_qwk:.4f}) by {train_qwk - test_qwk:.4f} > 0.15."
        )
    for w in overfit_warnings:
        logger.warning(w)

    raw_gain = booster.get_score(importance_type="gain")
    gain_importance = {
        feat: round(float(raw_gain.get(feat, 0.0)), 4) for feat in FEATURE_COLUMNS
    }
    gain_importance = dict(
        sorted(gain_importance.items(), key=lambda kv: kv[1], reverse=True)
    )

    model_path = out_model_dir / MODEL_FILENAME
    booster.save_model(model_path)

    metadata = {
        "model_type": "xgboost_multi_softprob",
        "device": "cpu",
        "feature_columns": list(FEATURE_COLUMNS),
        "observed_cdr_classes": [str(CLASS_TO_CDR[i]) for i in OBSERVED_STAGE_LABELS],
        "padded_clinical_stages": [str(CLASS_TO_CDR[i]) for i in ALL_STAGE_LABELS],
        "grid_candidates_evaluated": len(candidates),
        "best_unweighted_cv": best_unweighted,
        "best_balanced_cv": best_balanced,
        "runner_up_val_qwk": runner_val_eval["qwk"],
        "selected_config": winner,
        "metrics": eval_results,
        "overfitting_audit": {
            "train_minus_oof_qwk": round(train_qwk - winner["oof_qwk"], 4),
            "train_minus_val_qwk": round(train_qwk - val_qwk, 4),
            "train_minus_test_qwk": round(train_qwk - test_qwk, 4),
            "warnings": overfit_warnings,
        },
        "global_gain_importance": gain_importance,
    }
    metadata_path = out_model_dir / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved XGBoost model to %s (oof_qwk=%.4f, val_qwk=%.4f, test_qwk=%.4f)",
        model_path,
        winner["oof_qwk"],
        val_qwk,
        test_qwk,
    )
    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate XGBoost CDR staging model on OASIS-2 splits."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    result = select_and_train_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        seed=args.seed,
    )
    meta = result["metadata"]

    print("\n=== M4 XGBoost Training & Evaluation Summary ===")
    print("Model artifact      :", result["model_path"])
    print("Grid evaluated      :", meta["grid_candidates_evaluated"], "configs (5-fold StratifiedGroupKFold)")
    print("Best Unweighted CV  :", meta["best_unweighted_cv"])
    print("Best Balanced CV    :", meta["best_balanced_cv"])
    print("Selected Config     :", meta["selected_config"])
    print("\n--- Split Metrics ---")
    for split in ("train", "val", "test"):
        m = meta["metrics"][split]
        print(
            f"  {split:5s}: QWK={m['qwk']:.4f} | Acc={m['accuracy']:.4f} | "
            f"MacroF1={m['macro_f1']:.4f} | CM={m['confusion_matrix']}"
        )
    print("\nOverfitting audit   :", meta["overfitting_audit"])
    print("Gain importance     :", meta["global_gain_importance"])


if __name__ == "__main__":
    main()
