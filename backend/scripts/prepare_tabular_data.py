"""Tabular data preparation pipeline for OASIS-2 Longitudinal (Module M3).

Loads raw OASIS-2 longitudinal clinical/volumetric records, audits missingness
and class imbalance, splits strictly by `Subject ID` (preventing longitudinal
leakage across repeated MRI visits), fits median imputation statistics on the
training split only, drops leakage/protocol columns (`Group`, `Hand`, `Visit`,
`MR Delay`), and writes reproducible `train.csv`, `val.csv`, `test.csv`,
`imputation_stats.json`, and `split_metadata.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.core.config import settings

logger = logging.getLogger(__name__)

REQUIRED_RAW_COLUMNS = (
    "Subject ID",
    "MRI ID",
    "Group",
    "Visit",
    "MR Delay",
    "M/F",
    "Hand",
    "Age",
    "EDUC",
    "SES",
    "MMSE",
    "CDR",
    "eTIV",
    "nWBV",
    "ASF",
)
ID_COLUMNS = ("Subject ID", "MRI ID")
DROPPED_COLUMNS = ("Group", "Hand", "Visit", "MR Delay")
NUMERIC_FEATURE_COLUMNS = ("Age", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF")
FEATURE_COLUMNS = (
    "Age",
    "sex_male",
    "EDUC",
    "SES",
    "MMSE",
    "eTIV",
    "nWBV",
    "ASF",
    "SES_missing",
)
TARGET_COLUMN = "CDR"
TARGET_CLASS_COLUMN = "cdr_class"

CDR_TO_CLASS: dict[float, int] = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3, 3.0: 4}
CLASS_TO_CDR: dict[int, float] = {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.0, 4: 3.0}

DEFAULT_INPUT_CSV = settings.raw_data_dir / "oasis2" / "oasis_longitudinal.csv"
DEFAULT_OUTPUT_DIR = settings.raw_data_dir.parent / "processed" / "tabular"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw_oasis2(csv_path: Path) -> pd.DataFrame:
    """Load and validate raw OASIS-2 Longitudinal CSV schema and target labels."""
    if not csv_path.exists():
        raise FileNotFoundError(f"OASIS-2 CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OASIS-2 columns: {missing_cols}")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'CDR' contains missing values.")

    cdr_vals = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if cdr_vals.isna().any() or not set(cdr_vals.unique()).issubset(CDR_TO_CLASS.keys()):
        raise ValueError(
            f"Unexpected CDR values found; expected subset of {sorted(CDR_TO_CLASS.keys())}"
        )
    df[TARGET_COLUMN] = cdr_vals.astype(float)

    sex_norm = df["M/F"].astype(str).str.strip().str.upper()
    if not set(sex_norm.unique()).issubset({"M", "F"}):
        raise ValueError("Column 'M/F' must contain only 'M' and 'F'.")
    df["M/F"] = sex_norm

    for col in NUMERIC_FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _cdr_counts(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts().to_dict()
    return {str(float(k)): int(counts[k]) for k in sorted(counts.keys())}


def audit_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute aggregate EDA metrics and flag leakage/class-imbalance risks."""
    visits_per_subj = df.groupby("Subject ID")["MRI ID"].count()
    subj_max_cdr = df.groupby("Subject ID")[TARGET_COLUMN].max()
    missing_counts = {
        col: int(df[col].isna().sum()) for col in REQUIRED_RAW_COLUMNS if df[col].isna().any()
    }
    row_cdr_counts = _cdr_counts(df[TARGET_COLUMN])
    subj_cdr_counts = _cdr_counts(subj_max_cdr)
    group_counts = {str(k): int(v) for k, v in df["Group"].value_counts().to_dict().items()}
    hand_values = [str(v) for v in sorted(df["Hand"].dropna().astype(str).unique())]

    warnings: list[str] = [
        "Dropped 'Group' column because it encodes clinical diagnosis / future longitudinal conversion (target leakage).",
        f"Dropped 'Hand' column because it has zero variance in OASIS-2 ({hand_values}).",
        "Excluded 'Visit' and 'MR Delay' from features so M4 matches single-visit clinical inference.",
    ]
    if row_cdr_counts.get("2.0", 0) <= 5:
        warnings.append(
            f"Severe class imbalance: CDR=2.0 has only {row_cdr_counts.get('2.0', 0)} sessions "
            f"({subj_cdr_counts.get('2.0', 0)} subjects)."
        )
    if row_cdr_counts.get("3.0", 0) == 0:
        warnings.append(
            "Missing class: CDR=3.0 (severe dementia) has 0 samples in OASIS-2; "
            "OASIS-3 upgrade is required for 5-stage coverage."
        )

    return {
        "total_rows": int(len(df)),
        "unique_subjects": int(df["Subject ID"].nunique()),
        "visits_per_subject": {
            "min": int(visits_per_subj.min()),
            "median": float(visits_per_subj.median()),
            "max": int(visits_per_subj.max()),
        },
        "missing_counts": missing_counts,
        "row_cdr_counts": row_cdr_counts,
        "subject_max_cdr_counts": subj_cdr_counts,
        "group_counts": group_counts,
        "hand_unique_values": hand_values,
        "warnings": warnings,
    }


def split_by_subject(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split rows strictly by `Subject ID` into stratified train/val/test sets."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    # Deterministic subject ordering + grouped rare stage (>=1.0) for valid stratification
    subj_df = (
        df.groupby("Subject ID", as_index=False)[TARGET_COLUMN]
        .max()
        .sort_values("Subject ID", kind="mergesort")
        .reset_index(drop=True)
    )
    subj_df["strat_bucket"] = subj_df[TARGET_COLUMN].apply(
        lambda v: ">=1.0" if v >= 1.0 else str(float(v))
    )

    # Fallback to unstratified split only on tiny synthetic test fixtures (< 3 per stratum)
    bucket_counts = subj_df["strat_bucket"].value_counts()
    use_strat = int(bucket_counts.min()) >= 3

    train_subj, temp_subj = train_test_split(
        subj_df,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=subj_df["strat_bucket"] if use_strat else None,
    )

    temp_counts = temp_subj["strat_bucket"].value_counts()
    use_temp_strat = use_strat and int(temp_counts.min()) >= 2
    val_share_of_temp = val_ratio / (val_ratio + test_ratio)

    val_subj, test_subj = train_test_split(
        temp_subj,
        train_size=val_share_of_temp,
        random_state=seed,
        stratify=temp_subj["strat_bucket"] if use_temp_strat else None,
    )

    train_ids = set(train_subj["Subject ID"])
    val_ids = set(val_subj["Subject ID"])
    test_ids = set(test_subj["Subject ID"])

    assert not (train_ids & val_ids), "Subject leakage between train and val!"
    assert not (train_ids & test_ids), "Subject leakage between train and test!"
    assert not (val_ids & test_ids), "Subject leakage between val and test!"

    train_df = df[df["Subject ID"].isin(train_ids)].copy().reset_index(drop=True)
    val_df = df[df["Subject ID"].isin(val_ids)].copy().reset_index(drop=True)
    test_df = df[df["Subject ID"].isin(test_ids)].copy().reset_index(drop=True)

    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Row count mismatch after split!"

    split_info = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "stratified_by": "subject_max_cdr_bucket (0.0, 0.5, >=1.0)" if use_strat else "none",
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "subjects": int(len(train_ids)),
                "cdr_counts": _cdr_counts(train_df[TARGET_COLUMN]),
            },
            "val": {
                "rows": int(len(val_df)),
                "subjects": int(len(val_ids)),
                "cdr_counts": _cdr_counts(val_df[TARGET_COLUMN]),
            },
            "test": {
                "rows": int(len(test_df)),
                "subjects": int(len(test_ids)),
                "cdr_counts": _cdr_counts(test_df[TARGET_COLUMN]),
            },
        },
        "subject_overlap_check": {"train_val": 0, "train_test": 0, "val_test": 0},
    }
    return train_df, val_df, test_df, split_info


def fit_imputation_stats(train_df: pd.DataFrame) -> dict[str, float]:
    """Compute numeric feature medians strictly from the training split."""
    medians: dict[str, float] = {}
    for col in NUMERIC_FEATURE_COLUMNS:
        med = float(train_df[col].median())
        if pd.isna(med):
            raise ValueError(f"Training split median is NaN for column '{col}'.")
        medians[col] = med
    return medians


def transform_split(
    df: pd.DataFrame,
    medians: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean, impute using train medians, encode features, and drop leakage columns."""
    out = pd.DataFrame(index=df.index)
    for id_col in ID_COLUMNS:
        out[id_col] = df[id_col].astype(str)

    # Capture missingness indicator before imputing SES
    ses_missing = df["SES"].isna().astype(int)

    imputed_counts: dict[str, int] = {}
    for col in NUMERIC_FEATURE_COLUMNS:
        na_count = int(df[col].isna().sum())
        if na_count > 0:
            imputed_counts[col] = na_count
        out[col] = df[col].fillna(medians[col]).astype(float)

    out["sex_male"] = (df["M/F"].astype(str).str.strip().str.upper() == "M").astype(int)
    out["SES_missing"] = ses_missing
    out[TARGET_COLUMN] = df[TARGET_COLUMN].astype(float)
    out[TARGET_CLASS_COLUMN] = out[TARGET_COLUMN].map(CDR_TO_CLASS).astype(int)

    ordered_cols = [*ID_COLUMNS, *FEATURE_COLUMNS, TARGET_COLUMN, TARGET_CLASS_COLUMN]
    out = out[ordered_cols]

    if out[[*FEATURE_COLUMNS, TARGET_COLUMN, TARGET_CLASS_COLUMN]].isna().any().any():
        raise ValueError("Transformed split still contains NaN values.")

    return out, imputed_counts


def prepare_tabular_data(
    raw_csv_path: Path | None = None,
    output_dir: Path | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Run end-to-end OASIS-2 loading, auditing, splitting, imputation, and export."""
    input_path = raw_csv_path or DEFAULT_INPUT_CSV
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_oasis2(input_path)
    audit = audit_raw_dataset(raw_df)
    for w in audit["warnings"]:
        logger.warning(w)

    train_raw, val_raw, test_raw, split_info = split_by_subject(
        raw_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    medians = fit_imputation_stats(train_raw)
    train_clean, train_imp = transform_split(train_raw, medians)
    val_clean, val_imp = transform_split(val_raw, medians)
    test_clean, test_imp = transform_split(test_raw, medians)

    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"
    train_clean.to_csv(train_path, index=False)
    val_clean.to_csv(val_path, index=False)
    test_clean.to_csv(test_path, index=False)

    imputation_payload = {
        "strategy": "train_median_plus_ses_missing_indicator",
        "fit_on_split": "train",
        "medians": medians,
        "imputed_cells_per_split": {
            "train": train_imp,
            "val": val_imp,
            "test": test_imp,
        },
    }
    imputation_path = out_dir / "imputation_stats.json"
    imputation_path.write_text(json.dumps(imputation_payload, indent=2), encoding="utf-8")

    file_hashes = {
        "train.csv": _file_sha256(train_path),
        "val.csv": _file_sha256(val_path),
        "test.csv": _file_sha256(test_path),
    }

    metadata_payload = {
        "dataset": "OASIS-2 Longitudinal",
        "feature_columns": list(FEATURE_COLUMNS),
        "id_columns": list(ID_COLUMNS),
        "dropped_columns": list(DROPPED_COLUMNS),
        "target_column": TARGET_COLUMN,
        "target_class_column": TARGET_CLASS_COLUMN,
        "cdr_to_class": {str(k): v for k, v in CDR_TO_CLASS.items()},
        "audit": audit,
        "split_info": split_info,
        "output_sha256": file_hashes,
    }
    metadata_path = out_dir / "split_metadata.json"
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    logger.info(
        "Prepared OASIS-2 splits in %s: train=%d (%d subj), val=%d (%d subj), test=%d (%d subj)",
        out_dir,
        len(train_clean),
        split_info["splits"]["train"]["subjects"],
        len(val_clean),
        split_info["splits"]["val"]["subjects"],
        len(test_clean),
        split_info["splits"]["test"]["subjects"],
    )

    return {
        "input_csv": str(input_path),
        "output_dir": str(out_dir),
        "audit": audit,
        "split_info": split_info,
        "imputation": imputation_payload,
        "output_sha256": file_hashes,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-free subject-level OASIS-2 tabular splits."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Raw OASIS-2 CSV path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Processed output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subject split.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    summary = prepare_tabular_data(
        raw_csv_path=args.input,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print("\n=== OASIS-2 Tabular Preparation Summary ===")
    print("Raw rows / subjects :", summary["audit"]["total_rows"], "/", summary["audit"]["unique_subjects"])
    print("Raw missing counts  :", summary["audit"]["missing_counts"])
    print("Train medians       :", summary["imputation"]["medians"])
    print("Imputed cells       :", summary["imputation"]["imputed_cells_per_split"])
    for name, info in summary["split_info"]["splits"].items():
        print(f"  {name:5s}: {info['rows']:3d} rows, {info['subjects']:3d} subjects | CDR={info['cdr_counts']}")
    print("Output SHA-256      :", summary["output_sha256"])


if __name__ == "__main__":
    main()
