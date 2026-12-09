"""Unit tests for M3 OASIS-2 tabular data pipeline (`backend/scripts/prepare_tabular_data.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backend.scripts.prepare_tabular_data import (
    DEFAULT_INPUT_CSV,
    DROPPED_COLUMNS,
    FEATURE_COLUMNS,
    fit_imputation_stats,
    load_raw_oasis2,
    prepare_tabular_data,
    split_by_subject,
    transform_split,
)


def _make_synthetic_oasis2(n_subjects: int = 60) -> pd.DataFrame:
    rows = []
    for i in range(n_subjects):
        subj = f"SUBJ_{i:03d}"
        if i % 5 == 0:
            cdr = 1.0
        elif i % 2 == 0:
            cdr = 0.5
        else:
            cdr = 0.0
        n_visits = 2 + (i % 3)
        for v in range(1, n_visits + 1):
            rows.append(
                {
                    "Subject ID": subj,
                    "MRI ID": f"{subj}_MR{v}",
                    "Group": "Demented" if cdr > 0 else "Nondemented",
                    "Visit": v,
                    "MR Delay": (v - 1) * 365,
                    "M/F": "M" if i % 2 == 0 else "F",
                    "Hand": "R",
                    "Age": 70 + (i % 15),
                    "EDUC": 14,
                    "SES": float("nan") if i % 7 == 0 else 2.0,
                    "MMSE": 28.0 if cdr == 0 else 22.0,
                    "CDR": cdr,
                    "eTIV": 1500,
                    "nWBV": 0.74,
                    "ASF": 1.15,
                }
            )
    return pd.DataFrame(rows)


def test_split_by_subject_zero_leakage_and_deterministic() -> None:
    df = _make_synthetic_oasis2(60)
    tr1, va1, te1, info1 = split_by_subject(df, seed=42)
    tr2, va2, te2, _ = split_by_subject(df, seed=42)

    s_tr = set(tr1["Subject ID"])
    s_va = set(va1["Subject ID"])
    s_te = set(te1["Subject ID"])

    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_te) == 0
    assert len(s_va & s_te) == 0
    assert len(tr1) + len(va1) + len(te1) == len(df)
    assert info1["subject_overlap_check"] == {"train_val": 0, "train_test": 0, "val_test": 0}

    assert tr1["MRI ID"].tolist() == tr2["MRI ID"].tolist()
    assert va1["MRI ID"].tolist() == va2["MRI ID"].tolist()
    assert te1["MRI ID"].tolist() == te2["MRI ID"].tolist()


def test_fit_imputation_stats_train_only_no_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "Subject ID": ["S1", "S2", "S3"],
            "MRI ID": ["M1", "M2", "M3"],
            "M/F": ["M", "F", "M"],
            "Age": [70.0, 72.0, 74.0],
            "EDUC": [12.0, 14.0, 16.0],
            "SES": [2.0, 3.0, float("nan")],
            "MMSE": [28.0, 29.0, 30.0],
            "eTIV": [1400.0, 1500.0, 1600.0],
            "nWBV": [0.70, 0.72, 0.74],
            "ASF": [1.10, 1.15, 1.20],
            "CDR": [0.0, 0.0, 0.5],
        }
    )
    val_df = train_df.copy()
    val_df["SES"] = [99.0, 99.0, float("nan")]
    val_df["MMSE"] = [999.0, 999.0, float("nan")]

    medians = fit_imputation_stats(train_df)
    assert medians["SES"] == 2.5
    assert medians["MMSE"] == 29.0

    val_clean, imputed_counts = transform_split(val_df, medians)
    assert val_clean.loc[2, "SES"] == 2.5
    assert val_clean.loc[2, "MMSE"] == 29.0
    assert val_clean["SES_missing"].tolist() == [0, 0, 1]
    assert imputed_counts == {"SES": 1, "MMSE": 1}


def test_transform_split_drops_leakage_columns_and_encodes_features() -> None:
    df = _make_synthetic_oasis2(20)
    medians = fit_imputation_stats(df)
    clean, _ = transform_split(df, medians)

    for col in DROPPED_COLUMNS:
        assert col not in clean.columns
    assert "M/F" not in clean.columns
    for col in FEATURE_COLUMNS:
        assert col in clean.columns
    assert set(clean["sex_male"].unique()).issubset({0, 1})
    assert set(clean["cdr_class"].unique()).issubset({0, 1, 2, 3, 4})
    assert not clean.isna().any().any()


def test_load_raw_oasis2_validation_errors(tmp_path: Path) -> None:
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("Subject ID,CDR\nS1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required OASIS-2 columns"):
        load_raw_oasis2(bad_cols)

    df = _make_synthetic_oasis2(4)
    df.loc[0, "CDR"] = 9.9
    bad_cdr = tmp_path / "bad_cdr.csv"
    df.to_csv(bad_cdr, index=False)
    with pytest.raises(ValueError, match="Unexpected CDR values"):
        load_raw_oasis2(bad_cdr)


def test_prepare_tabular_data_end_to_end_on_real_oasis2(tmp_path: Path) -> None:
    if not DEFAULT_INPUT_CSV.exists():
        pytest.skip("Real OASIS-2 CSV not present")

    out_dir = tmp_path / "processed_tabular"
    summary = prepare_tabular_data(raw_csv_path=DEFAULT_INPUT_CSV, output_dir=out_dir)

    assert summary["audit"]["total_rows"] == 373
    assert summary["audit"]["unique_subjects"] == 150
    assert summary["split_info"]["subject_overlap_check"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    for fname in ("train.csv", "val.csv", "test.csv", "imputation_stats.json", "split_metadata.json"):
        assert (out_dir / fname).exists()

    # Privacy check: aggregate JSON metadata must not leak Subject IDs
    meta_text = (out_dir / "split_metadata.json").read_text(encoding="utf-8")
    imp_text = (out_dir / "imputation_stats.json").read_text(encoding="utf-8")
    assert "OAS2_" not in meta_text
    assert "OAS2_" not in imp_text

    # Re-read CSVs to confirm zero NaNs and disjoint subjects
    tr = pd.read_csv(out_dir / "train.csv")
    va = pd.read_csv(out_dir / "val.csv")
    te = pd.read_csv(out_dir / "test.csv")
    assert len(tr) + len(va) + len(te) == 373
    assert not tr.isna().any().any()
    assert not va.isna().any().any()
    assert not te.isna().any().any()
    assert not (set(tr["Subject ID"]) & set(va["Subject ID"]))
    assert not (set(tr["Subject ID"]) & set(te["Subject ID"]))
    assert not (set(va["Subject ID"]) & set(te["Subject ID"]))
    meta = json.loads(meta_text)
    assert meta["split_info"]["splits"]["train"]["rows"] == len(tr)
