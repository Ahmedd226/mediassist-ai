"""OASIS 2D MRI slice selection, preprocessing, and subject-level split pipeline (Module M5).

Scans `data/raw/oasis_mri_2d/`, parses `Subject ID` and repeat `mpr-*` acquisition
runs from filenames, deduplicates repeated `mpr-*` runs per MRI session, selects
10 central informative axial slices per session, preprocesses each slice to
square-padded 224x224 RGB PNGs with [1%, 99%] percentile normalization, splits
strictly by `Subject ID` (70/15/15, seed=42), and exports `train_slices.csv`,
`val_slices.csv`, `test_slices.csv`, and aggregate `cv_split_metadata.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.core.config import settings
from backend.cv.dataset import (
    CDR_TO_CLASS,
    FOLDER_TO_CDR,
    IMAGE_SIZE,
    preprocess_mri_slice,
)

logger = logging.getLogger(__name__)

SLICE_FILENAME_RE = re.compile(r"^(OAS\d+_\d+)_(MR\d+)_(mpr-\d+)_(\d+)$", re.IGNORECASE)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

DEFAULT_RAW_CV_DIR = settings.raw_data_dir / "oasis_mri_2d"
DEFAULT_PROCESSED_CV_DIR = settings.raw_data_dir.parent / "processed" / "cv"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan_oasis_2d_directory(raw_dir: Path) -> pd.DataFrame:
    """Scan Kaggle OASIS 2D class folders and parse strict Subject/Session/Slice metadata."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"OASIS 2D MRI directory not found: {raw_dir}")

    # Support optional nested `Data/` folder if unzipped inside one
    search_root = raw_dir / "Data" if (raw_dir / "Data").is_dir() else raw_dir

    records: list[dict[str, Any]] = []
    unmatched = 0
    for class_name, cdr_val in FOLDER_TO_CDR.items():
        class_dir = search_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class folder missing: {class_dir}")

        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            match = SLICE_FILENAME_RE.match(img_path.stem)
            if not match:
                unmatched += 1
                continue

            subj_id, mr_id, mpr_id, slice_idx = (
                match.group(1).upper(),
                match.group(2).upper(),
                match.group(3).lower(),
                int(match.group(4)),
            )
            records.append(
                {
                    "subject_id": subj_id,
                    "mr_id": mr_id,
                    "session_id": f"{subj_id}_{mr_id}",
                    "mpr_id": mpr_id,
                    "slice_index": slice_idx,
                    "class_name": class_name,
                    "cdr": float(cdr_val),
                    "cdr_class": int(CDR_TO_CLASS[float(cdr_val)]),
                    "raw_path": str(img_path),
                }
            )

    if unmatched > 0:
        logger.warning("Skipped %d files not matching OASIS Subject/Session naming.", unmatched)
    if not records:
        raise ValueError(f"No valid OASIS 2D slices found in {search_root}")

    df = pd.DataFrame(records)
    classes_per_subj = df.groupby("subject_id")["cdr_class"].nunique()
    multi_class_count = int((classes_per_subj > 1).sum())
    if multi_class_count > 0:
        raise ValueError(f"Found {multi_class_count} subjects appearing in multiple CDR folders.")

    return df


def select_canonical_central_slices(
    index_df: pd.DataFrame,
    slices_per_session: int = 10,
    depth_range: tuple[float, float] = (0.35, 0.65),
) -> pd.DataFrame:
    """Deduplicate repeat `mpr-*` runs per session and pick `slices_per_session` central slices."""
    selected_parts: list[pd.DataFrame] = []

    for _session_id, sess_df in index_df.groupby("session_id", sort=True):
        canonical_mpr = sorted(sess_df["mpr_id"].unique())[0]
        run_df = (
            sess_df[sess_df["mpr_id"] == canonical_mpr]
            .sort_values("slice_index", kind="mergesort")
            .reset_index(drop=True)
        )
        n = len(run_df)
        i_start = max(0, int(round((n - 1) * depth_range[0])))
        i_end = min(n - 1, int(round((n - 1) * depth_range[1])))
        if i_end <= i_start:
            i_start, i_end = 0, n - 1

        band_len = i_end - i_start + 1
        if band_len <= slices_per_session:
            chosen_pos = list(range(i_start, i_end + 1))
        else:
            raw_pos = np.linspace(i_start, i_end, slices_per_session).round().astype(int)
            chosen_pos = list(dict.fromkeys(raw_pos.tolist()))

        selected_parts.append(run_df.iloc[chosen_pos])

    return (
        pd.concat(selected_parts, ignore_index=True)
        .sort_values(["subject_id", "session_id", "slice_index"], kind="mergesort")
        .reset_index(drop=True)
    )


def _cdr_counts(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts().to_dict()
    return {str(float(k)): int(counts[k]) for k in sorted(counts.keys())}


def split_cv_by_subject(
    slices_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split MRI slices strictly by `subject_id` into stratified train/val/test sets."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    subj_df = (
        slices_df.groupby("subject_id", as_index=False)["cdr_class"]
        .max()
        .sort_values("subject_id", kind="mergesort")
        .reset_index(drop=True)
    )
    # Group rare Moderate Dementia (cdr_class=3, only 2 subjects) with Mild (2) for valid stratification
    subj_df["strat_bucket"] = subj_df["cdr_class"].clip(upper=2)

    use_strat = int(subj_df["strat_bucket"].value_counts().min()) >= 3
    train_subj, temp_subj = train_test_split(
        subj_df,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=subj_df["strat_bucket"] if use_strat else None,
    )

    use_temp_strat = use_strat and int(temp_subj["strat_bucket"].value_counts().min()) >= 2
    val_share_of_temp = val_ratio / (val_ratio + test_ratio)
    val_subj, test_subj = train_test_split(
        temp_subj,
        train_size=val_share_of_temp,
        random_state=seed,
        stratify=temp_subj["strat_bucket"] if use_temp_strat else None,
    )

    train_ids = set(train_subj["subject_id"])
    val_ids = set(val_subj["subject_id"])
    test_ids = set(test_subj["subject_id"])

    assert not (train_ids & val_ids), "Subject leakage between train and val!"
    assert not (train_ids & test_ids), "Subject leakage between train and test!"
    assert not (val_ids & test_ids), "Subject leakage between val and test!"

    train_df = slices_df[slices_df["subject_id"].isin(train_ids)].copy().reset_index(drop=True)
    val_df = slices_df[slices_df["subject_id"].isin(val_ids)].copy().reset_index(drop=True)
    test_df = slices_df[slices_df["subject_id"].isin(test_ids)].copy().reset_index(drop=True)
    assert len(train_df) + len(val_df) + len(test_df) == len(slices_df)

    split_info = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "stratified_by": "subject_cdr_bucket (0, 0.5, >=1.0)" if use_strat else "none",
        "splits": {
            name: {
                "slices": int(len(df_part)),
                "sessions": int(df_part["session_id"].nunique()),
                "subjects": int(df_part["subject_id"].nunique()),
                "cdr_slice_counts": _cdr_counts(df_part["cdr"]),
            }
            for name, df_part in (("train", train_df), ("val", val_df), ("test", test_df))
        },
        "subject_overlap_check": {"train_val": 0, "train_test": 0, "val_test": 0},
    }
    return train_df, val_df, test_df, split_info


def export_processed_slices(
    splits: dict[str, pd.DataFrame],
    output_dir: Path,
    target_size: int = IMAGE_SIZE,
) -> dict[str, str]:
    """Preprocess selected MRI slices to square 224x224 RGB PNGs and write manifests."""
    manifest_hashes: dict[str, str] = {}

    for split_name, df_part in splits.items():
        img_dir = output_dir / "images" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)

        rel_paths: list[str] = []
        for row in df_part.itertuples(index=False):
            raw_img = cv2.imread(str(row.raw_path), cv2.IMREAD_GRAYSCALE)
            if raw_img is None:
                raise RuntimeError(f"Failed to decode MRI image: {row.raw_path}")

            rgb = preprocess_mri_slice(raw_img, target_size=target_size)
            out_name = f"{row.session_id}_s{int(row.slice_index):03d}.png"
            out_path = img_dir / out_name
            ok = cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError(f"Failed to write preprocessed slice: {out_path}")

            rel_paths.append(f"images/{split_name}/{out_name}")

        manifest = df_part[
            ["subject_id", "session_id", "mpr_id", "slice_index", "class_name", "cdr", "cdr_class"]
        ].copy()
        manifest.insert(0, "slice_path", rel_paths)
        manifest_path = output_dir / f"{split_name}_slices.csv"
        manifest.to_csv(manifest_path, index=False)
        manifest_hashes[manifest_path.name] = _file_sha256(manifest_path)

    return manifest_hashes


def prepare_cv_data(
    raw_dir: Path | None = None,
    output_dir: Path | None = None,
    slices_per_session: int = 10,
    depth_range: tuple[float, float] = (0.35, 0.65),
    target_size: int = IMAGE_SIZE,
    seed: int = 42,
) -> dict[str, Any]:
    """Run end-to-end OASIS 2D MRI deduplication, slice selection, splitting, and PNG export."""
    in_dir = raw_dir or DEFAULT_RAW_CV_DIR
    out_dir = output_dir or DEFAULT_PROCESSED_CV_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_index = scan_oasis_2d_directory(in_dir)
    selected = select_canonical_central_slices(
        raw_index, slices_per_session=slices_per_session, depth_range=depth_range
    )
    train_df, val_df, test_df, split_info = split_cv_by_subject(selected, seed=seed)

    manifest_hashes = export_processed_slices(
        {"train": train_df, "val": val_df, "test": test_df},
        output_dir=out_dir,
        target_size=target_size,
    )

    subj_cdr = selected.groupby("subject_id")["cdr"].max()
    subj_cdr_counts = _cdr_counts(subj_cdr)
    warnings = [
        "CV dataset uses OASIS-1 2D axial slices (OAS1_*), separate from M3/M4 OASIS-2 tabular subjects (OAS2_*).",
        f"Deduplicated repeat mpr-* runs per session: {len(raw_index)} raw slices -> {len(selected)} canonical central slices across {selected['session_id'].nunique()} sessions.",
        f"Severe class imbalance: Moderate Dementia (CDR=2.0) has only {subj_cdr_counts.get('2.0', 0)} subjects.",
        "Missing class: CDR=3.0 has 0 subjects in OASIS-1 2D dataset.",
    ]
    for w in warnings:
        logger.warning(w)

    metadata = {
        "dataset": "OASIS-1 2D Axial MRI (Kaggle)",
        "raw_total_images": int(len(raw_index)),
        "raw_unique_subjects": int(raw_index["subject_id"].nunique()),
        "raw_unique_sessions": int(raw_index["session_id"].nunique()),
        "raw_unique_mpr_runs": int(raw_index.groupby(["session_id", "mpr_id"]).ngroups),
        "selected_total_slices": int(len(selected)),
        "slices_per_session_target": slices_per_session,
        "depth_range": list(depth_range),
        "image_size": [target_size, target_size, 3],
        "subject_cdr_counts": subj_cdr_counts,
        "split_info": split_info,
        "manifest_sha256": manifest_hashes,
        "warnings": warnings,
    }
    meta_path = out_dir / "cv_split_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Prepared CV slices in %s: train=%d (%d subj), val=%d (%d subj), test=%d (%d subj)",
        out_dir,
        len(train_df),
        split_info["splits"]["train"]["subjects"],
        len(val_df),
        split_info["splits"]["val"]["subjects"],
        len(test_df),
        split_info["splits"]["test"]["subjects"],
    )
    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare subject-level OASIS 2D MRI slices for M6.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_CV_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_CV_DIR)
    parser.add_argument("--slices-per-session", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    meta = prepare_cv_data(
        raw_dir=args.input_dir,
        output_dir=args.output_dir,
        slices_per_session=args.slices_per_session,
        seed=args.seed,
    )
    print("\n=== M5 CV Data Preparation Summary ===")
    print(
        f"Raw: {meta['raw_total_images']} images | {meta['raw_unique_mpr_runs']} mpr runs | "
        f"{meta['raw_unique_sessions']} sessions | {meta['raw_unique_subjects']} subjects"
    )
    print(f"Selected canonical slices: {meta['selected_total_slices']} ({meta['image_size']})")
    for name, info in meta["split_info"]["splits"].items():
        print(
            f"  {name:5s}: {info['slices']:4d} slices | {info['sessions']:3d} sessions | "
            f"{info['subjects']:3d} subjects | CDR={info['cdr_slice_counts']}"
        )
    print("Manifest SHA-256:", meta["manifest_sha256"])


if __name__ == "__main__":
    main()
