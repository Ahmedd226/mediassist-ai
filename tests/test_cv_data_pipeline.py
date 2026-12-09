"""Unit tests for M5 CV data pipeline (`backend/cv/dataset.py`, `backend/scripts/prepare_cv_data.py`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from backend.cv.dataset import (
    IMAGE_SIZE,
    MRISliceDataset,
    extract_central_slices_from_nifti,
    get_eval_transforms,
    get_train_transforms,
    preprocess_mri_slice,
)
from backend.scripts.prepare_cv_data import (
    DEFAULT_PROCESSED_CV_DIR,
    select_canonical_central_slices,
    split_cv_by_subject,
)


def test_preprocess_mri_slice_shape_normalization_and_blank_safety() -> None:
    # Blank slice -> zero array without divide-by-zero
    blank = np.zeros((248, 496), dtype=np.uint8)
    out_blank = preprocess_mri_slice(blank, target_size=IMAGE_SIZE)
    assert out_blank.shape == (224, 224, 3)
    assert out_blank.dtype == np.uint8
    assert int(out_blank.max()) == 0

    # Non-square brain-like rectangle (248x496) -> square-padded 224x224x3 normalized
    img = np.zeros((248, 496, 3), dtype=np.uint8)
    cv2.ellipse(img, (248, 124), (160, 90), 0, 0, 360, (200, 200, 200), -1)
    img[10, 10] = 255  # outlier pixel clipped by 99th percentile
    out = preprocess_mri_slice(img, target_size=IMAGE_SIZE)
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8
    assert int(out.max()) == 255
    assert int(out.min()) == 0


def test_extract_central_slices_from_nifti_synthetic_volume(tmp_path: Path) -> None:
    vol = np.zeros((64, 64, 40), dtype=np.float32)
    # Populate central slices z=12..28 with bright brain ellipse
    for z in range(12, 29):
        yy, xx = np.ogrid[:64, :64]
        mask = ((yy - 32) ** 2 + (xx - 32) ** 2) <= 18**2
        vol[:, :, z][mask] = 150.0 + z

    nii_path = tmp_path / "synthetic_mri.nii.gz"
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(nii_path))

    slices = extract_central_slices_from_nifti(nii_path, num_slices=10, depth_range=(0.35, 0.65))
    assert len(slices) == 10
    for z_idx, rgb in slices:
        assert 12 <= z_idx <= 28
        assert rgb.shape == (224, 224, 3)
        assert rgb.dtype == np.uint8
        assert int(rgb.max()) > 0


def test_select_canonical_central_slices_deduplicates_mpr_runs() -> None:
    rows = []
    for mpr in ("mpr-1", "mpr-2", "mpr-3"):
        for s in range(100, 161):
            rows.append(
                {
                    "subject_id": "OAS1_0001",
                    "mr_id": "MR1",
                    "session_id": "OAS1_0001_MR1",
                    "mpr_id": mpr,
                    "slice_index": s,
                    "class_name": "Non Demented",
                    "cdr": 0.0,
                    "cdr_class": 0,
                    "raw_path": f"dummy/{mpr}_{s}.jpg",
                }
            )
    df = pd.DataFrame(rows)
    selected = select_canonical_central_slices(df, slices_per_session=10, depth_range=(0.35, 0.65))
    assert len(selected) == 10
    assert selected["mpr_id"].unique().tolist() == ["mpr-1"]
    assert int(selected["slice_index"].min()) >= 120
    assert int(selected["slice_index"].max()) <= 140


def test_split_cv_by_subject_zero_leakage_and_deterministic() -> None:
    rows = []
    for i in range(40):
        subj = f"OAS1_{i:04d}"
        cdr_cls = 2 if i % 6 == 0 else (1 if i % 2 == 0 else 0)
        for s in range(120, 130):
            rows.append(
                {
                    "subject_id": subj,
                    "mr_id": "MR1",
                    "session_id": f"{subj}_MR1",
                    "mpr_id": "mpr-1",
                    "slice_index": s,
                    "class_name": "Test",
                    "cdr": float(cdr_cls),
                    "cdr_class": cdr_cls,
                    "raw_path": f"dummy/{subj}_{s}.jpg",
                }
            )
    df = pd.DataFrame(rows)
    tr1, va1, te1, info1 = split_cv_by_subject(df, seed=42)
    tr2, va2, te2, _ = split_cv_by_subject(df, seed=42)

    s_tr = set(tr1["subject_id"])
    s_va = set(va1["subject_id"])
    s_te = set(te1["subject_id"])
    assert not (s_tr & s_va)
    assert not (s_tr & s_te)
    assert not (s_va & s_te)
    assert len(tr1) + len(va1) + len(te1) == len(df)
    assert info1["subject_overlap_check"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert tr1["subject_id"].tolist() == tr2["subject_id"].tolist()


def test_mri_slice_dataset_and_dataloader_transforms(tmp_path: Path) -> None:
    img_dir = tmp_path / "images" / "train"
    img_dir.mkdir(parents=True)
    records = []
    for i in range(4):
        arr = np.full((224, 224, 3), 50 + i * 30, dtype=np.uint8)
        p = img_dir / f"S{i}_s125.png"
        cv2.imwrite(str(p), arr)
        records.append(
            {
                "slice_path": f"images/train/S{i}_s125.png",
                "subject_id": f"OAS1_{i:04d}",
                "session_id": f"OAS1_{i:04d}_MR1",
                "mpr_id": "mpr-1",
                "slice_index": 125,
                "class_name": "Non Demented",
                "cdr": 0.0,
                "cdr_class": 0,
            }
        )
    manifest = tmp_path / "train_slices.csv"
    pd.DataFrame(records).to_csv(manifest, index=False)

    ds_train = MRISliceDataset(manifest, root_dir=tmp_path, transform=get_train_transforms())
    ds_eval = MRISliceDataset(manifest, root_dir=tmp_path, transform=get_eval_transforms(), return_metadata=True)
    loader = DataLoader(ds_train, batch_size=2, shuffle=False)
    xb, yb = next(iter(loader))
    assert xb.shape == (2, 3, 224, 224)
    assert xb.dtype == torch.float32
    assert torch.isfinite(xb).all()
    assert yb.shape == (2,)

    x0, y0, meta0 = ds_eval[0]
    assert x0.shape == (3, 224, 224)
    assert y0 == 0
    assert meta0["subject_id"] == "OAS1_0000"


def test_real_processed_cv_outputs_privacy_zero_overlap_and_batch_load() -> None:
    meta_path = DEFAULT_PROCESSED_CV_DIR / "cv_split_metadata.json"
    if not meta_path.exists():
        pytest.skip("Processed CV dataset not generated yet")

    meta_text = meta_path.read_text(encoding="utf-8")
    assert re.search(r"OAS1_\d{4}", meta_text) is None  # Privacy check: no patient Subject IDs
    meta = json.loads(meta_text)
    assert meta["split_info"]["subject_overlap_check"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    tr = pd.read_csv(DEFAULT_PROCESSED_CV_DIR / "train_slices.csv")
    va = pd.read_csv(DEFAULT_PROCESSED_CV_DIR / "val_slices.csv")
    te = pd.read_csv(DEFAULT_PROCESSED_CV_DIR / "test_slices.csv")
    assert not (set(tr["subject_id"]) & set(va["subject_id"]))
    assert not (set(tr["subject_id"]) & set(te["subject_id"]))
    assert not (set(va["subject_id"]) & set(te["subject_id"]))

    ds = MRISliceDataset(
        DEFAULT_PROCESSED_CV_DIR / "val_slices.csv",
        root_dir=DEFAULT_PROCESSED_CV_DIR,
        transform=get_eval_transforms(),
    )
    xb, yb = next(iter(DataLoader(ds, batch_size=16, shuffle=False)))
    assert xb.shape == (16, 3, 224, 224)
    assert torch.isfinite(xb).all()
