"""Unit tests for M6 CV agent & ResNet-18 Grad-CAM (`model.py`, `cv_agent.py`)."""

from __future__ import annotations

from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from backend.agents import cv_agent
from backend.core.state import CVOutput, create_initial_state
from backend.cv.model import (
    build_resnet18_classifier,
    freeze_backbone_for_warmup,
    generate_gradcam_overlay,
    unfreeze_top_blocks,
)
from backend.scripts.prepare_cv_data import DEFAULT_PROCESSED_CV_DIR
from backend.scripts.train_cv_model import CV_MODEL_FILENAME, DEFAULT_CV_MODEL_DIR


def test_build_resnet18_and_freeze_unfreeze_schedule() -> None:
    model = build_resnet18_classifier(num_classes=4, pretrained=False, dropout=0.3)

    freeze_backbone_for_warmup(model)
    assert all(not p.requires_grad for p in model.layer1.parameters())
    assert all(not p.requires_grad for p in model.layer4.parameters())
    assert all(p.requires_grad for p in model.fc.parameters())

    unfreeze_top_blocks(model)
    assert all(not p.requires_grad for p in model.layer1.parameters())
    assert all(p.requires_grad for p in model.layer3.parameters())
    assert all(p.requires_grad for p in model.layer4.parameters())
    assert all(p.requires_grad for p in model.fc.parameters())


def test_generate_gradcam_overlay_shape_and_hook_cleanup() -> None:
    model = build_resnet18_classifier(num_classes=4, pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    base_rgb = np.full((224, 224, 3), 120, dtype=np.uint8)

    overlay = generate_gradcam_overlay(model, x, base_rgb, target_class=1)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8
    # Hooks must be removed cleanly
    assert len(model.layer4[-1]._forward_hooks) == 0
    assert len(model.layer4[-1]._backward_hooks) == 0


def test_load_mri_slices_supports_2d_image_dir_and_nifti(tmp_path: Path) -> None:
    # 1. Single 2D PNG
    img_path = tmp_path / "slice.png"
    arr = np.zeros((248, 496), dtype=np.uint8)
    cv2.circle(arr, (248, 124), 80, 200, -1)
    cv2.imwrite(str(img_path), arr)
    s_2d = cv_agent.load_mri_slices_from_path(img_path)
    assert len(s_2d) == 1
    assert s_2d[0][1].shape == (224, 224, 3)

    # 2. Slice directory
    sdir = tmp_path / "slices_dir"
    sdir.mkdir()
    for i in range(4):
        cv2.imwrite(str(sdir / f"s_{i:02d}.png"), arr)
    s_dir = cv_agent.load_mri_slices_from_path(sdir, num_slices=10)
    assert len(s_dir) == 4

    # 3. 3D NIfTI volume
    vol = np.zeros((48, 48, 30), dtype=np.float32)
    vol[12:36, 12:36, 8:22] = 180.0
    nii_path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(nii_path))
    s_3d = cv_agent.load_mri_slices_from_path(nii_path, num_slices=6)
    assert len(s_3d) == 6
    assert s_3d[0][1].shape == (224, 224, 3)


def test_predict_mri_with_synthetic_checkpoint_and_heatmap(tmp_path: Path) -> None:
    model = build_resnet18_classifier(num_classes=4, pretrained=False)
    ckpt = tmp_path / "resnet18_cdr.pt"
    torch.save(model.state_dict(), ckpt)

    img_path = tmp_path / "brain.png"
    arr = np.zeros((224, 224), dtype=np.uint8)
    cv2.circle(arr, (112, 112), 70, 210, -1)
    cv2.imwrite(str(img_path), arr)

    hdir = tmp_path / "heatmaps"
    out, warnings, stats = cv_agent.predict_mri(
        mri_path=img_path,
        patient_id="P_TEST",
        model_path=ckpt,
        heatmap_dir=hdir,
        device="cpu",
        generate_heatmap=True,
    )

    assert set(out.keys()) == {"predicted_findings", "confidence", "heatmap_path"}
    assert 0.0 <= out["confidence"] <= 1.0
    assert len(out["predicted_findings"]) == 2
    assert out["heatmap_path"] is not None
    hm_path = Path(out["heatmap_path"])
    assert hm_path.exists()
    decoded = cv2.imread(str(hm_path))
    assert decoded is not None and decoded.shape == (224, 224, 3)
    assert any("OASIS-1" in w for w in warnings)
    assert stats["device"] == "cpu"


def test_cv_node_success_missing_path_and_graceful_degradation(monkeypatch) -> None:
    # 1. Missing mri_path -> failed + warning, partial dict keys only
    missing_res = cv_agent.cv_node(create_initial_state("P001"))
    assert set(missing_res.keys()) == {"cv_output", "cv_status", "agent_warnings"}
    assert missing_res["cv_status"] == "failed"
    assert missing_res["cv_output"] is None
    assert len(missing_res["agent_warnings"]) == 1

    # 2. Success path -> partial keys only
    fake_out = CVOutput(
        predicted_findings=["CDR 0.5 pattern"],
        confidence=0.72,
        heatmap_path="data/processed/cv/heatmaps/P002_gradcam.png",
    )
    monkeypatch.setattr(
        cv_agent, "predict_mri", lambda mri_path, patient_id: (fake_out, ["note"], {"device": "cpu"})
    )
    ok_res = cv_agent.cv_node(create_initial_state("P002", mri_path="scan.png"))
    assert set(ok_res.keys()) == {"cv_output", "cv_status", "agent_warnings"}
    assert ok_res["cv_status"] == "success"
    assert ok_res["cv_output"] == fake_out

    # 3. Exception inside predict_mri -> graceful degradation
    def _boom(mri_path, patient_id):
        raise RuntimeError("Corrupt MRI file")

    monkeypatch.setattr(cv_agent, "predict_mri", _boom)
    err_res = cv_agent.cv_node(create_initial_state("P003", mri_path="bad.nii"))
    assert err_res["cv_status"] == "failed"
    assert err_res["cv_output"] is None
    assert "Corrupt MRI file" in err_res["agent_warnings"][0]


def test_cv_node_on_real_trained_artifact_and_test_slice() -> None:
    ckpt = DEFAULT_CV_MODEL_DIR / CV_MODEL_FILENAME
    test_csv = DEFAULT_PROCESSED_CV_DIR / "test_slices.csv"
    if not ckpt.exists() or not test_csv.exists():
        pytest.skip("Trained ResNet-18 checkpoint or test_slices.csv not present yet")

    rel = pd.read_csv(test_csv).iloc[0]["slice_path"]
    slice_path = DEFAULT_PROCESSED_CV_DIR / rel
    res = cv_agent.cv_node(create_initial_state("CV_SMOKE", mri_path=str(slice_path)))
    assert res["cv_status"] == "success"
    assert res["cv_output"]["heatmap_path"] is not None
    assert Path(res["cv_output"]["heatmap_path"]).exists()
