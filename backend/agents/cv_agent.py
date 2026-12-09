"""Computer Vision MRI staging agent and LangGraph node (Module M6).

Supports 2D images (.png/.jpg), 3D NIfTI/Analyze volumes (.nii/.nii.gz/.img/.hdr),
and directories of 2D slices. Uses mean-probability pooling across central
slices with ResNet-18, generates a Grad-CAM overlay on the highest-confidence
slice, frees GPU VRAM explicitly in `finally:`, and degrades gracefully inside
`cv_node(state)`.
"""

from __future__ import annotations

import argparse
import gc
import logging
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from backend.core.state import CVOutput, MedicalAssistantState
from backend.cv.dataset import (
    CLASS_TO_CDR,
    IMAGE_SIZE,
    extract_central_slices_from_nifti,
    get_eval_transforms,
    preprocess_mri_slice,
)
from backend.cv.model import (
    NUM_OBSERVED_CLASSES,
    build_resnet18_classifier,
    generate_gradcam_overlay,
)
from backend.scripts.prepare_cv_data import DEFAULT_PROCESSED_CV_DIR
from backend.scripts.train_cv_model import CV_MODEL_FILENAME, DEFAULT_CV_MODEL_DIR

logger = logging.getLogger(__name__)

DEFAULT_CV_MODEL_PATH = DEFAULT_CV_MODEL_DIR / CV_MODEL_FILENAME
DEFAULT_HEATMAP_DIR = DEFAULT_PROCESSED_CV_DIR / "heatmaps"

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
_NIFTI_EXTS = {".nii", ".gz", ".img", ".hdr"}

STAGE_FINDINGS: dict[float, str] = {
    0.0: "CDR 0.0 pattern: No significant structural atrophy pattern detected on MRI slices.",
    0.5: "CDR 0.5 pattern: Subtle/early dementia-associated structural changes consistent with very mild impairment.",
    1.0: "CDR 1.0 pattern: Mild dementia-associated structural atrophy pattern across central axial brain slices.",
    2.0: "CDR 2.0 pattern: Moderate dementia-associated structural atrophy pattern across central axial brain slices.",
}


def load_mri_slices_from_path(
    mri_path: Path,
    num_slices: int = 10,
    target_size: int = IMAGE_SIZE,
) -> list[tuple[int, np.ndarray]]:
    """Load and preprocess MRI slices from a 2D image, slice folder, or 3D NIfTI/Analyze scan."""
    if not mri_path.exists():
        raise FileNotFoundError(f"MRI input path not found: {mri_path}")

    if mri_path.is_dir():
        files = sorted(
            p for p in mri_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if not files:
            raise ValueError(f"No 2D MRI slice images found in directory: {mri_path}")
        if len(files) > num_slices:
            i0 = max(0, int(round((len(files) - 1) * 0.35)))
            i1 = min(len(files) - 1, int(round((len(files) - 1) * 0.65)))
            band = files[i0 : i1 + 1] if i1 > i0 else files
            if len(band) > num_slices:
                pos = np.linspace(0, len(band) - 1, num_slices).round().astype(int)
                files = [band[i] for i in dict.fromkeys(pos.tolist())]
            else:
                files = band
        slices: list[tuple[int, np.ndarray]] = []
        for idx, img_p in enumerate(files):
            raw = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise RuntimeError(f"Failed to decode MRI image: {img_p}")
            slices.append((idx, preprocess_mri_slice(raw, target_size=target_size)))
        return slices

    name_lower = mri_path.name.lower()
    if name_lower.endswith(".nii.gz") or mri_path.suffix.lower() in _NIFTI_EXTS:
        return extract_central_slices_from_nifti(
            mri_path, num_slices=num_slices, target_size=target_size
        )

    if mri_path.suffix.lower() in _IMAGE_EXTS:
        raw = cv2.imread(str(mri_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise RuntimeError(f"Failed to decode MRI image: {mri_path}")
        return [(0, preprocess_mri_slice(raw, target_size=target_size))]

    raise ValueError(f"Unsupported MRI file format: {mri_path}")


def _sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return cleaned or "patient"


def predict_mri(
    mri_path: str | Path,
    patient_id: str = "patient",
    model_path: Path = DEFAULT_CV_MODEL_PATH,
    heatmap_dir: Path = DEFAULT_HEATMAP_DIR,
    device: str | None = None,
    generate_heatmap: bool = True,
) -> tuple[CVOutput, list[str], dict[str, Any]]:
    """Run session-pooled ResNet-18 inference + Grad-CAM overlay with explicit VRAM cleanup."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained CV checkpoint not found: {model_path}")

    path_obj = Path(mri_path)
    slices = load_mri_slices_from_path(path_obj)
    eval_tfm = get_eval_transforms()

    tensors = [eval_tfm(Image.fromarray(rgb)) for _idx, rgb in slices]
    batch = torch.stack(tensors, dim=0)

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()

    model: torch.nn.Module | None = None
    batch_dev: torch.Tensor | None = None
    best_tensor: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    peak_allocated_mb = 0.0
    peak_reserved_mb = 0.0
    post_cleanup_mb = 0.0
    heatmap_path_str: str | None = None

    try:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        model = build_resnet18_classifier(
            num_classes=NUM_OBSERVED_CLASSES,
            pretrained=False,
            dropout=0.3,
        )
        state_dict = torch.load(model_path, map_location=resolved_device, weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(resolved_device)
        model.eval()

        batch_dev = batch.to(resolved_device)
        with torch.inference_mode():
            logits = model(batch_dev)
            slice_probs = torch.softmax(logits, dim=1).cpu().numpy()

        mean_probs = slice_probs.mean(axis=0)
        pred_cls = int(np.argmax(mean_probs))
        pred_cdr = float(CLASS_TO_CDR[pred_cls])
        confidence = round(float(mean_probs[pred_cls]), 4)

        if generate_heatmap:
            best_slice_pos = int(np.argmax(slice_probs[:, pred_cls]))
            best_tensor = batch[best_slice_pos : best_slice_pos + 1].to(resolved_device)
            best_rgb = slices[best_slice_pos][1]
            overlay_rgb = generate_gradcam_overlay(
                model=model,
                input_tensor=best_tensor,
                base_rgb_uint8=best_rgb,
                target_class=pred_cls,
            )
            heatmap_dir.mkdir(parents=True, exist_ok=True)
            out_png = heatmap_dir / f"{_sanitize_filename(patient_id)}_gradcam.png"
            ok = cv2.imwrite(str(out_png), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError(f"Failed to save Grad-CAM overlay: {out_png}")
            heatmap_path_str = str(out_png)

        if is_cuda:
            peak_allocated_mb = torch.cuda.max_memory_allocated() / (1024**2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024**2)
    finally:
        if logits is not None:
            del logits
        if best_tensor is not None:
            del best_tensor
        if batch_dev is not None:
            del batch_dev
        if model is not None:
            del model
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            post_cleanup_mb = torch.cuda.memory_allocated() / (1024**2)

    prob_summary = ", ".join(
        f"CDR {CLASS_TO_CDR[i]}: {mean_probs[i]:.3f}" for i in range(NUM_OBSERVED_CLASSES)
    ) + ", CDR 3.0: 0.000"

    findings = [
        STAGE_FINDINGS[pred_cdr],
        f"Mean-pooled across {len(slices)} central slice(s) ({prob_summary}).",
    ]
    warnings = [
        "CV model trained on OASIS-1 2D slices (CDR 0-2 only; CDR=3.0 has 0 samples and CDR=2.0 has 2 training subjects)."
    ]
    vram_stats = {
        "device": resolved_device,
        "slices_evaluated": len(slices),
        "peak_allocated_mb": round(peak_allocated_mb, 2),
        "peak_reserved_mb": round(peak_reserved_mb, 2),
        "post_cleanup_allocated_mb": round(post_cleanup_mb, 2),
    }
    logger.info("CV inference stats: %s", vram_stats)

    return (
        CVOutput(
            predicted_findings=findings,
            confidence=confidence,
            heatmap_path=heatmap_path_str,
        ),
        warnings,
        vram_stats,
    )


def cv_node(state: MedicalAssistantState) -> dict[str, Any]:
    """LangGraph node: runs 2D ResNet-18 MRI staging + Grad-CAM with graceful degradation."""
    mri_path = state.get("mri_path")
    if not isinstance(mri_path, str) or not mri_path.strip():
        return {
            "cv_output": None,
            "cv_status": "failed",
            "agent_warnings": ["CV agent skipped: no mri_path provided."],
        }

    try:
        cv_output, warnings, _stats = predict_mri(
            mri_path=mri_path.strip(),
            patient_id=state.get("patient_id") or "patient",
        )
        return {
            "cv_output": cv_output,
            "cv_status": "success",
            "agent_warnings": warnings,
        }
    except Exception as exc:
        logger.exception("CV node failed: %s", exc)
        return {
            "cv_output": None,
            "cv_status": "failed",
            "agent_warnings": [f"CV agent failed: {exc}"],
        }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MediAssist AI CV MRI staging agent.")
    parser.add_argument("--mri-path", type=Path, required=True, help="2D slice, slice dir, or 3D NIfTI path.")
    parser.add_argument("--patient-id", type=str, default="patient")
    parser.add_argument("--device", type=str, default=None)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    out, warnings, stats = predict_mri(
        mri_path=args.mri_path,
        patient_id=args.patient_id,
        device=args.device,
    )
    print("\n=== CV Agent Prediction ===")
    print("Findings   :", out["predicted_findings"])
    print("Confidence :", out["confidence"])
    print("Heatmap    :", out["heatmap_path"])
    print("Warnings   :", warnings)
    print("VRAM stats :", stats)


if __name__ == "__main__":
    main()
