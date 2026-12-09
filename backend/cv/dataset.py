"""MRI slice preprocessing, NIfTI/Analyze extraction, PyTorch Dataset, and transforms (Module M5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FOLDER_TO_CDR: dict[str, float] = {
    "Non Demented": 0.0,
    "Very mild Dementia": 0.5,
    "Mild Dementia": 1.0,
    "Moderate Dementia": 2.0,
}
CDR_TO_CLASS: dict[float, int] = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3, 3.0: 4}
CLASS_TO_CDR: dict[int, float] = {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.0, 4: 3.0}


def preprocess_mri_slice(image: np.ndarray, target_size: int = IMAGE_SIZE) -> np.ndarray:
    """Normalize intensity ([1%, 99%] clip), foreground-crop, square-pad, and resize to RGB uint8.

    Preserves anatomical brain aspect ratio via symmetric black padding rather
    than stretching non-square slices such as (248, 496) directly to (224, 224).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] >= 3 else image[:, :, 0]
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}")

    arr = gray.astype(np.float32)
    p1 = float(np.percentile(arr, 1.0))
    p99 = float(np.percentile(arr, 99.0))
    if p99 <= p1:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)

    clipped = np.clip(arr, p1, p99)
    norm = ((clipped - p1) / (p99 - p1) * 255.0).astype(np.uint8)

    # Tight foreground crop around brain tissue (> 5) with 5% padding margin
    fg_y, fg_x = np.where(norm > 5)
    if len(fg_y) > 0 and len(fg_x) > 0:
        h, w = norm.shape
        y0, y1 = int(fg_y.min()), int(fg_y.max()) + 1
        x0, x1 = int(fg_x.min()), int(fg_x.max()) + 1
        pad_y = max(1, int(0.05 * (y1 - y0)))
        pad_x = max(1, int(0.05 * (x1 - x0)))
        cropped = norm[max(0, y0 - pad_y) : min(h, y1 + pad_y), max(0, x0 - pad_x) : min(w, x1 + pad_x)]
    else:
        cropped = norm

    ch, cw = cropped.shape
    side = max(ch, cw)
    top = (side - ch) // 2
    bottom = side - ch - top
    left = (side - cw) // 2
    right = side - cw - left
    squared = cv2.copyMakeBorder(
        cropped, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=0
    )

    interp = cv2.INTER_AREA if side >= target_size else cv2.INTER_LINEAR
    resized = cv2.resize(squared, (target_size, target_size), interpolation=interp)
    return np.stack([resized, resized, resized], axis=-1).astype(np.uint8)


def extract_central_slices_from_nifti(
    volume_path: Path,
    num_slices: int = 10,
    depth_range: tuple[float, float] = (0.35, 0.65),
    target_size: int = IMAGE_SIZE,
) -> list[tuple[int, np.ndarray]]:
    """Extract and preprocess `num_slices` central axial 2D slices from a 3D NIfTI/Analyze volume."""
    if not volume_path.exists():
        raise FileNotFoundError(f"MRI volume not found: {volume_path}")

    img = nib.load(str(volume_path))
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = np.squeeze(data, axis=-1)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D MRI volume, got shape {data.shape}")

    depth = data.shape[2]
    z_start = max(0, int(round(depth * depth_range[0])))
    z_end = min(depth - 1, int(round(depth * depth_range[1])))
    if z_end <= z_start:
        z_start, z_end = 0, depth - 1

    # Filter out nearly blank slices inside the depth band when informative slices exist
    candidate_indices = list(range(z_start, z_end + 1))
    non_blank = [z for z in candidate_indices if float((data[:, :, z] > 0).mean()) >= 0.05]
    pool = non_blank if non_blank else candidate_indices

    if len(pool) <= num_slices:
        chosen = pool
    else:
        pos = np.linspace(0, len(pool) - 1, num_slices).round().astype(int)
        chosen = [pool[i] for i in dict.fromkeys(pos.tolist())]

    results: list[tuple[int, np.ndarray]] = []
    for z_idx in chosen:
        # Rotate 90 deg counter-clockwise for standard radiological axial orientation
        raw_slice = np.rot90(data[:, :, z_idx])
        rgb = preprocess_mri_slice(raw_slice, target_size=target_size)
        results.append((int(z_idx), rgb))
    return results


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Anatomically safe MRI augmentations applied strictly to the training split."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10.0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing transforms for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class MRISliceDataset(Dataset):
    """PyTorch Dataset backed by M5 processed slice manifest CSVs."""

    def __init__(
        self,
        manifest_csv: Path,
        root_dir: Path | None = None,
        transform: transforms.Compose | None = None,
        return_metadata: bool = False,
    ) -> None:
        if not manifest_csv.exists():
            raise FileNotFoundError(f"Slice manifest not found: {manifest_csv}")

        self.manifest = pd.read_csv(manifest_csv)
        self.root_dir = root_dir or manifest_csv.parent
        self.transform = transform or get_eval_transforms()
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return int(len(self.manifest))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, dict[str, Any]]:
        row = self.manifest.iloc[idx]
        img_path = Path(row["slice_path"])
        if not img_path.is_absolute():
            img_path = self.root_dir / img_path

        with Image.open(img_path) as pil_img:
            rgb = pil_img.convert("RGB")
            tensor = self.transform(rgb)

        label = int(row["cdr_class"])
        if self.return_metadata:
            meta = {
                "subject_id": str(row["subject_id"]),
                "session_id": str(row["session_id"]),
                "slice_index": int(row["slice_index"]),
                "cdr": float(row["cdr"]),
            }
            return tensor, label, meta
        return tensor, label
