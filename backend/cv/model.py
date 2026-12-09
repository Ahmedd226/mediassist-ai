"""2D ResNet-18 transfer-learning model and pure-PyTorch Grad-CAM overlay (Module M6)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_OBSERVED_CLASSES = 4  # OASIS-1 2D covers CDR {0.0, 0.5, 1.0, 2.0} -> classes {0, 1, 2, 3}


def build_resnet18_classifier(
    num_classes: int = NUM_OBSERVED_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Create a 2D ResNet-18 classifier with dropout head for MRI CDR staging."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone_for_warmup(model: nn.Module) -> None:
    """Freeze all convolutional layers and train only the classification head `fc`."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True


def unfreeze_top_blocks(model: nn.Module) -> None:
    """Fine-tune high-level semantic blocks (`layer3`, `layer4`) plus `fc`."""
    for param in model.parameters():
        param.requires_grad = False
    for block_name in ("layer3", "layer4", "fc"):
        block = getattr(model, block_name, None)
        if block is not None:
            for param in block.parameters():
                param.requires_grad = True


def generate_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    base_rgb_uint8: np.ndarray,
    target_class: int,
    alpha: float = 0.40,
) -> np.ndarray:
    """Compute Grad-CAM saliency over `layer4[-1]` and blend onto an RGB MRI slice."""
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(f"Expected input_tensor shape (1, 3, H, W), got {tuple(input_tensor.shape)}")

    target_layer = model.layer4[-1]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out.detach())

    def _bwd_hook(
        _mod: nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(_fwd_hook)
    bwd_handle = target_layer.register_full_backward_hook(_bwd_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = input_tensor.detach().clone().requires_grad_(True)
            logits = model(x)
            score = logits[0, int(target_class)]
            score.backward()

        act = activations[0][0]   # (C, h, w)
        grad = gradients[0][0]    # (C, h, w)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0)).cpu().numpy()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)

    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam = cam / cam_max
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    h, w = base_rgb_uint8.shape[:2]
    cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * base_rgb_uint8.astype(np.float32) + alpha * heatmap_rgb.astype(
        np.float32
    )
    return np.clip(blended, 0, 255).astype(np.uint8)
