"""Two-stage ResNet-18 transfer-learning trainer for MRI CDR staging (Module M6).

Trains on M5's subject-level OASIS-1 2D MRI slices (`data/processed/cv/`) using
dampened inverse-sqrt class weights in `CrossEntropyLoss`, AMP mixed precision on
RTX 3060, 3-epoch head warmup followed by 12-epoch top-block fine-tuning with
cosine LR decay and early stopping on session-level `val` QWK, evaluates on
untouched `test`, frees GPU memory explicitly, and exports `resnet18_cdr.pt` +
`cv_model_metadata.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from backend.core.config import settings
from backend.cv.dataset import (
    CLASS_TO_CDR,
    MRISliceDataset,
    get_eval_transforms,
    get_train_transforms,
)
from backend.cv.model import (
    NUM_OBSERVED_CLASSES,
    build_resnet18_classifier,
    freeze_backbone_for_warmup,
    unfreeze_top_blocks,
)
from backend.scripts.prepare_cv_data import DEFAULT_PROCESSED_CV_DIR

logger = logging.getLogger(__name__)

DEFAULT_CV_MODEL_DIR = settings.models_dir / "cv_cnn"
CV_MODEL_FILENAME = "resnet18_cdr.pt"
CV_METADATA_FILENAME = "cv_model_metadata.json"
ALL_STAGE_LABELS = [0, 1, 2, 3, 4]
OBSERVED_STAGE_LABELS = [0, 1, 2, 3]


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Quadratic Weighted Kappa across the 5 ordinal CDR stages (0..4)."""
    score = cohen_kappa_score(y_true, y_pred, labels=ALL_STAGE_LABELS, weights="quadratic")
    return 0.0 if np.isnan(score) else float(score)


def compute_inverse_sqrt_weights(
    labels: pd.Series,
    num_classes: int = NUM_OBSERVED_CLASSES,
) -> torch.Tensor:
    """Compute dampened `1 / sqrt(freq)` class weights normalized to mean 1.0."""
    counts = np.bincount(labels.to_numpy(dtype=int), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw_weights = 1.0 / np.sqrt(counts)
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def _metrics_from_probs(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    qwk = compute_qwk(y_true, y_pred)
    acc = float(accuracy_score(y_true, y_pred))
    present = sorted({int(v) for v in y_true} | {int(v) for v in y_pred})
    macro_f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=OBSERVED_STAGE_LABELS).tolist()
    return {
        "qwk": round(qwk, 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "support": {str(CLASS_TO_CDR[i]): int(np.sum(y_true == i)) for i in OBSERVED_STAGE_LABELS},
    }


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    use_amp: bool,
) -> dict[str, Any]:
    """Evaluate both slice-level and session-mean-pooled metrics on a split."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    slice_probs_list: list[np.ndarray] = []
    slice_labels_list: list[np.ndarray] = []
    session_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    session_labels: dict[str, int] = {}

    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.inference_mode():
        for images, labels, meta in loader:
            images = images.to(device)
            labels_dev = labels.to(device)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(images)
                    loss = criterion(logits, labels_dev)
            else:
                logits = model(images)
                loss = criterion(logits, labels_dev)

            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            labels_np = labels.numpy()
            total_loss += float(loss.item()) * len(labels_np)
            total_items += len(labels_np)

            slice_probs_list.append(probs)
            slice_labels_list.append(labels_np)

            for i, sess_id in enumerate(meta["session_id"]):
                session_probs[str(sess_id)].append(probs[i])
                session_labels[str(sess_id)] = int(labels_np[i])

    all_slice_probs = np.concatenate(slice_probs_list, axis=0)
    all_slice_labels = np.concatenate(slice_labels_list, axis=0)

    sess_ids = sorted(session_probs.keys())
    all_sess_probs = np.stack([np.mean(session_probs[s], axis=0) for s in sess_ids], axis=0)
    all_sess_labels = np.array([session_labels[s] for s in sess_ids], dtype=int)

    slice_metrics = _metrics_from_probs(all_slice_labels, all_slice_probs)
    session_metrics = _metrics_from_probs(all_sess_labels, all_sess_probs)
    return {
        "loss": round(total_loss / max(1, total_items), 4),
        "slice_count": int(total_items),
        "session_count": int(len(sess_ids)),
        "slice_metrics": slice_metrics,
        "session_metrics": session_metrics,
    }


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    use_amp: bool,
) -> float:
    model.train()
    running_loss = 0.0
    total = 0
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for images, labels, _meta in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += float(loss.item()) * len(labels)
        total += len(labels)

    return round(running_loss / max(1, total), 4)


def train_cv_model(
    data_dir: Path = DEFAULT_PROCESSED_CV_DIR,
    model_dir: Path | None = None,
    warmup_epochs: int = 3,
    finetune_epochs: int = 12,
    batch_size: int = 32,
    patience: int = 5,
    seed: int = 42,
    device: str | None = None,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Run two-stage ResNet-18 training on M5 slices, evaluate, free VRAM, and export."""
    set_seed(seed)
    out_dir = model_dir or DEFAULT_CV_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()
    use_amp = is_cuda

    train_ds = MRISliceDataset(
        data_dir / "train_slices.csv",
        root_dir=data_dir,
        transform=get_train_transforms(),
        return_metadata=True,
    )
    train_eval_ds = MRISliceDataset(
        data_dir / "train_slices.csv",
        root_dir=data_dir,
        transform=get_eval_transforms(),
        return_metadata=True,
    )
    val_ds = MRISliceDataset(
        data_dir / "val_slices.csv",
        root_dir=data_dir,
        transform=get_eval_transforms(),
        return_metadata=True,
    )
    test_ds = MRISliceDataset(
        data_dir / "test_slices.csv",
        root_dir=data_dir,
        transform=get_eval_transforms(),
        return_metadata=True,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    class_weights = compute_inverse_sqrt_weights(train_ds.manifest["cdr_class"]).to(resolved_device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model: nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    peak_allocated_mb = 0.0
    peak_reserved_mb = 0.0
    post_cleanup_mb = 0.0

    try:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        model = build_resnet18_classifier(
            num_classes=NUM_OBSERVED_CLASSES,
            pretrained=pretrained,
            dropout=0.3,
        ).to(resolved_device)

        best_val_qwk = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, Any]] = []

        # Stage 1: Head warmup
        freeze_backbone_for_warmup(model)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=1e-3,
            weight_decay=1e-4,
        )
        for epoch in range(1, warmup_epochs + 1):
            tr_loss = _train_one_epoch(model, train_loader, criterion, optimizer, resolved_device, use_amp)
            val_res = evaluate_split(model, val_loader, criterion, resolved_device, use_amp)
            val_qwk = val_res["session_metrics"]["qwk"]
            history.append(
                {
                    "epoch": epoch,
                    "stage": "warmup",
                    "train_loss": tr_loss,
                    "val_loss": val_res["loss"],
                    "val_session_qwk": val_qwk,
                    "val_session_acc": val_res["session_metrics"]["accuracy"],
                }
            )
            logger.info(
                "Epoch %02d/%02d [warmup] | train_loss=%.4f | val_loss=%.4f | val_sess_qwk=%.4f",
                epoch,
                warmup_epochs + finetune_epochs,
                tr_loss,
                val_res["loss"],
                val_qwk,
            )
            if (val_qwk > best_val_qwk) or (val_qwk == best_val_qwk and val_res["loss"] < best_val_loss):
                best_val_qwk = val_qwk
                best_val_loss = val_res["loss"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Stage 2: Fine-tune layer3 + layer4 + fc with cosine annealing & early stopping
        unfreeze_top_blocks(model)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=1e-4,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, finetune_epochs)
        )
        epochs_without_improve = 0

        for ft_idx in range(1, finetune_epochs + 1):
            epoch = warmup_epochs + ft_idx
            tr_loss = _train_one_epoch(model, train_loader, criterion, optimizer, resolved_device, use_amp)
            scheduler.step()
            val_res = evaluate_split(model, val_loader, criterion, resolved_device, use_amp)
            val_qwk = val_res["session_metrics"]["qwk"]
            history.append(
                {
                    "epoch": epoch,
                    "stage": "finetune",
                    "train_loss": tr_loss,
                    "val_loss": val_res["loss"],
                    "val_session_qwk": val_qwk,
                    "val_session_acc": val_res["session_metrics"]["accuracy"],
                }
            )
            logger.info(
                "Epoch %02d/%02d [finetune] | train_loss=%.4f | val_loss=%.4f | val_sess_qwk=%.4f",
                epoch,
                warmup_epochs + finetune_epochs,
                tr_loss,
                val_res["loss"],
                val_qwk,
            )

            improved = (val_qwk > best_val_qwk) or (
                val_qwk == best_val_qwk and val_res["loss"] < best_val_loss
            )
            if improved:
                best_val_qwk = val_qwk
                best_val_loss = val_res["loss"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= patience:
                    logger.info("Early stopping triggered at epoch %d (best epoch=%d).", epoch, best_epoch)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        train_eval = evaluate_split(model, train_eval_loader, criterion, resolved_device, use_amp)
        val_eval = evaluate_split(model, val_loader, criterion, resolved_device, use_amp)
        test_eval = evaluate_split(model, test_loader, criterion, resolved_device, use_amp)

        if is_cuda:
            peak_allocated_mb = torch.cuda.max_memory_allocated() / (1024**2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024**2)

        model_path = out_dir / CV_MODEL_FILENAME
        torch.save(model.state_dict(), model_path)
    finally:
        if optimizer is not None:
            del optimizer
        if model is not None:
            del model
        del criterion, class_weights
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            post_cleanup_mb = torch.cuda.memory_allocated() / (1024**2)

    tr_qwk = train_eval["session_metrics"]["qwk"]
    va_qwk = val_eval["session_metrics"]["qwk"]
    te_qwk = test_eval["session_metrics"]["qwk"]
    warnings = [
        "OASIS-1 2D covers CDR {0.0, 0.5, 1.0, 2.0} only; CDR=3.0 has 0 training samples (P(CDR=3.0)=0.0) and CDR=2.0 has only 2 subjects."
    ]
    if tr_qwk - va_qwk > 0.15:
        warnings.append(
            f"Overfitting risk: train session QWK ({tr_qwk:.4f}) exceeds val session QWK ({va_qwk:.4f}) by {tr_qwk - va_qwk:.4f} > 0.15."
        )
    if tr_qwk - te_qwk > 0.15:
        warnings.append(
            f"Overfitting risk: train session QWK ({tr_qwk:.4f}) exceeds test session QWK ({te_qwk:.4f}) by {tr_qwk - te_qwk:.4f} > 0.15."
        )
    for w in warnings:
        logger.warning(w)

    vram_stats = {
        "device": resolved_device,
        "peak_allocated_mb": round(peak_allocated_mb, 2),
        "peak_reserved_mb": round(peak_reserved_mb, 2),
        "post_cleanup_allocated_mb": round(post_cleanup_mb, 2),
    }

    metadata = {
        "backbone": "resnet18",
        "num_observed_classes": NUM_OBSERVED_CLASSES,
        "class_weights_inverse_sqrt": [round(float(x), 4) for x in class_weights.cpu().tolist()],
        "schedule": {
            "warmup_epochs": warmup_epochs,
            "finetune_epochs": finetune_epochs,
            "batch_size": batch_size,
            "patience": patience,
            "best_epoch": best_epoch,
            "seed": seed,
        },
        "vram_stats": vram_stats,
        "metrics": {"train": train_eval, "val": val_eval, "test": test_eval},
        "overfitting_audit": {
            "train_minus_val_session_qwk": round(tr_qwk - va_qwk, 4),
            "train_minus_test_session_qwk": round(tr_qwk - te_qwk, 4),
            "warnings": warnings,
        },
        "history": history,
    }
    meta_path = out_dir / CV_METADATA_FILENAME
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
        "metadata": metadata,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ResNet-18 CDR classifier on M5 MRI slices.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PROCESSED_CV_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_CV_MODEL_DIR)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    res = train_cv_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    meta = res["metadata"]
    print("\n=== M6 ResNet-18 Training Summary ===")
    print("Model artifact :", res["model_path"])
    print("Best epoch     :", meta["schedule"]["best_epoch"])
    print("Class weights  :", meta["class_weights_inverse_sqrt"])
    print("VRAM stats     :", meta["vram_stats"])
    for split in ("train", "val", "test"):
        m = meta["metrics"][split]
        sm = m["slice_metrics"]
        gm = m["session_metrics"]
        print(
            f"  {split:5s} | sess_QWK={gm['qwk']:.4f} Acc={gm['accuracy']:.4f} F1={gm['macro_f1']:.4f} "
            f"CM={gm['confusion_matrix']} | slice_QWK={sm['qwk']:.4f} ({m['slice_count']} slices, {m['session_count']} sess)"
        )
    print("Overfit audit  :", meta["overfitting_audit"])


if __name__ == "__main__":
    main()
