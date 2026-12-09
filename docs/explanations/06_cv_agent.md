# Module M6: CV Agent (`model.py` + `train_cv_model.py` + `cv_agent.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M6 (Phase 4: Agent Building — Computer Vision Vertical)  
**Primary Artifacts:** `backend/cv/model.py`, `backend/scripts/train_cv_model.py`, `backend/agents/cv_agent.py`, `tests/test_cv_agent.py`, `models/cv_cnn/resnet18_cdr.pt`, `models/cv_cnn/cv_model_metadata.json`

---

## 1. Overview

Module M5 prepared `3,660` deduplicated, square-padded `224×224` RGB brain MRI slices across `347` disjoint `OAS1_*` subjects. Module M6 completes the **Computer Vision vertical** by:
1. Defining a **2D ResNet-18** transfer-learning classifier with pure-PyTorch **Grad-CAM** explainability (`backend/cv/model.py`).
2. Training and evaluating the classifier on the RTX 3060 with two-stage unfreezing and session-level QWK model selection (`backend/scripts/train_cv_model.py`).
3. Exposing the runtime LangGraph node `cv_node(state)` supporting 2D images, slice folders, and 3D NIfTI/Analyze scans with explicit GPU cleanup (`backend/agents/cv_agent.py`).

```text
M5 Slices (2,530 train / 570 val / 560 test)
      │
      ▼  train_cv_model.py (ResNet-18, 3-ep warmup + 12-ep layer3/4 finetune, AMP bf16)
models/cv_cnn/resnet18_cdr.pt + cv_model_metadata.json
      │
      ▼  cv_agent.py :: cv_node(MedicalAssistantState)
2D / Slice Dir / 3D NIfTI ─▶ ResNet-18 (mean-pool across slices) + Grad-CAM on layer4[-1]
      │
      ▼  finally: del tensors/model + gc.collect() + empty_cache()
{"cv_output": CVOutput(predicted_findings, confidence, heatmap_path), "cv_status": "success"}
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Two-Stage Transfer Learning (Warmup → Top-Block Unfreeze)
ImageNet-pretrained `ResNet-18` already knows how to extract edges, textures, and structural contours in `conv1`–`layer2`.
- **Stage 1 (Head Warmup, Epochs 1–3, `lr = 1e-3`):** The backbone is frozen while only the randomly initialized `fc` layer (`Dropout(0.3) -> Linear(512, 4)`) trains. If you unfreeze all layers immediately with a random `fc` head, large noisy gradients backpropagating from `fc` overwrite useful ImageNet filters on epoch 1.
- **Stage 2 (Top-Block Fine-Tuning, Epochs 4–15, `lr = 1e-4` + Cosine Annealing):** `layer3` and `layer4` are unfrozen alongside `fc` at a `10×` smaller learning rate, allowing high-level spatial representations to adapt specifically to ventricular enlargement and cortical atrophy while keeping low-level edge detectors frozen.

### 2.2 Dampened Inverse-Square-Root Class Weights (`1 / √count`)
In M5's training split, `Non Demented` (`1,970` slices) outnumbers `Moderate Dementia` (`20` slices) by `98.5×`. Raw inverse-frequency weights (`1 / freq`) would give `Moderate Dementia` nearly `100×` gradient weight per pixel, causing severe instability on just 2 subjects. Dampening with `w_c ∝ 1 / √count_c` (normalized to mean `1.0`) yields `[0.2368, 0.5254, 0.8881, 2.3497]` — boosting minority CDR gradients (`~10×` contrast between `0.0` and `2.0` instead of `~100×`) without exploding loss.

### 2.3 Session-Level Mean-Probability Pooling vs. Single-Slice Classification
A single 2D MRI slice can be noisy or miss regional atrophy visible 4 mm higher or lower. Passing all `K = 10` central slices of a session through ResNet-18 and averaging their softmax probabilities (`mean(slice_probs)`) acts like an anatomical ensemble across brain depth, stabilizing predictions (verified in Section 6: session QWK outperformed slice QWK on both `val` and `test`).

### 2.4 Pure-PyTorch Grad-CAM (`layer4[-1]`)
Grad-CAM (Gradient-weighted Class Activation Mapping) visualizes *where* in the brain slice the CNN looked to predict class `c`. At the final residual block `layer4[-1]` (`512` channels of `7×7` spatial feature maps `A^k`):

> `α_k = (1 / (H·W)) · Σ_i Σ_j ∂y^c / ∂A^k_{ij}`  
> `L_GradCAM = ReLU( Σ_k α_k · A^k )`

Channels whose activations positively raise the logit `y^c` receive positive weights `α_k`; `ReLU` keeps only positive evidence, upsampling `7×7 -> 224×224` and blending a `COLORMAP_JET` heatmap onto the grayscale MRI slice. Removing both forward and backward hooks in `finally:` prevents memory leaks across repeated `cv_node()` calls.

---

## 3. Architecture & Data Flow

1. **Model & Grad-CAM (`backend/cv/model.py`):** Builds `ResNet-18` (`IMAGENET1K_V1` weights, `Dropout(0.3)` + 4-class linear head), provides `freeze_backbone_for_warmup` / `unfreeze_top_blocks`, and implements hook-based `generate_gradcam_overlay`.
2. **Offline Training (`backend/scripts/train_cv_model.py`):** Trains on RTX 3060 (`batch_size=32`, AMP `bfloat16`), evaluates **both slice-level and session-level** QWK per epoch, saves the best `val` session QWK checkpoint (`resnet18_cdr.pt`), evaluates `train`/`val`/`test`, audits overfitting, frees GPU memory, and writes aggregate `cv_model_metadata.json`.
3. **Runtime Node (`backend/agents/cv_agent.py`):** `load_mri_slices_from_path()` accepts a 2D image, slice folder, or 3D `.nii`/`.img` scan; `predict_mri()` runs `torch.inference_mode()` session pooling, generates a Grad-CAM PNG on the most confident slice under `data/processed/cv/heatmaps/`, cleans up GPU tensors in `finally:`, and `cv_node()` returns partial state updates (`cv_output`, `cv_status`, `agent_warnings`).

---

## 4. Code Walkthrough

### 4.1 Hook-Safe Grad-CAM (`backend/cv/model.py`)
```python
fwd_handle = target_layer.register_forward_hook(_fwd_hook)
bwd_handle = target_layer.register_full_backward_hook(_bwd_hook)
try:
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        x = input_tensor.detach().clone().requires_grad_(True)
        logits = model(x)
        logits[0, int(target_class)].backward()
    ...
finally:
    fwd_handle.remove()
    bwd_handle.remove()
    model.zero_grad(set_to_none=True)
```
- **Why `with torch.enable_grad():` and `finally: handle.remove()`:** Outer inference callers run under `torch.inference_mode()` or `no_grad()`, where gradients would otherwise be disabled; removing hook handles in `finally:` guarantees hooks never accumulate across requests.

### 4.2 Session-Level Aggregation in Training & Inference
```python
for i, sess_id in enumerate(meta["session_id"]):
    session_probs[str(sess_id)].append(probs[i])
    session_labels[str(sess_id)] = int(labels_np[i])
all_sess_probs = np.stack([np.mean(session_probs[s], axis=0) for s in sess_ids], axis=0)
```
- **Why checkpoint by session-level `val` QWK:** Patients are evaluated per MRI scan session (`10` slices averaged), not isolated individual slices, so early stopping tracks the exact downstream deployment objective.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | 2D CNN backbone | A) `ResNet-18`, B) `EfficientNet-B0`, C) `DenseNet-121` | **A** | Locked `ResNet-18` (~11.2M params); fast 6.5-min training on RTX 3060 (`312.81 MB` peak allocated VRAM). |
| 2 | Schedule & loss | A) 3-ep warmup + 12-ep `layer3/4` fine-tune + `1/√freq` weights + AMP bf16, B) Full raw weights, C) Linear probe | **A** | Smooth convergence from `val_sess_qwk=0.0000` (ep 1) to `0.5095` (ep 10). |
| 3 | Aggregation & findings | A) Mean softmax pooling + honest CDR-stage descriptors, B) Max-severity pooling | **A** | Session pooling boosted `val` QWK (`0.4062 -> 0.5095`) and `test` QWK (`0.4227 -> 0.4253`). |
| 4 | Grad-CAM implementation | A) Pure PyTorch hooks + OpenCV `COLORMAP_JET`, B) `pytorch-grad-cam` | **A** | Zero new dependencies; `224×224×3` PNG heatmaps saved cleanly. |
| 5 | Runtime device & inputs | A) 2D / slice-dir / 3D NIfTI on auto-CUDA + `finally:` cleanup, B) CPU-only inference | **A** | Fast GPU inference (`169–174 MB` peak allocated) across all 3 MRI input types. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 ResNet-18 Training & Evaluation (`train_cv_model.py` on RTX 3060)
Command:
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.train_cv_model
```
- **Training time & VRAM:** `6m35s` total (`15` epochs, best checkpoint **Epoch 10**); `peak_allocated_mb = 312.81 MB`, `peak_reserved_mb = 360.0 MB` (and added `del criterion, class_weights` to `finally:` afterwards).
- **Class weights (`1 / √freq`):** `[0.2368, 0.5254, 0.8881, 2.3497]`.

| Split | Slices / Sessions | Slice QWK | Session QWK | Session Acc | Session Macro-F1 | Session Confusion Matrix (`[0.0, 0.5, 1.0, 2.0]`) |
|---|---|---|---|---|---|---|
| **train** | 2,530 / 253 | 0.9453 | **0.9946** | 0.9960 | 0.9962 | `[[197, 0, 0, 0], [1, 39, 0, 0], [0, 0, 14, 0], [0, 0, 0, 2]]` |
| **val** | 570 / 57 | 0.4062 | **0.5095** | 0.7895 | 0.4728 | `[[39, 6, 0, 0], [2, 6, 1, 0], [1, 2, 0, 0], [0, 0, 0, 0]]` |
| **test** | 560 / 56 | 0.4227 | **0.4253** | 0.7321 | 0.3662 | `[[39, 4, 0, 0], [6, 2, 1, 0], [1, 3, 0, 0], [0, 0, 0, 0]]` |

### 6.2 Runtime `cv_agent` + Grad-CAM Verification (RTX 3060)
1. **10-slice test session (`OAS1_0035_MR1`, True `CDR=1.0`):**
   - Predicted `CDR 0.5 pattern` (`confidence = 0.6921`; probabilities `CDR 0.0: 0.305, 0.5: 0.692, 1.0: 0.002, 2.0: 0.002, 3.0: 0.000`).
   - Grad-CAM PNG saved: `224×224×3`, `55,938` bytes.
   - VRAM: `peak_allocated_mb = 173.89 MB`, `peak_reserved_mb = 188.0 MB`, `post_cleanup_allocated_mb = 66.02 MB`.
2. **Single-slice check (`OAS1_0035_MR1_s121.png`, after tightening GPU tensor cleanup):**
   - VRAM: `peak_allocated_mb = 168.96 MB`, `peak_reserved_mb = 184.0 MB`, `post_cleanup_allocated_mb = 58.94 MB`.

### 6.3 Full Unit Test Suite (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **40 passed, 1 external plugin warning (`anyio`) in 57.93s** (9 M1 + 8 M2 + 5 M3 + 6 M4 + 6 M5 + 6 new M6 tests in `tests/test_cv_agent.py`).

---

## 7. Pitfalls & Lessons Learned (Overfitting & Imbalance Audit)

1. **Pronounced CNN Overfitting on Small Subject Cohort (`242` Train Subjects):** Our audit logged `train_session_qwk (0.9946) - val_session_qwk (0.5095) = 0.4851` and `train - test (0.4253) = 0.5693`. Unlike tabular XGBoost (`9` features, `max_depth=2`, `test_qwk=0.7670`), `ResNet-18` with `layer3+layer4` unfrozen has millions of parameters and memorized individual `OAS1_*` brain contours (`train_loss -> 0.0884`). Moreover, `test` contains only `4` `CDR=1.0` sessions (`9` `CDR=0.5`, `43` `CDR=0.0`, `0` `CDR=2.0/3.0`), so `3` of `4` `CDR=1.0` sessions were predicted as `CDR=0.5` (an adjacent 1-step boundary miss) and `0` as `CDR=1.0`.
   - **Concrete upgrade path:** Freezing `layer3` (`layer4`-only unfreeze), stronger weight decay / `Dropout(0.5)`, `LabelSmoothing`, or upgrading to a larger MRI cohort (OASIS-3) directly addresses this overfitting gap.
2. **Why `0` `CDR=1.0` Test Sessions Were Predicted Exactly:** With only `14` `CDR=1.0` sessions in `train` vs. `197` `CDR=0.0` sessions, the model shifted impaired scans toward `CDR=0.5` (`6/9` `CDR=0.5` recalled on `val`, `3/4` `CDR=1.0` predicted as `0.5` on `test`) — useful as an impairment screening signal alongside XGBoost (`test_qwk=0.7670`), while clearly needing caution on exact severe staging.
3. **GPU Tensor Cleanup Detail:** Deleting `model` alone leaves local GPU tensors (`batch_dev`, `best_tensor`, `logits`, `state_dict`) alive until frame exit; explicitly `del`eting those tensor variables before `torch.cuda.empty_cache()` ensures clean memory release before Mistral-7B loads in M7.

---

## 8. How to Run It

From `d:\AI projects\mediassist-ai` inside `.venv`:

```powershell
# 1. Train ResNet-18 on M5 slices (RTX 3060)
.\.venv\Scripts\python.exe -m backend.scripts.train_cv_model

# 2. Run single-slice or NIfTI inference + Grad-CAM
.\.venv\Scripts\python.exe -m backend.agents.cv_agent --mri-path data\processed\cv\images\test\OAS1_0035_MR1_s121.png --patient-id demo_patient

# 3. Run full test suite (M1-M6)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\06_cv_agent.md docs\explanations\06_cv_agent.pdf
```

---

## 9. Understanding Check

1. Why does `train_cv_model.py` freeze the ResNet-18 backbone for 3 warmup epochs before unfreezing `layer3` and `layer4` at `10×` lower learning rate?
2. Why did we use `1 / √freq` dampened class weights instead of `1 / freq` raw inverse-frequency weights?
3. Why did session-level mean-probability pooling beat slice-level QWK on both `val` (`0.5095` vs `0.4062`) and `test` (`0.4253` vs `0.4227`)?
4. Why does `generate_gradcam_overlay()` wrap its forward/backward pass in `with torch.enable_grad():` and remove hooks inside `finally:`?
5. Why did ResNet-18 achieve `train_sess_qwk=0.9946` vs `test_sess_qwk=0.4253`, and how should M7 treat CV predictions relative to Tabular XGBoost (`test_qwk=0.7670`)?

### Answer Key
1. Training a randomly initialized `fc` layer with the backbone unfrozen sends large, noisy gradients into `layer3/4` on early batches, damaging pretrained ImageNet feature detectors. Warmup aligns `fc` first, then `1e-4` gently adapts high-level spatial blocks.
2. `CDR=0.0` (`1,970` slices) vs `CDR=2.0` (`20` slices) is a `98.5:1` ratio; raw `1/freq` destabilizes gradients on just 2 subjects, whereas `1/√freq` gives a gentler `~10:1` ratio.
3. Averaging predicted probabilities across 10 adjacent central slices smooths out per-slice positioning noise and boundary ambiguity, acting as an intra-scan ensemble.
4. Callers often invoke inference under `torch.inference_mode()` where gradients are disabled; `enable_grad()` guarantees Grad-CAM can compute `∂y^c/∂A^k`, and `finally:` prevents dangling hooks from leaking tensors on subsequent calls.
5. With millions of parameters and only `242` training subjects (`253` sessions), `layer3+4` memorized individual skull/gyral shapes. In M7, CV serves as supportive neuroimaging evidence + Grad-CAM visual explainability alongside the stronger Tabular (`0.7670`) and Literature RAG signals, rather than overriding them alone.

---

## 10. What Comes Next

**Module M7 — Orchestration (`backend/orchestrator/graph.py`):**
All three specialist agents (**RAG**, **Tabular**, **CV**) are now built and verified! M7 will wire them into a unified **LangGraph `StateGraph`** over `MedicalAssistantState` with B+C hybrid routing (validation/mismatch resolution, conditional execution of selected/available agents, strict sequential GPU safety between CV and RAG, graceful degradation, and a structured clinical report assembler).
