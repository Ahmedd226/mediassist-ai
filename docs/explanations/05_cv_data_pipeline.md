# Module M5: CV Data Pipeline (`backend/cv/dataset.py` + `backend/scripts/prepare_cv_data.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M5 (Phase 4: Agent Building — Computer Vision Vertical)  
**Primary Artifacts:** `backend/cv/dataset.py`, `backend/scripts/prepare_cv_data.py`, `tests/test_cv_data_pipeline.py`, `data/processed/cv/`

---

## 1. Overview

Modules M3 and M4 built the tabular ML pipeline on OASIS-2 clinical features. Module M5 launches the **Computer Vision (MRI)** vertical by converting `86,437` raw OASIS-1 2D axial brain MRI slices (`347` unique subjects, `366` sessions) into a clean, deduplicated, subject-level split (`train` / `val` / `test`) of `3,660` square-padded `224×224` RGB PNGs, paired with a reusable PyTorch `MRISliceDataset`, anatomically safe `torchvision` augmentations, and 3D NIfTI/Analyze slice extraction (`nibabel`) for single-scan clinical inference in M6/M8.

```text
data/raw/oasis_mri_2d/ (86,437 JPGs, 1,417 mpr runs, 366 sessions, 347 subjects)
      │
      ▼  scan_oasis_2d_directory() + select_canonical_central_slices()
3,660 canonical central slices (1 mpr run/session × 10 slices in 35%–65% depth)
      │
      ▼  split_cv_by_subject(seed=42, 70/15/15) + preprocess_mri_slice()
data/processed/cv/{train,val,test}_slices.csv + images/{train,val,test}/*.png + cv_split_metadata.json
      │
      ▼  MRISliceDataset + get_train_transforms() / get_eval_transforms()
PyTorch DataLoader batches: (B, 3, 224, 224) float32 ImageNet-normalized tensors
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Double Leakage Trap in Kaggle OASIS 2D (`mpr-*` Repeats + Slice Splits)
In raw Kaggle `imagesoasis`, each MRI session (`OAS1_XXXX_MR1`) contains up to `4`–`6` repeat MPRAGE scans (`mpr-1`, `mpr-2`, `mpr-3`, `mpr-4`), each sliced into `61` near-identical consecutive axial images (`100`–`160`).
- **Slice-level leakage:** Splitting `86,437` images randomly places adjacent slices `130` and `131` (or `mpr-1_130` and `mpr-2_130`) of the **same patient** into both `train` and `test`. A CNN then scores ~99% accuracy by memorizing skull contour and brain folding rather than Alzheimer's pathology.
- **MPR repetition skew:** Taking all `mpr-*` runs per session weights a 4-MPR patient `4×` more heavily than a 1-MPR patient. Keeping **one canonical `mpr` run** (`mpr-1`, or lowest sorted `mpr`) and **10 evenly spaced central slices** per session gives equal weight per session and zero cross-split subject overlap.

### 2.2 Aspect-Ratio Square Padding vs. Naive Stretching on `(248, 496)` Slices
The raw Kaggle JPGs have shape `(248, 496)` — a `1:2` wide rectangle. Calling `cv2.resize(img, (224, 224))` directly squashes brain width by `50%`, distorting cortical thickness and ventricular enlargement ratios (key Alzheimer's biomarkers!). Instead, `preprocess_mri_slice()` crops tightly around brain tissue, pads symmetrically with black (`0`) to a square bounding box via `cv2.copyMakeBorder`, and only *then* resizes to `224×224`, preserving exact geometric proportions.

### 2.3 `[1%, 99%]` Percentile Intensity Clipping
Unlike calibrated Hounsfield units in CT, MRI voxel intensities vary arbitrarily across scanners and gain settings. A single bright skull/artifact pixel can crush brain gray-white contrast during naive `min-max` scaling. Clipping each slice to its `[1st, 99th]` intensity percentiles before scaling to `[0, 255]` eliminates outlier spikes while preserving cortical and hippocampal tissue contrast.

### 2.4 Anatomically Safe Augmentations (Train Only)
- **Allowed on `train`:** `RandomHorizontalFlip(p=0.5)` (brain hemispheres are approximately symmetric), mild `RandomAffine` (`±10°` rotation, `±5%` shift, `±5%` scale — mimics small head positioning variations in the scanner), and `ColorJitter(brightness=0.10, contrast=0.10)` (mimics scanner gain differences).
- **Forbidden:** Vertical flips (upside-down brains never occur in axial acquisition) and strong elastic warping (artificially distorts sulcal widening and ventricular atrophy).
- **Validation/Test:** Strictly deterministic `Resize` + `ToTensor` + `Normalize(IMAGENET_MEAN, IMAGENET_STD)` so evaluation is reproducible and zero-noise.

---

## 3. Architecture & Data Flow

1. **Filename Parsing & Auditing (`scan_oasis_2d_directory`):** Matches `^(OAS\d+_\d+)_(MR\d+)_(mpr-\d+)_(\d+)$`, verifies `0` unmatched files and `0` subjects spanning multiple CDR folders.
2. **Canonical Slice Selection (`select_canonical_central_slices`):** Picks 1 `mpr` run per session (`366` sessions) and `10` evenly spaced slices in the `[35%, 65%]` central depth band (`3,660` slices total).
3. **Subject-Level Stratified Split (`split_cv_by_subject`):** Groups by `subject_id`, clips `cdr_class` at `2` (`{0, 0.5, >=1.0}`) so the 2-subject `Moderate Dementia` class never crashes stratification, splits `70/15/15` (`seed=42`), and asserts zero subject overlap across all 3 pairs.
4. **Slice Preprocessing & Manifest Export (`export_processed_slices`):** Applies `preprocess_mri_slice()` to every slice, saves `224×224` 3-channel RGB PNGs under `data/processed/cv/images/{train,val,test}/` (gitignored), writes `train_slices.csv`, `val_slices.csv`, `test_slices.csv`, and writes aggregate `cv_split_metadata.json` (zero patient IDs).
5. **PyTorch Runtime Loading (`backend/cv/dataset.py`):** Exposes `MRISliceDataset`, `get_train_transforms()`, `get_eval_transforms()`, and `extract_central_slices_from_nifti()` (`nibabel`) for M6 training and M8 3D MRI upload inference.

---

## 4. Code Walkthrough

### 4.1 Intensity Normalization & Square Padding (`backend/cv/dataset.py`)
```python
p1 = float(np.percentile(arr, 1.0))
p99 = float(np.percentile(arr, 99.0))
if p99 <= p1:
    return np.zeros((target_size, target_size, 3), dtype=np.uint8)
clipped = np.clip(arr, p1, p99)
norm = ((clipped - p1) / (p99 - p1) * 255.0).astype(np.uint8)
```
- **Why `if p99 <= p1:` guard:** Blank or constant-value slices cause division by zero (`0 / 0 = NaN`); returning an explicit zero uint8 array prevents `NaN` corruption in PyTorch tensors.
- **Why `cv2.INTER_AREA` when downsampling:** Avoids aliasing/moiré artifacts when shrinking `>224` pixel crops down to `224×224`, whereas `cv2.INTER_LINEAR` is used if a tight crop is smaller than `224`.

### 4.2 3D NIfTI / Analyze Support (`extract_central_slices_from_nifti`)
```python
non_blank = [z for z in candidate_indices if float((data[:, :, z] > 0).mean()) >= 0.05]
pool = non_blank if non_blank else candidate_indices
```
- **Why:** Even though M5 trains on OASIS-1 2D PNGs (`1B`), real clinical/OASIS-2 uploads in M6/M8 are `.nii` / `.nii.gz` / `.img` 3D volumes. Filtering out `< 5%` non-zero slices and rotating `np.rot90` feeds identical `224×224` RGB arrays into the same CNN backbone.

### 4.3 Canonical Deduplication & Subject Isolation (`backend/scripts/prepare_cv_data.py`)
```python
canonical_mpr = sorted(sess_df["mpr_id"].unique())[0]
run_df = sess_df[sess_df["mpr_id"] == canonical_mpr].sort_values("slice_index", kind="mergesort")
```
- **Why:** Reduces `86,437` raw slices (`1,417` repeat MPR runs) down to `3,660` clean, unweighted canonical slices (`10` per session × `366` sessions) before `split_cv_by_subject()` enforces `train ∩ val = train ∩ test = val ∩ test = ∅`.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | MRI dataset source | A) OASIS-2 3D (~20 GB), B) Kaggle OASIS 2D with Subject IDs (`ninadaithal/imagesoasis`), C) OASIS-2 Part 1 | **B** | `347` unique `OAS1_*` subjects (`86,437` slices), fast local setup, separate from `OAS2_*` tabular IDs. |
| 2 | CV dependencies | A) `opencv-python-headless` + `nibabel`, B) OpenCV only | **A** | Pinned `opencv-python-headless==5.1.0.95` and `nibabel==5.5.0`; supports both 2D PNGs and 3D `.nii/.img`. |
| 3 | Slice selection & resolution | A) `K=10` central slices (`35%–65%`), `[1%, 99%]` clip, square-padded `224×224` RGB PNGs, B) `K=1`, C) Multi-view `256×256` | **A** | `3,660` clean aspect-preserving `224×224` RGB PNGs ready for ImageNet transfer learning. |
| 4 | Augmentation strategy | A) Safe `torchvision` rigid/affine + mild brightness/contrast on `train` only, B) Minimal, C) `albumentations` | **A** | Preserves brain geometry; zero extra dependencies. |
| 5 | Labels & split | A) 4-stage ordinal CDR (`0, 0.5, 1, 2 -> 0..3`) + `70/15/15` subject split (`seed=42`), B) Binary CDR | **A** | Matches M3/M4 ordinal CDR staging and QWK metric. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 Dataset Preparation (`prepare_cv_data.py`)
Command:
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.prepare_cv_data
```
**Real Observed Counts:**
- **Raw scanned:** `86,437` images | `1,417` `mpr-*` runs | `366` sessions | `347` unique subjects (`0` unmatched, `0` multi-class subjects).
- **Selected & exported:** `3,660` canonical `224×224×3` RGB PNGs.

| Split | Slices | Sessions | Subjects | `CDR=0.0` | `CDR=0.5` | `CDR=1.0` | `CDR=2.0` | `CDR=3.0` | Manifest SHA-256 |
|---|---|---|---|---|---|---|---|---|---|
| **train** | 2,530 | 253 | 242 | 1,970 | 400 | 140 | 20 | 0 | `46f53152d5848b8ac3986a0dc4e474d0a0e43849325887392608c7776b004f14` |
| **val** | 570 | 57 | 52 | 450 | 90 | 30 | 0 | 0 | `2689fe07419c86ab353a36b670d2cf83170abc20f528bb173ed5624ddf291fd9` |
| **test** | 560 | 56 | 53 | 430 | 90 | 40 | 0 | 0 | `53126a6dda46fd992253940d848dc026fc3b503216ccd7d1713113866934564e` |
| **Total** | **3,660** | **366** | **347** | **2,850** | **580** | **210** | **20** | **0** | Subject overlap: `train_val=0, train_test=0, val_test=0` |

### 6.2 PyTorch `DataLoader` Verification
- `train_slices.csv`: `len=2530 | batch=(16, 3, 224, 224) torch.float32 | min=-2.118 max=2.640 | missing=0`
- `val_slices.csv`: `len=570 | batch=(16, 3, 224, 224) torch.float32 | min=-2.118 max=2.640 | missing=0`
- `test_slices.csv`: `len=560 | batch=(16, 3, 224, 224) torch.float32 | min=-2.118 max=2.640 | missing=0`

### 6.3 Full Unit Test Suite (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **34 passed, 1 external plugin warning (`anyio`) in 51.02s** (9 M1 + 8 M2 + 5 M3 + 6 M4 + 6 new M5 tests in `tests/test_cv_data_pipeline.py`).

---

## 7. Pitfalls & Lessons Learned

1. **`mpr-*` Deduplication Cut Dataset 23× Without Losing Subjects:** Raw Kaggle `imagesoasis` holds `86,437` images only because each session is duplicated across ~4 `mpr-*` runs (`1,417` runs for `366` sessions) × `61` slices. Deduplicating to `10` central slices of 1 canonical `mpr` per session reduced disk/training cost by `23.6×` (`86,437 -> 3,660`) while preserving **every single subject (`347`) and session (`366`)**.
2. **Severe Class Imbalance & Subject-Dataset Separation:** Only `2` subjects (`20` canonical slices) exist for `Moderate Dementia` (`CDR=2.0`, both placed in `train`, `0` in `val`/`test`), `CDR=3.0` has `0` subjects, and `Non Demented` accounts for `77.9%` of slices (`2,850 / 3,660`). In addition, CV uses `OAS1_*` subjects while Tabular (M3/M4) uses `OAS2_*` subjects — meaning M7 will run Tabular and CV as complementary specialist predictors rather than fusing shared patient IDs during offline training.
3. **Privacy Regex Precision:** Our initial test asserted `"OAS1_" not in meta_text`, which tripped on the dataset warning string `"OASIS-1 2D axial slices (OAS1_*)"`. Switching to `re.search(r"OAS1_\d{4}", meta_text) is None` accurately verifies zero patient IDs appear in `cv_split_metadata.json`.

---

## 8. How to Run It

From `d:\AI projects\mediassist-ai` inside `.venv`:

```powershell
# 1. Extract, normalize, and split OASIS 2D MRI slices
.\.venv\Scripts\python.exe -m backend.scripts.prepare_cv_data

# 2. Run full test suite (M1-M5)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\05_cv_data_pipeline.md docs\explanations\05_cv_data_pipeline.pdf
```

---

## 9. Understanding Check

1. Why is splitting Kaggle's `86,437` OASIS-1 images with a standard image-level `train_test_split` fundamentally invalid, even after removing `mpr-2..4` duplicates?
2. Why does `preprocess_mri_slice()` pad the cropped `(248, 496)` brain image to a square before calling `cv2.resize(..., (224, 224))`?
3. Why do we apply `[1%, 99%]` percentile clipping instead of standard `[min, max]` scaling on MRI slices?
4. Why does `get_train_transforms()` permit horizontal flips (`p=0.5`) and `±10°` rotations while avoiding vertical flips and strong elastic deformations?
5. How will M6 evaluate a 3D MRI scan (or multi-slice session) at inference time given that `MRISliceDataset` yields individual `224×224` 2D slices?

### Answer Key
1. Each MRI session yields `10` adjacent slices (`s120..s140`) from the same brain. Image-level splitting leaks near-identical slices from the same subject across `train` and `test`, inflating metrics via subject memorization.
2. Resizing a `1:2` rectangle directly to `1:1` squashes width by `50%`, artificially distorting brain width, ventricular shape, and cortical atrophy geometry.
3. MRI pixel scales are uncalibrated and prone to high-intensity skull/coil spikes; `[1%, 99%]` clipping suppresses outliers so brain tissue fills the `[0, 255]` dynamic range.
4. Axial brain scans have approximate left-right symmetry and mild head-tilt variation (`±10°`), whereas upside-down brains never occur and elastic warping can mimic cortical atrophy.
5. M6 will pass all `K` central slices of a session/NIfTI volume through the 2D CNN and aggregate slice-level class probabilities (mean/max pooling) into a single session-level `CVOutput` prediction, plus compute a Grad-CAM heatmap on the most informative/highest-scoring slice.

---

## 10. What Comes Next

**Module M6 — CV Agent (`backend/agents/cv_agent.py` + CNN Transfer-Learning Training):**
Before building M6, **you will choose the locked 2D CNN backbone** (e.g., `ResNet-18`, `EfficientNet-B0`, or `DenseNet-121` — Section 5 noted the CV backbone is still an open decision for Ahmed!). M6 will train the chosen backbone on M5's splits on your RTX 3060 (reporting peak VRAM, freeing GPU memory cleanly), evaluate session-level QWK on `val` & `test`, generate Grad-CAM heatmaps (`CVOutput.heatmap_path`), and implement `cv_node(state)`.
