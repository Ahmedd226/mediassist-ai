# MediAssist AI — Progress Log

---

## Module Report: M1 — RAG Ingestion (`backend/scripts/ingest_literature.py`)
**Date:** 2026-12-09  
**Built:**
- Built `backend/scripts/ingest_literature.py` reading all parameters from locked `backend/core/config.py` `Settings`.
- Implemented column-preserving PDF extraction (`pymupdf`, `sort=False`), academic normalization (NFKC ligature cleanup, hyphen rejoining, boilerplate stripping), and section-bounded `References` trimming that retains post-reference figures/tables (preserving O'Bryant 2008 Tables 1–3 on pages 9–11).
- Implemented exact `BAAI/bge-small-en-v1.5` WordPiece token-bounded sentence chunking (`chunk_size=400`, `chunk_overlap=80`) with deterministic SHA-256 `chunk_id`s (`source_document:chunk_index`).
- Implemented GPU embedding generation (`384`-dim normalized vectors) with explicit `del` / `gc.collect()` / `torch.cuda.empty_cache()` cleanup and idempotent ChromaDB cosine upsert (`--reset` optional).
- Added 9 pytest unit tests (`tests/test_ingest_literature.py`) and reusable Markdown-to-PDF renderer (`docs/render_pdf.py`).

**Why (key choices):**
- `1A`: Placed PDFs in `data/raw/literature/` to separate literature from future OASIS-2 data without altering locked `config.py`.
- `2A`: Downloaded PLOS ONE automatically; PMC's reCAPTCHA gate triggered the clean manual browser fallback for O'Bryant 2008 and AAN 2018.
- `3A`: Chose `pymupdf` (`2.2`) for reliable 2-column academic reading order alongside `chromadb` (`1.5.9`) and `pytest` (`9.2.0`).
- `4A`: Built a custom BGE-tokenizer-aware sentence chunker (zero extra deps, zero silent >512 truncation).
- `5A`: Targeted academic cleaning + auditable section-bounded References trimming (23,504 noisy citation chars removed while keeping O'Bryant Tables 1–3).
- `6A`: Deterministic SHA-256 upsert + `--reset` CLI flag for idempotency.
- `7A`: `markdown-it-py` + `Pygments` → HTML → headless Chrome/Edge PDF (`docs/render_pdf.py`).

**Files created/changed:**
- `backend/__init__.py` (new)
- `backend/scripts/__init__.py` (new)
- `backend/scripts/ingest_literature.py` (new)
- `tests/test_ingest_literature.py` (new)
- `docs/render_pdf.py` (new)
- `docs/explanations/01_rag_ingestion.md` & `docs/explanations/01_rag_ingestion.pdf` (new)
- `docs/progress_log.md` & `docs/HANDOFF.md` (new)
- `requirements.txt` (pinned `chromadb==1.5.9`, `pymupdf==2.2`, `pytest==9.2.0`)
- `data/raw/literature/` (3 locked PDFs) & `data/vectorstore/` (ChromaDB `medical_literature`, 74 chunks)

**Verification:**
- `.\.venv\Scripts\python.exe -m pytest -v` → `9 passed, 1 warning in 7.62s` (warning is external `anyio` plugin deprecation).
- `.\.venv\Scripts\python.exe -m backend.scripts.ingest_literature --reset --verify` → 3 documents, `74` chunks ingested, ChromaDB count = `74`; VRAM `peak_allocated_mb=368.19`, `peak_reserved_mb=510.0`, `post_cleanup_allocated_mb=8.12`; all 3 clinical sanity queries returned the expected source paper at rank `#1` (`0.7386`, `0.8451`, `0.7984`).
- `.\.venv\Scripts\python.exe -m backend.scripts.ingest_literature` (no `--reset`) → ChromaDB count remained `74` (idempotent).
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\01_rag_ingestion.md docs\explanations\01_rag_ingestion.pdf` → `8 pages`, `547,043` bytes, verified via `pymupdf`.

**Issues/risks:**
- PMC PDF endpoints serve a Google reCAPTCHA challenge to automated HTTP clients; manual browser download resolved this cleanly.
- Multi-page numeric tables without `.` sentence terminators (O'Bryant p.9–11) fall back to uncased WordPiece token-window decoding (`5 - 7 . 0` lowercase spacing); embeddings remain valid, and M2 should format or quote carefully when citing table chunks.

**PDF:** `docs/explanations/01_rag_ingestion.pdf`  
**Next module:** M2 — RAG Node (`backend/agents/rag_agent.py`)

---

## Module Report: M2 — RAG Node (`backend/agents/rag_agent.py`)
**Date:** 2026-12-09  
**Built:**
- Extended `backend/core/state.py` (approved Decision 1B) with optional `query: str | None` in `MedicalAssistantState` and `create_initial_state()`.
- Implemented `backend/agents/rag_agent.py` with 3-tier `resolve_query_from_state()`, CPU-side `BAAI/bge-small-en-v1.5` query embedding (`0` MB VRAM), ChromaDB retrieval (`top_k=4`, cosine threshold `0.55`), and two-layer hallucination defense (LLM-skipping similarity gate + grounded system prompt).
- Integrated `transformers` 4-bit NF4 `BitsAndBytesConfig` (`bfloat16` compute, `double_quant=True`, `device_map={"": 0}`, `attn_implementation="sdpa"`) over local `models/Mistral-7B-Instruct-v0.3/` with deterministic greedy decoding (`do_sample=False`, `max_new_tokens=384`), inline `[Source: <filename>, p.<pages>]` citations, portfolio disclaimer, and `finally:` GPU VRAM cleanup.
- Added 8 unit tests in `tests/test_rag_agent.py` covering state resolution, local model discovery, cosine filtering, low-confidence LLM skipping, disclaimer enforcement, and graceful degradation.

**Why (key choices):**
- `1B`: Added optional `query` directly to `state.py` while keeping `chat_history` and patient-context fallbacks.
- `2A`: Stored `Mistral-7B-Instruct-v0.3` (~14.5 GB sharded safetensors, excluding duplicate `consolidated.safetensors`) under `models/` on `D:`.
- `3A`: `top_k=4`, `similarity_threshold=0.55` to block off-domain queries before loading the LLM.
- `4B`: CPU-only BGE query embedding (`0` MB VRAM) so Mistral-7B NF4 receives the full 6 GB RTX 3060 budget.
- `5A`: Strict grounded prompt + inline citations + non-clinical disclaimer + deterministic greedy decoding.

**Files created/changed:**
- `backend/core/state.py` (added optional `query: str | None`)
- `backend/agents/__init__.py` (new)
- `backend/agents/rag_agent.py` (implemented)
- `tests/test_rag_agent.py` (new)
- `docs/explanations/02_rag_node.md` & `docs/explanations/02_rag_node.pdf` (new)
- `models/Mistral-7B-Instruct-v0.3/` (downloaded weights & tokenizer, gitignored)

**Verification:**
- `.\.venv\Scripts\python.exe -m pytest -v` → `17 passed, 1 warning in 11.14s` (9 M1 + 8 M2).
- RTX 3060 GPU end-to-end runs (`4-bit NF4`, `Mistral-7B-Instruct-v0.3`):
  - Query 1 (CDR-SOB): `43.91s`, `peak_allocated_mb=4905.58`, `peak_reserved_mb=4986.0`, `post_cleanup_allocated_mb=8.14`, `max_raw_similarity=0.7386`, cited `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf`.
  - Query 2 (AAN MCI): `33.30s`, `peak_allocated_mb=5449.93`, `peak_reserved_mb=5538.0`, `post_cleanup_allocated_mb=8.14`, `max_raw_similarity=0.7984`, cited `AAN_2018_MCI_Guideline_PMC5772157.pdf`.
  - Query 3 (Pancreatic chemo — off-topic medical): `0.6179 >= 0.55`, Mistral ran (`29.56s`, `peak_reserved_mb=5728.0`, `post_cleanup=8.14`) and refused via Layer 2 prompt without hallucinating.
  - Query 4 (Chocolate chip cookies — off-domain via `rag_node`): `0.4282 < 0.55`, skipped LLM (`0 MB` VRAM), `rag_status='success'`, warning appended to `agent_warnings`.
  - `rag_node(create_initial_state(...))` on Query 1: `38.15s`, `peak_reserved_mb=4994.0`, `post_cleanup=8.14`, returned exact keys `['agent_warnings', 'rag_output', 'rag_status']`.
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\02_rag_node.md docs\explanations\02_rag_node.pdf` → `5 pages`, `441,028` bytes, verified via `pymupdf`.

**Issues/risks:**
- Peak reserved VRAM reached `5,728 MB` on 4-chunk context (`~416 MB` below the `6,144 MB` hardware ceiling); keeping BGE on CPU and `max_new_tokens=384` is essential.
- On Query 1, WordPiece-decoded O'Bryant tables (`p.9-11`) + figure captions (`p.8`) crowded out `p.1-2` prose from top-4, causing Mistral to hedge on CDR `1.0` (`4.5-9.0`) and add a minor trailing contradiction on CDR `2`/`3`.

**PDF:** `docs/explanations/02_rag_node.pdf`  
**Next module:** M3 — Tabular Data Pipeline (`OASIS-2 Longitudinal`)

---

## Module Report: M3 — Tabular Data Pipeline (`backend/scripts/prepare_tabular_data.py`)
**Date:** 2026-12-09  
**Built:**
- Installed and pinned `pandas==3.1.2` in `requirements.txt`.
- Implemented `backend/scripts/prepare_tabular_data.py` with raw OASIS-2 schema/domain validation, aggregate leakage/imbalance auditing, deterministic subject-level `70/15/15` stratified splitting (`seed=42`, pairwise overlap assertions), train-only median imputation + `SES_missing` flag, and reproducible CSV + aggregate JSON export.
- Added 5 unit tests in `tests/test_prepare_tabular_data.py` verifying zero subject overlap, determinism, train-only imputation isolation, leakage-column removal, and aggregate-JSON privacy (`"OAS2_" not in json`).
- Generated `docs/explanations/03_tabular_pipeline.md` & `.pdf` (4 pages).

**Why (key choices):**
- `1A`: Placed OASIS-2 CSV at `data/raw/oasis2/oasis_longitudinal.csv`.
- `2A`: Installed `pandas==3.1.2` and exported human-readable CSVs + JSON metadata.
- `3A`: `70/15/15` subject-level split (`104 / 23 / 23` subjects) stratified by `min(max_cdr, 1.0)`.
- `4B`: Train-only median imputation + `SES_missing` flag saved in `imputation_stats.json`.
- `5A`: Core single-visit clinical features (`Age`, `sex_male`, `EDUC`, `SES`, `MMSE`, `eTIV`, `nWBV`, `ASF`, `SES_missing`), dropping `Group`, `Hand`, `Visit`, and `MR Delay`.

**Files created/changed:**
- `requirements.txt` (pinned `pandas==3.1.2`)
- `backend/scripts/prepare_tabular_data.py` (new)
- `tests/test_prepare_tabular_data.py` (new)
- `data/processed/tabular/` (`train.csv`, `val.csv`, `test.csv` gitignored; `imputation_stats.json`, `split_metadata.json` generated)
- `docs/explanations/03_tabular_pipeline.md` & `docs/explanations/03_tabular_pipeline.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m pytest -v` → `22 passed, 1 warning in 7.80s` (9 M1 + 8 M2 + 5 M3).
- Two consecutive runs of `.\.venv\Scripts\python.exe -m backend.scripts.prepare_tabular_data` produced byte-identical SHA-256 hashes:
  - `train`: `263` rows, `104` subjects (`CDR={'0.0': 150, '0.5': 79, '1.0': 31, '2.0': 3}`)
  - `val`: `57` rows, `23` subjects (`CDR={'0.0': 27, '0.5': 25, '1.0': 5}`)
  - `test`: `53` rows, `23` subjects (`CDR={'0.0': 29, '0.5': 19, '1.0': 5}`)
  - Train medians: `{'Age': 77.0, 'EDUC': 15.0, 'SES': 2.0, 'MMSE': 29.0, 'eTIV': 1475.0, 'nWBV': 0.733, 'ASF': 1.19}`
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\03_tabular_pipeline.md docs\explanations\03_tabular_pipeline.pdf` → `4 pages`, `481,744` bytes, verified via `pymupdf`.

**Issues/risks:**
- Extreme class imbalance in OASIS-2: `CDR=2.0` has only `3` subjects (all in `train`, `0` in `val`/`test`) and `CDR=3.0` has `0` rows anywhere in OASIS-2. M4 must pad probability outputs to the 5-stage schema and note OASIS-2's coverage ceiling.

**PDF:** `docs/explanations/03_tabular_pipeline.pdf`  
**Next module:** M4 — Tabular Agent (`backend/agents/tabular_agent.py`)

---

## Module Report: M4 — Tabular Agent (`train_tabular_model.py` + `tabular_agent.py`)
**Date:** 2026-12-09  
**Built:**
- Installed and pinned `xgboost==3.4.1` in `requirements.txt`.
- Implemented `backend/scripts/train_tabular_model.py` running a 108-config grid search over unweighted vs. fold-isolated balanced `sample_weight` using 5-fold `StratifiedGroupKFold` (`Subject ID`-grouped) inside `train.csv` optimizing QWK, evaluating `val.csv` and untouched `test.csv`, auditing overfitting gaps, and exporting portable JSON artifacts (`models/tabular_xgb/xgb_cdr_model.json`, `model_metadata.json`).
- Implemented `backend/agents/tabular_agent.py` with case-insensitive feature normalization, M3 train-median fallback imputation + `agent_warnings`, 5-stage `class_probabilities` padding (`"3.0": 0.0`), per-patient native TreeSHAP (`pred_contribs=True`) top-5 drivers, and `tabular_node(state)` graceful degradation on CPU (`0 MB` VRAM).
- Added 6 unit tests in `tests/test_tabular_agent.py` and generated `docs/explanations/04_tabular_agent.md` & `.pdf` (8 pages).

**Why (key choices):**
- `1A`: `xgboost==3.4.1` only + native C++ TreeSHAP (`pred_contribs=True`) without `shap`.
- `2A`: Empirical CV comparison between unweighted (`oof_qwk=0.6282`) and balanced (`oof_qwk=0.6510`) weights; selected balanced + padded `class_probabilities` to 5 clinical stages.
- `3A`: Regularized shallow trees (`max_depth=2, eta=0.05, min_child_weight=2, num_boost_round=60`) via 5-fold grouped CV inside `train`.
- `4A`: Separated offline training (`train_tabular_model.py`) from runtime inference (`tabular_agent.py`) via XGBoost JSON.
- `5A`: Case-insensitive input normalization + M3 train-median imputation fallback with explicit warnings.

**Files created/changed:**
- `requirements.txt` (pinned `xgboost==3.4.1`)
- `backend/scripts/train_tabular_model.py` (new)
- `backend/agents/tabular_agent.py` (implemented)
- `tests/test_tabular_agent.py` (new)
- `models/tabular_xgb/xgb_cdr_model.json` & `model_metadata.json` (gitignored under `models/`)
- `docs/explanations/04_tabular_agent.md` & `docs/explanations/04_tabular_agent.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m backend.scripts.train_tabular_model`:
  - Best Unweighted CV `oof_qwk = 0.6282` (`val_qwk = 0.4939`) vs. Best Balanced CV `oof_qwk = 0.6510` (selected).
  - `train` (`263` rows / `104` subj): `QWK=0.7832`, `Acc=0.7909`, `MacroF1=0.7313`.
  - `val` (`57` rows / `23` subj): `QWK=0.5331`, `Acc=0.5965`, `MacroF1=0.3750` (overfitting warning logged: `0.7832 - 0.5331 = 0.2501 > 0.15`).
  - `test` (`53` rows / `23` subj): `QWK=0.7670`, `Acc=0.7547`, `MacroF1=0.6786`, `CM=[[26,3,0,0],[3,10,6,0],[0,1,4,0],[0,0,0,0]]` (zero errors > 1 adjacent stage).
  - Global Gain: `MMSE (10.25) > Age (6.32) > EDUC (5.35) > nWBV (4.34) > ASF (4.08) > sex_male (3.41) > SES_missing (3.15) > SES (2.68) > eTIV (2.34)`.
- `tabular_agent` spot checks on `test.csv`: Row 3 (`True 0.0 -> Pred 0.0`, `P(0.0)=0.6148`, `MMSE=30 (+0.92)`); Row 9 (`True 1.0 -> Pred 1.0`, `P(1.0)=0.5982`, `Age=66 (+0.53), MMSE=21 (+0.39)`).
- `.\.venv\Scripts\python.exe -m pytest -v` → `28 passed, 1 warning in 8.84s` (9 M1 + 8 M2 + 5 M3 + 6 M4).
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\04_tabular_agent.md docs\explanations\04_tabular_agent.pdf` → `8 pages`, `484,378` bytes, verified via `pymupdf`.

**Issues/risks:**
- `val` (`23` subjects, `0` true `CDR=2.0`) showed sensitivity to inverse-frequency weighting (`5` borderline rows spilled into `CDR=2.0`), triggering the `> 0.15` overfitting audit flag against `train`, though `oof_qwk=0.6510` and `test_qwk=0.7670` generalized well.
- `CDR=3.0` has `0` training samples in OASIS-2 (`P(CDR=3.0)=0.0`, flagged in `agent_warnings`).

**PDF:** `docs/explanations/04_tabular_agent.pdf`  
**Next module:** M5 — CV Data Pipeline (`MRI Slice Extraction, Preprocessing & Subject-Level Split`)

---

## Module Report: M5 — CV Data Pipeline (`backend/cv/dataset.py` + `backend/scripts/prepare_cv_data.py`)
**Date:** 2026-12-09  
**Built:**
- Installed and pinned `opencv-python-headless==5.1.0.95` and `nibabel==5.5.0` in `requirements.txt`; added `data/processed/cv/images/` to `.gitignore`.
- Implemented `backend/cv/dataset.py` with `[1%, 99%]` percentile intensity clipping, foreground cropping, aspect-ratio square padding, `224x224` RGB conversion (`preprocess_mri_slice`), 3D NIfTI/Analyze central slice extraction (`extract_central_slices_from_nifti`), anatomically safe train/eval `torchvision` transforms, and PyTorch `MRISliceDataset`.
- Implemented `backend/scripts/prepare_cv_data.py` to scan `data/raw/oasis_mri_2d/`, deduplicate repeat `mpr-*` runs per session, select 10 central slices (`35%–65%` depth) per session, perform deterministic `70/15/15` subject-level stratified splitting (`seed=42`, pairwise zero-overlap assertions), and export `224x224` RGB PNGs + slice manifests + aggregate `cv_split_metadata.json`.
- Added 6 unit tests in `tests/test_cv_data_pipeline.py` and generated `docs/explanations/05_cv_data_pipeline.md` & `.pdf` (4 pages).

**Why (key choices):**
- `1B`: Used Kaggle OASIS-1 2D axial slices (`ninadaithal/imagesoasis`) with parsed `OAS1_XXXX` Subject IDs for strict subject-level anti-leakage hygiene.
- `2A`: Installed `opencv-python-headless==5.1.0.95` + `nibabel==5.5.0` for both 2D PNGs and 3D `.nii/.img` inference support.
- `3A`: `K=10` canonical central slices per session, `[1%, 99%]` clip, square-padded `224x224` RGB PNGs.
- `4A`: Safe `torchvision` rigid/affine + mild brightness/contrast jitter on `train` only.
- `5A`: 4-stage ordinal CDR (`0.0, 0.5, 1.0, 2.0 -> 0..3`) subject-level split (`seed=42`).

**Files created/changed:**
- `.gitignore` (ignore `data/processed/cv/images/`)
- `requirements.txt` (pinned `opencv-python-headless==5.1.0.95`, `nibabel==5.5.0`)
- `backend/cv/__init__.py` & `backend/cv/dataset.py` (new)
- `backend/scripts/prepare_cv_data.py` (new)
- `tests/test_cv_data_pipeline.py` (new)
- `data/processed/cv/` (`train_slices.csv`, `val_slices.csv`, `test_slices.csv`, `images/` gitignored; `cv_split_metadata.json` generated)
- `docs/explanations/05_cv_data_pipeline.md` & `docs/explanations/05_cv_data_pipeline.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m backend.scripts.prepare_cv_data`:
  - Raw scanned: `86,437` images | `1,417` `mpr` runs | `366` sessions | `347` subjects (`0` unmatched, `0` multi-class subjects).
  - Exported `3,660` canonical `224x224x3` RGB PNGs:
    - `train`: `2,530` slices | `253` sessions | `242` subjects (`CDR={'0.0': 1970, '0.5': 400, '1.0': 140, '2.0': 20}`)
    - `val`: `570` slices | `57` sessions | `52` subjects (`CDR={'0.0': 450, '0.5': 90, '1.0': 30}`)
    - `test`: `560` slices | `56` sessions | `53` subjects (`CDR={'0.0': 430, '0.5': 90, '1.0': 40}`)
  - Subject overlap: `train_val=0`, `train_test=0`, `val_test=0`.
- `DataLoader` (`batch_size=16`): `(16, 3, 224, 224)` `torch.float32`, `min=-2.118, max=2.640`, `missing=0` across all 3 splits.
- `.\.venv\Scripts\python.exe -m pytest -v` → `34 passed, 1 warning in 51.02s` (9 M1 + 8 M2 + 5 M3 + 6 M4 + 6 M5).
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\05_cv_data_pipeline.md docs\explanations\05_cv_data_pipeline.pdf` → `4 pages`, `450,429` bytes, verified via `pymupdf`.

**Issues/risks:**
- Extreme class imbalance in OASIS-1 2D: `77.9%` Non Demented (`2,850/3,660`), only `2` subjects (`20` slices) for `CDR=2.0` (both in `train`), and `0` for `CDR=3.0`.
- CV subjects (`OAS1_*`) are disjoint from Tabular subjects (`OAS2_*`), so M7 evaluates multimodal agents as specialist predictors rather than shared-patient late fusion during offline training.

**PDF:** `docs/explanations/05_cv_data_pipeline.pdf`  
**Next module:** M6 — CV Agent (`backend/agents/cv_agent.py` + 2D CNN Transfer Learning)

---

## Module Report: M6 — CV Agent (`model.py` + `train_cv_model.py` + `cv_agent.py`)
**Date:** 2026-12-09  
**Built:**
- Added `data/processed/cv/heatmaps/` to `.gitignore`.
- Implemented `backend/cv/model.py` with `ResNet-18` (`IMAGENET1K_V1` pretrained, `Dropout(0.3)` + 4-class head), `freeze_backbone_for_warmup` / `unfreeze_top_blocks`, and hook-safe pure-PyTorch `generate_gradcam_overlay` (`layer4[-1]`, `COLORMAP_JET`).
- Implemented `backend/scripts/train_cv_model.py` with two-stage transfer learning (3-epoch warmup `lr=1e-3` -> 12-epoch `layer3/layer4/fc` fine-tuning `lr=1e-4`, AdamW + CosineAnnealingLR + AMP `bfloat16`), dampened `1/sqrt(freq)` class weights, session-level `val` QWK early stopping, overfitting audit, and explicit VRAM cleanup exporting `models/cv_cnn/resnet18_cdr.pt` + `cv_model_metadata.json`.
- Implemented `backend/agents/cv_agent.py` supporting 2D images, slice folders, and 3D `.nii/.nii.gz/.img` scans via mean-probability session pooling, Grad-CAM heatmap export, GPU tensor cleanup in `finally:`, and `cv_node(state)` graceful degradation.
- Added 6 unit tests in `tests/test_cv_agent.py` and generated `docs/explanations/06_cv_agent.md` & `.pdf` (7 pages).

**Why (key choices):**
- `1A`: Locked `ResNet-18` backbone (~11.2M params, low VRAM footprint, clear `layer4` Grad-CAM).
- `2A`: Two-stage warmup/fine-tuning with dampened `1/sqrt(freq)` weights (`[0.2368, 0.5254, 0.8881, 2.3497]`).
- `3A`: Mean-probability session pooling + honest CDR-stage structural descriptors.
- `4A`: Pure PyTorch forward/backward hooks + OpenCV `COLORMAP_JET` (zero extra deps).
- `5A`: 2D / slice-dir / 3D NIfTI input support on auto-CUDA with explicit `finally:` cleanup.

**Files created/changed:**
- `.gitignore` (ignore `data/processed/cv/heatmaps/`)
- `backend/cv/model.py` (new)
- `backend/scripts/train_cv_model.py` (new)
- `backend/agents/cv_agent.py` (implemented)
- `tests/test_cv_agent.py` (new)
- `models/cv_cnn/resnet18_cdr.pt` & `cv_model_metadata.json` (gitignored under `models/`)
- `docs/explanations/06_cv_agent.md` & `docs/explanations/06_cv_agent.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m backend.scripts.train_cv_model` (RTX 3060, `6m35s`, best epoch `10`):
  - Training VRAM: `peak_allocated_mb=312.81`, `peak_reserved_mb=360.0` (tightened `finally:` tensor cleanup afterward).
  - `train` (`2,530` slices / `253` sess): `sess_QWK=0.9946`, `Acc=0.9960`, `MacroF1=0.9962` (`slice_QWK=0.9453`).
  - `val` (`570` slices / `57` sess): `sess_QWK=0.5095`, `Acc=0.7895`, `MacroF1=0.4728` (`slice_QWK=0.4062`).
  - `test` (`560` slices / `56` sess): `sess_QWK=0.4253`, `Acc=0.7321`, `MacroF1=0.3662`, `CM=[[39,4,0,0],[6,2,1,0],[1,3,0,0],[0,0,0,0]]` (`slice_QWK=0.4227`).
- Runtime `predict_mri` on RTX 3060:
  - 10-slice session `OAS1_0035_MR1` (True `1.0`): predicted `CDR 0.5` (`confidence=0.6921`), Grad-CAM PNG `(224, 224, 3)`, `55,938` bytes; `peak_allocated_mb=173.89`, `peak_reserved_mb=188.0`.
  - Single slice `OAS1_0035_MR1_s121.png` (after tensor cleanup refinement): `peak_allocated_mb=168.96`, `peak_reserved_mb=184.0`, `post_cleanup_allocated_mb=58.94`.
- `.\.venv\Scripts\python.exe -m pytest -v` → `40 passed, 1 warning in 57.93s` (9 M1 + 8 M2 + 5 M3 + 6 M4 + 6 M5 + 6 M6).
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\06_cv_agent.md docs\explanations\06_cv_agent.pdf` → `7 pages`, `452,516` bytes, verified via `pymupdf`.

**Issues/risks:**
- Pronounced overfitting (`train_sess_QWK=0.9946` vs. `val=0.5095`, `test=0.4253`) due to fine-tuning `layer3+4` on only `242` training subjects (`2` `CDR=2.0` subjects, `0` `CDR=3.0`); `3` of `4` `CDR=1.0` test sessions were predicted as adjacent `CDR=0.5` (`0` exact `CDR=1.0` test hits).

**PDF:** `docs/explanations/06_cv_agent.pdf`  
**Next module:** M7 — Orchestration (`backend/orchestrator/graph.py`)

---

## Module Report: M7 — Orchestration (`backend/orchestrator/graph.py`)
**Date:** 2026-12-09  
**Built:**
- Installed and pinned `langgraph==1.3.0` in `requirements.txt`.
- Implemented `backend/orchestrator/graph.py` (`validator_node` with B+C hybrid auto-infer and input-gated mismatch filtering, strict sequential conditional chain `tabular -> cv -> rag -> report_assembler`, deterministic Markdown `report_assembler_node` with multimodal concordance check & disclaimer, `build_graph`, `run_assessment`, `run_chat_turn`, and CLI).
- Added 6 unit tests in `tests/test_orchestrator.py` and generated `docs/explanations/07_orchestration.md` & `.pdf` (7 pages).

**Why (key choices):**
- `1A`: Installed `langgraph==1.3.0` inside existing `backend/orchestrator/graph.py`.
- `2A`: B+C hybrid validator auto-infers from inputs when `selected_agents` is empty, or gracefully drops/warns on mismatched selections.
- `3A`: Strict sequential `tabular -> cv -> rag` prevents 6 GB VRAM collisions between ResNet-18 and Mistral-7B and enables multimodal RAG synthesis.
- `4A`: Deterministic Markdown report assembler (`0 MB` VRAM, `<5 ms`) with ordinal concordance checking.
- `5A`: Added `run_chat_turn(state, user_message)` preserving Tabular/CV outputs and `agent_warnings` without duplication.

**Files created/changed:**
- `requirements.txt` (pinned `langgraph==1.3.0`)
- `backend/orchestrator/__init__.py` (new)
- `backend/orchestrator/graph.py` (implemented)
- `tests/test_orchestrator.py` (new)
- `docs/explanations/07_orchestration.md` & `docs/explanations/07_orchestration.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m pytest -v` → `46 passed, 1 warning in 67.84s` (9 M1 + 8 M2 + 5 M3 + 6 M4 + 6 M5 + 6 M6 + 6 M7).
- Real multimodal RTX 3060 E2E (`DEMO_MULTIMODAL`, `150.24s`, zero OOM):
  - `agents_to_run=['tabular', 'cv', 'rag']`, `statuses=success/success/success`.
  - Tabular `CDR 1.0` (`0.598`), CV `CDR 0.0` (`0.6656`, Grad-CAM saved at `DEMO_MULTIMODAL_gradcam.png`), concordance flagged 2-stage discordance, RAG synthesized query from both and cited `OBryant_2008` (`0.7995`) + `Franko_Joly_2013` (`0.7821`).
- Real graceful degradation (`DEMO_DEGRADE`, `selected_agents=['tabular', 'cv']` with `mri_path=None`): `agents_to_run=['tabular']`, `tabular=success`, `cv=failed` with mismatch warning.
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\07_orchestration.md docs\explanations\07_orchestration.pdf` → `7 pages`, `419,457` bytes, verified via `pymupdf`.

**Issues/risks:**
- End-to-end multimodal execution takes `~150 s` cold on RTX 3060 because ResNet-18 and 4-bit NF4 Mistral-7B reload/unload cleanly to avoid 6 GB VRAM collisions; M8 FastAPI should account for request timeouts or async execution.
- Long multimodal RAG answers hit `max_new_tokens=384` near the final sentence.

**PDF:** `docs/explanations/07_orchestration.pdf`  
**Next module:** M8 — FastAPI Backend (`backend/api/main.py`)


---

## Module Report: M8 — FastAPI Backend (`backend/api/main.py`)
**Date:** 2026-12-09  
**Built:**
- Installed and pinned `fastapi==0.166.0`, `python-multipart==0.0.34`, and `uvicorn==0.56.0` in `requirements.txt`.
- Implemented `backend/api/__init__.py` and `backend/api/main.py` exposing `GET /health`, `POST /assess` (multipart MRI upload + JSON fields), `POST /assess/json`, `POST /chat/{session_id}`, and `GET /heatmaps/{filename}` via `create_app(...)` and `app`.
- Implemented thread-safe bounded LRU `SessionStore` (`max=50`), process-wide `threading.Lock` serializing GPU inference across concurrent HTTP worker threads, `100 MB` streaming upload limit, compound `.nii.gz` / image extension allowlist, temp file cleanup in `finally:`, configurable `CORS_ORIGINS`, and basename/containment path-traversal guard for `/heatmaps/{filename}`.
- Added 8 unit & integration tests in `tests/test_api.py` and generated `docs/explanations/08_fastapi_backend.md` & `.pdf` (8 pages).

**Why (key choices):**
- `1A`: Installed `fastapi==0.166.0` + `python-multipart==0.0.34` alongside `uvicorn==0.56.0` for multipart browser MRI uploads.
- `2A`: 5-endpoint surface (`/health`, multipart `/assess`, `/assess/json`, `/chat/{session_id}`, `/heatmaps/{filename}`) for M9 Streamlit and CLI/Swagger clients.
- `3A`: Bounded thread-safe in-memory LRU `SessionStore` (`max=50`) with shallow-copy safety and `404` on expired sessions.
- `4A`: Synchronous `def` endpoints + process-wide `threading.Lock` so FastAPI threadpool handles blocking RTX 3060 work serially without starving `/health` or `/heatmaps/*`.
- `5A`: Env-configurable `CORSMiddleware` (`localhost:8501`), strict extension/`100 MB` limits, and `.resolve().is_relative_to()` heatmap traversal defense.

**Files created/changed:**
- `requirements.txt` (pinned `fastapi==0.166.0`, `python-multipart==0.0.34`, `uvicorn==0.56.0`)
- `backend/api/__init__.py` (new)
- `backend/api/main.py` (implemented)
- `tests/test_api.py` (new)
- `docs/explanations/08_fastapi_backend.md` & `docs/explanations/08_fastapi_backend.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m pytest -v` → `54 passed, 1 warning in 100.08s` (8 M8 + 46 prior M1–M7 tests).
- Live `uvicorn` + RTX 3060 HTTP verification via `httpx`:
  - `GET /health` → `200`, `status="ok"`, all 5 artifacts `true`, `NVIDIA GeForce RTX 3060 Laptop GPU`, `active_sessions=0`, `inference_busy=false`.
  - `POST /assess` (`multipart/form-data`, OASIS-2 test row 0 + OASIS-1 test slice 0 PNG, `selected_agents=["tabular", "cv"]`) → `200`, `session_id=1e74465df428486f9f84dcb9fc22958f`, Tabular `CDR 1.0`, CV `conf=0.8863`, `heatmap_url=/heatmaps/LIVE_M8_DEMO_gradcam.png`, `elapsed_seconds=2.445`, discordance flagged.
  - `GET /heatmaps/LIVE_M8_DEMO_gradcam.png` → `200`, `image/png`, `58,775` bytes.
  - `POST /chat/1e74465df428486f9f84dcb9fc22958f` → `200`, `rag_status="success"`, `elapsed_seconds=141.995`, `chat_history` length `2`, cited `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` (`p.3-4`).
  - Post-run `/health`: `active_sessions=1`, `inference_busy=false`, `stray_temp_uploads=0`.
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\08_fastapi_backend.md docs\explanations\08_fastapi_backend.pdf` → `8 pages`, verified via `pymupdf`.

**Issues/risks:**
- In-memory `SessionStore` resets on server restart (acceptable for single-node portfolio use; swappable for SQLite/Redis later if needed).
- Real cold 4-bit Mistral-7B follow-up chat takes `~142 s` on RTX 3060, so M9 Streamlit HTTP client timeouts must be set >= `300 s`.

**PDF:** `docs/explanations/08_fastapi_backend.pdf`  
**Next module:** M9 — Streamlit Frontend (`frontend/app.py`)


---

## Module Report: M9 — Streamlit Frontend (`frontend/app.py` + `frontend/api_client.py`)
**Date:** 2026-12-09  
**Built:**
- Installed and pinned `streamlit==1.68.0` and `plotly==7.2.0` in `requirements.txt`.
- Implemented `frontend/__init__.py` and `frontend/api_client.py` (`MediAssistClient` wrapping `/health`, multipart `/assess`, `/chat/{session_id}`, and `/heatmaps/{filename}` with `300 s` default timeout, `load_sample_presets()` pairing held-out OASIS-2 test rows with OASIS-1 MRI slices, `parse_shap_drivers()`, and interactive Plotly charts `build_cdr_probabilities_figure` + `build_shap_drivers_figure`).
- Implemented `frontend/app.py` as a single-page wide clinical dashboard featuring a persistent medical disclaimer banner, sidebar (`/health` + GPU + artifact readiness, configurable API URL & timeout, agent routing controls, OASIS demo presets), Tab 1 (cognitive inputs + MRI upload/preview + run button with `is_running` guard), Tab 2 (KPIs, multimodal concordance warnings, Plotly charts, side-by-side MRI & Grad-CAM PNG, retrieved RAG citations, downloadable Markdown report), and Tab 3 (session-scoped follow-up RAG chat).
- Added 6 automated unit/UI tests in `tests/test_frontend.py` and generated `docs/explanations/09_streamlit_frontend.md` & `.pdf` (7 pages).

**Why (key choices):**
- `1B`: `streamlit==1.68.0` + `plotly==7.2.0` for interactive CDR probability and diverging TreeSHAP hover charts.
- `2A`: Single-page sidebar + 3 tabs keeping `st.session_state` (`session_id`, assessment results, chat history) unified.
- `3A`: Held-out OASIS test preset loader paired with existing MRI slices plus full manual entry.
- `4A`: `300 s` configurable timeout (`API_TIMEOUT_SECONDS`), RAG cold-latency notice, and double-submit lock.
- `5A`: Decoupled `frontend/api_client.py` + `MockTransport` unit tests + Streamlit `AppTest` + live dual-server startup check.

**Files created/changed:**
- `requirements.txt` (pinned `plotly==7.2.0`, `streamlit==1.68.0`)
- `frontend/__init__.py` (new)
- `frontend/api_client.py` (new)
- `frontend/app.py` (implemented)
- `tests/test_frontend.py` (new)
- `docs/explanations/09_streamlit_frontend.md` & `docs/explanations/09_streamlit_frontend.pdf` (new)

**Verification:**
- `.\.venv\Scripts\python.exe -m pytest -v` → `60 passed, 1 warning in 99.68s` (6 M9 + 54 prior M1–M8 tests).
- Live dual-server verification (`uvicorn :8000` + `streamlit :8501`):
  - `GET http://127.0.0.1:8501/_stcore/health` → `200 (ok)`, `GET /` → `200` (`7,863` HTML bytes).
  - `MediAssistClient.get_health()` → `status="ok"`, `NVIDIA GeForce RTX 3060 Laptop GPU`.
  - Loaded preset `CDR 0.0 — Tabular: OAS2_0008_MR1 | MRI: OAS1_0002_MR1_s131.png` (`48,876` bytes), ran live multipart `POST /assess` (`tabular`, `cv`) → `session_id=16f7983a379542a69558a99e37e75e97`, `predicted_cdr=0.0`, `cv_confidence=0.9217`, `heatmap_bytes=63,362`, `elapsed_seconds=2.911`, 5 CDR bars & 5 TreeSHAP drivers rendered cleanly.
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\09_streamlit_frontend.md docs\explanations\09_streamlit_frontend.pdf` → `7 pages`, verified via `pymupdf`.

**Issues/risks:**
- FastAPI (`8000`) and Streamlit (`8501`) currently launch via two separate local terminal commands; M10 (`docker-compose.yml`) will orchestrate them cleanly with `MEDIASSIST_API_URL=http://backend:8000`.

**PDF:** `docs/explanations/09_streamlit_frontend.pdf`  
**Next module:** M10 — Docker & Deployment (`Dockerfile`, `docker-compose.yml`)


---

## Module Report: M10 — Docker & Deployment (`docker/Dockerfile` + `docker/docker-compose.yml`)
**Date:** 2026-12-09  
**Built:**
- Created `.dockerignore` excluding `.git`, `.venv/`, `.env`, `*.env`, `models/`, `data/`, `docs/`, `notebooks/`, `tests/`, and `MEDIASSIST_AGENT_PROMPT.md` from Docker build context.
- Created `.env.example` documenting all runtime environment variables (`HF_TOKEN`, LLM quantization, BGE embeddings, ChromaDB, CORS, `MEDIASSIST_API_URL`, `API_TIMEOUT_SECONDS`) with safe placeholder defaults.
- Implemented multi-target `docker/Dockerfile` on `python:3.12-slim` with non-root `appuser` (`base`, `backend` with CUDA PyTorch wheels + FastAPI/Uvicorn + healthcheck, and lightweight `frontend` with Streamlit/Plotly/httpx/pandas/pillow + healthcheck).
- Implemented `docker/docker-compose.yml` (`mediassist-backend` on `8000` with NVIDIA GPU reservation, `:ro` mounts for `models/` & `data/vectorstore/`, `:rw` `data/processed/`, named `hf_cache`, and `mediassist-frontend` on `8501` waiting on `service_healthy` + `http://backend:8000`) plus `docker/docker-compose.cpu.yml` (`!reset []` GPU override for CPU-only hosts).
- Created portfolio-grade root `README.md`, added 5 container/config tests in `tests/test_docker_config.py`, and generated `docs/explanations/10_docker_deployment.md` & `.pdf` (7 pages).

**Why (key choices):**
- `1A`: Multi-target Dockerfile (`backend` + lightweight `frontend`) avoids duplicating PyTorch/CUDA into the Streamlit container.
- `2A`: `python:3.12-slim` + PyTorch CUDA wheels + NVIDIA reservation (plus clean CPU override) keeps `.venv` Python 3.12 parity without multi-GB CUDA OS bloat.
- `3A`: Host bind mounts (`models/`, `data/vectorstore/`, `data/processed/`) + named `hf_cache` + `.dockerignore` protect weights, patient files, and `.env` secrets.
- `4A` (Live Container Update): Switched `4B` -> `4A` after Docker Desktop (`29.10.1`) started. Fixed `requirements.txt` (`python-dotenv==1.2.3` UTF-8), added BuildKit pip cache + `gcc`/`libc6-dev` for Linux Triton CUDA JIT in `docker/Dockerfile`, switched `data/vectorstore` mount to `:rw` for ChromaDB WAL, added `_build_contextual_chat_query` in `backend/orchestrator/graph.py`, and fixed chat container ordering in `frontend/app.py`.
- `5A`: Complete root `README.md` + `.env.example` documenting verified metrics, limitations, and dual quickstarts.

**Files created/changed (including live-container fixes):**
- `requirements.txt` (`python-dotenv==1.2.3` UTF-8)
- `backend/orchestrator/graph.py` & `tests/test_orchestrator.py` (`_build_contextual_chat_query`)
- `frontend/app.py` (`messages_container` ordering & RAG warning surfacing)
- `docker/Dockerfile` & `docker/docker-compose.yml` & `tests/test_docker_config.py`
- `docs/explanations/10_docker_deployment.md` & `docs/explanations/10_docker_deployment.pdf` (8 pages)

**Verification (Final Live Container + Full Pytest):**
- `docker compose -f docker/docker-compose.yml up -d --build` → `docker-backend` (`10.6 GB`) and `docker-frontend` (`887 MB`) both `Up (healthy)`; cross-container DNS `http://backend:8000/health` → `200 ok NVIDIA GeForce RTX 3060 Laptop GPU`.
- Containerized `POST /assess` (`tabular` + `cv`, `OAS2_0008_MR1`) → `predicted_cdr=0.0`, `confidence=0.9217`, Grad-CAM `63,362` bytes in `3.071 s`.
- Containerized multi-turn `POST /chat` on RTX 3060 → `"can this be treated?"` (`rag_status=success`, `120.634 s`, 4 cited chunks) & `"what kind"` (`rag_status=success`, `126.828 s`, `history_len=4`, 4 cited chunks).
- `.\.venv\Scripts\python.exe -m pytest -v` → `65 passed, 1 warning in 44.18s`.
- `.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\10_docker_deployment.md docs\explanations\10_docker_deployment.pdf` → re-rendered & verified via `pymupdf`.

**PDF:** `docs/explanations/10_docker_deployment.pdf`  
**Next module:** All planned modules (M1–M10) complete & live-container verified!
