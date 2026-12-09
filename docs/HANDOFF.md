# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 4 — Agent Building (`M1–M5` complete; ready for `M6` upon Ahmed's approval)  
**Environment:** Windows, `.venv` Python 3.12.10 (`torch==2.13.0+cu132`, CUDA verified on NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM)

---

## Finalized / Locked Files (Do Not Alter Without Approval)
- `backend/core/state.py` — `MedicalAssistantState` (includes approved M2 `query: str | None`), `AgentStatus`, `RetrievedChunk`, `TabularOutput`, `CVOutput`, `create_initial_state()`
- `backend/core/config.py` — frozen `Settings` dataclass + `settings` singleton

## Completed Modules
- **M1 — RAG Ingestion:** (committed `508992a`) `ingest_literature.py`, `data/vectorstore/` (74 chunks), `01_rag_ingestion.pdf`
- **M2 — RAG Node:** (committed `582a037`) `rag_agent.py` (4-bit NF4 `Mistral-7B-Instruct-v0.3`), `02_rag_node.pdf`
- **M3 — Tabular Data Pipeline:** (committed `ab003c1`) `prepare_tabular_data.py` (`263/57/53` rows, `104/23/23` OASIS-2 subjects), `03_tabular_pipeline.pdf`
- **M4 — Tabular Agent:** (committed `e73ed42`) `train_tabular_model.py`, `tabular_agent.py` (`test_qwk=0.7670`), `04_tabular_agent.pdf`
- **M5 — CV Data Pipeline:** (uncommitted locally, awaiting commit approval)
  - `backend/cv/__init__.py`, `backend/cv/dataset.py` (`preprocess_mri_slice`, `extract_central_slices_from_nifti`, `MRISliceDataset`, `get_train_transforms`, `get_eval_transforms`)
  - `backend/scripts/prepare_cv_data.py`, `tests/test_cv_data_pipeline.py` (`6 passed`; total suite `34 passed`)
  - `data/processed/cv/` (`train` 2,530 / `val` 570 / `test` 560 slices; `242/52/53` disjoint `OAS1_*` subjects; `cv_split_metadata.json`)
  - `docs/explanations/05_cv_data_pipeline.md` & `docs/explanations/05_cv_data_pipeline.pdf` (4 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, `bfloat16` compute, `double_quant=True`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim; CPU at query time = 0 MB VRAM)
- **Tabular:** XGBoost (`multi:softprob` + balanced `sample_weight`, `max_depth=2, eta=0.05, num_boost_round=60`, native TreeSHAP), QWK metric
- **CV:** 2D slice-based transfer learning (backbone **still open** — Ahmed to decide at M6 start)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018; `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph, B+C hybrid routing, graceful degradation

### Ahmed's M1–M5 Decisions
- **M1 (`1A–7A`)**, **M2 (`1B, 2A, 3A, 4B, 5A`)**, **M3 (`1A, 2A, 3A, 4B, 5A`)**, **M4 (`1A, 2A, 3A, 4A, 5A`)** (logged in prior entries).
- **M5 (`1B, 2A, 3A, 4A, 5A`):** Kaggle OASIS-1 2D axial slices (`data/raw/oasis_mri_2d/`), `opencv-python-headless==5.1.0.95` + `nibabel==5.5.0`, `K=10` deduplicated central slices (`35%–65%`) with `[1%, 99%]` clip & square-padded `224x224` RGB PNGs, anatomically safe `torchvision` augmentations on `train` only, 4-stage ordinal CDR (`0..3`) subject-level `70/15/15` split (`seed=42`).

## Open Items & Pending Decisions
- **Git commit:** M5 files (`.gitignore`, `requirements.txt`, `backend/cv/`, `backend/scripts/prepare_cv_data.py`, `data/processed/cv/cv_split_metadata.json`, `tests/test_cv_data_pipeline.py`, `docs/`) await Ahmed's approval to commit.
- **M6 (Immediate Next):** Open decisions for Ahmed at M6 kickoff — **2D CNN backbone choice** (`ResNet-18` vs. `EfficientNet-B0` vs. `DenseNet-121`), class-imbalance loss (`CrossEntropyLoss` with class weights / focal loss), session-level slice aggregation (`mean` vs. `max` probabilities), Grad-CAM heatmap generation (`CVOutput.heatmap_path`), and RTX 3060 training hyperparameters + VRAM cleanup.

## Immediate Next Step
Wait for Ahmed to review [05_cv_data_pipeline.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/05_cv_data_pipeline.pdf) and explicitly approve committing M5 (if desired) and starting **Module M6: CV Agent (`backend/agents/cv_agent.py`)**.
