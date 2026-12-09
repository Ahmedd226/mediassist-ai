# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 4 — Agent Building (`M1`, `M2`, `M3`, `M4` complete; ready for `M5` upon Ahmed's approval)  
**Environment:** Windows, `.venv` Python 3.12.10 (`torch==2.13.0+cu132`, CUDA verified on NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM)

---

## Finalized / Locked Files (Do Not Alter Without Approval)
- `backend/core/state.py` — `MedicalAssistantState` (includes approved M2 `query: str | None`), `AgentStatus`, `RetrievedChunk`, `TabularOutput`, `CVOutput`, `create_initial_state()`
- `backend/core/config.py` — frozen `Settings` dataclass + `settings` singleton

## Completed Modules
- **M1 — RAG Ingestion:** (committed `508992a`)
  - `backend/scripts/ingest_literature.py`, `tests/test_ingest_literature.py` (`9 passed`), `data/vectorstore/` (`medical_literature`, 74 chunks), `docs/explanations/01_rag_ingestion.pdf`
- **M2 — RAG Node:** (committed `582a037`)
  - `backend/agents/rag_agent.py`, `tests/test_rag_agent.py` (`8 passed`), `models/Mistral-7B-Instruct-v0.3/`, `docs/explanations/02_rag_node.pdf`
- **M3 — Tabular Data Pipeline:** (committed `ab003c1`)
  - `backend/scripts/prepare_tabular_data.py`, `tests/test_prepare_tabular_data.py` (`5 passed`), `data/processed/tabular/` (`train` 263 / `val` 57 / `test` 53 rows; `104/23/23` disjoint subjects), `docs/explanations/03_tabular_pipeline.pdf`
- **M4 — Tabular Agent:** (uncommitted locally, awaiting commit approval)
  - `backend/scripts/train_tabular_model.py`, `backend/agents/tabular_agent.py`, `tests/test_tabular_agent.py` (`6 passed`; total suite `28 passed`)
  - `models/tabular_xgb/xgb_cdr_model.json` & `model_metadata.json` (`oof_qwk=0.6510`, `val_qwk=0.5331`, `test_qwk=0.7670`, `test_acc=0.7547`, CPU `0 MB` VRAM)
  - `docs/explanations/04_tabular_agent.md` & `docs/explanations/04_tabular_agent.pdf` (8 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, `bfloat16` compute, `double_quant=True`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim; CPU at query time = 0 MB VRAM)
- **Tabular:** XGBoost (`multi:softprob` + balanced `sample_weight`, `max_depth=2, eta=0.05, num_boost_round=60`, native TreeSHAP), metric QWK, subject-level split
- **CV:** 2D slice-based transfer learning (backbone **still open** — Ahmed to decide in M6)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018; `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph, B+C hybrid routing, graceful degradation

### Ahmed's M1–M4 Decisions
- **M1 (`1A–7A`):** `data/raw/literature/`, OA download + manual fallback, `pymupdf` + `chromadb` + `pytest`, BGE-tokenizer sentence chunker, section-bounded `References` trim, SHA-256 upsert + `--reset`, Chrome/Edge PDF rendering.
- **M2 (`1B, 2A, 3A, 4B, 5A`):** Optional `query` in `state.py`, local `models/Mistral-7B-Instruct-v0.3/`, `top_k=4` & `0.55` threshold, CPU BGE + GPU NF4 Mistral, strict grounded inline citations + disclaimer + greedy decoding.
- **M3 (`1A, 2A, 3A, 4B, 5A`):** OASIS-2 CSV at `data/raw/oasis2/oasis_longitudinal.csv`, `pandas==3.1.2` + CSV/JSON, `70/15/15` subject-level stratified split (`seed=42`), train-only median imputation + `SES_missing`, 9 single-visit features (dropping `Group`, `Hand`, `Visit`, `MR Delay`).
- **M4 (`1A, 2A, 3A, 4A, 5A`):** `xgboost==3.4.1` + native C++ TreeSHAP (`pred_contribs=True`), empirical unweighted vs. balanced comparison via 5-fold `StratifiedGroupKFold` CV + 5-stage probability padding, separate `train_tabular_model.py` (JSON artifact) & `tabular_agent.py`, flexible case-insensitive normalization + M3 median imputation fallback with warnings.

## Open Items & Pending Decisions
- **Git commit:** M4 files (`requirements.txt`, `backend/scripts/train_tabular_model.py`, `backend/agents/tabular_agent.py`, `tests/test_tabular_agent.py`, `docs/`) await Ahmed's approval to commit.
- **M5 (Immediate Next):** OASIS-2 MRI neuroimaging dataset acquisition/format, aligning splits strictly with M3's `train/val/test` `Subject ID`s, 2D slice selection/extraction (axial/coronal/sagittal, NIfTI/Analyze/IMG/PNG handling), preprocessing & augmentation pipeline.
- **M6:** 2D CNN backbone selection for MRI slices (`ResNet` / `EfficientNet` / `DenseNet`, etc.).

## Immediate Next Step
Wait for Ahmed to review [04_tabular_agent.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/04_tabular_agent.pdf) and explicitly approve committing M4 (if desired) and starting **Module M5: CV Data Pipeline**.
