# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 4 — Agent Building (`M1`, `M2`, `M3` complete; ready for `M4` upon Ahmed's approval)  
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
- **M3 — Tabular Data Pipeline:** (uncommitted locally, awaiting commit approval)
  - `backend/scripts/prepare_tabular_data.py`, `tests/test_prepare_tabular_data.py` (`5 passed`; total suite `22 passed`)
  - `data/processed/tabular/` (`train.csv` 263 rows / 104 subj, `val.csv` 57 rows / 23 subj, `test.csv` 53 rows / 23 subj; `imputation_stats.json`, `split_metadata.json`)
  - `docs/explanations/03_tabular_pipeline.md` & `docs/explanations/03_tabular_pipeline.pdf` (4 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, `bfloat16` compute, `double_quant=True`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim; CPU at query time = 0 MB VRAM)
- **Tabular:** XGBoost (plain CDR classification; optional ordinal upgrade later), metric QWK, subject-level split
- **CV:** 2D slice-based transfer learning (backbone **still open** — Ahmed to decide in M6)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018; `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph, B+C hybrid routing, graceful degradation

### Ahmed's M1–M3 Decisions
- **M1 (`1A–7A`):** `data/raw/literature/`, OA download + manual fallback, `pymupdf` + `chromadb` + `pytest`, BGE-tokenizer sentence chunker, section-bounded `References` trim, SHA-256 upsert + `--reset`, Chrome/Edge PDF rendering.
- **M2 (`1B, 2A, 3A, 4B, 5A`):** Optional `query` in `state.py`, local `models/Mistral-7B-Instruct-v0.3/`, `top_k=4` & `0.55` threshold, CPU BGE + GPU NF4 Mistral, strict grounded inline citations + disclaimer + greedy decoding.
- **M3 (`1A, 2A, 3A, 4B, 5A`):** OASIS-2 CSV at `data/raw/oasis2/oasis_longitudinal.csv`, `pandas==3.1.2` + CSV/JSON, `70/15/15` subject-level stratified split (`seed=42`), train-only median imputation + `SES_missing`, 9 single-visit features (dropping `Group`, `Hand`, `Visit`, `MR Delay`).

## Open Items & Pending Decisions
- **Git commit:** M3 files (`requirements.txt`, `backend/scripts/prepare_tabular_data.py`, `tests/test_prepare_tabular_data.py`, `data/processed/tabular/*.json`, `docs/`) await Ahmed's approval to commit.
- **M4 (Immediate Next):** Installing `xgboost` (plus `imbalanced-learn` or class weights if chosen), XGBoost objective (`multi:softprob` vs. ordinal/sample-weighted), hyperparameter/early-stopping/threshold tuning protocol on `val`, and 5-class probability padding for absent `CDR=3.0` (`CDR=2.0` rarity).
- **M5:** OASIS-2 MRI download + 2D slice extraction.
- **M6:** 2D CNN backbone selection for MRI slices.

## Immediate Next Step
Wait for Ahmed to review [03_tabular_pipeline.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/03_tabular_pipeline.pdf) and explicitly approve committing M3 (if desired) and starting **Module M4: Tabular Agent (`backend/agents/tabular_agent.py`)**.
