# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 4 — Agent Building (`M1` and `M2` complete; ready for `M3` upon Ahmed's approval)  
**Environment:** Windows, `.venv` Python 3.12.10 (`torch==2.13.0+cu132`, CUDA verified on NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM, `bf16` supported)

---

## Finalized / Locked Files (Do Not Alter Without Approval)
- `backend/core/state.py` — `MedicalAssistantState` (includes approved M2 `query: str | None`), `AgentStatus`, `RetrievedChunk`, `TabularOutput`, `CVOutput`, `create_initial_state()`
- `backend/core/config.py` — frozen `Settings` dataclass + `settings` singleton

## Completed Modules
- **M1 — RAG Ingestion:** (committed locally as `508992a`)
  - `backend/scripts/ingest_literature.py`, `tests/test_ingest_literature.py` (`9 passed`)
  - `data/raw/literature/` (3 locked OA papers) & `data/vectorstore/` (`medical_literature`, 74 chunks)
  - `docs/render_pdf.py`, `docs/explanations/01_rag_ingestion.md` & `.pdf` (8 pages)
- **M2 — RAG Node:** (uncommitted locally, awaiting commit approval)
  - `backend/agents/rag_agent.py` (3-tier query resolver, CPU BGE embedder, ChromaDB retrieval `top_k=4`/`threshold=0.55`, 4-bit NF4 `Mistral-7B-Instruct-v0.3` on CUDA with `sdpa` + `finally:` cleanup, grounded citations + disclaimer, `rag_node` graceful degradation)
  - `tests/test_rag_agent.py` (`8 passed`; total suite `17 passed`)
  - `models/Mistral-7B-Instruct-v0.3/` (14.5 GB sharded safetensors + tokenizer, gitignored)
  - `docs/explanations/02_rag_node.md` & `docs/explanations/02_rag_node.pdf` (5 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, `bfloat16` compute, `double_quant=True`; 4,906–5,636 MB peak allocated / 4,986–5,728 MB peak reserved during M2 runs; 8.14 MB post-cleanup)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim; CPU at query time = 0 MB VRAM)
- **Tabular:** XGBoost (plain CDR classification; optional ordinal upgrade later), metric QWK, subject-level split
- **CV:** 2D slice-based transfer learning (backbone **still open** — Ahmed to decide in M6)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018
- **Chunking:** `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph, B+C hybrid routing, graceful degradation

### Ahmed's M1 Decisions (`1A–7A`)
- `1A`: `data/raw/literature/` | `2A`: OA download + manual fallback | `3A`: `pymupdf` + `chromadb` + `pytest` | `4A`: BGE-tokenizer sentence chunker | `5A`: Section-bounded `References` trim | `6A`: SHA-256 upsert + `--reset` | `7A`: `markdown-it-py` + `Pygments` + headless Chrome/Edge PDF.

### Ahmed's M2 Decisions (`1B, 2A, 3A, 4B, 5A`)
- **1B:** Added optional `query: str | None` to `backend/core/state.py` (`create_initial_state` backward-compatible).
- **2A:** Downloaded `Mistral-7B-Instruct-v0.3` (sharded safetensors) into `models/Mistral-7B-Instruct-v0.3/` on `D:`.
- **3A:** `top_k=4`, `similarity_threshold=0.55` (skip LLM + warn if 0 chunks pass).
- **4B:** CPU-side BGE query embedding (`0 MB` VRAM) + CUDA reserved exclusively for 4-bit NF4 Mistral-7B.
- **5A:** Strictly grounded prompt with inline `[Source: <filename>, p.<pages>]` citations, mandatory portfolio disclaimer, deterministic greedy decoding (`do_sample=False`, `max_new_tokens=384`).

## Open Items & Pending Decisions
- **Git commit:** M2 files (`backend/core/state.py`, `backend/agents/`, `tests/test_rag_agent.py`, `docs/`) await Ahmed's approval to commit.
- **Optional M1 table-chunk polish:** Split multi-page numeric tables on `\n\n` instead of uncased BGE token-window decode if cleaner table citations are desired later.
- **M3 (Immediate Next):** OASIS-2 Longitudinal CSV acquisition, missing-value imputation/cleaning choices, longitudinal feature engineering, and reproducible subject-level train/val/test split.
- **M6:** 2D CNN backbone selection for MRI slices.

## Immediate Next Step
Wait for Ahmed to review [02_rag_node.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/02_rag_node.pdf) and explicitly approve committing M2 (if desired) and starting **Module M3: Tabular Data Pipeline**.
