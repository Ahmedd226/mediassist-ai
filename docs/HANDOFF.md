# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 4 — Agent Building (`M1` complete, ready for `M2` upon Ahmed's approval)  
**Environment:** Windows, `.venv` Python 3.12.10 (`torch==2.13.0+cu132`, CUDA verified on RTX 3060 6 GB VRAM)

---

## Finalized / Locked Files (Do Not Alter Without Approval)
- `backend/core/state.py` — `MedicalAssistantState`, `AgentStatus`, `RetrievedChunk`, `TabularOutput`, `CVOutput`, `create_initial_state()`
- `backend/core/config.py` — frozen `Settings` dataclass + `settings` singleton

## Completed Modules
- **M1 — RAG Ingestion:**
  - `backend/scripts/ingest_literature.py` (tested, verified, idempotent)
  - `tests/test_ingest_literature.py` (`9 passed`)
  - `data/raw/literature/` populated with the 3 locked OA papers:
    - `AAN_2018_MCI_Guideline_PMC5772157.pdf` (29 chunks)
    - `Franko_Joly_2013_Hippocampal_Atrophy_PLOSONE.pdf` (27 chunks)
    - `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` (18 chunks; post-ref Tables 1–3 on p7–p11 preserved)
  - `data/vectorstore/` ChromaDB collection `medical_literature` (`hnsw:space=cosine`, `74` chunks, `384`-dim `BAAI/bge-small-en-v1.5`)
  - `docs/render_pdf.py` (reusable Markdown → HTML → Chrome/Edge PDF utility)
  - `docs/explanations/01_rag_ingestion.md` & `docs/explanations/01_rag_ingestion.pdf` (8 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, ~4.2 GB VRAM)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim, ~130 MB model weights; 368.19 MB peak allocated during M1 CUDA batch encode, 8.12 MB post-cleanup)
- **Tabular:** XGBoost (plain CDR classification; optional ordinal upgrade later), metric QWK, subject-level split
- **CV:** 2D slice-based transfer learning (backbone **still open** — Ahmed to decide in M6)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018 (Jack et al. 2018 dropped over licensing)
- **Chunking:** `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph, B+C hybrid routing, graceful degradation

### Ahmed's M1 Decisions (`1A–7A`)
- **1A:** Literature stored in `data/raw/literature/`
- **2A:** Open-access PDF download with manual browser fallback when PMC served reCAPTCHA
- **3A:** `pymupdf==2.2` + `chromadb==1.5.9` + `pytest==9.2.0` (pinned in `requirements.txt`)
- **4A:** Custom BGE-tokenizer-aware sentence/paragraph chunker (`token_count <= 400` strictly enforced)
- **5A:** Targeted academic cleaning + auditable section-bounded `References` trim (retaining post-ref `Figure N` / `Table N` pages)
- **6A:** Deterministic SHA-256 `upsert` + `--reset` CLI flag
- **7A:** Explanation PDF pipeline via `markdown-it-py` + `Pygments` → HTML → headless Chrome/Edge (`docs/render_pdf.py`)

## Open Items & Pending Decisions
- **Git commit:** Uncommitted M1 files + `requirements.txt` + `.gitignore` changes await Ahmed's explicit approval before any `git commit`.
- **M2 (Immediate Next):** Open decisions to present when Ahmed starts M2 (retrieval `top_k`, cosine similarity low-confidence threshold, Mistral-7B prompt/citation format, lazy/sequential VRAM unload strategy between BGE and Mistral-7B, caching/HF local check).
- **M3 / M5:** OASIS-2 Longitudinal dataset acquisition from Kaggle.
- **M6:** 2D CNN backbone selection for MRI slices.

## Immediate Next Step
Wait for Ahmed to review [01_rag_ingestion.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/01_rag_ingestion.pdf) and explicitly approve starting **Module M2: RAG Node (`backend/agents/rag_agent.py`)**.
