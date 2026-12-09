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
