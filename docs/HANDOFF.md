# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 7 Next (`M9` Streamlit Frontend complete and verified; ready to commit M9 locally and start **M10 — Docker & Deployment** upon Ahmed's approval)  
**Environment:** Windows, `.venv` Python 3.12.10 (`torch==2.13.0+cu132`, CUDA verified on NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM)

---

## Finalized / Locked Files (Do Not Alter Without Approval)
- `backend/core/state.py` — `MedicalAssistantState` (includes approved M2 `query: str | None`), `AgentStatus`, `RetrievedChunk`, `RAGOutput`, `TabularOutput`, `CVOutput`, `create_initial_state()`
- `backend/core/config.py` — frozen `Settings` dataclass + `settings` singleton

## Completed Modules
- **M1 — RAG Ingestion:** (committed `508992a`) `ingest_literature.py`, `data/vectorstore/` (`74` chunks), `01_rag_ingestion.pdf`
- **M2 — RAG Node:** (committed `582a037`) `rag_agent.py` (4-bit NF4 `Mistral-7B-Instruct-v0.3`), `02_rag_node.pdf`
- **M3 — Tabular Data Pipeline:** (committed `ab003c1`) `prepare_tabular_data.py` (`263/57/53` rows, `104/23/23` OASIS-2 subjects), `03_tabular_pipeline.pdf`
- **M4 — Tabular Agent:** (committed `e73ed42`) `train_tabular_model.py`, `tabular_agent.py` (`test_qwk=0.7670`), `04_tabular_agent.pdf`
- **M5 — CV Data Pipeline:** (committed `a8d33fe`) `backend/cv/dataset.py`, `prepare_cv_data.py` (`2,530/570/560` slices, `242/52/53` OASIS-1 subjects), `05_cv_data_pipeline.pdf`
- **M6 — CV Agent:** (committed `e5657cc`) `backend/cv/model.py`, `train_cv_model.py`, `cv_agent.py` (`ResNet-18`, Grad-CAM), `06_cv_agent.pdf`
- **M7 — Orchestration:** (committed `b6ff9e1`) `backend/orchestrator/graph.py` (`langgraph==1.3.0`), `tests/test_orchestrator.py` (`6 passed`), `07_orchestration.pdf` (7 pages)
- **M8 — FastAPI Backend:** (committed `03bd3f2`) `backend/api/main.py` (`fastapi==0.166.0`, `python-multipart==0.0.34`, `uvicorn==0.56.0`), `tests/test_api.py` (`8 passed`), `08_fastapi_backend.pdf` (8 pages)
- **M9 — Streamlit Frontend:** (uncommitted locally, awaiting commit approval)
  - `requirements.txt` (`plotly==7.2.0`, `streamlit==1.68.0`)
  - `frontend/__init__.py`, `frontend/api_client.py` (`MediAssistClient`, OASIS test preset loader, Plotly CDR probability & TreeSHAP charts), `frontend/app.py` (sidebar + 3 tabs + persistent disclaimer)
  - `tests/test_frontend.py` (`6 passed`; full suite `60 passed`; live FastAPI :8000 + Streamlit :8501 dual-server check verified)
  - `docs/explanations/09_streamlit_frontend.md` & `docs/explanations/09_streamlit_frontend.pdf` (7 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, `bfloat16` compute, `double_quant=True`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim; CPU at query time = `0 MB` VRAM)
- **Tabular:** XGBoost (`multi:softprob` + balanced `sample_weight`, `max_depth=2, eta=0.05, num_boost_round=60`, native TreeSHAP), QWK metric
- **CV:** `ResNet-18` 2D slice-based transfer learning (`IMAGENET1K_V1`, `layer4[-1]` Grad-CAM)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018; `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph (`1.3.0`), B+C hybrid validation, strict sequential chain, deterministic report + concordance check, `run_chat_turn`
- **Backend API:** FastAPI (`0.166.0`) + Uvicorn (`0.56.0`), multipart/JSON `/assess`, `/chat/{session_id}`, `/heatmaps/{filename}`, `/health`, LRU in-memory sessions (`max=50`), `threading.Lock` GPU serialization
- **Frontend UI:** Streamlit (`1.68.0`) + Plotly (`7.2.0`), single-page sidebar + 3 tabs, OASIS test presets, `300 s` default RAG timeout, persistent disclaimer

### Ahmed's M1–M9 Decisions
- **M1–M8:** Logged in prior entries.
- **M9 (`1B, 2A, 3A, 4A, 5A`):** `streamlit==1.68.0` + `plotly==7.2.0`, single-page sidebar + 3 tabs (`Assessment`, `Clinical Report & Explainability`, `Follow-Up Literature Chat`), OASIS test preset loader, `300 s` configurable timeout (`API_TIMEOUT_SECONDS`) + wait notice, split `api_client.py` + `app.py` + `MockTransport`/`AppTest`/live dual-server tests.

## Open Items & Pending Decisions
- **Git commit:** M9 files (`requirements.txt`, `frontend/`, `tests/test_frontend.py`, `docs/`) await Ahmed's approval to commit locally.
- **M10 (Immediate Next — Final Module):** Docker & Deployment (`Dockerfile`, `docker-compose.yml`, `.dockerignore`, GPU passthrough vs CPU/hybrid Docker base image, volume mounts for `models/` + `data/`, HuggingFace cache mounting, README runbook).

## Immediate Next Step
Wait for Ahmed to review [09_streamlit_frontend.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/09_streamlit_frontend.pdf) and explicitly approve committing M9 locally and starting **Module M10: Docker & Deployment**.
