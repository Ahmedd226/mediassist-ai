# MediAssist AI — Project Handoff

**Last Updated:** 2026-12-09  
**Current Phase:** Phase 4 complete (`M1–M6`: RAG, Tabular, and CV agents all built & verified); ready for **Phase 5 — Orchestration (`M7`)** upon Ahmed's approval  
**Environment:** Windows, `.venv` Python 3.12.10 (`torch==2.13.0+cu132`, CUDA verified on NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM)

---

## Finalized / Locked Files (Do Not Alter Without Approval)
- `backend/core/state.py` — `MedicalAssistantState` (includes approved M2 `query: str | None`), `AgentStatus`, `RetrievedChunk`, `TabularOutput`, `CVOutput`, `create_initial_state()`
- `backend/core/config.py` — frozen `Settings` dataclass + `settings` singleton

## Completed Modules
- **M1 — RAG Ingestion:** (committed `508992a`) `ingest_literature.py`, `data/vectorstore/` (`74` chunks), `01_rag_ingestion.pdf`
- **M2 — RAG Node:** (committed `582a037`) `rag_agent.py` (4-bit NF4 `Mistral-7B-Instruct-v0.3`), `02_rag_node.pdf`
- **M3 — Tabular Data Pipeline:** (committed `ab003c1`) `prepare_tabular_data.py` (`263/57/53` rows, `104/23/23` OASIS-2 subjects), `03_tabular_pipeline.pdf`
- **M4 — Tabular Agent:** (committed `e73ed42`) `train_tabular_model.py`, `tabular_agent.py` (`test_qwk=0.7670`), `04_tabular_agent.pdf`
- **M5 — CV Data Pipeline:** (committed `a8d33fe`) `backend/cv/dataset.py`, `prepare_cv_data.py` (`2,530/570/560` slices, `242/52/53` OASIS-1 subjects), `05_cv_data_pipeline.pdf`
- **M6 — CV Agent:** (uncommitted locally, awaiting commit approval)
  - `backend/cv/model.py` (`ResNet-18` + pure-PyTorch `layer4[-1]` Grad-CAM), `backend/scripts/train_cv_model.py`, `backend/agents/cv_agent.py` (`cv_node`)
  - `models/cv_cnn/resnet18_cdr.pt` & `cv_model_metadata.json` (`val_sess_QWK=0.5095`, `test_sess_QWK=0.4253`, `test_acc=0.7321`)
  - `tests/test_cv_agent.py` (`6 passed`; total suite `40 passed`)
  - `docs/explanations/06_cv_agent.md` & `docs/explanations/06_cv_agent.pdf` (7 pages)

## Decisions Log
### Locked Architecture & Model Decisions
- **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4, `bfloat16` compute, `double_quant=True`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim; CPU at query time = `0 MB` VRAM)
- **Tabular:** XGBoost (`multi:softprob` + balanced `sample_weight`, `max_depth=2, eta=0.05, num_boost_round=60`, native TreeSHAP), QWK metric
- **CV:** `ResNet-18` 2D slice-based transfer learning (`IMAGENET1K_V1`, 3-ep warmup + 12-ep `layer3/4` fine-tune, `1/sqrt(freq)` weights, mean-prob session pooling, `layer4[-1]` Grad-CAM)
- **RAG Corpus:** O'Bryant et al. 2008, Frankó & Joly 2013, AAN 2018; `chunk_size=400`, `chunk_overlap=80`
- **Orchestration:** LangGraph, B+C hybrid routing, graceful degradation

### Ahmed's M1–M6 Decisions
- **M1 (`1A–7A`)**, **M2 (`1B, 2A, 3A, 4B, 5A`)**, **M3 (`1A, 2A, 3A, 4B, 5A`)**, **M4 (`1A, 2A, 3A, 4A, 5A`)**, **M5 (`1B, 2A, 3A, 4A, 5A`)** (logged in prior entries).
- **M6 (`1A, 2A, 3A, 4A, 5A`):** `ResNet-18` backbone, two-stage warmup/fine-tuning + dampened inverse-sqrt weights, mean-probability session pooling + honest CDR descriptors, pure-PyTorch `layer4[-1]` Grad-CAM (`COLORMAP_JET`), 2D/slice-dir/3D NIfTI support on auto-CUDA with `finally:` VRAM cleanup.

## Open Items & Pending Decisions
- **Git commit:** M6 files (`.gitignore`, `backend/cv/model.py`, `backend/scripts/train_cv_model.py`, `backend/agents/cv_agent.py`, `tests/test_cv_agent.py`, `docs/`) await Ahmed's approval to commit.
- **M7 (Immediate Next):** Installing `langgraph` (currently not in `.venv`), B+C hybrid validator/mismatch-resolution logic, sequential vs. parallel node execution (must run **Tabular/CV before RAG** so Mistral-7B doesn't contend on 6 GB VRAM AND so RAG can synthesize patient staging context when `query` is absent!), report assembler (template vs. Mistral-7B synthesis), and medical disclaimer enforcement.

## Immediate Next Step
Wait for Ahmed to review [06_cv_agent.pdf](file:///d:/AI%20projects/mediassist-ai/docs/explanations/06_cv_agent.pdf) and explicitly approve committing M6 (if desired) and starting **Module M7: Orchestration (`backend/orchestrator/graph.py`)**.
