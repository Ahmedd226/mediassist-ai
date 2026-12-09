# MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant

> **Medical Safety Disclaimer:** MediAssist AI is an academic portfolio decision-support project, **not a medical device, diagnostic tool, or clinical advice**. All predictions, Grad-CAM visualizations, and literature syntheses are generated purely for AI engineering demonstration and must be reviewed by a qualified clinician.

An end-to-end **local, privacy-preserving multimodal AI clinical assistant** built with **LangGraph**, **FastAPI**, **Streamlit**, **PyTorch**, **XGBoost**, and **4-bit NF4 Mistral-7B-Instruct-v0.3** — engineered to fit comfortably inside an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)** via strict sequential model loading and explicit VRAM cleanup.

---

## Architecture Overview

```text
  Streamlit Dashboard (:8501)
   ├── Sidebar: Backend /health, GPU & Lock Status, OASIS Test Presets, Agent Toggles
   ├── Tab 1: Cognitive/Demographic Form + MRI Upload (.png/.jpg/.bmp/.nii/.nii.gz)
   ├── Tab 2: Plotly CDR & TreeSHAP Charts, MRI vs. Grad-CAM, Concordance, MD Report
   └── Tab 3: Session-Scoped Follow-Up Literature Chat
         │
         ▼  (HTTP/REST over httpx, 300s RAG timeout, process-wide threading.Lock)
  FastAPI Backend (:8000)
   ├── GET  /health               ──▶ Artifact readiness, CUDA device, lock state
   ├── POST /assess               ──▶ Multipart upload (100 MB cap) ──▶ LangGraph
   ├── POST /assess/json          ──▶ JSON path + tabular payload     ──▶ LangGraph
   ├── POST /chat/{session_id}    ──▶ Bounded LRU SessionStore (50)   ──▶ RAG Follow-Up
   └── GET  /heatmaps/{filename}  ──▶ Basename traversal-guarded Grad-CAM PNGs
         │
         ▼  (LangGraph StateGraph over shared MedicalAssistantState)
  Sequential VRAM-Safe Chain:
   [Validator (B+C)] ──▶ [Tabular XGBoost (CPU, 0 MB)]
                     ──▶ [CV ResNet-18 + Grad-CAM (~174 MB VRAM, freed in finally:)]
                     ──▶ [RAG CPU BGE + 4-bit NF4 Mistral-7B (~4.9–5.7 GB reserved)]
                     ──▶ [Deterministic Report Assembler + Concordance Check]
```

---

## Modules Completed (M1–M10)

| Module | Scope & Primary Artifacts | Explanation Guide |
|---|---|---|
| **M1** | Open-access literature ingestion (`400/80` chunks, `74` ChromaDB vectors): `backend/scripts/ingest_literature.py` | [01_rag_ingestion.pdf](docs/explanations/01_rag_ingestion.pdf) |
| **M2** | Literature RAG node (CPU BGE + 4-bit NF4 Mistral-7B + citations): `backend/agents/rag_agent.py` | [02_rag_node.pdf](docs/explanations/02_rag_node.pdf) |
| **M3** | OASIS-2 subject-level tabular pipeline (`263/57/53` splits): `backend/scripts/prepare_tabular_data.py` | [03_tabular_pipeline.pdf](docs/explanations/03_tabular_pipeline.pdf) |
| **M4** | Tabular XGBoost CDR agent + native TreeSHAP drivers: `backend/agents/tabular_agent.py` | [04_tabular_agent.pdf](docs/explanations/04_tabular_agent.pdf) |
| **M5** | OASIS-1 2D MRI preprocessing & subject-level split (`3,660` slices): `backend/cv/dataset.py`, `backend/scripts/prepare_cv_data.py` | [05_cv_data_pipeline.pdf](docs/explanations/05_cv_data_pipeline.pdf) |
| **M6** | ResNet-18 transfer learning & Grad-CAM CV agent: `backend/cv/model.py`, `backend/agents/cv_agent.py` | [06_cv_agent.pdf](docs/explanations/06_cv_agent.pdf) |
| **M7** | LangGraph multimodal orchestrator, concordance check & multi-turn chat: `backend/orchestrator/graph.py` | [07_orchestration.pdf](docs/explanations/07_orchestration.pdf) |
| **M8** | FastAPI backend (`GET /health`, `/assess`, `/assess/json`, `/chat/{session_id}`, `/heatmaps/{filename}`): `backend/api/main.py` | [08_fastapi_backend.pdf](docs/explanations/08_fastapi_backend.pdf) |
| **M9** | Streamlit clinical dashboard + interactive Plotly explainability charts: `frontend/app.py`, `frontend/api_client.py` | [09_streamlit_frontend.pdf](docs/explanations/09_streamlit_frontend.pdf) |
| **M10** | Multi-target Dockerfile, Compose GPU/CPU orchestration & deployment docs: `docker/Dockerfile`, `docker/docker-compose.yml` | [10_docker_deployment.pdf](docs/explanations/10_docker_deployment.pdf) |

---

## Models, Datasets & Observed Metrics

| Component | Dataset / Corpus | Verified Evaluation & Limitations |
|---|---|---|
| **Tabular Staging** (`XGBoost`, `multi:softprob` + balanced weights) | **OASIS-2 Longitudinal** (`150` subjects: `104` train / `23` val / `23` test; `0` subject leakage) | Held-out **`test_qwk = 0.7670`**. `CDR = 3.0` has `0` OASIS-2 training samples (`P(CDR=3.0) = 0.0`, flagged automatically in warnings). |
| **Structural MRI CV** (`ResNet-18` `IMAGENET1K_V1` + `layer4[-1]` Grad-CAM) | **OASIS-1 2D Axial Slices** (`347` subjects / `366` sessions / `3,660` slices; `242` train / `52` val / `53` test) | Held-out **`val_sess_qwk = 0.5095`**, **`test_sess_qwk = 0.4253`**. Exhibits pronounced overfitting vs `train_sess_qwk = 0.9946` and strong class imbalance (`77.9%` `CDR 0.0`; only `2` `CDR = 2.0` training subjects; `0` `CDR = 3.0`). |
| **Literature RAG** (`BAAI/bge-small-en-v1.5` + 4-bit NF4 `Mistral-7B-Instruct-v0.3`) | **3 Open-Access Papers** (`O'Bryant et al. 2008`, `Franko & Joly 2013`, `AAN 2018`, `74` ChromaDB chunks) | CPU BGE cosine gate (`0 MB` VRAM) filters retrieval (`threshold = 0.55`); Mistral-7B generates inline source citations (`O'Bryant`, `p.X-Y`) cleanly on RTX 3060. |
| **Hardware & Latency** (RTX 3060 Laptop 6 GB VRAM) | Sequential GPU lifecycle (`tabular -> cv -> rag`) | CV inference uses ~`169–174 MB` allocated (`184–188 MB` reserved) before cleanup; Tabular + CV API runs complete in `~2.45–2.91 s`, cold follow-up `/chat` in `~142.0 s`, and full cold multimodal E2E in `~150.2 s` with zero CUDA OOM. |

*Note: OASIS-2 (`OAS2_*`) and OASIS-1 (`OAS1_*`) subjects are disjoint cohorts; multimodal concordance warnings transparently flag cross-cohort staging disagreement for clinician review.*

---

## Quickstart

### Option 1 — Local Windows `.venv` (Python 3.12.10)

1. Copy `.env.example` to `.env` if you need custom environment overrides:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start **FastAPI Backend** (Terminal 1):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
   ```
3. Start **Streamlit Dashboard** (Terminal 2):
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
   ```
4. Open `http://localhost:8501` in your browser (`http://127.0.0.1:8000/docs` for Swagger API docs).
5. Run the automated test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

### Option 2 — Docker Compose (Multi-Service GPU or CPU Override)

Ensure Docker Desktop (with NVIDIA Container Toolkit enabled for GPU hosts) is running, and make sure local trained models (`models/`) and vector store (`data/vectorstore/`) exist:

- **NVIDIA GPU (Recommended for 4-bit NF4 CUDA inference):**
  ```powershell
  docker compose -f docker/docker-compose.yml up --build
  ```
- **CPU-Only Hosts (without NVIDIA GPU passthrough):**
  ```powershell
  docker compose -f docker/docker-compose.yml -f docker/docker-compose.cpu.yml up --build
  ```
Then open `http://localhost:8501` for Streamlit and `http://localhost:8000/health` for FastAPI health checks.

---

## Repository Structure

```text
mediassist-ai/
├── backend/
│   ├── agents/          # rag_agent.py, tabular_agent.py, cv_agent.py
│   ├── api/             # FastAPI backend (main.py)
│   ├── core/            # state.py, config.py
│   ├── cv/              # dataset.py, model.py (ResNet-18 + Grad-CAM)
│   ├── orchestrator/    # LangGraph graph.py
│   └── scripts/         # Ingestion, splitting & training CLIs
├── frontend/
│   ├── api_client.py    # httpx client, OASIS presets, Plotly figures
│   └── app.py           # Streamlit clinical dashboard
├── docker/
│   ├── Dockerfile       # Multi-stage targets: base, backend, frontend
│   ├── docker-compose.yml
│   └── docker-compose.cpu.yml
├── docs/
│   ├── explanations/    # 01–10 architectural module PDFs & Markdown
│   ├── progress_log.md
│   └── HANDOFF.md
├── tests/               # pytest unit, integration, AppTest & container suites
├── .dockerignore
├── .env.example
└── requirements.txt
```

---

## Licensing & Privacy
- Built exclusively with open-source frameworks and open-access medical literature (`O'Bryant et al. 2008`, `Frankó & Joly 2013`, `AAN 2018`).
- Runs **100% locally** — patient measurements, uploaded MRI scans (stored only in ephemeral temp files cleaned up after each request), and vectorstore queries stay on your host machine.
