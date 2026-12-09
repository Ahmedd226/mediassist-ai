# Module M10: Docker & Deployment (`docker/Dockerfile` + `docker/docker-compose.yml`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M10 (Phase 7: Docker & Deployment — Final Module)  
**Primary Artifacts:** `docker/Dockerfile`, `docker/docker-compose.yml`, `docker/docker-compose.cpu.yml`, `.dockerignore`, `.env.example`, `README.md`, `tests/test_docker_config.py`

---

## 1. Overview

Modules M1–M9 built and verified every agent, LangGraph orchestration, the FastAPI backend (`8000`), and the Streamlit dashboard (`8501`) locally inside `.venv`. Module M10 packages both runtime services into reproducible containers orchestrated by **Docker Compose**, separates heavy CUDA/ML dependencies from the lightweight UI container, preserves patient privacy and git secrets via `.dockerignore`, mounts local trained weights and ChromaDB cleanly via Docker volumes, and documents the complete portfolio repository inside root `README.md`.

```text
  Host Machine (Windows + WSL2 / Linux, RTX 3060 6 GB)
   ├── ./models/          ──(ro bind)──▶ /app/models          ┐
   ├── ./data/vectorstore ──(ro bind)──▶ /app/data/vectorstore│  mediassist-backend (:8000)
   ├── ./data/processed   ──(rw bind)──▶ /app/data/processed  │  target: backend (CUDA + ML)
   └── hf_cache (volume)  ──(rw vol)───▶ ~/.cache/huggingface ┘         ▲
                                                                       │ http://backend:8000
   └── ./data/processed   ──(ro bind)──▶ /app/data/processed  ──▶ mediassist-frontend (:8501)
                                                                  target: frontend (Streamlit + Plotly)
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Multi-Target Dockerfile (`base` -> `backend` & `frontend`)
A naive single-stage Dockerfile installs PyTorch (`cu132`), Transformers, bitsandbytes, XGBoost, and ChromaDB into every container—even the Streamlit UI container that only renders HTTP responses and Plotly graphs.
- **`base` stage (`python:3.12-slim`):** Sets `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PIP_NO_CACHE_DIR=1`, and creates an unprivileged UID `1000` user (`appuser`) so neither container runs as `root`.
- **`backend` stage:** Installs minimal native runtime libs (`libglib2.0-0`, `libgomp1`), installs pinned `requirements.txt` with `--extra-index-url https://download.pytorch.org/whl/cu132`, copies `backend/`, and launches `uvicorn backend.api.main:app --host 0.0.0.0 --port 8000`.
- **`frontend` stage:** Installs only 5 pinned UI packages (`streamlit==1.68.0`, `plotly==7.2.0`, `httpx==0.28.1`, `pandas==3.1.2`, `pillow==12.3.0`), copies `frontend/`, and launches Streamlit headless on `0.0.0.0:8501`.

### 2.2 `.dockerignore` for Build Context Speed & Secret Hygiene
Before Docker runs `docker build`, the Docker CLI archives the entire build context directory (`..`, project root) and streams it to the Docker daemon. Without `.dockerignore`, Docker would pack `.venv/`, `.git/`, multi-GB `models/`, `data/`, and private `.env` secrets into every build context! Excluding them cuts build context size from many gigabytes to ~1 MB and guarantees `.env` is never baked into an image layer.

### 2.3 Bind Mounts vs. Named Volumes
- **Read-only model weights (`../models:/app/models:ro`):** Keep XGBoost, ResNet-18, and Mistral-7B weights on the host outside the image while preventing inference code from modifying artifacts.
- **Read-write vectorstore & processed outputs (`../data/vectorstore:/app/data/vectorstore:rw`, `../data/processed:/app/data/processed:rw`):** ChromaDB's embedded SQLite engine opens WAL/SHM journal locks even during read queries (`:ro` triggers `attempt to write a readonly database`), and `cv_agent.py` writes Grad-CAM overlays into `heatmaps/`. Both services access OASIS test CSVs/slices cleanly (`ro` on `frontend`).
- **Named volume (`hf_cache:/home/appuser/.cache/huggingface`):** Preserves downloaded `BAAI/bge-small-en-v1.5` embeddings across `docker compose down` / container rebuilds without re-downloading from Hugging Face.

### 2.4 Compose DNS, `service_healthy`, and GPU vs. CPU Override
- Containers on the same Compose network resolve each other by service name (`MEDIASSIST_API_URL: "http://backend:8000"`). Notice M9 already read `MEDIASSIST_API_URL` from env, so zero Python edits were needed!
- `depends_on: backend: { condition: service_healthy }` ensures Streamlit waits until `GET http://127.0.0.1:8000/health` passes inside `mediassist-backend` before serving clinicians.
- `docker/docker-compose.cpu.yml` uses Compose's `!reset []` tag on `devices` and sets `LLM_LOAD_IN_4BIT="false"` so CPU-only hosts can validate and run the stack without NVIDIA Container Toolkit.

---

## 3. Architecture & Data Flow

1. **`.dockerignore`** filters `.git`, `.venv`, `.env`, `models/`, `data/`, `docs/`, and `tests/` out of build context.
2. **`docker/Dockerfile`** builds `backend` (full ML/GPU API image) and `frontend` (lightweight Streamlit + Plotly UI image), both running as `appuser` with built-in `HEALTHCHECK`s.
3. **`docker/docker-compose.yml`** wires volumes, `.env` injection (`required: false`), `CORS_ORIGINS`, `API_TIMEOUT_SECONDS=300`, NVIDIA GPU reservation, and `service_healthy` startup ordering.
4. **`.env.example` & `README.md`** document environment overrides, verified metrics/limitations, and local + Docker commands.

---

## 4. Code Walkthrough

### 4.1 Non-Root Shared Base Stage (`docker/Dockerfile`)
```dockerfile
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser
```
- **Why UID/GID `1000` + pre-created mount directories:** Creating `/app/models`, `/app/data/vectorstore`, `/app/data/processed/cv/heatmaps`, and `/home/appuser/.cache/huggingface` owned by `appuser` ensures volume mounts don't silently fail with `PermissionError` when Docker Desktop mounts host paths or named volumes.

### 4.2 Compose Environment Injection Matches `Settings` (`docker/docker-compose.yml`)
```yaml
    environment:
      CORS_ORIGINS: "http://localhost:8501,http://127.0.0.1:8501"
      CHROMA_PERSIST_DIR: "/app/data/vectorstore"
      MODELS_DIR: "/app/models"
      RAW_DATA_DIR: "/app/data/raw"
      HF_HOME: "/home/appuser/.cache/huggingface"
```
- **Why Windows paths aren't hardcoded:** Locked `backend/core/config.py` uses `default_factory=lambda: _env_str(...)`, so setting Linux container paths via environment variables rewires all agents cleanly with zero source modifications.

### 4.3 Clean CPU Override via `!reset []` (`docker/docker-compose.cpu.yml`)
```yaml
services:
  backend:
    environment:
      LLM_LOAD_IN_4BIT: "false"
    deploy:
      resources:
        reservations:
          devices: !reset []
```
- **Why `!reset []`:** Standard YAML merge appends lists or retains keys; Compose Spec's `!reset []` cleanly clears `deploy.resources.reservations.devices` so `docker compose` does not request an NVIDIA driver on CPU-only machines.

---

## 5. Decisions Made (Ahmed's Choices for M10)

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Dockerfile Architecture | **A)** Multi-target (`backend` + lightweight `frontend`) vs **B)** Single shared image | **1A** | Keeps `mediassist-frontend` free of PyTorch/CUDA/Transformers and fast to rebuild. |
| 2 | Backend Base & GPU | **A)** `python:3.12-slim` + CUDA wheels + NVIDIA reservation (+ CPU override) vs **B)** Full `nvidia/cuda` OS vs **C)** CPU-only | **2A** | Python 3.12 parity with `.venv`, smaller pull than CUDA OS images, GPU acceleration + CPU fallback. |
| 3 | Models & Secrets | **A)** Bind-mount `models/` (`ro`), `data/vectorstore/` (`rw` for SQLite WAL), `data/processed/` + `hf_cache` + `.dockerignore` vs **B)** `COPY` weights | **3A** | Small images (`10.6 GB` backend / `887 MB` frontend), rapid rebuilds, `.env` and weights never leak into image layers. |
| 4 | Verification Mode | **A)** Live daemon build/up/GPU test vs **B)** Daemon-free config check | **4A** | Built both images live in Docker Desktop, verified `(healthy)` containers, cross-container DNS, and containerized RTX 3060 `/assess` + `/chat`. |
| 5 | Portfolio Docs | **A)** Portfolio root `README.md` + `.env.example` + PDF vs **B)** Docker files + PDF only | **5A** | Complete recruiter/reviewer documentation with verified metrics, disclaimers, and dual quickstarts. |

---

## 6. Verification

### 6.1 Docker Compose CLI & Live Container Verification (`4A`)
```powershell
docker compose -f docker/docker-compose.yml config --quiet; echo "GPU_CONFIG_EXIT=$LASTEXITCODE"
docker compose -f docker/docker-compose.yml -f docker/docker-compose.cpu.yml config --quiet; echo "CPU_CONFIG_EXIT=$LASTEXITCODE"
docker compose -f docker/docker-compose.yml up -d --build
```
Observed live container & GPU results (`Docker 29.10.1`, `Compose v5.3.0`):
- **Built Image Sizes:** `docker-backend:latest` (`10.6 GB`), `docker-frontend:latest` (`887 MB`).
- **Healthchecks & Cross-Container DNS:** `mediassist-backend` (`8000`) and `mediassist-frontend` (`8501`) both `Up (healthy)`; `docker compose exec -T frontend python -c "import httpx; ... http://backend:8000/health"` → `200 ok NVIDIA GeForce RTX 3060 Laptop GPU`.
- **Containerized `POST /assess` (`tabular` + `cv`, OASIS preset `OAS2_0008_MR1`):** `tabular_status="success"` (`predicted_cdr=0.0`), `cv_status="success"` (`confidence=0.9217`), Grad-CAM PNG (`63,362` bytes) served cleanly in `3.071 s`.
- **Containerized Multi-Turn `POST /chat` on RTX 3060:**
  - Turn 1 (`"can this be treated?"`): `rag_status="success"`, `120.634 s`, 4 cited chunks (`Franko_Joly_2013`, `OBryant_2008`).
  - Turn 2 (`"what kind"`): `rag_status="success"`, `126.828 s`, `history_len=4`, 4 cited chunks via contextual query enrichment.

### 6.2 Full `pytest` Suite Across All 10 Modules (`M1–M10`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Observed output:
```text
================== 65 passed, 1 warning in 44.18s ==================
```
The tests in `tests/test_docker_config.py` and updated orchestrator/UI tests verified:
1. `.dockerignore` excludes `.git`, `.venv/`, `.env`, `*.env`, `models/`, `data/`, `docs/`, and `MEDIASSIST_AGENT_PROMPT.md`.
2. `docker/Dockerfile` defines `base`, `backend`, and `frontend` targets on `python:3.12-slim`, drops root (`USER appuser` in both runtime stages), defines `EXPOSE 8000` / `8501` and `HEALTHCHECK`, and keeps heavy ML libraries out of `frontend`.
3. `docker/docker-compose.yml` configures both services, `models` (`:ro`), `vectorstore` (`:rw`), `hf_cache`, NVIDIA GPU reservation, internal DNS (`http://backend:8000`), `API_TIMEOUT_SECONDS=300`, and `service_healthy` dependency.
4. Real `docker compose config` subprocess checks pass (`exit 0`) for both GPU default and CPU `!reset []` override.
5. `.env.example` documents all config variables with no real HuggingFace secret (`hf_`), and `README.md` includes the mandatory medical disclaimer and all `M1–M10` sections.

---

## 7. Pitfalls & Lessons (Real Bugs Caught During Live Container Testing)

1. **`requirements.txt` UTF-16 LE BOM & `dotenv` -> `python-dotenv`:** Legacy Windows PowerShell output had saved `requirements.txt` in UTF-16 LE with `dotenv==1.2.3` (nonexistent on PyPI); Linux Docker pip failed until converted to pure UTF-8 with `python-dotenv==1.2.3`.
2. **BuildKit `--mount=type=cache` for Huge CUDA Wheels:** `pypi.nvidia.com` dropped `nvidia-cufft` at `27.7 / 218.3 MB`, failing SHA-256 on the truncated file; mounting `/root/.cache/pip` (`unset PIP_NO_CACHE_DIR`) + `--retries 10 --timeout 120` keeps wheels cached across retries without adding cache bytes to the image.
3. **ChromaDB `:rw` Volume Mount:** Mounting `data/vectorstore/` as `:ro` triggers `chromadb.errors.InternalError: attempt to write a readonly database` when SQLite opens WAL/journal files; switching to `:rw` fixed retrieval immediately.
4. **Linux PyTorch 2.13 Triton JIT Requires `gcc` + `libc6-dev`:** On Linux, Mistral-7B rotary embeddings dispatch to Triton (`torch._native.ops.bmm_outer_product.triton_impl`), which compiles `cuda_utils.c` at runtime; installing `gcc` and `libc6-dev` in `docker/Dockerfile` resolved `RuntimeError: Failed to find C compiler`.
5. **Contextual Short Follow-Ups & Streamlit Chat Layout:** `_build_contextual_chat_query()` in `backend/orchestrator/graph.py` enriches ambiguous follow-ups (`"what kind"`) with patient staging + prior turn context, and wrapping `st.chat_message` inside `st.container()` above `st.chat_input()` keeps the input bar anchored below chat bubbles inside `st.tabs`.

---

## 8. How to Run It

When Docker Desktop is running on Windows (with WSL2 GPU support enabled):
```powershell
# GPU-accelerated (RTX 3060 6 GB)
docker compose -f docker/docker-compose.yml up --build

# Or CPU-only hosts
docker compose -f docker/docker-compose.yml -f docker/docker-compose.cpu.yml up --build
```
Verify running containers in a second terminal:
```powershell
docker compose -f docker/docker-compose.yml ps
Invoke-RestMethod http://127.0.0.1:8000/health
```
Shut down cleanly:
```powershell
docker compose -f docker/docker-compose.yml down
```

---

## 9. Understanding Check

1. Why does `mediassist-frontend` connect to `http://backend:8000` while the user's browser still connects to `http://localhost:8501`?
2. Why did we mount `./models` and `./data/vectorstore` as `:ro` volumes instead of copying them into `docker/Dockerfile`?
3. Why does `docker/Dockerfile` install `--extra-index-url https://download.pytorch.org/whl/cu132` into `backend` only and NOT into `frontend`?
4. How does `docker/docker-compose.cpu.yml` disable GPU device reservations cleanly without duplicating the whole Compose file?

### Answers
1. Streamlit runs Python `MediAssistClient` *inside* the frontend container on the Docker bridge network, where Docker's embedded DNS resolves the service hostname `backend`; the user's web browser runs on the *host* machine and accesses port-forwarded `localhost:8501`.
2. Copying gigabytes of weights and ChromaDB bloats the image, slows every code rebuild, and risks baking sensitive data/tokens into layers; read-only bind mounts share host artifacts instantly across rebuilds.
3. `frontend` only renders UI widgets, sends HTTP requests via `httpx`, and builds Plotly charts—excluding PyTorch/CUDA keeps the UI container much smaller and faster to build.
4. Compose merges multiple `-f` files left-to-right, and `!reset []` clears the inherited `deploy.resources.reservations.devices` list cleanly on CPU hosts.

---

## 10. What Comes Next (Beyond M10 Portfolio Roadmap)

All **10 modules (`M1–M10`)** of the planned MediAssist AI architecture are complete and verified (`65 passed` pytest tests):
- **Immediate optional live container test:** Start Docker Desktop and run `docker compose -f docker/docker-compose.yml up --build` once to pull base/CUDA images and test live containerized healthchecks.
- **Research upgrade paths:** Apply for OASIS-3 longitudinal multimodal data (matching MRI scans and clinical scores per subject instead of disjoint OASIS-1 / OASIS-2 cohorts), explore 3D volumetric MRI CNNs/ViTs with ordinal regression losses for CDR, and push finished branches cleanly to `github.com/Ahmedd226/mediassist-ai`.
