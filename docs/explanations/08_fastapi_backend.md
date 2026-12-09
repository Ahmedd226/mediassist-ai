# Module M8: FastAPI Backend (`backend/api/main.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M8 (Phase 5: FastAPI Backend)  
**Primary Artifacts:** `backend/api/main.py`, `backend/api/__init__.py`, `tests/test_api.py`, `requirements.txt`

---

## 1. Overview

Module M7 assembled the specialist agents (`tabular_node`, `cv_node`, `rag_node`) into a sequential LangGraph state machine callable from Python. Module M8 exposes that clinical orchestrator over **HTTP/REST** using **FastAPI** and **Uvicorn** so external clients—specifically the upcoming M9 Streamlit frontend, Swagger UI (`/docs`), and automated tests—can check readiness, upload brain MRI scans alongside cognitive/demographic data, retrieve Grad-CAM overlays securely, and run multi-turn literature-grounded chat follow-ups.

```text
  HTTP Client (M9 Streamlit / Swagger / httpx)
        │
        ├── GET  /health               ──▶ Artifact + CUDA + lock check (non-blocking)
        ├── GET  /heatmaps/{filename}  ──▶ Basename + containment guard ──▶ PNG FileResponse
        │
        └── GPU-Serialized Routes (acquire process-wide threading.Lock)
              ├── POST /assess         ──▶ Stream MRI Upload ──▶ Temp File ──▶ run_assessment() ──▶ SessionStore (LRU)
              ├── POST /assess/json    ──▶ Validate JSON Body ─────────────────▶ run_assessment() ──▶ SessionStore (LRU)
              └── POST /chat/{sid}     ──▶ Lookup Session ─────────────────────▶ run_chat_turn()  ──▶ Update SessionStore
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Synchronous (`def`) vs. `async def` Endpoints for Blocking GPU Work
FastAPI runs on an asynchronous **ASGI** event loop (`asyncio` via Uvicorn). However:
- Declaring a route with **`async def`** runs the coroutine directly on the main event loop thread. If it calls blocking synchronous code such as PyTorch CUDA inference (`~2.4 s` for ResNet-18, `~142 s` for 4-bit Mistral-7B), the entire event loop freezes—blocking even `GET /health`!
- Declaring a route with plain **`def`** tells FastAPI/AnyIO to automatically dispatch that endpoint to a **worker threadpool**. Meanwhile, `GET /health` and `GET /heatmaps/{filename}` remain responsive immediately on other threads because they never acquire the GPU inference lock.

### 2.2 Process-Wide `threading.Lock` for 6 GB VRAM Protection
Our RTX 3060 Laptop GPU has **6,144 MB** VRAM. `Mistral-7B-Instruct-v0.3` in 4-bit NF4 reserves ~4.9–5.7 GB during generation, while `ResNet-18` uses ~174 MB. Even though M7 runs agents sequentially *within one request*, two simultaneous HTTP clients hitting `POST /assess` and `POST /chat/{id}` at the same time would overlap on two worker threads and trigger an immediate `CUDA OutOfMemoryError`. A single process-wide `threading.Lock` (`gpu_lock`) forces GPU-backed endpoints to execute strictly one at a time while exposing `inference_busy = gpu_lock.locked()` via `/health`.

### 2.3 Streaming Multipart Uploads & HTTP `413 Payload Too Large`
Browser clients upload MRI scans as `multipart/form-data`. Calling `await file.read()` on an unvalidated upload would buffer arbitrarily huge files in RAM before rejecting them. Instead, `_save_upload_to_temp()` first checks the filename extension (handling compound `.nii.gz`), then streams chunks (`1 MB` at a time) to disk via `tempfile.NamedTemporaryFile(delete=False)`, aborting immediately with HTTP `413` if `total_bytes > MAX_UPLOAD_BYTES` (`100 MB`) and deleting the temp file in `finally:` as soon as `run_assessment()` returns.

### 2.4 Bounded Thread-Safe LRU Session Memory
`run_chat_turn(state, user_message)` needs the prior `MedicalAssistantState` (including `tabular_output`, `cv_output`, and `chat_history`) produced by `run_assessment()`. Storing every patient session forever in a plain `dict` would leak memory and risk race conditions across worker threads. `SessionStore` wraps `collections.OrderedDict` with a `threading.Lock`, promoting touched sessions via `move_to_end()` and evicting the least-recently-used entry (`popitem(last=False)`) once capacity exceeds `DEFAULT_MAX_SESSIONS = 50`.

### 2.5 Path Traversal Defense on `/heatmaps/{filename}`
CV predictions produce an absolute server-side file path (`heatmap_path`). Never expose arbitrary server filesystem paths directly to clients or let callers fetch arbitrary `GET /heatmaps/../../.env` paths:
- Responses rewrite internal `heatmap_path` to a clean relative URL (`/heatmaps/<basename>.png`).
- `_resolve_safe_heatmap_path()` blocks slashes, backslashes, null bytes, `..`, non-`.png` extensions, and verifies `(base_dir / filename).resolve().is_relative_to(base_dir.resolve())` so symlinks or directory escapes are impossible.

---

## 3. Architecture & Data Flow

1. **Application Factory (`create_app(...)`):** Injects dependencies (`graph`, `session_store`, `inference_lock`, `heatmap_dir`, `cors_origins`, `max_upload_bytes`) with production defaults while allowing fast isolated `TestClient` substitution in `pytest`. Also builds module-level `app = create_app()` for `uvicorn backend.api.main:app`.
2. **`GET /health`:** Checks existence of all 5 local artifacts (`xgb_cdr_model.json`, `imputation_stats.json`, `resnet18_cdr.pt`, non-empty ChromaDB directory, local `Mistral-7B-Instruct-v0.3/config.json`), CUDA device name, `active_sessions`, and `inference_busy` without acquiring `gpu_lock`.
3. **`POST /assess` (`multipart/form-data`):** Validates `patient_id`, parses optional JSON `tabular_data` string and `selected_agents` (JSON array or comma-separated), validates + streams optional `mri_file` to temp file, executes `run_assessment()` inside `with gpu_lock:`, stores the resulting state under a UUID hex `session_id`, deletes the temp file in `finally:`, and returns `AssessmentResponse`.
4. **`POST /assess/json`:** Same LangGraph + `gpu_lock` + `SessionStore` flow for programmatic callers passing a JSON payload (`AssessJSONRequest`).
5. **`POST /chat/{session_id}`:** Verifies `session_id` exists (`404` otherwise), acquires `gpu_lock`, re-checks state (in case LRU eviction occurred while queued), invokes `run_chat_turn()`, updates `SessionStore`, and returns `ChatResponse`.
6. **`GET /heatmaps/{filename}`:** Validates basename safely against `DEFAULT_HEATMAP_DIR` and streams `FileResponse(..., media_type="image/png")`.

---

## 4. Code Walkthrough (`backend/api/main.py`)

### 4.1 Thread-Safe Bounded LRU `SessionStore`
```python
class SessionStore:
    def __init__(self, max_sessions: int = DEFAULT_MAX_SESSIONS) -> None:
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")
        self._max_sessions = max_sessions
        self._store: OrderedDict[str, MedicalAssistantState] = OrderedDict()
        self._lock = threading.Lock()
```
- **Why `dict(state)` on read/write:** Returning a shallow copy ensures that if an exception occurs mid-turn in `run_chat_turn()`, partially mutated dictionaries cannot corrupt the committed session snapshot inside `_store`.

### 4.2 Compound `.nii.gz` & Chunked Upload Guard
```python
def _extract_allowed_mri_extension(filename: str | None) -> str:
    lowered = filename.strip().lower()
    if lowered.endswith(".nii.gz"):
        return ".nii.gz"
    suffix = Path(lowered).suffix
    if suffix in _ALLOWED_SINGLE_MRI_SUFFIXES:
        return suffix
    raise HTTPException(status_code=400, detail=...)
```
- **Why special-case `.nii.gz`:** `Path("scan.nii.gz").suffix` returns only `".gz"`, whereas `nibabel` requires both extensions (`".nii.gz"`) on the temp file suffix to recognize gzipped NIfTI volumes inside `cv_agent.py`.

### 4.3 Temp File Cleanup & GPU Serialization in `POST /assess`
```python
        tmp_mri_path: Path | None = None
        try:
            if mri_file is not None:
                tmp_mri_path = _save_upload_to_temp(mri_file, max_bytes=max_upload_bytes)
            with gpu_lock:
                final_state = run_assessment(...)
            ...
        finally:
            if tmp_mri_path is not None:
                tmp_mri_path.unlink(missing_ok=True)
            if mri_file is not None:
                mri_file.file.close()
```
- **Why `finally:` cleanup:** Even if input validation succeeds and inference raises an exception, temp MRI uploads are always unlinked from `%TEMP%` so clinical scans never accumulate on disk.

### 4.4 Safe Heatmap Containment Check
```python
    base_dir = heatmap_dir.resolve()
    candidate = (base_dir / filename).resolve()
    if not candidate.is_relative_to(base_dir):
        raise HTTPException(status_code=400, detail="Invalid heatmap path.")
```
- **Why `.resolve()` + `is_relative_to()`:** String checks alone miss subtle path tricks or symlinks; resolving both canonical filesystem paths guarantees the served file resides strictly inside `DEFAULT_HEATMAP_DIR`.

---

## 5. Decisions Made (Ahmed's Choices for M8)

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Dependencies | **A)** `fastapi` + `python-multipart` vs **B)** `fastapi` only | **1A** | Installed and pinned `fastapi==0.166.0`, `python-multipart==0.0.34`, `uvicorn==0.56.0` for multipart browser MRI uploads. |
| 2 | API Surface | **A)** 5 endpoints (`/health`, `/assess` multipart, `/assess/json`, `/chat/{session_id}`, `/heatmaps/{filename}`) vs **B)** 3 JSON-only endpoints | **2A** | Full HTTP upload, programmatic JSON, multi-turn chat, health readiness, and Grad-CAM image serving ready for M9 Streamlit. |
| 3 | Session Storage | **A)** Bounded thread-safe in-memory LRU (`max=50`) vs **B)** Disk SQLite | **3A** | Zero extra DB complexity, constant memory bound, clean 404 semantics on expired sessions. |
| 4 | Concurrency & VRAM | **A)** Sync `def` endpoints + process-wide `threading.Lock` vs **B)** Async job queue + polling | **4A** | Serializes GPU work deterministically to protect 6 GB VRAM without blocking `/health` or `/heatmaps/*`. |
| 5 | Security Hygiene | **A)** Env `CORS_ORIGINS` (`localhost:8501`), MRI allowlist + `100 MB` limit, basename traversal guard vs **B)** Wildcard CORS + minimal checks | **5A** | Blocks unauthorized browser origins, oversized/disallowed uploads (`413`/`400`), and directory traversal (`400`/`404`). |

---

## 6. Verification

### 6.1 Full `pytest` Suite (All Modules M1–M8)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Observed output:
```text
================== 54 passed, 1 warning in 100.08s (0:01:40) ==================
```
The 8 new tests in `tests/test_api.py` verified:
1. `/health` schema, artifact booleans, `inference_busy`, and mandatory portfolio disclaimer.
2. `/assess/json` + multi-turn `/chat/{session_id}` history progression (`2 -> 4`), `404` on unknown session, `422` on blank chat message.
3. Multipart `/assess` verifying CV received an existing readable temp `.png` during execution and that the temp file was deleted afterwards.
4. Multipart validation (`400` disallowed `.exe` / empty upload, `413` oversized payload, `422` invalid JSON `tabular_data` / blank `patient_id`).
5. `/heatmaps/{filename}` serving exact `image/png` bytes, `404` on missing files, `400` on non-PNG, and blocking traversal attempts (`%2e%2e%2fsecret.png`, `..%5csecret.png`).
6. `SessionStore(max_sessions=2)` LRU eviction order under repeat `/chat` access.
7. `ThreadPoolExecutor` concurrency test confirming `max_concurrent == 1` across simultaneous `/assess/json` calls while `GET /health` remained responsive (`200`).
8. CORS allow (`http://localhost:8501`) and block (`http://unauthorized.example`).

### 6.2 Live `uvicorn` + RTX 3060 End-to-End HTTP Smoke Test
Running `uvicorn backend.api.main:app --host 127.0.0.1 --port 8000` over real `httpx` requests against OASIS-2 test row `0`, OASIS-1 test slice `0`, and ChromaDB + 4-bit Mistral-7B on RTX 3060 produced:
- **`GET /health`:** `200 OK`, `status="ok"`, all 5 artifacts `true`, `cuda_available=true`, `gpu_name="NVIDIA GeForce RTX 3060 Laptop GPU"`, `active_sessions=0`, `inference_busy=false`.
- **`POST /assess` (`multipart/form-data`, `selected_agents=["tabular", "cv"]`):** `200 OK`, `session_id="1e74465df428486f9f84dcb9fc22958f"`, `tabular_status="success"` (`predicted_cdr=1.0`), `cv_status="success"` (`confidence=0.8863`), `heatmap_url="/heatmaps/LIVE_M8_DEMO_gradcam.png"`, `elapsed_seconds=2.445`, with multimodal discordance flagged cleanly in `agent_warnings`.
- **`GET /heatmaps/LIVE_M8_DEMO_gradcam.png`:** `200 OK`, `content-type: image/png`, `58,775` bytes.
- **`POST /chat/1e74465df428486f9f84dcb9fc22958f`** (`"How should CDR 0.5 vs CDR 1.0 findings be interpreted in clinical literature?"`): `200 OK`, `rag_status="success"`, `elapsed_seconds=141.995`, `chat_history` length `2`, cited `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` (`p.3-4`).
- **Post-run `/health` & hygiene check:** `active_sessions=1`, `inference_busy=false`, `stray_temp_uploads=0`.

---

## 7. Pitfalls & Lessons

1. **Windows `subprocess.PIPE` Deadlock During Heavy Model Loading:** On the first automated live-server run, redirecting `uvicorn`'s `stdout`/`stderr` into un-drained `subprocess.PIPE` handles caused `uvicorn` to stall mid-Mistral-7B load (~4,047 MB VRAM allocated) once tqdm/Transformers output filled the Windows OS pipe buffer. Redirecting `uvicorn` logs directly to a log file eliminated the deadlock completely.
2. **Compound `.nii.gz` Suffix Parsing:** Always check `.endswith(".nii.gz")` before `Path.suffix`; otherwise temp files receive `.gz` instead of `.nii.gz` and fail downstream NIfTI loaders.
3. **Sync `def` + Explicit `gpu_lock` vs Event-Loop Starvation:** Using plain `def` endpoints prevents long `~142 s` Mistral-7B generations from stalling Uvicorn's ASGI event loop, while gating only `/assess*` and `/chat/*` behind `threading.Lock` preserves non-blocking health and image routes.
4. **URL Normalization on Path Traversal Probes:** ASGI/Starlette decodes percent-encoded slashes differently depending on client URL normalization; combining explicit character checks (`..`, `/`, `\`, `\x00`) with `.resolve().is_relative_to(base_dir)` protects both encoded and unencoded edge cases.

---

## 8. How to Run It

Start the FastAPI backend inside `.venv`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```
Open interactive Swagger API documentation in your browser at `http://127.0.0.1:8000/docs`, or verify all tests:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
To allow custom frontend origins via environment variable:
```powershell
$env:CORS_ORIGINS = "http://localhost:8501,http://127.0.0.1:8501"
```

---

## 9. Understanding Check

1. Why are `POST /assess` and `POST /chat/{session_id}` written as synchronous `def` functions rather than `async def`, and why do they acquire `threading.Lock`?
2. What would break if `_save_upload_to_temp()` used only `Path(upload.filename).suffix` for a gzipped 3D MRI upload (`brain_scan.nii.gz`)?
3. Why does `POST /chat/{session_id}` check `store.get(session_id)` both before and after acquiring `gpu_lock`?
4. Why does `SessionStore.get()` return `dict(state)` instead of returning the stored dictionary reference directly?

### Answers
1. FastAPI dispatches synchronous `def` handlers onto a worker threadpool so blocking CPU/GPU inference never freezes Uvicorn's async event loop; the `threading.Lock` serializes worker threads so two concurrent requests never load ResNet-18 or Mistral-7B onto the 6 GB RTX 3060 simultaneously.
2. `Path("brain_scan.nii.gz").suffix` evaluates to `".gz"`, rejecting valid compressed NIfTI scans and breaking downstream `nibabel` extension detection.
3. Checking before avoids waiting on a `140 s` GPU lock for a nonexistent session; re-checking inside `with gpu_lock:` guards against LRU eviction while the request was queued behind another assessment.
4. Returning a copy prevents partial mutations or failed mid-turn errors from corrupting the stored clinical state or mutating it without holding the store lock.

---

## 10. What Comes Next

- **Module M9 — Streamlit Frontend (`frontend/app.py`):** Builds the interactive clinician decision-support web UI consuming these 5 FastAPI endpoints (`GET /health` sidebar status, `POST /assess` upload + cognitive form, `GET /heatmaps/{filename}` Grad-CAM visualization, Markdown clinical report + concordance alerts, and multi-turn `POST /chat/{session_id}` literature Q&A with inline citations and persistent medical disclaimer).
