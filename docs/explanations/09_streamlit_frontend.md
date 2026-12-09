# Module M9: Streamlit Frontend (`frontend/app.py` + `frontend/api_client.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M9 (Phase 6: Streamlit Frontend)  
**Primary Artifacts:** `frontend/app.py`, `frontend/api_client.py`, `frontend/__init__.py`, `tests/test_frontend.py`, `requirements.txt`

---

## 1. Overview

Module M8 exposed the LangGraph clinical orchestrator (`backend/orchestrator/graph.py`) over 5 HTTP endpoints in `backend/api/main.py`. Module M9 delivers the clinician-facing **interactive Streamlit dashboard** (`frontend/app.py`) backed by a decoupled HTTP + visualization helper module (`frontend/api_client.py`). Clinicians and reviewers can verify FastAPI + RTX 3060 readiness, load held-out OASIS test presets or manually enter cognitive measurements + upload MRI scans, inspect interactive **Plotly** CDR probability and **TreeSHAP** driver charts alongside **Grad-CAM** overlays, download Markdown reports, and ask session-grounded follow-up questions in a literature-cited chat tab—with the non-medical-device disclaimer prominently pinned at all times.

```text
  Streamlit UI (frontend/app.py on localhost:8501)
     ├── Sidebar: API URL, Timeout (>=300s), /health Check, Agent Selection, OASIS Preset Loader
     ├── Tab 1: Patient Assessment  ──▶ MediAssistClient.run_assessment() ──▶ POST /assess (FastAPI :8000)
     ├── Tab 2: Clinical Report & Explainability
     │     ├── Plotly 5-Stage CDR Probabilities + TreeSHAP Diverging Drivers
     │     ├── Side-by-Side MRI Slice + Fetched Grad-CAM Overlay (GET /heatmaps/{name})
     │     └── Warnings, Concordance, RAG Chunks & Downloadable Markdown Report
     └── Tab 3: Follow-Up Literature Chat ──▶ MediAssistClient.send_chat() ──▶ POST /chat/{session_id}
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Streamlit's Rerun Execution Model & `st.session_state`
Unlike event-driven React apps where components maintain independent state, **every button click, slider change, or chat submission re-executes the entire `frontend/app.py` script top-to-bottom**.
- Persistent state (`session_id`, `last_assessment`, `chat_history`, `heatmap_bytes`, `is_running`, and widget keys) lives inside `st.session_state` initialized once in `_init_session_state()`.
- **Why initialize widget keys BEFORE rendering widgets (without passing duplicate `value=` arguments):** Setting both `value=...` on `st.number_input(..., key="mmse")` and mutating `st.session_state["mmse"]` raises Streamlit state conflict warnings; keeping defaults purely in `st.session_state` makes `"Load Sample"` and `"Reset Form"` updates deterministic.
- **Why sidebar renders before main tabs:** Clicking `"Load Sample"` in the sidebar mutates widget keys (`patient_id`, `age`, `mmse`, `preset_mri_path`, etc.) *before* Tab 1 instantiates those inputs, avoiding `StreamlitAPIException: cannot modify session_state after widget instantiation`.

### 2.2 Clean Separation: `frontend/api_client.py` vs. `frontend/app.py`
Keeping HTTP calls (`MediAssistClient`), OASIS CSV preset loading (`load_sample_presets()`), TreeSHAP regex parsing (`parse_shap_drivers()`), and Plotly chart construction (`build_cdr_probabilities_figure()`, `build_shap_drivers_figure()`) in a pure Python module free of `streamlit` imports gives two major benefits:
1. Unit tests can exercise multipart uploads, HTTP 404/500 handling, timeouts, and Plotly traces via `httpx.MockTransport` without launching a browser or GPU.
2. The exact same `MediAssistClient` works identically from headless scripts, CI smoke tests, and Docker containers in M10.

### 2.3 Interactive Explainability Charts with Plotly
- **5-Stage CDR Probabilities (`build_cdr_probabilities_figure`):** Plots all 5 canonical stages (`0.0` to `3.0`) on `[0, 112]%` y-axis, highlighting the predicted CDR stage in `#2563eb` (others `#94a3b8`) with exact hover percentages so clinicians immediately spot borderline splits (e.g., `CDR 0.5` vs `CDR 1.0`).
- **TreeSHAP Drivers (`build_shap_drivers_figure`):** Parses backend formatted strings (`"MMSE=23 (+0.92)"`) and renders a diverging horizontal bar chart—positive contributions in red (`#dc2626`, increasing odds of the predicted class) and negative contributions in teal (`#0d9488`, opposing it)—sorted with the strongest driver at the top.

### 2.4 Long-Running GPU Inference UX (`~2.5 s` vs `~150 s`)
Because M8 serializes GPU work behind a process-wide `threading.Lock` and sequentially unloads `ResNet-18` before loading 4-bit NF4 `Mistral-7B-Instruct-v0.3`, Tabular + CV completes in `~2–3 s`, whereas full RAG or `/chat` takes `~142–150 s` cold on 6 GB VRAM. Setting `DEFAULT_TIMEOUT_SECONDS = 300.0`, displaying an explicit timing notice before running RAG, using `st.spinner(...)`, and disabling double clicks via `st.session_state["is_running"]` prevents premature timeouts and queued duplicate requests.

### 2.5 Mandatory Medical Disclaimer Guardrail
Per `MEDIASSIST_AGENT_PROMPT.md` Section 15, every user-facing surface must explicitly state that MediAssist AI is an academic portfolio decision-support tool, not a medical device or clinical advice. `st.warning(PORTFOLIO_DISCLAIMER)` stays pinned directly beneath the page title across all tabs.

---

## 3. Architecture & Data Flow

1. **Startup / Health Check:** `main()` initializes `st.session_state`, renders the header and disclaimer banner, then `_render_sidebar()` runs `MediAssistClient.get_health()` once (`health_checked`) and whenever the user clicks **"Check Backend Health"**.
2. **Preset or Manual Input (Tab 1):** The user either clicks **"Load Sample"** in the sidebar (loading one held-out OASIS-2 test row paired with an OASIS-1 test MRI slice of matching CDR) or edits measurements and uploads a `.png/.jpg/.bmp/.nii/.nii.gz` file.
3. **Assessment Execution (`POST /assess`):** `MediAssistClient.run_assessment()` posts multipart form data + optional MRI bytes using the configured timeout (`300 s` default), then fetches the Grad-CAM PNG from `/heatmaps/{filename}` into session memory.
4. **Explainability Review (Tab 2):** Renders KPIs, concordance/dataset warnings, both Plotly charts side-by-side, input MRI vs. Grad-CAM overlay side-by-side, retrieved RAG chunks, and downloadable `.md` report.
5. **Follow-Up Literature Chat (Tab 3):** Reads `st.session_state["session_id"]` and sends prompts through `POST /chat/{session_id}`, appending grounded replies and cited sources (`O'Bryant et al. 2008`, `Frankó & Joly 2013`, `AAN 2018`).

---

## 4. Code Walkthrough

### 4.1 Typed `MediAssistClient` with Mockable `httpx.BaseTransport` (`frontend/api_client.py`)
```python
class MediAssistClient:
    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._transport = transport
```
- **Why normalize errors into `APIError`:** Network outages (`httpx.ConnectError`), read timeouts (`httpx.TimeoutException`), and HTTP 4xx/5xx responses from FastAPI all become clean human-readable `APIError(detail, status_code)` messages shown in `st.error(...)` instead of raw Python tracebacks.

### 4.2 Held-Out OASIS Preset Pairing (`load_sample_presets`)
- Iterates unique sorted `CDR` stages in `data/processed/tabular/test.csv`, reads the 8 model features (`Age`, `M/F`, `EDUC`, `SES`, `MMSE`, `eTIV`, `nWBV`, `ASF`), and searches `data/processed/cv/test_slices.csv` for a central axial PNG matching that CDR stage (`_pick_mri_slice_for_cdr`), verifying `full_path.is_file()` before exposing the preset.

### 4.3 Double-Submit & Timeout Safe Execution (`frontend/app.py`)
```python
        st.session_state["is_running"] = True
        try:
            with st.spinner(spinner_msg):
                result = client.run_assessment(...)
                ...
        except APIError as exc:
            st.error(f"Assessment failed: {exc}")
        finally:
            st.session_state["is_running"] = False
```
- **Why `finally: is_running = False`:** Guarantees the **"Run Multimodal Assessment"** button is never permanently stuck disabled if the backend disconnects or returns HTTP 413/422.

---

## 5. Decisions Made (Ahmed's Choices for M9)

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Dependencies & Charts | **A)** `streamlit` only + native charts vs **B)** `streamlit` + `plotly` | **1B** | Installed and pinned `streamlit==1.68.0` and `plotly==7.2.0` for interactive CDR probability & TreeSHAP hover charts. |
| 2 | Layout & Navigation | **A)** Single-page sidebar + 3 tabs vs **B)** Multi-page `pages/` | **2A** | Unified `st.session_state` (`session_id`, assessment, chat history) across Assessment, Report/Explainability, and Chat tabs. |
| 3 | Sample Preset Loader | **A)** Sidebar OASIS test loader + manual editing vs **B)** Manual entry only | **3A** | Ready-to-run held-out CDR presets paired with real OASIS-1 test MRI slices for fast demos. |
| 4 | Long GPU Inference UX | **A)** `300 s` configurable timeout + wait notice + lock visibility vs **B)** `60 s` short timeout | **4A** | Prevents client disconnects during `~142–150 s` cold Mistral-7B RAG calls on RTX 3060. |
| 5 | Modularity & Testing | **A)** Separate `api_client.py` + `app.py` + `MockTransport` + `AppTest` + live dual-server check vs **B)** Monolithic script | **5A** | Deterministic offline CI tests alongside verified FastAPI (`8000`) + Streamlit (`8501`) integration. |

---

## 6. Verification

### 6.1 Full `pytest` Suite (All Modules M1–M9)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Observed output:
```text
================== 60 passed, 1 warning in 99.68s (0:01:39) ==================
```
The 6 new tests in `tests/test_frontend.py` verified:
1. `MediAssistClient.get_health()` (`200`, `500 -> APIError`, `ConnectError -> APIError`).
2. `MediAssistClient.run_assessment()` multipart payload encoding (`patient_id`, `tabular_data`, `selected_agents`, `query`, `mri_file`) and `fetch_heatmap_bytes()`.
3. `MediAssistClient.send_chat()` (`200` reply/history and `404 -> APIError(status_code=404)`).
4. `parse_shap_drivers()`, `build_cdr_probabilities_figure()` (5 stages + highlight color `#2563eb`), and `build_shap_drivers_figure()` (diverging `#dc2626`/`#0d9488`, sorted top-down, `None` on empty list).
5. `load_sample_presets()` returning valid held-out presets with existing MRI PNG files and `[]` cleanly on missing paths.
6. `streamlit.testing.v1.AppTest` booting `frontend/app.py` with mocked `/health` — zero exceptions, mandatory medical disclaimer visible, 3 tabs rendered cleanly.

### 6.2 Live Dual-Server Verification (`uvicorn :8000` + `streamlit :8501`)
Spawning both live servers cleanly and driving `MediAssistClient` + OASIS preset #0 against real RTX 3060 inference produced:
- **Streamlit (`127.0.0.1:8501`):** `GET /_stcore/health` → `200 ("ok")`; `GET /` → `200` (`7,863` HTML bytes).
- **`MediAssistClient.get_health()`:** `status="ok"`, `gpu_name="NVIDIA GeForce RTX 3060 Laptop GPU"`, `active_sessions=0`.
- **Loaded Preset:** `CDR 0.0 — Tabular: OAS2_0008_MR1 | MRI: OAS1_0002_MR1_s131.png` (`48,876` bytes).
- **Live Assessment (`POST /assess`, Tabular + CV):** `session_id="16f7983a379542a69558a99e37e75e97"`, `predicted_cdr=0.0`, `cv_confidence=0.9217`, `heatmap_url="/heatmaps/OAS2_0008_MR1_gradcam.png"`, fetched `63,362`-byte Grad-CAM PNG in `2.911 s`, rendered 5 CDR probability bars and 5 TreeSHAP drivers cleanly.

---

## 7. Pitfalls & Lessons

1. **`AppTest.from_file()` Relative Path Resolution:** Streamlit resolves relative paths passed to `AppTest.from_file("frontend/app.py")` relative to the *test file's directory* (`tests/frontend/app.py`), not the repository root! Always resolve the entrypoint from `Path(__file__).resolve().parent.parent / "frontend" / "app.py"`.
2. **Avoid Dual Default-Value + `session_state` Widget Assignment:** Initializing all widget defaults once inside `_init_session_state()` lets `"Load Sample"` and `"Reset Form"` cleanly overwrite `st.session_state[key]` before main-tab widgets execute without triggering Streamlit's duplicate-default warnings.
3. **Env-Configurable API Base URL for M10 Docker Compose:** Reading `MEDIASSIST_API_URL` (`http://127.0.0.1:8000` locally, overridable to `http://backend:8000` inside `docker-compose.yml`) prepares `frontend/app.py` for containerized deployment with zero code edits.

---

## 8. How to Run It

Open **two terminals** inside `d:\AI projects\mediassist-ai` with `.venv`:

**Terminal 1 — FastAPI Backend (`8000`):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Dashboard (`8501`):**
```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```
Then open `http://localhost:8501` in your browser. To point the UI to another backend host or timeout:
```powershell
$env:MEDIASSIST_API_URL = "http://127.0.0.1:8000"
$env:API_TIMEOUT_SECONDS = "300"
```

---

## 9. Understanding Check

1. Why does `frontend/app.py` use `st.session_state` to initialize form defaults instead of passing `value=...` directly inside every widget call?
2. Why does `AppTest.from_file()` fail if passed `"frontend/app.py"` inside `tests/test_frontend.py`, and how is that fixed?
3. Why was `MediAssistClient` built inside `frontend/api_client.py` with an optional `transport: httpx.BaseTransport | None` parameter?
4. How does M9 avoid crashing during cold 4-bit NF4 Mistral-7B RAG calls on the 6 GB RTX 3060?

### Answers
1. Streamlit reruns `app.py` on every interaction; initializing keys once in `st.session_state` avoids conflicting widget defaults and allows sidebar buttons (`Load Sample`, `Reset Form`) to mutate widget state cleanly before the main-tab widgets render.
2. Streamlit resolves relative paths in `AppTest.from_file()` relative to the *caller test file's folder* (`tests/`), so tests must resolve the path from `Path(__file__).resolve().parent.parent`.
3. Passing `httpx.MockTransport` enables deterministic offline `pytest` tests of multipart requests, heatmaps, and HTTP 404/500 error handling without spinning up FastAPI or CUDA.
4. `DEFAULT_TIMEOUT_SECONDS` defaults to `300 s` (`API_TIMEOUT_SECONDS`), RAG warnings inform the clinician of `~2–3 min` cold latency, and `st.session_state["is_running"]` prevents duplicate form submissions while `gpu_lock` is held.

---

## 10. What Comes Next

- **Module M10 — Docker & Deployment (`Dockerfile`, `docker-compose.yml`, `.dockerignore`):** Containerizes the FastAPI backend (with CUDA/volume mounts for local `models/` and `data/vectorstore/`) and the Streamlit frontend (`MEDIASSIST_API_URL=http://backend:8000`), verifying end-to-end containerized startup and documentation.
