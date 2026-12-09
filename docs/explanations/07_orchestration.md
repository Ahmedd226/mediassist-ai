# Module M7: Orchestration (`backend/orchestrator/graph.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M7 (Phase 5: Orchestration)  
**Primary Artifacts:** `backend/orchestrator/graph.py`, `backend/orchestrator/__init__.py`, `tests/test_orchestrator.py`

---

## 1. Overview

Modules M1–M6 built the three specialist agents independently (`rag_node`, `tabular_node`, `cv_node`). Module M7 wires them together into a single **LangGraph `StateGraph`** inside `backend/orchestrator/graph.py` over the shared `MedicalAssistantState` contract, enforcing:
- **B+C hybrid validation & mismatch resolution** (`validator_node`),
- **Strict sequential GPU-safe routing** (`tabular -> cv -> rag -> report_assembler`),
- **Graceful degradation** when an agent lacks inputs or raises an error at runtime,
- **Deterministic clinical report assembly** with multimodal concordance checking and mandatory portfolio disclaimer (`report_assembler_node`), and
- **Multi-turn chat follow-ups** (`run_chat_turn`).

```text
START ──▶ validator_node (B+C hybrid: auto-infer or input-gated filter)
               │
               ├──▶ [tabular] ──▶ [cv] ──▶ [rag] ──▶ report_assembler ──▶ END
               │       (CPU)     (ResNet)  (Mistral)   (Markdown + Concordance)
               └── (any missing/unselected node skipped cleanly via conditional edges)
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 LangGraph `StateGraph` & Conditional Routing
Unlike linear Python scripts, a LangGraph `StateGraph` models workflow execution as nodes reading from and returning partial updates to a typed shared dictionary (`MedicalAssistantState`). Conditional edges (`add_conditional_edges`) inspect state keys (`agents_to_run`) after each step to jump directly to the next enabled node — skipping disabled or mismatched agents without complex nested `if/else` boilerplate.

### 2.2 Reducers (`operator.add`) vs. Overwrite Keys & Why Partial Returns Matter
In `backend/core/state.py`:
- `tabular_status`, `cv_status`, `rag_status`, `tabular_output`, `cv_output`, `rag_output`, `final_report` use **overwrite semantics** ("last writer wins").
- `agent_warnings` and `chat_history` use `Annotated[list, operator.add]`.

Whenever a node returns `{"agent_warnings": ["new warning"]}`, LangGraph **concatenates** `existing_warnings + ["new warning"]`. Consequently:
1. Nodes must **never** return `{**state, ...}` — doing so would re-append every existing warning and chat message on every hop (exponential duplication!).
2. Even in `report_assembler_node()` during multi-turn `run_chat_turn()`, we check `existing_set = set(state.get("agent_warnings") or [])` before emitting a concordance warning so carried-over `tabular_output`/`cv_output` don't duplicate the same discordance warning across follow-up chat turns.

### 2.3 B+C Hybrid Routing (`validator_node`)
- **Mode B (Auto-Infer):** When `selected_agents` is empty (`[]`), `validator_node` inspects available inputs (`tabular_data`, `mri_path`, `query`/`chat_history`/clinical context) and runs every feasible agent automatically.
- **Mode C (Explicit Selection + Mismatch Resolution):** When a clinician checks specific agents in the UI (e.g., `["tabular", "cv"]`) without uploading an MRI (`mri_path=None`), `validator_node` drops `"cv"` from `agents_to_run`, sets `cv_status="failed"`, records an explicit mismatch warning in `agent_warnings`, and still executes `"tabular"` cleanly.

### 2.4 Why Strict Sequential Chaining (`tabular -> cv -> rag`) Is Mandatory on 6 GB VRAM
1. **Zero GPU Contention:** `cv_node` (`ResNet-18`, ~`174 MB` peak) completes and runs `torch.cuda.empty_cache()` *before* `rag_node` loads 4-bit NF4 `Mistral-7B-Instruct-v0.3` (~`4.9–5.7 GB` peak reserved). Running CV and RAG in parallel would collide inside the `6,144 MB` RTX 3060 ceiling.
2. **Multimodal Query Synthesis:** When no explicit `query` is provided, `rag_node` runs *after* `tabular_node` and `cv_node` so `resolve_query_from_state()` automatically sees `predicted_cdr` and `predicted_findings` and retrieves literature tailored to the patient's multimodal profile.

---

## 3. Architecture & Data Flow

1. **`validator_node(state)`:** Validates `tabular_data`, `mri_path`, and `query`/`chat_history`/clinical context; computes ordered `agents_to_run ⊆ ["tabular", "cv", "rag"]`; marks mismatched requests `"failed"` with warnings.
2. **Conditional Edges (`_route_after_validator`, `_route_after_tabular`, `_route_after_cv`):** Route sequentially through only the agents present in `agents_to_run`, landing at `report_assembler`.
3. **Specialist Nodes (`tabular_node`, `cv_node`, `rag_node`):** Each catches its own exceptions and returns only its own `<agent>_output`, `<agent>_status`, and new `agent_warnings`.
4. **`report_assembler_node(state)`:** Deterministic `0 MB`-VRAM Markdown builder comparing Tabular vs. CV CDR stages (`_assess_multimodal_concordance`), formatting all agent results, deduplicating warnings, and appending the mandatory portfolio disclaimer.
5. **Public Entrypoints:** `build_graph()` (with injectable node callables for testing), `run_assessment(...)`, and `run_chat_turn(state, user_message)` for follow-up RAG Q&A.

---

## 4. Code Walkthrough (`backend/orchestrator/graph.py`)

### 4.1 Sequential Conditional Edges
```python
builder.add_conditional_edges(
    "validator",
    _route_after_validator,
    {"tabular": "tabular", "cv": "cv", "rag": "rag", "report_assembler": "report_assembler"},
)
```
- **Why:** Guarantees canonical execution order `tabular -> cv -> rag` regardless of what order strings appeared in `selected_agents` (e.g., `["rag", "cv"]` still executes `cv` before `rag` so VRAM stays safe and RAG sees CV findings).

### 4.2 Multimodal Concordance Check (`_assess_multimodal_concordance`)
```python
diff = abs(STAGE_ORDER[tab_cdr] - STAGE_ORDER[cv_cdr])
```
- **Why ordinal index distance (`STAGE_ORDER = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3, 3.0: 4}`):** Distance `0` = Concordant; `1` = Mildly Discordant (adjacent stage); `≥ 2` = Discordant, emitting an explicit clinical-review warning into both `final_report` and `agent_warnings`.

### 4.3 Multi-Turn Chat Without Duplication (`run_chat_turn`)
```python
next_state = dict(state)
next_state["selected_agents"] = ["rag"]
next_state["query"] = msg
next_state["rag_status"] = "pending"
result = compiled.invoke(next_state)
```
- **Why append `user` + `assistant` turns after `compiled.invoke`:** Preserves prior `tabular_output` and `cv_output` (available to both the UI and `report_assembler`) without re-running Tabular/CV or duplicating existing warnings.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | `langgraph` & folder | A) Install `langgraph` (`1.3.0`) inside `backend/orchestrator/graph.py`, B) New `backend/graph/` | **A** | Pinned `langgraph==1.3.0` in `requirements.txt`; zero unused scaffold files. |
| 2 | B+C hybrid validator | A) Auto-infer when empty + graceful mismatch filter when selected, B) Strict abort | **A** | Mismatched requests warn and skip cleanly while valid sibling agents finish. |
| 3 | Execution topology | A) Sequential chain (`validator -> tabular -> cv -> rag -> report_assembler`), B) Parallel | **A** | Zero 6 GB VRAM collision; RAG automatically grounds Tabular + CV outputs. |
| 4 | Report assembler | A) Deterministic Markdown + concordance check, B) Second Mistral-7B synthesis pass | **A** | `0 MB` VRAM, `<5 ms` latency, zero altered probabilities/citations. |
| 5 | Chatbot helper | A) `run_chat_turn(state, user_message)` inside `graph.py`, B) Defer to M8/M9 | **A** | Keeps M8 FastAPI endpoints thin and testable. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 Full Unit Test Suite (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **46 passed, 1 external plugin warning (`anyio`) in 67.84s** (9 M1 + 8 M2 + 5 M3 + 6 M4 + 6 M5 + 6 M6 + 6 new M7 tests in `tests/test_orchestrator.py`).

### 6.2 Real End-to-End Multimodal Run on RTX 3060 (`run_assessment`)
Combined OASIS-2 `test.csv` Row 9 (`tabular_node`, CPU), OASIS-1 `test_slices.csv` `OAS1_0035_MR1_s121.png` (`cv_node`, RTX 3060), and automatic multimodal RAG (`rag_node`, CPU BGE + RTX 3060 4-bit NF4 Mistral-7B, no explicit `query`):
- **Total wall-clock latency:** `150.24 s` (`zero` CUDA OOM; clean sequential GPU handoff).
- **`agents_to_run`:** `['tabular', 'cv', 'rag']` | **Statuses:** `tabular=success`, `cv=success`, `rag=success`.
- **Tabular output:** `CDR 1.0` (`P(1.0)=0.598`), Top TreeSHAP: `Age=66 (+0.53), MMSE=21 (+0.39), EDUC=18 (-0.16), nWBV=0.717 (+0.06), SES=2 (+0.04)`.
- **CV output:** `CDR 0.0 pattern` (`confidence=0.6656`), Grad-CAM saved at `data\processed\cv\heatmaps\DEMO_MULTIMODAL_gradcam.png`.
- **Concordance check:** Flagged `Multimodal discordance: Tabular XGBoost predicted CDR 1.0 whereas MRI CV predicted CDR 0.0 (2 ordinal stages apart); clinician review advised.`
- **RAG output:** Retrieved 4 chunks (`OBryant_2008` `0.7995`, `0.7869`, `0.7796`; `Franko_Joly_2013` `0.7821`) and generated a grounded synthesis explicitly noting the discrepancy between `CDR 1.0 / MMSE 21` and `CDR 0.0` MRI findings, plus mandatory disclaimer.

### 6.3 Real Graceful-Degradation Run (`DEMO_DEGRADE`)
Called `run_assessment(patient_id='DEMO_DEGRADE', mri_path=None, tabular_data=tab_dict, selected_agents=['tabular', 'cv'])`:
- **`agents_to_run`:** `['tabular']` | **Statuses:** `tabular=success`, `cv=failed`, `rag=pending`.
- **Warnings:** `"Validator mismatch: 'cv' agent was requested but mri_path is missing; skipped gracefully."` + OASIS-2 coverage note.

---

## 7. Pitfalls & Lessons Learned

1. **`operator.add` Reducers Across Multi-Turn Runs:** Calling `report_assembler_node` again during a follow-up `run_chat_turn` would re-emit the same multimodal concordance warning via `operator.add` if it didn't check `existing_set = set(state.get("agent_warnings") or [])` first. Deduplicating newly emitted warnings against existing state keeps `chat_history` and `agent_warnings` clean across turns.
2. **End-to-End Runtime (~150 s Cold Load):** In M7, `rag_node` loads 4-bit NF4 Mistral-7B from disk (~33 s weight load + generation) and `cv_node` loads ResNet-18 from disk per call so GPU VRAM returns to near-zero between agents. That keeps 6 GB VRAM 100% safe, while showing M8/M9 should execute assessments asynchronously / show progress spinners rather than blocking short HTTP timeouts.
3. **Mistral `max_new_tokens=384` Truncation on Long Multimodal Prompt:** Notice the final sentence of RAG's answer (`"However, it is important to monitor"`) stopped right at the `384`-token generation cap because the multimodal prompt was detailed. Raising `max_new_tokens` slightly (e.g. `512`) or keeping RAG concise is an easy tuning knob in M8 if desired.

---

## 8. How to Run It

From `d:\AI projects\mediassist-ai` inside `.venv`:

```powershell
# 1. Run full unit test suite (M1-M7)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run end-to-end multimodal demo via CLI
.\.venv\Scripts\python.exe -m backend.orchestrator.graph --demo-test-row 9

# 3. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\07_orchestration.md docs\explanations\07_orchestration.pdf
```

---

## 9. Understanding Check

1. Why must every LangGraph node return **only** its modified keys (and only *newly* added list items for `agent_warnings`) rather than returning `{**state, ...}`?
2. Why does `build_graph()` force the order `tabular -> cv -> rag` regardless of what order the user passed in `selected_agents`?
3. What happens in `validator_node()` when `selected_agents=["tabular", "cv"]` and `mri_path=None`, vs. when `selected_agents=[]`?
4. Why did we pick a deterministic Markdown `report_assembler_node` instead of running Mistral-7B a second time to summarize the report?
5. In the real multimodal verification run (`DEMO_MULTIMODAL`), why did `report_assembler_node` emit a `Multimodal discordance` warning, and why did RAG explicitly mention that discrepancy?

### Answer Key
1. Because `agent_warnings` and `chat_history` use `operator.add` reducers (`existing + update`). Returning `{**state}` re-concatenates old list items (duplicating them) and overwrites sibling statuses if parallelized.
2. Sequential ordering ensures `cv_node` (`ResNet-18`) frees GPU memory *before* `rag_node` loads 4-bit NF4 `Mistral-7B` (`~5.7 GB` peak), and lets `rag_node` synthesize clinical queries from `tabular_output` + `cv_output`.
3. With explicit selection `["tabular", "cv"]` and `mri_path=None`, `validator_node` drops `"cv"`, sets `cv_status="failed"`, logs a mismatch warning, and runs `"tabular"`. With `selected_agents=[]`, it auto-infers feasible agents without marking absent inputs as failed.
4. Deterministic assembly uses `0 MB` VRAM, finishes in `<5 ms`, cannot hallucinate or alter numeric probabilities/citations, and saves another ~35–45 s LLM reload.
5. Tabular XGBoost predicted `CDR 1.0` while CV ResNet-18 predicted `CDR 0.0` (2 ordinal stages apart in `STAGE_ORDER`), triggering the `diff >= 2` warning; because `rag_node` ran afterward, its synthesized query contained both findings so Mistral-7B addressed the mismatch directly.

---

## 10. What Comes Next

**Module M8 — FastAPI Backend (`backend/api/main.py`):**
Phase 5 wraps our verified LangGraph orchestrator (`run_assessment`, `run_chat_turn`) into a clean **FastAPI** service with Pydantic request/response schemas, MRI file upload handling, health/status endpoints, in-memory session storage for follow-up chat turns, CORS/disclaimer headers, and `TestClient` API tests ready for the M9 Streamlit UI.
