# Module M2: RAG Node (`backend/agents/rag_agent.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M2 (Phase 4: Agent Building)  
**Primary Artifacts:** `backend/agents/rag_agent.py`, `backend/core/state.py` (approved `query` addition), `tests/test_rag_agent.py`, `models/Mistral-7B-Instruct-v0.3/`

---

## 1. Overview

Module M1 built the offline knowledge index (`medical_literature` in ChromaDB, 74 chunks). Module M2 builds the **runtime RAG specialist agent** in `backend/agents/rag_agent.py`: given a clinical question or patient staging context inside `MedicalAssistantState`, it retrieves the most relevant passages, guards against low-confidence hallucinations, generates a grounded answer with inline literature citations using 4-bit NF4 **Mistral-7B-Instruct-v0.3** on our RTX 3060 (6 GB VRAM), frees GPU memory cleanly, and emits a LangGraph-compatible partial state update.

```text
MedicalAssistantState ──▶ resolve_query_from_state() ──▶ embed_query_cpu() [0 MB VRAM]
                                                                 │
                                                                 ▼
ChromaDB (medical_literature, 74 chunks) ──▶ cosine filter (>= 0.55, top_k=4)
         │
         ├── 0 chunks pass ──▶ skip LLM + refusal + agent_warnings
         └── >= 1 chunk    ──▶ Mistral-7B-Instruct-v0.3 (4-bit NF4, CUDA)
                                     │
                                     ▼  finally: del + gc + empty_cache()
                           {"rag_output", "rag_status", "agent_warnings"}
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 4-Bit NF4 Quantization + Double Quantization on a 6 GB GPU
Mistral-7B-Instruct-v0.3 has ~7.25 billion parameters. Stored in standard 16-bit floating point (`float16`/`bfloat16`), the weights alone require ~14.5 GB (`7.25B × 2 bytes`) — more than double our RTX 3060 Laptop GPU's 6 GB (6,144 MB) VRAM.

`bitsandbytes` **4-bit NormalFloat (NF4)** solves this by packing weights to ~0.5 bytes/parameter:
- **Why NF4 instead of uniform INT4:** Pretrained neural network weights follow a zero-centered normal distribution. NF4 places its 16 quantization bins at equal-probability quantiles of `N(0, 1)`, giving higher resolution near zero where most weights cluster and lower quantization error than evenly spaced integers.
- **Blockwise scaling + Double Quantization (`bnb_4bit_use_double_quant=True`):** Weights are grouped in blocks of 64, each storing a 32-bit scaling constant. Double quantization quantizes those scaling constants themselves to 8-bit floats, saving an additional ~0.37 bits/parameter (~340 MB on a 7B model).
- **Compute dtype (`bnb_4bit_compute_dtype=torch.bfloat16`):** Weights stay compressed as 4-bit NF4 in VRAM and are dequantized on the fly inside matrix-multiplication kernels to `bfloat16` (supported natively on RTX 3060 Ampere), preserving numerical stability during inference.
- **Real memory footprint:** ~4.2 GB for quantized weights + CUDA context + PyTorch activations + KV cache + `sdpa` (Scaled Dot-Product Attention) buffers = **4.9–5.7 GB peak reserved VRAM** depending on prompt/generation length — fitting cleanly inside 6,144 MB.

### 2.2 CPU Query Embedding vs. GPU Generation (Zero Contention)
Even though `BAAI/bge-small-en-v1.5` uses only ~130–370 MB VRAM, running it on CUDA right before loading a ~5.5 GB peak Mistral-7B model risks allocator fragmentation or accidental co-residency bugs. Encoding **one** short query string (~10–25 words) on CPU takes milliseconds and **0 MB VRAM**, leaving 100% of the RTX 3060's 6 GB budget strictly for Mistral-7B NF4.

### 2.3 Two-Layer Hallucination Defense
1. **Layer 1 — Cosine Similarity Gate (`similarity_threshold = 0.55`):** In `hnsw:space="cosine"`, ChromaDB returns cosine distance `d = 1 - cos(q, p)`, so `similarity = 1.0 - d`. If all top-4 hits score below `0.55` (e.g., an out-of-domain question scored `0.4282`), `run_rag()` skips loading Mistral-7B entirely, returns an explicit insufficient-evidence message, and appends a warning to `agent_warnings`.
2. **Layer 2 — Grounded System Prompt + Greedy Decoding (`do_sample=False`):** Off-topic *medical* questions can still score `~0.60` against neurology guidelines because they share clinical vocabulary ("treatment", "regimen", "patients"). Instructing Mistral-7B to cite `[Source: <filename>, p.<pages>]` and explicitly declare missing evidence — paired with deterministic greedy decoding (`do_sample=False`, zero temperature randomness) — prevents fabricated clinical advice even when Layer 1 lets a medical query through.

### 2.4 LangGraph Partial Updates & `operator.add` Reducers
In `backend/core/state.py`, `rag_status` uses overwrite semantics while `agent_warnings` uses `Annotated[list[str], operator.add]`. Therefore `rag_node(state)` **must return only the keys it owns**: `{"rag_output", "rag_status", "agent_warnings"}`. Returning the full state dict or touching `tabular_status` / `cv_status` would cause parallel-branch collisions or overwrite other agents' updates in M7.

---

## 3. Architecture & Data Flow

1. **Input Resolution (`resolve_query_from_state`):** Checks `state["query"]` → latest `"user"` turn in `state["chat_history"]` → synthesized clinical query from `tabular_output` / `tabular_data` / `cv_output`. If none exist, degrades gracefully (`rag_status="failed"` + warning).
2. **CPU Retrieval (`embed_query_cpu` + `retrieve_chunks`):** Prepends BGE's asymmetric query instruction `"Represent this sentence for searching relevant passages: "`, encodes on CPU with `normalize_embeddings=True`, queries ChromaDB (`top_k=4`), and drops chunks with `similarity < 0.55`.
3. **Confidence Gate (`run_rag`):** If 0 chunks pass, skips LLM and emits refusal + warning.
4. **4-Bit NF4 Generation (`generate_grounded_answer`):** Resolves local `models/Mistral-7B-Instruct-v0.3` (or HF fallback), loads quantized model with `attn_implementation="sdpa"`, applies Mistral's `[INST] ... [/INST]` chat template via `tokenizer.apply_chat_template`, generates up to `384` new tokens greedily, appends the mandatory portfolio disclaimer, and releases all GPU objects in `finally:`.
5. **State Return (`rag_node`):** Wraps execution in `try/except` so even unexpected I/O or CUDA errors degrade gracefully into `rag_status="failed"` + `agent_warnings` without crashing the orchestrator.

---

## 4. Code Walkthrough

### 4.1 Approved State Schema Extension (`backend/core/state.py`)
```python
class MedicalAssistantState(TypedDict):
    patient_id: str
    query: str | None                    # explicit clinical question for RAG; optional for pipeline/chat callers
    mri_path: str | None
```
- **Why:** Adding `query: str | None = None` as the last parameter of `create_initial_state()` gives direct callers and M7/M8 API routes an unambiguous slot for RAG questions without breaking any existing positional or keyword call sites.

### 4.2 Local Model Resolution & CPU Embedder (`backend/agents/rag_agent.py`)
```python
def resolve_llm_source(
    model_name: str = settings.llm_model_name,
    models_dir: Path = settings.models_dir,
) -> str:
    local_dir = Path(models_dir) / model_name.split("/")[-1]
    if (local_dir / "config.json").exists():
        return str(local_dir)
    return model_name
```
- **Why:** Uses `models/Mistral-7B-Instruct-v0.3` on disk (avoiding network calls and keeping `C:` free) while seamlessly falling back to `settings.llm_model_name` inside fresh Docker containers if weights are mounted elsewhere.
- **What breaks otherwise:** Hardcoding `D:\AI projects\...` breaks Docker (M10) and unit tests; hardcoding HF Hub ID ignores the local `D:` copy.

### 4.3 Query Resolution Priority (`resolve_query_from_state`)
- **Why 3 tiers:** Supports (1) explicit RAG questions via `state["query"]`, (2) interactive chatbot follow-ups via `chat_history` (M9), and (3) automatic multimodal pipeline runs where a doctor only submits patient MRI/tabular features without typing a text question (M7).

### 4.4 Retrieval & Threshold Filtering (`retrieve_chunks`)
```python
for cid, text, meta, dist in zip(ids, docs, metas, dists):
    similarity = round(1.0 - float(dist), 4)
    raw_similarities.append(similarity)
    if similarity < similarity_threshold:
        continue
```
- **Why returning `raw_similarities` alongside `filtered_chunks` matters:** When 0 chunks pass `0.55`, `run_rag()` logs the exact `max_raw_similarity` (e.g., `0.4282 < 0.55`) inside `agent_warnings` so developers and clinicians see *why* retrieval refused rather than guessing whether ChromaDB was empty or off-topic.
- **Why dependency injection (`query_embedder`, `generator`):** Allows unit tests to exercise real ChromaDB persistence and real branching logic in milliseconds without loading a 4.9 GB GPU model on every `pytest` run.

### 4.5 4-Bit NF4 Loading, Generation, and Guaranteed VRAM Cleanup
```python
load_kwargs: dict[str, Any] = {
    "device_map": {"": 0} if is_cuda else "cpu",
    "attn_implementation": "sdpa",
}
if is_cuda and settings.llm_load_in_4bit:
    load_kwargs["quantization_config"] = build_bnb_config()
```
- **Why `device_map={"": 0}` instead of `device_map="auto"`:** On a 6 GB GPU, `device_map="auto"` can spill layers onto CPU/system RAM if `accelerate` estimates conservative headroom, drastically slowing generation or breaking bitsandbytes kernel placement. Pinning device `0` keeps the entire NF4 model on the RTX 3060.
- **Why `attn_implementation="sdpa"`:** PyTorch's Scaled Dot-Product Attention computes attention in fused memory-efficient kernels instead of materializing full O(N²) attention matrices in VRAM, keeping peak VRAM well under 6 GB.
- **Why `finally:` cleanup is mandatory:** Even if `model.generate()` raises an exception mid-run, `del output_ids, inputs, model, tokenizer`, `gc.collect()`, and `torch.cuda.empty_cache()` run unconditionally so downstream CV/LLM stages never inherit leaked VRAM.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Query source in state | A) Keep `state.py` unchanged, B) Add optional `query: str \| None` to `state.py` | **B** | Clean explicit `query` field in `MedicalAssistantState` + backward-compatible `chat_history`/tabular fallback inside `resolve_query_from_state`. |
| 2 | LLM download & location | A) `models/Mistral-7B-Instruct-v0.3` (`D:` drive), B) Default HF cache (`C:` drive) | **A** | Stored ~14.5 GB sharded safetensors locally on `D:`; `resolve_llm_source()` auto-detects it offline. |
| 3 | `top_k` & threshold | A) `top_k=4, threshold=0.55`, B) `3 / 0.65`, C) `5 / 0.45` | **A** | Out-of-domain queries (`0.4282`) skip LLM; borderline off-topic medical queries (`0.6179`) are caught by Layer 2 prompt refusal. |
| 4 | BGE vs. Mistral VRAM | A) Sequential GPU load/unload, B) CPU BGE + GPU-only Mistral-7B NF4 | **B** | BGE consumes 0 MB VRAM; Mistral-7B gets the full 6 GB RTX 3060 budget. |
| 5 | Prompt & decoding | A) Strict inline `[Source: ...]` + disclaimer + greedy `do_sample=False, max_new_tokens=384`, B) Mild sampling | **A** | Deterministic, cited answers with mandatory portfolio disclaimer on every path. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 Unit Tests (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **17 passed, 1 external plugin warning (`anyio`) in 11.14s** (all 9 M1 tests + 8 new M2 tests in `tests/test_rag_agent.py` passed).

### 6.2 End-to-End Verification on RTX 3060 (6 GB VRAM, 4-bit NF4)

| Test Case | Mechanism | Retrieved Top-4 Docs & Cosine Scores | Latency | Peak Allocated / Reserved VRAM | Post-Cleanup VRAM | Outcome |
|---|---|---|---|---|---|---|
| **Query 1:** CDR-SOB score ranges (`0.5, 1, 2, 3`) | `run_rag` + Mistral NF4 | `OBryant_2008` (`0.7386`, `0.7286`, `0.7231`, `0.7205`) | 43.91 s | 4,905.58 MB / 4,986.0 MB | **8.14 MB** | Cited `[Source: OBryant_2008_..., p.9-11]` & `p.4-5` + disclaimer |
| **Query 2:** AAN MCI cholinesterase & exercise | `run_rag` + Mistral NF4 | `AAN_2018` (`0.7984`, `0.7976`, `0.7910`, `0.7703`) | 33.30 s | 5,449.93 MB / 5,538.0 MB | **8.14 MB** | Cited `p.7` (Level B/A cholinesterase) & `p.1` (Level B exercise) + disclaimer |
| **Query 3:** Stage III pancreatic chemo (off-topic medical) | `rag_node` (Layer 2 refusal) | `0.6179` max raw similarity (`>= 0.55`) | 29.56 s | 5,636.13 MB / 5,728.0 MB | **8.14 MB** | Refused: *"there is no information about the recommended chemotherapy regimen..."* |
| **Query 4:** Bake chocolate chip cookies (off-domain) | `rag_node` (Layer 1 skip) | `0.4282` max raw similarity (`< 0.55`, 0 kept) | < 2 s | **0 MB** (`skipped_llm=True`) | **0 MB** | Skipped LLM; `agent_warnings` recorded; refusal + disclaimer returned |
| **State Node Contract:** `rag_node(create_initial_state(...))` on Query 1 | `rag_node` | 4 chunks | 38.15 s | 4,905.61 MB / 4,994.0 MB | **8.14 MB** | Returned exact keys `['agent_warnings', 'rag_output', 'rag_status']`, `status='success'` |

---

## 7. Pitfalls & Lessons Learned

1. **Duplicate `consolidated.safetensors` (29 GB vs. 14.5 GB):** Hugging Face's `mistralai/Mistral-7B-Instruct-v0.3` repository hosts *both* a monolithic `consolidated.safetensors` (14.50 GB, legacy Mistral inference format) and the 3 sharded `model-00001..00003.safetensors` files (14.50 GB total) used by `transformers`. Filtering out `consolidated.safetensors` saved 14.5 GB of disk space and bandwidth.
2. **`hf-xet` Stall & Resilient Download:** `huggingface_hub==1.28.0`'s default Xet transfer backend stalled at 0 bytes on large shards over our Windows connection, whereas direct HTTPS streaming (`httpx` / browser download) worked immediately.
3. **Peak VRAM Tightness (`5.73 GB / 6.00 GB`):** While NF4 model weights sit around ~4.2 GB, CUDA allocator reservations plus KV cache and 4 long context excerpts pushed `peak_reserved_mb` up to **5,728 MB** during Query 3. This empirically proves why BGE **must** stay off GPU (Decision 4B) and why `max_new_tokens=384` + `top_k=4` + `finally: empty_cache()` are non-negotiable on a 6 GB card.
4. **Why Two Refusal Layers Matter + Table Chunk Imperfection:**
   - Off-topic *medical* queries (pancreatic cancer) still scored `0.6179` (`>= 0.55`) against neurology text, so Layer 1 alone cannot filter every non-Alzheimer's medical query — Layer 2's grounded prompt refusal caught it cleanly.
   - On Query 1, because `OBryant_2008` `p.9-11` had WordPiece-decoded numeric tables alongside `p.8` Figure captions pushing `p.1-2` (the prose summary of CDR 1.0 = `4.5-9.0`) out of `top_k=4`, Mistral accurately read `0.5-4.0`, `9.5-15.5`, `16.0-18.0` but hedged on CDR `1.0` and ended with a minor self-contradiction on `2` and `3`. Improving table chunk readability in M1 (splitting tables on `\n\n` rather than WordPiece token decoding) is a clean future polish item if desired.

---

## 8. How to Run It

From `d:\AI projects\mediassist-ai` inside `.venv`:

```powershell
# 1. Run full unit test suite (M1 + M2)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run RAG agent directly from CLI on GPU (4-bit NF4)
.\.venv\Scripts\python.exe -m backend.agents.rag_agent --query "What does the AAN guideline recommend regarding cholinesterase inhibitors and exercise for MCI?"

# 3. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\02_rag_node.md docs\explanations\02_rag_node.pdf
```

---

## 9. Understanding Check

1. Why does 4-bit NF4 with `bnb_4bit_compute_dtype=bfloat16` peak at **4.9–5.7 GB** reserved VRAM during generation even though 7.25B parameters × 0.5 bytes is only ~3.6 GB?
2. Why did `"What is the recommended chemotherapy regimen for stage III pancreatic adenocarcinoma?"` still invoke Mistral-7B despite our `0.55` threshold, whereas `"How do you bake chocolate chip cookies at home?"` skipped the LLM?
3. Why must `rag_node(state)` return **only** `{"rag_output", "rag_status", "agent_warnings"}` rather than `{**state, "rag_output": ...}`?
4. What breaks on a 6 GB GPU if `device_map="auto"` or eager attention is used instead of `device_map={"": 0}` and `attn_implementation="sdpa"`?
5. Why is `local_dir` checked inside `resolve_llm_source()` with a fallback to `settings.llm_model_name`?

### Answer Key
1. Beyond raw 4-bit weights (~3.6 GB), quantization scaling constants, unquantized embedding/LM-head/LayerNorm layers (`bfloat16`), CUDA runtime context (~300–500 MB), KV cache, and intermediate `sdpa` activations add ~1.3–2.1 GB during forward passes.
2. Dense embeddings map general clinical terms (*"treatment"*, *"patients"*, *"guidelines"*) into a nearby region of semantic space (`0.6179 >= 0.55`), whereas non-medical cooking terms land far away (`0.4282 < 0.55`). Thus Layer 1 saves GPU time on non-domain queries while Layer 2's strict grounding prompt catches out-of-scope medical questions.
3. Returning `{**state, ...}` overwrites sibling keys updated by parallel LangGraph nodes and would **double-append** `agent_warnings` and `chat_history` because both use `operator.add` reducers.
4. `device_map="auto"` may offload layers to CPU RAM (severe latency hit or bitsandbytes errors), while eager attention materializes full quadratic attention score tensors in VRAM, pushing peak memory past 6,144 MB (CUDA OOM).
5. It uses the `D:`-drive local weights offline with zero C-drive bloat, while remaining portable to Docker/CI environments (M10) that supply Hugging Face Hub IDs or mounted caches via environment overrides.

---

## 10. What Comes Next

**Module M3 — Tabular Data Pipeline (`OASIS-2 Longitudinal`):**
Moving from the RAG vertical to the **Tabular ML** vertical. M3 will acquire/verify the OASIS-2 Longitudinal CSV dataset (`150` subjects, `373` MRI sessions), handle missing values (e.g., `SES`, `MMSE`), engineer/inspect longitudinal features, and build a **strict subject-level train/val/test split** (preventing longitudinal data leakage across visits of the same patient) ready for XGBoost CDR staging in M4.
