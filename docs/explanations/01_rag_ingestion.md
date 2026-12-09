# Module M1: RAG Literature Ingestion (`backend/scripts/ingest_literature.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M1 (Phase 4: Agent Building)  
**Primary Artifacts:** `backend/scripts/ingest_literature.py`, `tests/test_ingest_literature.py`, `data/vectorstore/` (`medical_literature` ChromaDB collection)

---

## 1. Overview

The RAG (Retrieval-Augmented Generation) agent in MediAssist AI grounds clinical explanations and CDR staging rationale in peer-reviewed open-access literature rather than unverified LLM parametric memory. Before the RAG LangGraph node (Module M2) can retrieve evidence at query time, the source literature must be parsed, cleaned, split into embedding-safe chunks, vectorized, and persisted in a vector database.

Module M1 builds that **offline, rerunnable ingestion pipeline** in `backend/scripts/ingest_literature.py`. It sits at the foundation of the RAG vertical:

```text
data/raw/literature/*.pdf  ──(M1: ingest_literature.py)──▶  data/vectorstore/ (ChromaDB)  ──(M2: rag_agent.py)──▶  Mistral-7B Grounded Citations
```

All configuration (model name, embedding dimension, chunk size/overlap, collection name, directories) is read exclusively from the locked `Settings` singleton in `backend/core/config.py`. Every stored chunk receives a deterministic SHA-256 `chunk_id` matching the contract documented in `backend/core/state.py` (`RetrievedChunk`).

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Dense Vector Embeddings & Cosine Similarity
Keyword search (BM25 / TF-IDF) matches exact surface strings: searching `"hippocampal shrinkage"` misses a passage written as `"medial temporal lobe atrophy rate"`. **Dense embeddings** map variable-length text into a fixed-dimensional vector space (384 dimensions for `BAAI/bge-small-en-v1.5`) trained via contrastive learning so semantically equivalent clinical phrasing lands at small angles apart.

When both passage vectors `p` and query vectors `q` are **L2-normalized** (`‖p‖₂ = ‖q‖₂ = 1`), cosine similarity reduces to a simple dot product:

> `sim(q, p) = (q · p) / (‖q‖₂ · ‖p‖₂) = q · p ∈ [-1, 1]`

ChromaDB stores cosine *distance* `d = 1 - sim(q, p)` inside an HNSW (Hierarchical Navigable Small World) index when configured with `{"hnsw:space": "cosine"}`. We therefore recover cosine similarity as `1.0 - distance`.

### 2.2 `BAAI/bge-small-en-v1.5`: 512-Token Cap & Asymmetric Query Prefix
- **Hard context limit (512 WordPiece tokens):** Any text longer than 512 tokens fed into BGE-small is silently truncated at token 512, meaning facts near the end of an oversized chunk become invisible to retrieval. Locking `chunk_size = 400` in `config.py` leaves a **112-token safety margin** below 512.
- **Tokenizer mismatch risk:** Estimating tokens with `len(text.split())` or GPT's `tiktoken` undercounts WordPiece subword splits on medical terminology (`hippocampal` → `hip`, `##po`, `##camp`, `##al`; `cholinesterase` → multiple subwords). Counting tokens directly with `AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")` guarantees zero silent truncation.
- **Asymmetric prefixing:** BGE-en-v1.5 was trained *asymmetrically*: documents/passages are embedded **raw** (no prefix), while short retrieval queries prepend `"Represent this sentence for searching relevant passages: "`. Putting the prefix on chunks at ingestion time would corrupt passage embeddings; it belongs **only** on queries (used in `verify_retrieval()` and M2).

### 2.3 Chunk Size = 400 & Overlap = 80
Splitting documents introduces boundary loss: a claim introduced in sentence `k` and quantified in sentence `k+1` loses its link if a chunk boundary falls between them.
- **400 tokens** (~280–320 English words) is large enough to hold a complete clinical recommendation plus its rationale, yet small enough that top-`k` retrieval in M2 fits comfortably inside Mistral-7B's prompt without drowning out the exact answer.
- **80 tokens** (20% overlap) carries the trailing sentences of chunk $i$ into the start of chunk $i+1$, preserving cross-boundary context without inflating storage excessively.

### 2.4 Deterministic SHA-256 IDs & Upsert Idempotency
If ingestion used `uuid4()` or ChromaDB auto-IDs, running the script twice would insert duplicate vectors (`74 -> 148 -> 222` chunks), skewing top-$k$ results with 3 copies of the exact same paragraph. By hashing `source_document:chunk_index` with SHA-256 (`make_chunk_id`) and calling `collection.upsert(...)`, re-running ingestion overwrites matching IDs in place while keeping the collection count constant. Adding `--reset` handles the complementary case: if a PDF is removed or shrunk, `--reset` drops and recreates the collection so no orphaned high-index chunks survive.

### 2.5 6 GB VRAM Discipline (RTX 3060)
Although `BAAI/bge-small-en-v1.5` (~33M parameters, FP32) is tiny compared to Mistral-7B (~4.2 GB in NF4), MediAssist AI's hard rule is **explicit VRAM lifecycle hygiene**: reset peak stats before loading, measure peak allocation, delete the model reference, run `gc.collect()`, and call `torch.cuda.empty_cache()` in a `finally` block so the GPU returns to near-zero allocation before any downstream LLM or CNN loads.

---

## 3. Architecture & Data Flow

```text
  [3 Locked Open-Access PDFs in data/raw/literature/]
                          │
                          ▼  extract_pdf_pages()  [pymupdf, sort=False]
              list[PageText(page_number, raw_text)]
                          │
                          ▼  trim_references_section() + clean_page_text()
        Cleaned PageText list + CleaningAudit (logged)
        (NFKC ligatures, hyphen rejoin, boilerplate strip,
         References trimmed; post-ref Figure/Table retained)
                          │
                          ▼  split_into_sentences() + chunk_pages()
   list[ChunkRecord(chunk_id=SHA256(doc:idx), token_count<=400)]
                          │
                          ▼  embed_chunks() [BGE-small on CUDA, normalize=True]
     384-dim unit vectors + VRAM stats ──▶ finally: del + empty_cache()
                          │
                          ▼  upsert_to_chromadb() [hnsw:space="cosine"]
        data/vectorstore/  (Collection: "medical_literature")
                          │
                          ▼  verify_retrieval() [--verify, BGE query prefix]
           Top-3 sanity hits per clinical query
```

---

## 4. Code Walkthrough (`backend/scripts/ingest_literature.py`)

### 4.1 Deterministic Chunk IDs
```python
def make_chunk_id(source_document: str, chunk_index: int) -> str:
    """Return deterministic SHA-256 hex ID for `source_document:chunk_index`."""
    payload = f"{source_document}:{chunk_index}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
```
- **Why:** Matches the `RetrievedChunk.chunk_id` contract in `backend/core/state.py`. Using `pdf_path.name` (filename only, not OS-specific full path) ensures identical IDs on Windows development machines and Linux Docker containers (M10).
- **What breaks otherwise:** Random IDs duplicate chunks on rerun; absolute paths produce different hashes across Windows vs. Docker (`/app/data/...` vs. `D:\AI projects\...`).

### 4.2 Column-Preserving PDF Extraction
```python
with pymupdf.open(pdf_path) as doc:
    for idx, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=False)
        pages.append(PageText(page_number=idx, text=text))
```
- **Why:** Two of our three papers (Franko & Joly 2013 in *PLOS ONE*; Petersen et al. 2018 in *Neurology*) use **2-column academic layouts**. Setting `sort=True` sorts text spans globally by `(y, x)` across the whole page width, interleaving left-column and right-column lines into unreadable sentences. MuPDF's default `sort=False` follows PDF stream/block reading order column by column.
- **Why `import pymupdf` instead of `import fitz`:** PyMuPDF 2.2 emits a `FutureWarning` when importing the legacy `fitz` alias.

### 4.3 Academic Normalization & Section-Bounded Reference Trimming
`_normalize_lines()` runs `unicodedata.normalize("NFKC", text)` first so PDF ligatures such as `beneﬁt` (`\ufb01`) and `deﬁcits` become standard ASCII `benefit` and `deficits` before tokenization, and strips running footers/watermarks (`NIH-PA Author Manuscript`, `PLOS ONE | www.plosone.org`, standalone page numbers, Neurology copyright lines).

Crucially, `trim_references_section()` inspects lines **before** `clean_page_text()` collapses wrapped newlines into spaces:
```python
if not in_references:
    if (
        not saw_post_ref_resume
        and page.page_number >= min_ref_page
        and _REFERENCES_HEADING_RE.match(stripped)
    ):
        in_references = True
        ...
else:
    if _POST_REF_RESUME_RE.match(stripped):
        in_references = False
        saw_post_ref_resume = True
        kept_lines.append(line)
```
- **Why two-stage line detection + post-reference resume:**
  1. If we collapsed newlines first, `REFERENCES` would merge into adjacent text and never match `^\s*REFERENCES\s*$`.
  2. Guarding `page_number >= min_ref_page` (`max(2, total_pages // 3 + 1)`) prevents prose mentions early in the paper from triggering truncation.
  3. **NIH-PA manuscript discovery:** In O'Bryant et al. (2008), `REFERENCES` sits on pages 5–6, while **Figures 1–2 and Tables 1–3 (the actual CDR-SOB staging cutoffs!)** are placed at the end on pages 7–11. Resuming retention when `_POST_REF_RESUME_RE` matches `Figure N` / `Table N` drops the 3,344-char reference list while keeping every staging table.
- **What breaks otherwise:** Cutting unconditionally from `REFERENCES` to EOF would silently delete O'Bryant's Tables 1–3, stripping the exact `0.5-4.0`, `4.5-9.0`, `9.5-15.5`, `16.0-18.0` lookup table from our RAG index.

### 4.4 Sentence-Aware, Token-Bounded Chunking
`split_into_sentences()` splits paragraphs on blank lines and sentence punctuation while skipping false splits after common academic abbreviations (`et al.`, `Fig.`, `Dr.`, `vs.`, `No.`, `Vol.`, `e.g.`, `i.e.`) and inside decimals (`0.5`, `4.5`, `p < 0.001`).

`chunk_pages()` then packs `(sentence, page_number, token_len)` units greedily up to `chunk_size=400`:
```python
chunk_text = " ".join(u[0] for u in selected)
exact_tokens = _count_tokens(chunk_text, tokenizer)
while exact_tokens > chunk_size and len(selected) > 1:
    selected.pop()
    end_idx -= 1
    chunk_text = " ".join(u[0] for u in selected)
    exact_tokens = _count_tokens(chunk_text, tokenizer)
```
- **Why the exact re-tokenization guard:** Summing per-sentence token lengths approximates the joined chunk length, but WordPiece tokenization across spaces/punctuation can occasionally merge or split tokens differently when joined. Re-encoding `chunk_text` and popping if needed guarantees `token_count <= chunk_size` strictly.
- **Why `_split_oversized_sentence()`:** If a multi-page table lacks period terminators and exceeds `chunk_size` tokens as a single unit, it falls back to token-ID slicing (`window=400, stride=320`) so BGE's 512 limit is still never violated.
- **Why `next_start = max(start_idx + 1, overlap_idx)`:** Guarantees forward progress by at least 1 unit per iteration, preventing infinite loops even under pathological inputs.

### 4.5 Embedding & VRAM Cleanup
`embed_chunks()` resets `torch.cuda.reset_peak_memory_stats()`, encodes all chunks with `normalize_embeddings=True`, verifies output dimensionality equals `settings.embedding_dim` (`384`), captures peak VRAM, and frees the model inside `finally:`:
```python
finally:
    if model is not None:
        del model
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        post_cleanup_mb = torch.cuda.memory_allocated() / (1024**2)
```
- **What breaks otherwise:** Leaving `SentenceTransformer` resident on GPU wastes VRAM and risks OOM when Mistral-7B (4-bit NF4, ~4.2 GB) loads in M2.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Literature folder | A) `data/raw/literature/`, B) `data/raw/` | **A** | Isolates literature PDFs from future OASIS-2 CSV/MRI files without altering locked `config.py`. |
| 2 | PDF acquisition | A) Download 3 OA PDFs (+ manual fallback), B) Manual only | **A** | PLOS ONE downloaded automatically; PMC's reCAPTCHA gate triggered the clean manual fallback for O'Bryant & AAN. |
| 3 | PDF parser + M1 deps | A) `pymupdf`, B) `pypdf`, C) `pdfplumber` (+ `chromadb`, `pytest`) | **A** | Fast C-based MuPDF block ordering kept 2-column reading order intact; pinned in `requirements.txt`. |
| 4 | Chunking strategy | A) Custom BGE-tokenizer sentence chunker, B) `langchain-text-splitters`, C) Fixed token window | **A** | Zero new deps, zero silent >512 truncation, readable sentence boundaries for M2 citations. |
| 5 | Academic cleaning | A) Targeted cleaning + auditable References trim, B) Minimal cleaning | **A** | Removed 23,504 chars of noisy citation lists across the 3 papers while preserving O'Bryant Tables 1–3. |
| 6 | Rerunnability | A) Deterministic SHA-256 upsert + `--reset`, B) Always delete & rebuild | **A** | Rerun without `--reset` kept count identical (`74 -> 74`); `--reset` enables clean rebuilds. |
| 7 | Explanation PDF tool | A) `markdown-it-py` + `Pygments` + headless Chrome/Edge, B) `fpdf2`, C) `weasyprint` | **A** | Zero new Python dependencies; clean typographic print rendering on Windows. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 Unit Tests (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **9 passed, 1 external plugin warning (`anyio`) in 7.62s**:
- `test_make_chunk_id_deterministic_and_unique` — PASSED
- `test_clean_page_text_normalizes_ligatures_hyphens_and_boilerplate` — PASSED
- `test_trim_references_section_cuts_to_eof_and_ignores_early_prose` — PASSED
- `test_trim_references_section_retains_post_reference_tables_and_figures` — PASSED
- `test_chunk_pages_enforces_token_cap_overlap_and_page_spans` — PASSED
- `test_chunk_pages_handles_oversized_sentence_and_empty_pages` — PASSED
- `test_extract_pdf_pages_on_synthetic_pdf` — PASSED
- `test_upsert_to_chromadb_idempotent_and_reset` — PASSED
- `test_chunk_pages_with_cached_bge_tokenizer` — PASSED (tested against real `BAAI/bge-small-en-v1.5` tokenizer)

### 6.2 Full Ingestion + Retrieval Sanity Run (`--reset --verify`)
Command:
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.ingest_literature --reset --verify
```
**Corpus & Chunk Metrics (Real Observed Output):**

| Source Document | Pages | Raw Chars | Cleaned Chars | Refs Trimmed (Pages / Chars) | Post-Ref Retained Pages | Chunks | Tokens (Min / Avg / Max) |
|---|---|---|---|---|---|---|---|
| `AAN_2018_MCI_Guideline_PMC5772157.pdf` | 10 | 52,948 | 41,956 | Yes (`p9–p10` / 9,815) | `[]` | 29 | 89 / 349.4 / 400 |
| `Franko_Joly_2013_Hippocampal_Atrophy_PLOSONE.pdf` | 11 | 46,896 | 35,741 | Yes (`p10–p11` / 10,345) | `[]` | 27 | 184 / 374.6 / 399 |
| `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` | 11 | 25,211 | 20,225 | Yes (`p5–p6` / 3,344) | `[7, 8, 9, 10, 11]` | 18 | 6 / 304.4 / 400 |
| **Total** | **32** | **125,055** | **97,922** | **23,504 chars trimmed** | **5 pages** | **74** | **All ≤ 400** |

**GPU VRAM Telemetry (RTX 3060 6 GB, CUDA):**
- `peak_allocated_mb`: **368.19 MB**
- `peak_reserved_mb`: **510.00 MB**
- `post_cleanup_allocated_mb`: **8.12 MB**

**Retrieval Sanity Check (Top-3 Cosine Similarity):**
1. *"What CDR Sum of Boxes score ranges correspond to global CDR stages 0.5, 1, 2, and 3?"*
   - `#1 [0.7386]` `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` (`p.4-5`, 365 tok)
   - `#2 [0.7286]` `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` (`p.9-11`, 379 tok — **post-References Tables 1–3**)
   - `#3 [0.7231]` `OBryant_2008_CDR_SOB_Staging_PMC3409562.pdf` (`p.8-8`, 59 tok — Figure 2)
2. *"How does regional hippocampal atrophy rate differ between progressive MCI and stable MCI?"*
   - `#1 [0.8451]` `Franko_Joly_2013_Hippocampal_Atrophy_PLOSONE.pdf` (`p.1-1`, 379 tok)
   - `#2 [0.8407]` `Franko_Joly_2013_Hippocampal_Atrophy_PLOSONE.pdf` (`p.3-3`, 398 tok)
   - `#3 [0.8357]` `Franko_Joly_2013_Hippocampal_Atrophy_PLOSONE.pdf` (`p.2-2`, 385 tok)
3. *"What does the AAN guideline recommend regarding cholinesterase inhibitors and exercise for MCI?"*
   - `#1 [0.7984]` `AAN_2018_MCI_Guideline_PMC5772157.pdf` (`p.7-7`, 368 tok — `Recommendation B3`)
   - `#2 [0.7976]` `AAN_2018_MCI_Guideline_PMC5772157.pdf` (`p.1-1`, 382 tok)
   - `#3 [0.7910]` `AAN_2018_MCI_Guideline_PMC5772157.pdf` (`p.1-1`, 240 tok)

### 6.3 Idempotency Check (Second Run Without `--reset`)
Command:
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.ingest_literature
```
Observed output: `Chunks ingested: 74`, `ChromaDB count: 74` (identical to Run 1 — zero duplicate vectors).

---

## 7. Pitfalls & Lessons Learned

1. **PMC reCAPTCHA Gate & Duplicate File Inspection:** Automated HTTP requests to PMC (`pmc.ncbi.nlm.nih.gov/.../pdf/`) returned a `RecaptchaChallengePageUi` HTML challenge, and EuropePMC returned HTTP 403. After manual browser placement, pre-ingestion inspection caught that `AAN_2018_MCI_Guideline_PMC5772157.pdf` was initially an accidental copy of O'Bryant 2008 (`408,941` bytes). Always verify extracted page-1 text, not just filenames!
2. **NIH-PA Manuscripts Put Tables *After* References:** Standard papers end with References. O'Bryant 2008 (NIH-PA manuscript format) puts `REFERENCES` on pages 5–6 and **Tables 1–3 on pages 9–11**. Inspection before coding caught this and led to section-bounded trimming (`_POST_REF_RESUME_RE`), preserving the core CDR-SOB lookup tables (verified by query #1 hit `#2 [0.7286]` on `p.9-11`).
3. **Table Chunk Lowercasing via Uncased Tokenizer Decode:** In O'Bryant `p.9-11`, the multi-page table lacked `.` sentence breaks, triggering `_split_oversized_sentence()` which decoded `BAAI/bge-small-en-v1.5` WordPiece IDs back to text. Because `bge-small-en-v1.5` uses an **uncased** BERT vocabulary, `tokenizer.decode()` produced lowercased text with spaced punctuation (`5 - 7 . 0`). Embedding similarity is unaffected (BGE itself is uncased), and we should keep an eye on citation formatting in M2 (or split tables on `\n\n` units if clean display matters).
4. **PyMuPDF `fitz` Deprecation & `sort=False`:** PyMuPDF 2.2 warns that `import fitz` is deprecated in favor of `import pymupdf`, and `sort=False` must be used for 2-column academic papers so columns aren't interleaved horizontally.

---

## 8. How to Run It

From the project root (`d:\AI projects\mediassist-ai`) using `.venv`:

```powershell
# 1. Run unit tests
.\.venv\Scripts\python.exe -m pytest -v

# 2. Clean rebuild + clinical retrieval sanity check
.\.venv\Scripts\python.exe -m backend.scripts.ingest_literature --reset --verify

# 3. Idempotent re-ingestion (updates in place, count remains 74)
.\.venv\Scripts\python.exe -m backend.scripts.ingest_literature

# 4. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\01_rag_ingestion.md docs\explanations\01_rag_ingestion.pdf
```

---

## 9. Understanding Check

1. Why does `ingest_literature.py` count tokens with `AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")` instead of `len(text.split())`, and why is there an extra `_count_tokens(chunk_text, tokenizer)` guard *after* joining selected sentences?
2. Why is `"Represent this sentence for searching relevant passages: "` applied in `verify_retrieval()` (and M2) but **omitted** inside `embed_chunks()`?
3. What would break in MediAssist AI if `trim_references_section()` truncated unconditionally from `REFERENCES` to the end of the file, and how was that prevented?
4. Why does `make_chunk_id` hash `f"{pdf_path.name}:{chunk_index}"` instead of `f"{pdf_path.resolve()}:{chunk_index}"` or `uuid.uuid4()`?
5. Why does `extract_pdf_pages()` pass `sort=False` to PyMuPDF's `page.get_text("text")`?

### Answer Key
1. WordPiece splits rare medical terms into multiple subwords (`len(words)` undercounts tokens), risking silent truncation past BGE's 512-token limit. Re-tokenizing the joined chunk catches rare boundary merge/split differences across spaces so `token_count <= 400` holds strictly.
2. `bge-small-en-v1.5` uses **asymmetric retrieval**: queries carry the instruction prefix, while stored passages are embedded raw. Prefixing passages at index time degrades cosine alignment.
3. O'Bryant et al. (2008) places Figures 1–2 and Tables 1–3 (the CDR-SOB staging ranges) on pages 7–11 *after* `REFERENCES` (pages 5–6). Unconditional EOF truncation would erase those tables; resuming retention on `Figure N` / `Table N` headers keeps them indexed.
4. `uuid.uuid4()` breaks upsert idempotency (duplicates every rerun); `pdf_path.resolve()` bakes OS-specific paths (`D:\...` vs `/app/...`) into IDs, breaking cross-environment consistency with Docker.
5. `sort=True` sorts text spans globally by `(y, x)` coordinates across the entire page width, interleaving left and right columns in 2-column papers (*PLOS ONE*, *Neurology*). `sort=False` preserves MuPDF's column-aware block order.

---

## 10. What Comes Next

**Module M2 — RAG Agent (`backend/agents/rag_agent.py`):**
M2 will load the ChromaDB collection populated in M1 (`data/vectorstore/`, `medical_literature`, 74 chunks), embed incoming clinical queries with `BGE-small-en-v1.5` (using the query prefix), retrieve top-`k` `RetrievedChunk` records, enforce a low-confidence refusal/warning threshold, unload BGE from VRAM, load **Mistral-7B-Instruct-v0.3** (4-bit NF4, ~4.2 GB VRAM) to generate grounded answers with explicit source citations, free GPU VRAM, and return state updates (`rag_output`, `rag_status`, `agent_warnings`) conforming to `MedicalAssistantState`.
