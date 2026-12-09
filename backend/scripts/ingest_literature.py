"""RAG literature ingestion pipeline for MediAssist AI (Module M1).

Extracts text from the locked open-access medical literature PDFs, cleans
academic boilerplate, trims trailing reference lists while preserving any
post-reference tables/figures (e.g., NIH-PA manuscript layouts), chunks text
using the exact BGE-small-en-v1.5 WordPiece tokenizer (400 tokens / 80 overlap),
embeds on GPU/CPU with explicit VRAM cleanup, and upserts into ChromaDB using
deterministic SHA-256 chunk IDs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
import pymupdf
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from backend.core.config import settings

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_LITERATURE_SUBDIR = "literature"

# Boilerplate line patterns common across PMC / PLOS ONE / Neurology PDFs
_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"(?:Page\s+)?\d+(?:\s+of\s+\d+)?"
    r"|NIH-PA Author Manuscript"
    r"|Arch Neurol\. Author manuscript; available in PMC .*"
    r"|PLOS ONE \| www\.plosone\.org"
    r"|August 2013 \| Volume 8 \| Issue 8 \| e71354"
    r"|Copyright\s+20\d+\s+American Academy of Neurology\..*"
    r"|dªfdr"
    r")$",
    re.IGNORECASE,
)

_REFERENCES_HEADING_RE = re.compile(
    r"^\s*(?:REFERENCES|References|BIBLIOGRAPHY|Bibliography)\s*$"
)
_POST_REF_RESUME_RE = re.compile(
    r"^\s*(?:Figure\s+\d+\.?|Table\s+\d+\.?|Appendix\b|Supplementary\b)"
)

# Abbreviations that end with a period but do not end a sentence
_NON_BREAKING_ABBREV_RE = re.compile(
    r"\b(?:et\s+al|Fig|Figs|Dr|vs|No|Vol|e\.g|i\.e|Eq|Ref|Refs|Prof|St|approx|ca)\.$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PageText:
    """Extracted text for a single 1-indexed PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class CleaningAudit:
    """Auditable summary of per-document cleaning and reference trimming."""

    source_document: str
    total_pages: int
    raw_chars: int
    cleaned_chars: int
    references_trimmed: bool
    references_start_page: int | None
    references_end_page: int | None
    references_trimmed_chars: int
    post_references_retained_pages: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class ChunkRecord:
    """One token-bounded chunk ready for embedding and ChromaDB upsert."""

    chunk_id: str
    text: str
    source_document: str
    chunk_index: int
    page_start: int
    page_end: int
    token_count: int


def make_chunk_id(source_document: str, chunk_index: int) -> str:
    """Return deterministic SHA-256 hex ID for `source_document:chunk_index`."""
    payload = f"{source_document}:{chunk_index}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_pdf_pages(pdf_path: Path) -> list[PageText]:
    """Extract per-page text from a PDF while preserving column reading order.

    Uses `sort=False` (MuPDF's native block/column reading order) rather than
    `sort=True`, which sorts strictly by (y, x) and interleaves 2-column text.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=False)
            pages.append(PageText(page_number=idx, text=text))
    return pages


def _normalize_lines(text: str) -> list[str]:
    """Normalize Unicode ligatures, line endings, and strip boilerplate lines."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00ad", "")

    kept_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        stripped = raw_line.strip()
        if stripped and _BOILERPLATE_LINE_RE.match(stripped):
            continue
        kept_lines.append(raw_line.rstrip())
    return kept_lines


def clean_page_text(text: str) -> str:
    """Clean extracted PDF text while preserving paragraph boundaries.

    Fixes ligatures via NFKC, removes soft hyphens and boilerplate lines,
    rejoins hyphenated line breaks across wrapped words, and collapses single
    in-paragraph line wraps into spaces while keeping blank-line paragraph breaks.
    """
    lines = _normalize_lines(text)
    if not lines:
        return ""

    # Rejoin line-end hyphenation before collapsing wrapped lines
    rejoined_text = "\n".join(lines)
    rejoined_text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", rejoined_text)

    # Split into paragraphs on blank lines, collapse single wraps within each
    raw_paragraphs = re.split(r"\n\s*\n+", rejoined_text.strip())
    cleaned_paragraphs: list[str] = []
    for para in raw_paragraphs:
        joined = re.sub(r"\s*\n\s*", " ", para.strip())
        joined = re.sub(r"[ \t]{2,}", " ", joined).strip()
        if joined:
            cleaned_paragraphs.append(joined)

    return "\n\n".join(cleaned_paragraphs)


def trim_references_section(
    pages: list[PageText],
    source_document: str,
) -> tuple[list[PageText], CleaningAudit]:
    """Trim the References/Bibliography section while keeping post-ref tables/figures.

    Heading detection runs on line-preserved text before paragraph collapsing so
    standalone `REFERENCES` / `References` and `Figure N` / `Table N` lines
    match reliably. Early pages (first third of the document) are excluded from
    triggering reference trimming so prose mentions cannot cause false cutoffs.
    """
    raw_chars = sum(len(p.text) for p in pages)
    total_pages = len(pages)
    min_ref_page = max(2, (total_pages // 3) + 1) if total_pages > 2 else 2

    in_references = False
    ref_start_page: int | None = None
    ref_end_page: int | None = None
    trimmed_chars = 0
    retained_pages: list[PageText] = []
    post_ref_retained: list[int] = []
    saw_post_ref_resume = False

    for page in pages:
        lines = _normalize_lines(page.text)
        kept_lines: list[str] = []
        dropped_lines: list[str] = []

        for line in lines:
            stripped = line.strip()
            if not in_references:
                if (
                    not saw_post_ref_resume
                    and page.page_number >= min_ref_page
                    and _REFERENCES_HEADING_RE.match(stripped)
                ):
                    in_references = True
                    ref_start_page = page.page_number
                    ref_end_page = page.page_number
                    dropped_lines.append(line)
                    continue
                kept_lines.append(line)
            else:
                if _POST_REF_RESUME_RE.match(stripped):
                    in_references = False
                    saw_post_ref_resume = True
                    kept_lines.append(line)
                else:
                    ref_end_page = page.page_number
                    dropped_lines.append(line)

        if dropped_lines:
            trimmed_chars += len("\n".join(dropped_lines))

        cleaned = clean_page_text("\n".join(kept_lines))
        if cleaned:
            retained_pages.append(PageText(page_number=page.page_number, text=cleaned))
            if saw_post_ref_resume and (ref_start_page is not None) and page.page_number > ref_start_page:
                post_ref_retained.append(page.page_number)

    cleaned_chars = sum(len(p.text) for p in retained_pages)
    audit = CleaningAudit(
        source_document=source_document,
        total_pages=total_pages,
        raw_chars=raw_chars,
        cleaned_chars=cleaned_chars,
        references_trimmed=ref_start_page is not None,
        references_start_page=ref_start_page,
        references_end_page=ref_end_page,
        references_trimmed_chars=trimmed_chars,
        post_references_retained_pages=post_ref_retained,
    )
    logger.info(
        "Cleaned %s: pages=%d->%d, chars=%d->%d, refs_trimmed=%s (pages %s-%s, %d chars), post_ref_retained=%s",
        source_document,
        total_pages,
        len(retained_pages),
        raw_chars,
        cleaned_chars,
        audit.references_trimmed,
        audit.references_start_page,
        audit.references_end_page,
        audit.references_trimmed_chars,
        audit.post_references_retained_pages,
    )
    return retained_pages, audit


def split_into_sentences(text: str) -> list[str]:
    """Split cleaned text into sentence units, preserving decimals and abbreviations."""
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n+", text.strip()):
        para = paragraph.strip()
        if not para:
            continue

        # Candidate splits after sentence-ending punctuation + space + capital/digit/quote
        parts: list[str] = []
        start = 0
        for match in re.finditer(r"([.!?]+(?:[\"')\]]+)?)\s+(?=[A-Z0-9\"'(])", para):
            end_idx = match.start() + len(match.group(1))
            candidate = para[start:end_idx].strip()

            # Guard against splitting inside decimal numbers (rare here due to lookahead)
            # and common academic abbreviations like "et al." or "Fig."
            if _NON_BREAKING_ABBREV_RE.search(candidate):
                continue

            if candidate:
                parts.append(candidate)
            start = match.end()

        tail = para[start:].strip()
        if tail:
            parts.append(tail)

        sentences.extend(parts)
    return sentences


def _count_tokens(text: str, tokenizer: Any) -> int:
    """Count tokens using the embedder's exact WordPiece tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def _split_oversized_sentence(
    sentence: str,
    tokenizer: Any,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Slice a single sentence exceeding `chunk_size` tokens via token-ID windows."""
    token_ids = tokenizer.encode(sentence, add_special_tokens=False)
    if len(token_ids) <= chunk_size:
        return [sentence]

    stride = max(1, chunk_size - chunk_overlap)
    pieces: list[str] = []
    pos = 0
    while pos < len(token_ids):
        end = min(len(token_ids), pos + chunk_size)
        decoded = tokenizer.decode(token_ids[pos:end], skip_special_tokens=True).strip()
        # Re-encode check in case decode->encode WordPiece boundary adds a token
        while decoded and _count_tokens(decoded, tokenizer) > chunk_size and end > pos + 1:
            end -= 1
            decoded = tokenizer.decode(token_ids[pos:end], skip_special_tokens=True).strip()
        if decoded:
            pieces.append(decoded)
        if end >= len(token_ids):
            break
        pos += stride
    return pieces


def chunk_pages(
    pages: list[PageText],
    source_document: str,
    tokenizer: Any,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[ChunkRecord]:
    """Pack cleaned pages into token-bounded overlapping ChunkRecords.

    Strictly guarantees `token_count <= chunk_size` under `tokenizer` so BGE
    never silently truncates chunk tails at its 512-token limit.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    units: list[tuple[str, int, int]] = []
    for page in pages:
        for sent in split_into_sentences(page.text):
            tok_len = _count_tokens(sent, tokenizer)
            if tok_len == 0:
                continue
            if tok_len > chunk_size:
                for sub in _split_oversized_sentence(sent, tokenizer, chunk_size, chunk_overlap):
                    sub_len = _count_tokens(sub, tokenizer)
                    if sub_len > 0:
                        units.append((sub, page.page_number, sub_len))
            else:
                units.append((sent, page.page_number, tok_len))

    if not units:
        return []

    chunks: list[ChunkRecord] = []
    start_idx = 0
    chunk_index = 0

    while start_idx < len(units):
        end_idx = start_idx
        running_tokens = 0

        while end_idx < len(units):
            unit_tok = units[end_idx][2]
            # +1 accounts loosely for whitespace joining; exact check runs below
            projected = unit_tok if end_idx == start_idx else running_tokens + unit_tok
            if projected > chunk_size and end_idx > start_idx:
                break
            running_tokens = projected
            end_idx += 1

        # Exact re-tokenization guard so joined text never exceeds chunk_size
        selected = units[start_idx:end_idx]
        chunk_text = " ".join(u[0] for u in selected)
        exact_tokens = _count_tokens(chunk_text, tokenizer)
        while exact_tokens > chunk_size and len(selected) > 1:
            selected.pop()
            end_idx -= 1
            chunk_text = " ".join(u[0] for u in selected)
            exact_tokens = _count_tokens(chunk_text, tokenizer)

        page_start = min(u[1] for u in selected)
        page_end = max(u[1] for u in selected)
        chunks.append(
            ChunkRecord(
                chunk_id=make_chunk_id(source_document, chunk_index),
                text=chunk_text,
                source_document=source_document,
                chunk_index=chunk_index,
                page_start=page_start,
                page_end=page_end,
                token_count=exact_tokens,
            )
        )
        chunk_index += 1

        if end_idx >= len(units):
            break

        # Carry trailing units up to `chunk_overlap` tokens into next chunk
        overlap_idx = end_idx
        overlap_tokens = 0
        while overlap_idx > start_idx + 1:
            candidate_tok = units[overlap_idx - 1][2]
            if overlap_tokens + candidate_tok > chunk_overlap:
                break
            overlap_tokens += candidate_tok
            overlap_idx -= 1

        # Always advance at least 1 unit so the loop terminates unconditionally
        next_start = max(start_idx + 1, overlap_idx)
        start_idx = next_start

    return chunks


def _resolve_device(device: str | None) -> str:
    """Resolve inference device ('cuda' when available unless overridden)."""
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed_chunks(
    chunks: list[ChunkRecord],
    model_name: str = settings.embedding_model_name,
    device: str | None = None,
    batch_size: int = 32,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Embed chunk texts with BGE-small-en-v1.5 and free GPU memory afterward."""
    if not chunks:
        return [], {
            "device": _resolve_device(device),
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "post_cleanup_allocated_mb": 0.0,
        }

    resolved_device = _resolve_device(device)
    is_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()
    model: SentenceTransformer | None = None
    peak_allocated_mb = 0.0
    peak_reserved_mb = 0.0
    post_cleanup_mb = 0.0

    try:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        model = SentenceTransformer(model_name, device=resolved_device)
        texts = [c.text for c in chunks]
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        if vectors.shape[1] != settings.embedding_dim:
            raise ValueError(
                f"Expected embedding dim {settings.embedding_dim}, got {vectors.shape[1]}"
            )

        if is_cuda:
            peak_allocated_mb = torch.cuda.max_memory_allocated() / (1024**2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024**2)

        embeddings = vectors.tolist()
    finally:
        if model is not None:
            del model
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            post_cleanup_mb = torch.cuda.memory_allocated() / (1024**2)

    vram_stats = {
        "device": resolved_device,
        "peak_allocated_mb": round(peak_allocated_mb, 2),
        "peak_reserved_mb": round(peak_reserved_mb, 2),
        "post_cleanup_allocated_mb": round(post_cleanup_mb, 2),
    }
    logger.info("Embedding VRAM stats: %s", vram_stats)
    return embeddings, vram_stats


def upsert_to_chromadb(
    chunks: list[ChunkRecord],
    embeddings: list[list[float]],
    persist_dir: str = settings.chroma_persist_dir,
    collection_name: str = settings.chroma_collection_name,
    reset: bool = False,
    batch_size: int = 100,
) -> int:
    """Persist chunks and embeddings into ChromaDB using cosine similarity space."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match")

    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)

    if reset:
        existing_names = [c.name for c in client.list_collections()]
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)
            logger.info("Deleted existing ChromaDB collection '%s' (--reset).", collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_vecs = embeddings[start : start + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch_chunks],
            documents=[c.text for c in batch_chunks],
            embeddings=batch_vecs,
            metadatas=[
                {
                    "source_document": c.source_document,
                    "chunk_index": c.chunk_index,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "token_count": c.token_count,
                }
                for c in batch_chunks
            ],
        )

    total_count = collection.count()
    logger.info(
        "Upserted %d chunks into '%s' (total count=%d).",
        len(chunks),
        collection_name,
        total_count,
    )
    return total_count


def verify_retrieval(
    persist_dir: str,
    collection_name: str,
    model_name: str,
    queries: list[str],
    top_k: int = 3,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run top-k cosine similarity sanity queries against the populated collection."""
    resolved_device = _resolve_device(device)
    is_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()
    model: SentenceTransformer | None = None
    results_summary: list[dict[str, Any]] = []

    try:
        model = SentenceTransformer(model_name, device=resolved_device)
        prefixed = [f"{BGE_QUERY_PREFIX}{q}" for q in queries]
        q_vecs = model.encode(
            prefixed,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        client = chromadb.PersistentClient(path=persist_dir)
        collection = client.get_collection(name=collection_name)

        for query, q_vec in zip(queries, q_vecs):
            res = collection.query(
                query_embeddings=[q_vec.tolist()],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            hits: list[dict[str, Any]] = []
            docs = res["documents"][0] if res["documents"] else []
            metas = res["metadatas"][0] if res["metadatas"] else []
            dists = res["distances"][0] if res["distances"] else []
            ids = res["ids"][0] if res["ids"] else []

            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                similarity = round(1.0 - float(dist), 4)
                hits.append(
                    {
                        "chunk_id": cid,
                        "source_document": meta.get("source_document"),
                        "pages": f"{meta.get('page_start')}-{meta.get('page_end')}",
                        "token_count": meta.get("token_count"),
                        "similarity": similarity,
                        "snippet": doc[:220],
                    }
                )
            results_summary.append({"query": query, "hits": hits})
    finally:
        if model is not None:
            del model
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    return results_summary


def ingest_literature(
    literature_dir: Path | None = None,
    persist_dir: str = settings.chroma_persist_dir,
    collection_name: str = settings.chroma_collection_name,
    model_name: str = settings.embedding_model_name,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
    reset: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """End-to-end RAG literature ingestion orchestrator."""
    lit_dir = literature_dir or (settings.raw_data_dir / DEFAULT_LITERATURE_SUBDIR)
    if not lit_dir.exists():
        raise FileNotFoundError(f"Literature directory not found: {lit_dir}")

    pdf_paths = sorted(lit_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {lit_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    all_chunks: list[ChunkRecord] = []
    audits: list[CleaningAudit] = []
    per_doc_stats: list[dict[str, Any]] = []

    for pdf_path in pdf_paths:
        raw_pages = extract_pdf_pages(pdf_path)
        cleaned_pages, audit = trim_references_section(raw_pages, pdf_path.name)
        audits.append(audit)

        doc_chunks = chunk_pages(
            pages=cleaned_pages,
            source_document=pdf_path.name,
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(doc_chunks)

        tok_counts = [c.token_count for c in doc_chunks]
        per_doc_stats.append(
            {
                "source_document": pdf_path.name,
                "chunks": len(doc_chunks),
                "min_tokens": min(tok_counts) if tok_counts else 0,
                "avg_tokens": round(sum(tok_counts) / len(tok_counts), 1) if tok_counts else 0.0,
                "max_tokens": max(tok_counts) if tok_counts else 0,
            }
        )

    embeddings, vram_stats = embed_chunks(
        chunks=all_chunks,
        model_name=model_name,
        device=device,
    )
    collection_count = upsert_to_chromadb(
        chunks=all_chunks,
        embeddings=embeddings,
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=reset,
    )

    return {
        "literature_dir": str(lit_dir),
        "persist_dir": persist_dir,
        "collection_name": collection_name,
        "documents_processed": len(pdf_paths),
        "total_chunks_ingested": len(all_chunks),
        "collection_count": collection_count,
        "audits": audits,
        "per_doc_stats": per_doc_stats,
        "vram_stats": vram_stats,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest locked medical literature PDFs into ChromaDB."
    )
    parser.add_argument(
        "--literature-dir",
        type=Path,
        default=settings.raw_data_dir / DEFAULT_LITERATURE_SUBDIR,
        help="Folder containing literature PDFs.",
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=settings.chroma_persist_dir,
        help="ChromaDB persistence directory.",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=settings.chroma_collection_name,
        help="ChromaDB collection name.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the ChromaDB collection before upserting.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override (e.g. 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-ingestion clinical retrieval sanity queries.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()

    summary = ingest_literature(
        literature_dir=args.literature_dir,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        reset=args.reset,
        device=args.device,
    )

    print("\n=== Ingestion Summary ===")
    print(f"Documents processed : {summary['documents_processed']}")
    print(f"Chunks ingested     : {summary['total_chunks_ingested']}")
    print(f"ChromaDB count      : {summary['collection_count']}")
    print(f"VRAM stats          : {summary['vram_stats']}")

    print("\n=== Per-Document Audit & Chunk Stats ===")
    for audit, stat in zip(summary["audits"], summary["per_doc_stats"]):
        print(
            f"- {audit.source_document}: pages={audit.total_pages}, "
            f"chars={audit.raw_chars}->{audit.cleaned_chars}, "
            f"refs_trimmed={audit.references_trimmed} "
            f"(p{audit.references_start_page}-p{audit.references_end_page}, {audit.references_trimmed_chars} chars), "
            f"post_ref_retained={audit.post_references_retained_pages}, "
            f"chunks={stat['chunks']} (min={stat['min_tokens']}, avg={stat['avg_tokens']}, max={stat['max_tokens']})"
        )

    if args.verify:
        sanity_queries = [
            "What CDR Sum of Boxes score ranges correspond to global CDR stages 0.5, 1, 2, and 3?",
            "How does regional hippocampal atrophy rate differ between progressive MCI and stable MCI?",
            "What does the AAN guideline recommend regarding cholinesterase inhibitors and exercise for MCI?",
        ]
        print("\n=== Retrieval Sanity Check (Top-3) ===")
        results = verify_retrieval(
            persist_dir=args.persist_dir,
            collection_name=args.collection,
            model_name=settings.embedding_model_name,
            queries=sanity_queries,
            top_k=3,
            device=args.device,
        )
        for item in results:
            print(f"\nQuery: {item['query']}")
            for rank, hit in enumerate(item["hits"], start=1):
                print(
                    f"  #{rank} [{hit['similarity']:.4f}] {hit['source_document']} "
                    f"(p.{hit['pages']}, {hit['token_count']} tok): {hit['snippet']}..."
                )


if __name__ == "__main__":
    main()
