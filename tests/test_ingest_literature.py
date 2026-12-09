"""Unit tests for M1 RAG literature ingestion (`backend/scripts/ingest_literature.py`)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from transformers import AutoTokenizer

from backend.core.config import settings
from backend.scripts.ingest_literature import (
    ChunkRecord,
    PageText,
    chunk_pages,
    clean_page_text,
    extract_pdf_pages,
    make_chunk_id,
    trim_references_section,
    upsert_to_chromadb,
)


class _DummyWordTokenizer:
    """Lightweight whitespace tokenizer for deterministic unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, token_ids: list[str], skip_special_tokens: bool = True) -> str:
        return " ".join(token_ids)


def test_make_chunk_id_deterministic_and_unique() -> None:
    id_a1 = make_chunk_id("paper_a.pdf", 0)
    id_a2 = make_chunk_id("paper_a.pdf", 0)
    id_b = make_chunk_id("paper_a.pdf", 1)
    id_c = make_chunk_id("paper_b.pdf", 0)

    assert id_a1 == id_a2
    assert len(id_a1) == 64
    assert all(ch in "0123456789abcdef" for ch in id_a1)
    assert len({id_a1, id_b, id_c}) == 3


def test_clean_page_text_normalizes_ligatures_hyphens_and_boilerplate() -> None:
    raw = (
        "Mild cognitive de\ufb01cits show clinical bene\ufb01t.\n"
        "Hippocam-\npal volume loss progresses.\n"
        "NIH-PA Author Manuscript\n"
        "Page 3 of 10\n\n"
        "Second paragraph stays separate."
    )
    cleaned = clean_page_text(raw)

    assert "deficits" in cleaned
    assert "benefit" in cleaned
    assert "Hippocampal volume loss progresses." in cleaned
    assert "NIH-PA Author Manuscript" not in cleaned
    assert "Page 3 of 10" not in cleaned
    assert "\n\nSecond paragraph stays separate." in cleaned


def test_trim_references_section_cuts_to_eof_and_ignores_early_prose() -> None:
    pages = [
        PageText(1, "Introduction discussing clinical references in dementia.\n\nDetails follow."),
        PageText(2, "Methods and CDR-SOB staging results."),
        PageText(3, "Discussion of biomarkers."),
        PageText(4, "Conclusion paragraph.\nReferences\n1. Author A. Title. 2005."),
        PageText(5, "2. Author B. Another citation. 2007."),
    ]
    retained, audit = trim_references_section(pages, "franko.pdf")

    assert audit.references_trimmed is True
    assert audit.references_start_page == 4
    assert audit.references_end_page == 5
    assert audit.post_references_retained_pages == []
    assert [p.page_number for p in retained] == [1, 2, 3, 4]
    assert "Conclusion paragraph." in retained[-1].text
    assert "Author A" not in retained[-1].text
    assert "clinical references" in retained[0].text


def test_trim_references_section_retains_post_reference_tables_and_figures() -> None:
    pages = [
        PageText(1, "Abstract and introduction."),
        PageText(2, "Methods."),
        PageText(3, "Results.\nREFERENCES\n1. Morris JC. 1993."),
        PageText(4, "2. Petersen RC. 2003."),
        PageText(5, "Figure 1.\nROC curve AUC = 0.99."),
        PageText(6, "Table 2\nCDR Sum of Boxes Range 0.5-4.0."),
    ]
    retained, audit = trim_references_section(pages, "obryant.pdf")

    assert audit.references_trimmed is True
    assert audit.references_start_page == 3
    assert audit.post_references_retained_pages == [5, 6]
    retained_nums = [p.page_number for p in retained]
    assert retained_nums == [1, 2, 3, 5, 6]
    assert "Morris JC" not in " ".join(p.text for p in retained)
    assert any("Table 2" in p.text and "0.5-4.0" in p.text for p in retained)


def test_chunk_pages_enforces_token_cap_overlap_and_page_spans() -> None:
    tok = _DummyWordTokenizer()
    pages = [
        PageText(1, "Sentence one has eight words here now. Sentence two also has eight words here now."),
        PageText(2, "Sentence three has eight words here now. Sentence four also has eight words here now."),
    ]
    chunks = chunk_pages(pages, "doc.pdf", tokenizer=tok, chunk_size=16, chunk_overlap=8)

    assert len(chunks) >= 2
    assert all(c.token_count <= 16 for c in chunks)
    assert chunks[0].page_start == 1
    assert any(c.page_end == 2 for c in chunks)
    # Second chunk should overlap with trailing sentence from first chunk
    assert "Sentence two" in chunks[1].text


def test_chunk_pages_handles_oversized_sentence_and_empty_pages() -> None:
    tok = _DummyWordTokenizer()
    assert chunk_pages([], "empty.pdf", tok, chunk_size=10, chunk_overlap=2) == []

    long_sentence = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_pages([PageText(1, long_sentence)], "long.pdf", tok, chunk_size=10, chunk_overlap=2)
    assert len(chunks) == 3
    assert all(c.token_count <= 10 for c in chunks)


def test_extract_pdf_pages_on_synthetic_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one medical content.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page two CDR staging content.")
    doc.save(pdf_path)
    doc.close()

    pages = extract_pdf_pages(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "Page one medical content." in pages[0].text
    assert pages[1].page_number == 2
    assert "Page two CDR staging content." in pages[1].text


def test_upsert_to_chromadb_idempotent_and_reset(tmp_path: Path) -> None:
    persist_dir = str(tmp_path / "chroma")
    chunks = [
        ChunkRecord(
            chunk_id=make_chunk_id("doc.pdf", 0),
            text="CDR-SOB range 0.5 to 4.0 indicates very mild impairment.",
            source_document="doc.pdf",
            chunk_index=0,
            page_start=1,
            page_end=1,
            token_count=10,
        ),
        ChunkRecord(
            chunk_id=make_chunk_id("doc.pdf", 1),
            text="Hippocampal atrophy rate distinguishes progressive MCI.",
            source_document="doc.pdf",
            chunk_index=1,
            page_start=2,
            page_end=2,
            token_count=7,
        ),
    ]
    vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    count_1 = upsert_to_chromadb(chunks, vecs, persist_dir=persist_dir, collection_name="test_col", reset=True)
    count_2 = upsert_to_chromadb(chunks, vecs, persist_dir=persist_dir, collection_name="test_col", reset=False)
    assert count_1 == 2
    assert count_2 == 2

    # Reset with a single chunk purges stale chunk_1
    count_3 = upsert_to_chromadb(chunks[:1], vecs[:1], persist_dir=persist_dir, collection_name="test_col", reset=True)
    assert count_3 == 1


def test_chunk_pages_with_cached_bge_tokenizer() -> None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model_name, local_files_only=True)
    except OSError:
        pytest.skip("BAAI/bge-small-en-v1.5 tokenizer not cached locally")

    para = (
        "The Clinical Dementia Rating Sum of Boxes (CDR-SOB) scores map cleanly onto "
        "global CDR stages, with 0.5 to 4.0 indicating questionable to very mild dementia "
        "and 4.5 to 9.0 indicating mild dementia. "
    ) * 18
    pages = [PageText(1, para)]
    chunks = chunk_pages(
        pages,
        "bge_test.pdf",
        tokenizer=tokenizer,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    assert len(chunks) >= 2
    assert all(0 < c.token_count <= settings.chunk_size for c in chunks)
