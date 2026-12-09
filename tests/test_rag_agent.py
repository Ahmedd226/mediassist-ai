"""Unit tests for M2 RAG agent (`backend/agents/rag_agent.py`)."""

from __future__ import annotations

from pathlib import Path

import chromadb

from backend.agents import rag_agent
from backend.core.state import RAGOutput, RetrievedChunk, create_initial_state


def test_create_initial_state_optional_query_backward_compatible() -> None:
    s_default = create_initial_state("P001")
    assert s_default["query"] is None
    assert s_default["rag_status"] == "pending"

    s_with_query = create_initial_state("P002", query="What is CDR 0.5?")
    assert s_with_query["query"] == "What is CDR 0.5?"


def test_resolve_query_from_state_priority_and_fallbacks() -> None:
    # 1. Explicit query wins over chat_history and tabular context
    state_explicit = create_initial_state(
        "P001",
        query="  Explicit CDR question?  ",
        tabular_data={"mmse": 24},
    )
    state_explicit["chat_history"] = [{"role": "user", "content": "Chat question?"}]
    assert rag_agent.resolve_query_from_state(state_explicit) == "Explicit CDR question?"

    # 2. Latest user message in chat_history wins over synthesized tabular query
    state_chat = create_initial_state("P001", tabular_data={"mmse": 24})
    state_chat["chat_history"] = [
        {"role": "user", "content": "Older turn"},
        {"role": "assistant", "content": "Reply"},
        {"role": "user", "content": "Latest user turn?"},
    ]
    assert rag_agent.resolve_query_from_state(state_chat) == "Latest user turn?"

    # 3. Synthesize from clinical outputs when no explicit/chat query exists
    state_synth = create_initial_state("P001", tabular_data={"MMSE": 23})
    state_synth["tabular_output"] = {
        "predicted_cdr": 0.5,
        "class_probabilities": {"0.5": 0.78},
        "top_features": ["MMSE"],
    }
    state_synth["cv_output"] = {
        "predicted_findings": ["mild hippocampal atrophy"],
        "confidence": 0.81,
        "heatmap_path": None,
    }
    synthesized = rag_agent.resolve_query_from_state(state_synth)
    assert synthesized is not None
    assert "predicted CDR stage 0.5" in synthesized
    assert "MMSE 23" in synthesized
    assert "mild hippocampal atrophy" in synthesized

    # 4. Empty state returns None
    assert rag_agent.resolve_query_from_state(create_initial_state("P001")) is None


def test_resolve_llm_source_prefers_local_models_dir(tmp_path: Path) -> None:
    local_dir = tmp_path / "Mistral-7B-Instruct-v0.3"
    local_dir.mkdir(parents=True)
    # Without config.json, falls back to repo ID
    assert (
        rag_agent.resolve_llm_source("mistralai/Mistral-7B-Instruct-v0.3", models_dir=tmp_path)
        == "mistralai/Mistral-7B-Instruct-v0.3"
    )
    # With config.json, returns local directory
    (local_dir / "config.json").write_text("{}", encoding="utf-8")
    assert rag_agent.resolve_llm_source(
        "mistralai/Mistral-7B-Instruct-v0.3", models_dir=tmp_path
    ) == str(local_dir)


def test_retrieve_chunks_filters_by_cosine_threshold(tmp_path: Path) -> None:
    persist_dir = str(tmp_path / "chroma")
    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_or_create_collection(name="test_lit", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=["c_high", "c_low"],
        documents=[
            "CDR-SOB 0.5 to 4.0 maps to global CDR 0.5.",
            "Unrelated administrative footnote.",
        ],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        metadatas=[
            {"source_document": "OBryant.pdf", "page_start": 10, "page_end": 10},
            {"source_document": "Other.pdf", "page_start": 1, "page_end": 1},
        ],
    )

    chunks, raw_sims = rag_agent.retrieve_chunks(
        query="CDR-SOB ranges",
        persist_dir=persist_dir,
        collection_name="test_lit",
        top_k=2,
        similarity_threshold=0.55,
        query_embedder=lambda _q: [1.0, 0.0, 0.0],
    )

    assert len(raw_sims) == 2
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "c_high"
    assert chunks[0]["source_document"] == "OBryant.pdf"
    assert chunks[0]["metadata"]["similarity"] >= 0.99


def test_run_rag_low_confidence_skips_llm_and_records_warning(tmp_path: Path) -> None:
    persist_dir = str(tmp_path / "chroma")
    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_or_create_collection(name="test_lit", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=["c1"],
        documents=["Hippocampal atrophy progression in MCI."],
        embeddings=[[1.0, 0.0, 0.0]],
        metadatas=[{"source_document": "Franko.pdf", "page_start": 1, "page_end": 1}],
    )

    def _should_not_run(_q: str, _c: list[RetrievedChunk]) -> tuple[str, dict]:
        raise AssertionError("LLM generator must not be called when similarity < threshold")

    out, warnings, stats = rag_agent.run_rag(
        query="Stage III pancreatic adenocarcinoma chemotherapy?",
        persist_dir=persist_dir,
        collection_name="test_lit",
        top_k=4,
        similarity_threshold=0.55,
        query_embedder=lambda _q: [0.0, 1.0, 0.0],  # orthogonal -> cosine similarity 0.0
        generator=_should_not_run,
    )

    assert out["retrieved_chunks"] == []
    assert "Insufficient evidence" in out["answer"]
    assert "not a medical device or clinical advice" in out["answer"].lower()
    assert len(warnings) == 1
    assert "skipped" in warnings[0].lower()
    assert stats["skipped_llm"] is True


def test_run_rag_grounded_generation_and_disclaimer(tmp_path: Path) -> None:
    persist_dir = str(tmp_path / "chroma")
    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_or_create_collection(name="test_lit", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=["c1"],
        documents=["Exercise training (6 months) improves cognitive measures in MCI."],
        embeddings=[[1.0, 0.0, 0.0]],
        metadatas=[{"source_document": "AAN_2018.pdf", "page_start": 7, "page_end": 7}],
    )

    def _fake_gen(q: str, chunks: list[RetrievedChunk]) -> tuple[str, dict]:
        assert "exercise" in q.lower()
        assert len(chunks) == 1
        return "Exercise is recommended [Source: AAN_2018.pdf, p.7].", {"skipped_llm": False}

    out, warnings, stats = rag_agent.run_rag(
        query="Is exercise recommended for MCI?",
        persist_dir=persist_dir,
        collection_name="test_lit",
        top_k=4,
        similarity_threshold=0.55,
        query_embedder=lambda _q: [1.0, 0.0, 0.0],
        generator=_fake_gen,
    )

    assert warnings == []
    assert stats["skipped_llm"] is False
    assert "[Source: AAN_2018.pdf, p.7]" in out["answer"]
    assert "not a medical device or clinical advice" in out["answer"].lower()
    assert len(out["retrieved_chunks"]) == 1


def test_build_grounded_messages_contains_citation_rules_and_excerpts() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="abc",
            text="CDR-SOB 4.5-9.0 corresponds to mild dementia.",
            source_document="OBryant_2008.pdf",
            metadata={"page_start": 10, "page_end": 11, "similarity": 0.78},
        )
    ]
    messages = rag_agent.build_grounded_messages("What is CDR 1?", chunks)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "[Source: <filename>, p.<pages>]" in messages[0]["content"]
    assert "OBryant_2008.pdf, p.10-11" in messages[1]["content"]
    assert "CDR-SOB 4.5-9.0" in messages[1]["content"]


def test_rag_node_success_missing_query_and_graceful_degradation(monkeypatch) -> None:
    # 1. Missing query -> failed + warning, partial dict only
    missing_update = rag_agent.rag_node(create_initial_state("P001"))
    assert set(missing_update.keys()) == {"rag_output", "rag_status", "agent_warnings"}
    assert missing_update["rag_status"] == "failed"
    assert missing_update["rag_output"] is None
    assert len(missing_update["agent_warnings"]) == 1

    # 2. Success path -> partial dict only (never overwrites tabular_status/cv_status)
    fake_out = RAGOutput(answer="Cited answer.", retrieved_chunks=[])
    monkeypatch.setattr(rag_agent, "run_rag", lambda query: (fake_out, [], {"skipped_llm": False}))
    ok_update = rag_agent.rag_node(create_initial_state("P002", query="What is CDR 1?"))
    assert set(ok_update.keys()) == {"rag_output", "rag_status", "agent_warnings"}
    assert ok_update["rag_status"] == "success"
    assert ok_update["rag_output"] == fake_out

    # 3. Exception inside run_rag -> graceful degradation
    def _boom(query: str):
        raise RuntimeError("Simulated ChromaDB failure")

    monkeypatch.setattr(rag_agent, "run_rag", _boom)
    err_update = rag_agent.rag_node(create_initial_state("P003", query="Test"))
    assert err_update["rag_status"] == "failed"
    assert err_update["rag_output"] is None
    assert "Simulated ChromaDB failure" in err_update["agent_warnings"][0]
