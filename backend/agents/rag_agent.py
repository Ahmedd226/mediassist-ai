"""RAG agent and LangGraph node for MediAssist AI (Module M2).

Retrieves relevant passages from the M1 ChromaDB literature collection using
CPU-side BAAI/bge-small-en-v1.5 embeddings (0 MB VRAM), applies a cosine
similarity confidence gate, and generates grounded, inline-cited answers via
4-bit NF4 Mistral-7B-Instruct-v0.3 on CUDA with explicit VRAM cleanup.
"""

from __future__ import annotations

import argparse
import gc
import logging
import time
from pathlib import Path
from typing import Any, Callable

import chromadb
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from backend.core.config import settings
from backend.core.state import MedicalAssistantState, RAGOutput, RetrievedChunk

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.55
DEFAULT_MAX_NEW_TOKENS = 384

MEDICAL_DISCLAIMER = (
    "\n\n---\n"
    "*Disclaimer: MediAssist AI is an academic portfolio decision-support tool, "
    "not a medical device or clinical advice. Outputs must be reviewed by a "
    "qualified clinician.*"
)

_TORCH_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_llm_source(
    model_name: str = settings.llm_model_name,
    models_dir: Path = settings.models_dir,
) -> str:
    """Prefer local `models/<model_repo_name>` directory when present, else HF repo ID."""
    local_dir = Path(models_dir) / model_name.split("/")[-1]
    if (local_dir / "config.json").exists():
        return str(local_dir)
    return model_name


def resolve_query_from_state(state: MedicalAssistantState) -> str | None:
    """Resolve the clinical query from state in priority order.

    Priority:
      1. Explicit `state["query"]` if non-empty.
      2. Latest `"user"` message in `state["chat_history"]`.
      3. Synthesized clinical staging query from `tabular_output`, `tabular_data`,
         or `cv_output`.
      4. `None` if no query or patient context exists.
    """
    explicit_query = state.get("query")
    if isinstance(explicit_query, str) and explicit_query.strip():
        return explicit_query.strip()

    chat_history = state.get("chat_history") or []
    for turn in reversed(chat_history):
        if isinstance(turn, dict) and turn.get("role") == "user":
            content = turn.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()

    context_parts: list[str] = []
    tabular_output = state.get("tabular_output")
    if isinstance(tabular_output, dict) and "predicted_cdr" in tabular_output:
        context_parts.append(f"predicted CDR stage {tabular_output['predicted_cdr']}")

    tabular_data = state.get("tabular_data")
    if isinstance(tabular_data, dict):
        if tabular_data.get("mmse") is not None:
            context_parts.append(f"MMSE {tabular_data['mmse']}")
        elif tabular_data.get("MMSE") is not None:
            context_parts.append(f"MMSE {tabular_data['MMSE']}")
        if tabular_data.get("cdr") is not None:
            context_parts.append(f"CDR {tabular_data['cdr']}")
        elif tabular_data.get("CDR") is not None:
            context_parts.append(f"CDR {tabular_data['CDR']}")

    cv_output = state.get("cv_output")
    if isinstance(cv_output, dict):
        findings = cv_output.get("predicted_findings") or []
        if findings:
            context_parts.append("MRI findings: " + ", ".join(str(f) for f in findings))

    if context_parts:
        summary = "; ".join(context_parts)
        return (
            f"What clinical staging criteria, hippocampal atrophy patterns, and "
            f"management guidelines apply to a patient with {summary}?"
        )

    return None


def embed_query_cpu(
    query: str,
    model_name: str = settings.embedding_model_name,
) -> list[float]:
    """Embed a single retrieval query strictly on CPU (0 MB VRAM)."""
    try:
        model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except OSError:
        model = SentenceTransformer(model_name, device="cpu", local_files_only=False)

    prefixed_query = f"{BGE_QUERY_PREFIX}{query}"
    vector = model.encode(
        [prefixed_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    if vector.shape[1] != settings.embedding_dim:
        raise ValueError(
            f"Expected query embedding dim {settings.embedding_dim}, got {vector.shape[1]}"
        )
    return vector[0].tolist()


def retrieve_chunks(
    query: str,
    persist_dir: str = settings.chroma_persist_dir,
    collection_name: str = settings.chroma_collection_name,
    model_name: str = settings.embedding_model_name,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    query_embedder: Callable[[str], list[float]] | None = None,
) -> tuple[list[RetrievedChunk], list[float]]:
    """Query ChromaDB and filter passages below `similarity_threshold`.

    Returns `(filtered_chunks, raw_similarities)` where `raw_similarities`
    records cosine similarity scores (`1.0 - distance`) for all `top_k` hits
    before threshold filtering.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(name=collection_name)
    total_count = collection.count()
    if total_count == 0:
        return [], []

    embed_fn = query_embedder or (lambda q: embed_query_cpu(q, model_name=model_name))
    query_vec = embed_fn(query)

    res = collection.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, total_count),
        include=["documents", "metadatas", "distances"],
    )

    ids = res["ids"][0] if res.get("ids") else []
    docs = res["documents"][0] if res.get("documents") else []
    metas = res["metadatas"][0] if res.get("metadatas") else []
    dists = res["distances"][0] if res.get("distances") else []

    filtered_chunks: list[RetrievedChunk] = []
    raw_similarities: list[float] = []

    for cid, text, meta, dist in zip(ids, docs, metas, dists):
        similarity = round(1.0 - float(dist), 4)
        raw_similarities.append(similarity)
        if similarity < similarity_threshold:
            continue

        meta_dict = dict(meta or {})
        meta_dict["similarity"] = similarity
        source_doc = str(meta_dict.get("source_document", "unknown"))
        filtered_chunks.append(
            RetrievedChunk(
                chunk_id=str(cid),
                text=str(text),
                source_document=source_doc,
                metadata=meta_dict,
            )
        )

    return filtered_chunks, raw_similarities


def _format_page_range(metadata: dict[str, Any]) -> str:
    page_start = metadata.get("page_start")
    page_end = metadata.get("page_end")
    if page_start is None:
        return "p.?"
    if page_end is None or page_start == page_end:
        return f"p.{page_start}"
    return f"p.{page_start}-{page_end}"


def build_grounded_messages(
    query: str,
    chunks: list[RetrievedChunk],
) -> list[dict[str, str]]:
    """Construct strict grounding + inline citation chat messages for Mistral-7B."""
    system_prompt = (
        "You are MediAssist AI's medical literature assistant. Answer ONLY using "
        "facts explicitly stated in the provided literature excerpts. Rules:\n"
        "1. Cite every clinical claim inline as [Source: <filename>, p.<pages>].\n"
        "2. Never fabricate statistics, citations, thresholds, or recommendations.\n"
        "3. If the excerpts do not cover part of the question, state explicitly "
        "what is missing.\n"
        "4. Never issue a medical diagnosis; frame responses as educational "
        "decision support."
    )

    excerpt_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        pages = _format_page_range(chunk["metadata"])
        sim = chunk["metadata"].get("similarity", "n/a")
        excerpt_blocks.append(
            f"[Excerpt {idx} | Source: {chunk['source_document']}, {pages} | "
            f"Similarity: {sim}]\n{chunk['text']}"
        )

    user_prompt = (
        "Literature Excerpts:\n\n"
        + "\n\n".join(excerpt_blocks)
        + f"\n\nClinical Question: {query}\n\n"
        + "Provide a concise, well-structured answer grounded strictly in the "
        "excerpts above with inline [Source: <filename>, p.<pages>] citations."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_bnb_config() -> BitsAndBytesConfig:
    """Build 4-bit NF4 bitsandbytes quantization config from locked Settings."""
    compute_dtype = _TORCH_DTYPE_MAP.get(settings.llm_compute_dtype.lower(), torch.bfloat16)
    return BitsAndBytesConfig(
        load_in_4bit=settings.llm_load_in_4bit,
        bnb_4bit_quant_type=settings.llm_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=settings.llm_double_quant,
    )


def _ensure_disclaimer(text: str) -> str:
    """Append the mandatory portfolio/non-clinical-advice disclaimer once."""
    stripped = text.strip()
    if "not a medical device or clinical advice" in stripped.lower():
        return stripped
    return f"{stripped}{MEDICAL_DISCLAIMER}"


def generate_grounded_answer(
    query: str,
    chunks: list[RetrievedChunk],
    model_source: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[str, dict[str, Any]]:
    """Load 4-bit NF4 Mistral-7B, generate a cited answer, and free GPU VRAM."""
    resolved_source = model_source or resolve_llm_source()
    is_cuda = torch.cuda.is_available()
    device = "cuda" if is_cuda else "cpu"

    model = None
    tokenizer = None
    inputs = None
    output_ids = None
    peak_allocated_mb = 0.0
    peak_reserved_mb = 0.0
    post_cleanup_mb = 0.0
    t0 = time.perf_counter()

    try:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        tokenizer = AutoTokenizer.from_pretrained(resolved_source)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "device_map": {"": 0} if is_cuda else "cpu",
            "attn_implementation": "sdpa",
        }
        if is_cuda and settings.llm_load_in_4bit:
            load_kwargs["quantization_config"] = build_bnb_config()

        model = AutoModelForCausalLM.from_pretrained(resolved_source, **load_kwargs)
        model.eval()

        messages = build_grounded_messages(query, chunks)
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt")
        if is_cuda:
            inputs = inputs.to("cuda")

        input_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_tokens = output_ids[0][input_len:]
        raw_answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        answer = _ensure_disclaimer(raw_answer)

        if is_cuda:
            peak_allocated_mb = torch.cuda.max_memory_allocated() / (1024**2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024**2)
    finally:
        if output_ids is not None:
            del output_ids
        if inputs is not None:
            del inputs
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            post_cleanup_mb = torch.cuda.memory_allocated() / (1024**2)

    elapsed_seconds = round(time.perf_counter() - t0, 2)
    stats = {
        "device": device,
        "model_source": resolved_source,
        "skipped_llm": False,
        "elapsed_seconds": elapsed_seconds,
        "peak_allocated_mb": round(peak_allocated_mb, 2),
        "peak_reserved_mb": round(peak_reserved_mb, 2),
        "post_cleanup_allocated_mb": round(post_cleanup_mb, 2),
    }
    logger.info("Mistral-7B generation stats: %s", stats)
    return answer, stats


def run_rag(
    query: str,
    persist_dir: str = settings.chroma_persist_dir,
    collection_name: str = settings.chroma_collection_name,
    model_name: str = settings.embedding_model_name,
    llm_source: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    query_embedder: Callable[[str], list[float]] | None = None,
    generator: Callable[[str, list[RetrievedChunk]], tuple[str, dict[str, Any]]] | None = None,
) -> tuple[RAGOutput, list[str], dict[str, Any]]:
    """Retrieve grounded chunks and generate a cited answer (or refuse on low confidence)."""
    chunks, raw_similarities = retrieve_chunks(
        query=query,
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        query_embedder=query_embedder,
    )

    warnings: list[str] = []
    max_sim = max(raw_similarities) if raw_similarities else None

    if not chunks:
        sim_note = (
            f"highest cosine similarity was {max_sim:.4f} < threshold {similarity_threshold:.2f}"
            if max_sim is not None
            else "vector store returned 0 documents"
        )
        warnings.append(
            f"RAG low-confidence retrieval ({sim_note}); LLM generation skipped to prevent hallucination."
        )
        refusal_answer = _ensure_disclaimer(
            "Insufficient evidence in the indexed medical literature corpus to answer this "
            f"question reliably ({sim_note}). Please rephrase around Alzheimer's/MCI staging "
            "(CDR/CDR-SOB), hippocampal atrophy progression, or AAN MCI guidelines."
        )
        return (
            RAGOutput(answer=refusal_answer, retrieved_chunks=[]),
            warnings,
            {"skipped_llm": True, "max_raw_similarity": max_sim},
        )

    if generator is not None:
        raw_answer, gen_stats = generator(query, chunks)
        answer = _ensure_disclaimer(raw_answer)
    else:
        answer, gen_stats = generate_grounded_answer(
            query=query,
            chunks=chunks,
            model_source=llm_source,
            max_new_tokens=max_new_tokens,
        )

    gen_stats = dict(gen_stats)
    gen_stats["max_raw_similarity"] = max_sim
    return RAGOutput(answer=answer, retrieved_chunks=chunks), warnings, gen_stats


def rag_node(state: MedicalAssistantState) -> dict[str, Any]:
    """LangGraph node: runs RAG retrieval + grounded generation with graceful degradation."""
    query = resolve_query_from_state(state)
    if not query:
        return {
            "rag_output": None,
            "rag_status": "failed",
            "agent_warnings": ["RAG agent skipped: no clinical query or patient context provided."],
        }

    try:
        rag_output, warnings, _stats = run_rag(query=query)
        return {
            "rag_output": rag_output,
            "rag_status": "success",
            "agent_warnings": warnings,
        }
    except Exception as exc:
        logger.exception("RAG node failed: %s", exc)
        return {
            "rag_output": None,
            "rag_status": "failed",
            "agent_warnings": [f"RAG agent failed: {exc}"],
        }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MediAssist AI RAG agent on a query.")
    parser.add_argument("--query", type=str, required=True, help="Clinical literature question.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k chunks to retrieve.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Minimum cosine similarity threshold.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum generated tokens for Mistral-7B.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    rag_output, warnings, stats = run_rag(
        query=args.query,
        top_k=args.top_k,
        similarity_threshold=args.threshold,
        max_new_tokens=args.max_new_tokens,
    )

    print("\n=== RAG Answer ===")
    print(rag_output["answer"])
    print("\n=== Retrieved Chunks ===")
    for i, ch in enumerate(rag_output["retrieved_chunks"], start=1):
        pages = _format_page_range(ch["metadata"])
        sim = ch["metadata"].get("similarity")
        print(f"  #{i} [{sim}] {ch['source_document']} ({pages}) id={ch['chunk_id'][:12]}...")
    print("\n=== Warnings & Stats ===")
    print("Warnings:", warnings)
    print("Stats:", stats)


if __name__ == "__main__":
    main()
