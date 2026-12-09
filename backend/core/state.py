# backend/core/state.py
"""
Shared state schema for the MediAssist AI LangGraph orchestrator.
Every node (RAG, Tabular, CV, validator, report assembler, chatbot)
reads from and writes partial updates to one MedicalAssistantState dict.
"""

from typing import TypedDict, Literal, Annotated
import operator


# Single source of truth for the 4 allowed status values —
# change it here once, all 3 status fields update together.
AgentStatus = Literal["pending", "running", "success", "failed"]


# --- RAG sub-structures ---

class RetrievedChunk(TypedDict):
    """One retrieved passage from the medical literature vector store."""
    chunk_id: str            # stable hash of source_document:chunk_index —
                             # NOT ChromaDB's auto-generated id, so the same
                             # passage always resolves to the same id across runs
    text: str                # the chunk's raw text
    source_document: str     # e.g. "NIA-AA_Research_Framework.pdf"
    metadata: dict           # section/page, etc. — flexible, not locked down yet


class RAGOutput(TypedDict):
    """Generated answer + the evidence that produced it, bundled together
    so the report/chatbot can always show sources alongside the claim."""
    answer: str
    retrieved_chunks: list[RetrievedChunk]


# --- Tabular sub-structure ---

class TabularOutput(TypedDict):
    """XGBoost CDR prediction from cognitive/demographic features."""
    predicted_cdr: float                     # 0, 0.5, 1, 2, or 3
    class_probabilities: dict[str, float]    # per-class confidence — not just the argmax
    top_features: list[str]                  # optional: feature importances for the report


# --- CV sub-structure ---

class CVOutput(TypedDict):
    """2D-slice CNN findings from the MRI scan."""
    predicted_findings: list[str]    # e.g. "hippocampal atrophy" — open design point,
                                     # may become a fixed enum later (still open)
    confidence: float
    heatmap_path: str | None         # Grad-CAM overlay path — explainability for the doctor


# --- Top-level shared state ---

class MedicalAssistantState(TypedDict):
    # --- Input / doctor selections ---
    patient_id: str
    query: str | None                    # explicit clinical question for RAG; optional for pipeline/chat callers
    mri_path: str | None
    tabular_data: dict | None
    selected_agents: list[str]           # what the doctor checked in the UI

    # --- Validation (graceful-degradation-with-consent logic) ---
    agents_to_run: list[str]             # doctor-confirmed set, AFTER mismatch resolution
    agent_warnings: Annotated[list[str], operator.add]
    # ^ operator.add makes LangGraph CONCATENATE lists from different nodes
    #   instead of the default "last writer wins" overwrite — every agent's
    #   warning survives, regardless of execution order.

    # --- Per-agent outputs (each written once, by exactly one node —
    #     default overwrite merge is correct here, no reducer needed) ---
    rag_output: RAGOutput | None
    tabular_output: TabularOutput | None
    cv_output: CVOutput | None

    # --- Per-agent status (split keys, not a shared dict — avoids the
    #     shallow-dict-overwrite bug a single `agent_status: dict` would have) ---
    rag_status: AgentStatus
    tabular_status: AgentStatus
    cv_status: AgentStatus

    # --- Report ---
    final_report: str | None

    # --- Chatbot ---
    chat_history: Annotated[list[dict], operator.add]
    # ^ same reducer logic as agent_warnings: every turn must EXTEND the
    #   history, never replace it.


def create_initial_state(
    patient_id: str,
    mri_path: str | None = None,
    tabular_data: dict | None = None,
    selected_agents: list[str] | None = None,
    query: str | None = None,
) -> MedicalAssistantState:
    """
    Builds a fully-populated starting state. This is the ONLY place that
    should set the required-but-not-yet-known fields — every other node
    only ever adds to or overwrites what's already here, so there's no
    KeyError risk from a field nobody initialized.
    """
    return MedicalAssistantState(
        patient_id=patient_id,
        query=query,
        mri_path=mri_path,
        tabular_data=tabular_data,
        selected_agents=selected_agents or [],
        agents_to_run=[],              # filled in by the validator node
        agent_warnings=[],             # operator.add needs a starting list to concatenate onto
        rag_output=None,
        tabular_output=None,
        cv_output=None,
        rag_status="pending",
        tabular_status="pending",
        cv_status="pending",
        final_report=None,
        chat_history=[],
    )