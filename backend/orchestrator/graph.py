"""LangGraph multimodal orchestrator for MediAssist AI (Module M7).

Wires the Tabular (XGBoost), CV (ResNet-18 + Grad-CAM), and RAG (BGE + 4-bit NF4
Mistral-7B) specialist agents over locked `MedicalAssistantState` using B+C hybrid
validation/routing, strict sequential execution for 6 GB VRAM safety, graceful
degradation, deterministic concordance reporting, and multi-turn chat follow-ups.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from langgraph.graph import END, START, StateGraph

from backend.agents.cv_agent import cv_node
from backend.agents.rag_agent import rag_node
from backend.agents.tabular_agent import tabular_node
from backend.core.state import (
    CVOutput,
    MedicalAssistantState,
    RAGOutput,
    TabularOutput,
    create_initial_state,
)
from backend.scripts.prepare_cv_data import DEFAULT_PROCESSED_CV_DIR
from backend.scripts.prepare_tabular_data import DEFAULT_OUTPUT_DIR, FEATURE_COLUMNS

logger = logging.getLogger(__name__)

CANONICAL_AGENTS = ("tabular", "cv", "rag")
STAGE_ORDER = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3, 3.0: 4}
PORTFOLIO_DISCLAIMER = (
    "Disclaimer: MediAssist AI is an academic portfolio decision-support tool, "
    "not a medical device or clinical advice. All outputs must be reviewed by a "
    "qualified clinician."
)
_CV_CDR_RE = re.compile(r"CDR\s+(0\.0|0\.5|1\.0|2\.0|3\.0)\b")


def _has_user_chat_message(state: MedicalAssistantState) -> bool:
    for turn in state.get("chat_history") or []:
        if isinstance(turn, dict) and turn.get("role") == "user":
            if isinstance(turn.get("content"), str) and turn["content"].strip():
                return True
    return False


def validator_node(state: MedicalAssistantState) -> dict[str, Any]:
    """B+C hybrid validator: auto-infer or filter requested agents against inputs."""
    tabular_data = state.get("tabular_data")
    has_tabular = isinstance(tabular_data, dict) and len(tabular_data) > 0

    mri_path = state.get("mri_path")
    has_cv = isinstance(mri_path, str) and bool(mri_path.strip())

    explicit_query = state.get("query")
    has_query = isinstance(explicit_query, str) and bool(explicit_query.strip())
    has_rag_context = (
        has_query
        or _has_user_chat_message(state)
        or has_tabular
        or has_cv
        or (state.get("tabular_output") is not None)
        or (state.get("cv_output") is not None)
    )

    availability = {"tabular": has_tabular, "cv": has_cv, "rag": has_rag_context}
    raw_selected = state.get("selected_agents") or []

    warnings: list[str] = []
    updates: dict[str, Any] = {}

    if not raw_selected:
        # Mode B: auto-infer available agents in canonical VRAM-safe order
        agents_to_run = [a for a in CANONICAL_AGENTS if availability[a]]
        if not agents_to_run:
            warnings.append(
                "Validator: no clinical inputs (tabular_data, mri_path, or query) were provided; skipping all agents."
            )
    else:
        # Mode C: validate doctor-selected agents, dropping mismatches gracefully
        requested: set[str] = set()
        for raw_name in raw_selected:
            name = str(raw_name).strip().lower()
            if name not in CANONICAL_AGENTS:
                warnings.append(f"Validator: unknown agent '{raw_name}' ignored.")
            else:
                requested.add(name)

        agents_to_run = []
        for agent in CANONICAL_AGENTS:
            if agent not in requested:
                continue
            if availability[agent]:
                agents_to_run.append(agent)
            else:
                updates[f"{agent}_status"] = "failed"
                missing_hint = {
                    "tabular": "tabular_data",
                    "cv": "mri_path",
                    "rag": "query or clinical context",
                }[agent]
                warnings.append(
                    f"Validator mismatch: '{agent}' agent was requested but {missing_hint} is missing; skipped gracefully."
                )

    updates["agents_to_run"] = agents_to_run
    updates["agent_warnings"] = warnings
    logger.info("Validator resolved agents_to_run=%s (warnings=%d)", agents_to_run, len(warnings))
    return updates


def _route_after_validator(state: MedicalAssistantState) -> str:
    agents = state.get("agents_to_run") or []
    if "tabular" in agents:
        return "tabular"
    if "cv" in agents:
        return "cv"
    if "rag" in agents:
        return "rag"
    return "report_assembler"


def _route_after_tabular(state: MedicalAssistantState) -> str:
    agents = state.get("agents_to_run") or []
    if "cv" in agents:
        return "cv"
    if "rag" in agents:
        return "rag"
    return "report_assembler"


def _route_after_cv(state: MedicalAssistantState) -> str:
    agents = state.get("agents_to_run") or []
    if "rag" in agents:
        return "rag"
    return "report_assembler"


def _parse_cv_cdr(cv_output: CVOutput | None) -> float | None:
    if not isinstance(cv_output, dict):
        return None
    for finding in cv_output.get("predicted_findings") or []:
        match = _CV_CDR_RE.search(str(finding))
        if match:
            return float(match.group(1))
    return None


def _assess_multimodal_concordance(
    tabular_output: TabularOutput | None,
    cv_output: CVOutput | None,
) -> tuple[str | None, list[str]]:
    """Compare Tabular and CV CDR stages and flag substantial discordance."""
    if not isinstance(tabular_output, dict) or not isinstance(cv_output, dict):
        return None, []

    tab_cdr = float(tabular_output["predicted_cdr"])
    cv_cdr = _parse_cv_cdr(cv_output)
    if cv_cdr is None:
        return None, []

    tab_idx = STAGE_ORDER.get(tab_cdr)
    cv_idx = STAGE_ORDER.get(cv_cdr)
    if tab_idx is None or cv_idx is None:
        return None, []

    diff = abs(tab_idx - cv_idx)
    if diff == 0:
        return (
            f"Concordant: Tabular XGBoost (CDR {tab_cdr}) and MRI ResNet-18 (CDR {cv_cdr}) agree on staging.",
            [],
        )
    if diff == 1:
        return (
            f"Mildly Discordant (adjacent stage): Tabular predicted CDR {tab_cdr} while MRI CV predicted CDR {cv_cdr} (confidence {cv_output['confidence']:.2f}).",
            [],
        )

    warn = (
        f"Multimodal discordance: Tabular XGBoost predicted CDR {tab_cdr} whereas MRI CV predicted "
        f"CDR {cv_cdr} ({diff} ordinal stages apart); clinician review advised."
    )
    return warn, [warn]


def report_assembler_node(state: MedicalAssistantState) -> dict[str, Any]:
    """Assemble deterministic structured Markdown clinical decision-support report."""
    patient_id = state.get("patient_id") or "unknown"
    agents_to_run = state.get("agents_to_run") or []
    tab_out = state.get("tabular_output")
    cv_out = state.get("cv_output")
    rag_out = state.get("rag_output")

    concordance_text, new_concordance_warnings = _assess_multimodal_concordance(tab_out, cv_out)
    existing_warnings = list(state.get("agent_warnings") or [])
    existing_set = set(existing_warnings)
    emitted_warnings = [w for w in new_concordance_warnings if w not in existing_set]
    all_warnings = list(dict.fromkeys([*existing_warnings, *emitted_warnings]))

    lines: list[str] = [
        f"# MediAssist AI Assessment Report — Patient `{patient_id}`",
        "",
        f"**Executed Agents:** {', '.join(agents_to_run) if agents_to_run else 'None'}",
        "",
        "| Agent | Status |",
        "|---|---|",
        f"| Tabular (XGBoost) | `{state.get('tabular_status', 'pending')}` |",
        f"| CV (ResNet-18 MRI) | `{state.get('cv_status', 'pending')}` |",
        f"| RAG (Literature + Mistral-7B) | `{state.get('rag_status', 'pending')}` |",
        "",
    ]

    if isinstance(tab_out, dict):
        probs_str = ", ".join(
            f"CDR {k}: {v:.3f}" for k, v in (tab_out.get("class_probabilities") or {}).items()
        )
        top_feats = ", ".join(tab_out.get("top_features") or [])
        lines.extend(
            [
                "## 1. Tabular Cognitive & Demographic Staging (XGBoost)",
                f"- **Predicted CDR:** `{tab_out['predicted_cdr']}`",
                f"- **Class Probabilities:** {probs_str}",
                f"- **Top TreeSHAP Drivers:** {top_feats}",
                "",
            ]
        )

    if isinstance(cv_out, dict):
        lines.extend(
            [
                "## 2. Structural MRI Assessment (ResNet-18 + Grad-CAM)",
                f"- **Confidence:** `{cv_out['confidence']:.4f}`",
                f"- **Grad-CAM Heatmap:** `{cv_out.get('heatmap_path')}`",
            ]
        )
        for finding in cv_out.get("predicted_findings") or []:
            lines.append(f"- {finding}")
        lines.append("")

    if concordance_text:
        lines.extend(["## 3. Multimodal Concordance", f"- {concordance_text}", ""])

    if isinstance(rag_out, dict):
        lines.extend(
            [
                "## 4. Literature Evidence & Clinical Synthesis (RAG)",
                rag_out.get("answer", "").strip(),
                "",
            ]
        )
        chunks = rag_out.get("retrieved_chunks") or []
        if chunks:
            lines.append("**Retrieved Literature Sources:**")
            for ch in chunks:
                meta = ch.get("metadata") or {}
                p_start = meta.get("page_start", "?")
                p_end = meta.get("page_end", p_start)
                pages = f"p.{p_start}" if p_start == p_end else f"p.{p_start}-{p_end}"
                sim = meta.get("similarity", "n/a")
                lines.append(f"- `{ch['source_document']}` ({pages}, similarity={sim})")
            lines.append("")

    if all_warnings:
        lines.append("## Warnings & Limitations")
        for w in all_warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(["---", f"*{PORTFOLIO_DISCLAIMER}*"])
    return {
        "final_report": "\n".join(lines),
        "agent_warnings": emitted_warnings,
    }


def build_graph(
    tabular_fn: Callable[[MedicalAssistantState], dict[str, Any]] = tabular_node,
    cv_fn: Callable[[MedicalAssistantState], dict[str, Any]] = cv_node,
    rag_fn: Callable[[MedicalAssistantState], dict[str, Any]] = rag_node,
):
    """Build and compile the sequential VRAM-safe MediAssist AI LangGraph."""
    builder = StateGraph(MedicalAssistantState)
    builder.add_node("validator", validator_node)
    builder.add_node("tabular", tabular_fn)
    builder.add_node("cv", cv_fn)
    builder.add_node("rag", rag_fn)
    builder.add_node("report_assembler", report_assembler_node)

    builder.add_edge(START, "validator")
    builder.add_conditional_edges(
        "validator",
        _route_after_validator,
        {"tabular": "tabular", "cv": "cv", "rag": "rag", "report_assembler": "report_assembler"},
    )
    builder.add_conditional_edges(
        "tabular",
        _route_after_tabular,
        {"cv": "cv", "rag": "rag", "report_assembler": "report_assembler"},
    )
    builder.add_conditional_edges(
        "cv",
        _route_after_cv,
        {"rag": "rag", "report_assembler": "report_assembler"},
    )
    builder.add_edge("rag", "report_assembler")
    builder.add_edge("report_assembler", END)
    return builder.compile()


def run_assessment(
    patient_id: str,
    mri_path: str | None = None,
    tabular_data: dict | None = None,
    selected_agents: list[str] | None = None,
    query: str | None = None,
    graph: Any = None,
) -> MedicalAssistantState:
    """Run a full multimodal or partial assessment through the compiled LangGraph."""
    compiled = graph or build_graph()
    initial = create_initial_state(
        patient_id=patient_id,
        mri_path=mri_path,
        tabular_data=tabular_data,
        selected_agents=selected_agents,
        query=query,
    )
    return compiled.invoke(initial)


def _build_contextual_chat_query(
    state: MedicalAssistantState,
    user_message: str,
) -> str:
    """Enrich short follow-up questions with patient staging and prior-turn context."""
    parts: list[str] = []
    tabular_output = state.get("tabular_output")
    if isinstance(tabular_output, dict) and "predicted_cdr" in tabular_output:
        parts.append(f"predicted CDR {tabular_output['predicted_cdr']}")

    tabular_data = state.get("tabular_data")
    if isinstance(tabular_data, dict):
        mmse = tabular_data.get("MMSE")
        if mmse is None:
            mmse = tabular_data.get("mmse")
        if mmse is not None:
            parts.append(f"MMSE {mmse}")

    cv_output = state.get("cv_output")
    if isinstance(cv_output, dict):
        findings = cv_output.get("predicted_findings") or []
        if findings:
            parts.append(str(findings[0]))

    for turn in reversed(state.get("chat_history") or []):
        if isinstance(turn, dict) and turn.get("role") == "user":
            prior = str(turn.get("content") or "").strip()
            if prior:
                parts.append(f"prior question: '{prior[:160]}'")
                break

    if not parts:
        return user_message
    return f"Alzheimer's/MCI/dementia clinical context ({'; '.join(parts)}). Follow-up question: {user_message}"


def run_chat_turn(
    state: MedicalAssistantState,
    user_message: str,
    graph: Any = None,
) -> MedicalAssistantState:
    """Execute a follow-up RAG chat turn preserving prior Tabular/CV outputs and history."""
    msg = user_message.strip()
    if not msg:
        raise ValueError("user_message must be non-empty.")

    compiled = graph or build_graph()
    next_state = dict(state)
    next_state["selected_agents"] = ["rag"]
    next_state["query"] = _build_contextual_chat_query(state, msg)
    next_state["rag_status"] = "pending"

    result = compiled.invoke(next_state)
    rag_out = result.get("rag_output")
    assistant_reply = (
        rag_out["answer"]
        if isinstance(rag_out, dict) and rag_out.get("answer")
        else "Unable to generate a literature-grounded reply for this follow-up question."
    )

    updated_history = list(result.get("chat_history") or []) + [
        {"role": "user", "content": msg},
        {"role": "assistant", "content": assistant_reply},
    ]
    result["chat_history"] = updated_history
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MediAssist AI LangGraph orchestrator.")
    parser.add_argument("--patient-id", type=str, default="demo_patient")
    parser.add_argument("--mri-path", type=str, default=None)
    parser.add_argument("--tabular-json", type=str, default=None)
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--agents", nargs="*", default=None)
    parser.add_argument(
        "--demo-test-row",
        type=int,
        default=None,
        help="Load patient tabular features from test.csv row index and a test MRI slice.",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    tabular_data = json.loads(args.tabular_json) if args.tabular_json else None
    mri_path = args.mri_path

    if args.demo_test_row is not None:
        tab_df = pd.read_csv(DEFAULT_OUTPUT_DIR / "test.csv")
        row = tab_df.iloc[args.demo_test_row]
        tabular_data = {col: float(row[col]) for col in FEATURE_COLUMNS}
        if mri_path is None:
            cv_df = pd.read_csv(DEFAULT_PROCESSED_CV_DIR / "test_slices.csv")
            mri_path = str(DEFAULT_PROCESSED_CV_DIR / cv_df.iloc[0]["slice_path"])

    final_state = run_assessment(
        patient_id=args.patient_id,
        mri_path=mri_path,
        tabular_data=tabular_data,
        selected_agents=args.agents,
        query=args.query,
    )
    print("\n" + (final_state.get("final_report") or ""))


if __name__ == "__main__":
    main()
