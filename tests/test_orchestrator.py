"""Unit tests for M7 LangGraph orchestrator (`backend/orchestrator/graph.py`)."""

from __future__ import annotations

from backend.core.state import (
    CVOutput,
    MedicalAssistantState,
    RAGOutput,
    TabularOutput,
    create_initial_state,
)
from backend.orchestrator import graph as orch


def _fake_tabular(call_order: list[str], cdr: float = 0.5):
    def _node(state: MedicalAssistantState) -> dict:
        call_order.append("tabular")
        return {
            "tabular_output": TabularOutput(
                predicted_cdr=cdr,
                class_probabilities={"0.0": 0.2, "0.5": 0.65, "1.0": 0.15, "2.0": 0.0, "3.0": 0.0},
                top_features=["MMSE=24 (+0.52)"],
            ),
            "tabular_status": "success",
            "agent_warnings": [],
        }

    return _node


def _fake_cv(call_order: list[str], cdr_str: str = "0.5", fail: bool = False):
    def _node(state: MedicalAssistantState) -> dict:
        call_order.append("cv")
        if fail:
            return {
                "cv_output": None,
                "cv_status": "failed",
                "agent_warnings": ["CV agent failed: simulated GPU error."],
            }
        return {
            "cv_output": CVOutput(
                predicted_findings=[f"CDR {cdr_str} pattern: Subtle structural changes."],
                confidence=0.71,
                heatmap_path="data/processed/cv/heatmaps/demo.png",
            ),
            "cv_status": "success",
            "agent_warnings": [],
        }

    return _node


def _fake_rag(call_order: list[str]):
    def _node(state: MedicalAssistantState) -> dict:
        call_order.append("rag")
        q = state.get("query") or "synthesized"
        return {
            "rag_output": RAGOutput(
                answer=f"Grounded reply for '{q}' [Source: AAN_2018.pdf, p.1].",
                retrieved_chunks=[],
            ),
            "rag_status": "success",
            "agent_warnings": [],
        }

    return _node


def test_auto_infer_routes_in_strict_sequential_order() -> None:
    calls: list[str] = []
    compiled = orch.build_graph(
        tabular_fn=_fake_tabular(calls),
        cv_fn=_fake_cv(calls),
        rag_fn=_fake_rag(calls),
    )

    state = orch.run_assessment(
        patient_id="P001",
        mri_path="scan.png",
        tabular_data={"age": 74, "sex": "F", "mmse": 25},
        graph=compiled,
    )

    assert calls == ["tabular", "cv", "rag"]
    assert state["agents_to_run"] == ["tabular", "cv", "rag"]
    assert state["tabular_status"] == "success"
    assert state["cv_status"] == "success"
    assert state["rag_status"] == "success"
    assert state["final_report"] is not None
    assert "Concordant" in state["final_report"]
    assert "not a medical device" in state["final_report"].lower()


def test_selected_agents_mismatch_graceful_degradation() -> None:
    calls: list[str] = []
    compiled = orch.build_graph(
        tabular_fn=_fake_tabular(calls),
        cv_fn=_fake_cv(calls),
        rag_fn=_fake_rag(calls),
    )

    state = orch.run_assessment(
        patient_id="P002",
        mri_path=None,  # CV requested without MRI!
        tabular_data={"age": 74, "sex": "F", "mmse": 25},
        selected_agents=["tabular", "cv", "rag"],
        graph=compiled,
    )

    assert calls == ["tabular", "rag"]
    assert state["agents_to_run"] == ["tabular", "rag"]
    assert state["tabular_status"] == "success"
    assert state["cv_status"] == "failed"
    assert state["rag_status"] == "success"
    assert any("mri_path is missing" in w for w in state["agent_warnings"])


def test_agent_runtime_failure_degrades_gracefully() -> None:
    calls: list[str] = []
    compiled = orch.build_graph(
        tabular_fn=_fake_tabular(calls),
        cv_fn=_fake_cv(calls, fail=True),
        rag_fn=_fake_rag(calls),
    )

    state = orch.run_assessment(
        patient_id="P003",
        mri_path="corrupt.nii",
        tabular_data={"age": 74, "sex": "F", "mmse": 25},
        graph=compiled,
    )

    assert calls == ["tabular", "cv", "rag"]
    assert state["tabular_status"] == "success"
    assert state["cv_status"] == "failed"
    assert state["rag_status"] == "success"
    assert any("simulated GPU error" in w for w in state["agent_warnings"])
    assert state["final_report"] is not None


def test_multimodal_concordance_and_discordance_warnings() -> None:
    # Discordant: Tabular CDR=1.0 vs CV CDR=0.0 (2 ordinal steps apart)
    state_disc = create_initial_state("P004")
    state_disc["tabular_output"] = TabularOutput(
        predicted_cdr=1.0,
        class_probabilities={"0.0": 0.1, "0.5": 0.2, "1.0": 0.7, "2.0": 0.0, "3.0": 0.0},
        top_features=["MMSE=21 (+0.4)"],
    )
    state_disc["cv_output"] = CVOutput(
        predicted_findings=["CDR 0.0 pattern: No atrophy."],
        confidence=0.80,
        heatmap_path=None,
    )
    res_disc = orch.report_assembler_node(state_disc)
    assert "Multimodal discordance" in res_disc["final_report"]
    assert len(res_disc["agent_warnings"]) == 1

    # Concordant: Tabular CDR=0.5 vs CV CDR=0.5
    state_conc = create_initial_state("P005")
    state_conc["tabular_output"] = state_disc["tabular_output"].copy()
    state_conc["tabular_output"]["predicted_cdr"] = 0.5
    state_conc["cv_output"] = CVOutput(
        predicted_findings=["CDR 0.5 pattern: Subtle atrophy."],
        confidence=0.75,
        heatmap_path=None,
    )
    res_conc = orch.report_assembler_node(state_conc)
    assert "Concordant" in res_conc["final_report"]
    assert res_conc["agent_warnings"] == []


def test_no_inputs_routes_directly_to_report_assembler() -> None:
    calls: list[str] = []
    compiled = orch.build_graph(
        tabular_fn=_fake_tabular(calls),
        cv_fn=_fake_cv(calls),
        rag_fn=_fake_rag(calls),
    )

    state = orch.run_assessment(patient_id="P006", graph=compiled)
    assert calls == []
    assert state["agents_to_run"] == []
    assert any("no clinical inputs" in w for w in state["agent_warnings"])
    assert state["final_report"] is not None
    assert "not a medical device" in state["final_report"].lower()


def test_run_chat_turn_multi_turn_preserves_context_without_duplication() -> None:
    calls: list[str] = []
    compiled = orch.build_graph(
        tabular_fn=_fake_tabular(calls, cdr=1.0),
        cv_fn=_fake_cv(calls, cdr_str="0.0"),  # triggers 1 concordance warning
        rag_fn=_fake_rag(calls),
    )

    s0 = orch.run_assessment(
        patient_id="P007",
        mri_path="scan.png",
        tabular_data={"age": 74, "sex": "F", "mmse": 21},
        graph=compiled,
    )
    assert len(s0["agent_warnings"]) == 1

    s1 = orch.run_chat_turn(s0, "What does AAN say about exercise?", graph=compiled)
    s2 = orch.run_chat_turn(s1, "what kind", graph=compiled)

    assert len(s2["chat_history"]) == 4
    assert s2["chat_history"][0]["role"] == "user"
    assert s2["chat_history"][1]["role"] == "assistant"
    assert s2["chat_history"][2]["content"] == "what kind"
    assert "predicted CDR 1.0" in s2["query"]
    assert "prior question: 'What does AAN say about exercise?'" in s2["query"]
    assert "Follow-up question: what kind" in s2["query"]
    # Prior multimodal outputs and warning count preserved without duplication
    assert s2["tabular_output"]["predicted_cdr"] == 1.0
    assert s2["cv_output"]["confidence"] == 0.71
    assert len(s2["agent_warnings"]) == 1
    assert calls == ["tabular", "cv", "rag", "rag", "rag"]
