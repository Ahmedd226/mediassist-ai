"""Streamlit clinical decision-support frontend for MediAssist AI (Module M9)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import (  # noqa: E402
    DEFAULT_API_URL,
    DEFAULT_TIMEOUT_SECONDS,
    PORTFOLIO_DISCLAIMER,
    APIError,
    MediAssistClient,
    build_cdr_probabilities_figure,
    build_shap_drivers_figure,
    load_sample_presets,
)

_IMAGE_PREVIEW_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


@st.cache_data(show_spinner=False)
def _cached_sample_presets() -> list[dict[str, Any]]:
    """Cache OASIS test presets across Streamlit reruns."""
    return load_sample_presets()


def _default_form_values() -> dict[str, Any]:
    return {
        "patient_id": "DEMO_PATIENT_01",
        "include_tabular": True,
        "age": 75.0,
        "sex": "M",
        "educ": 14.0,
        "ses": 2.0,
        "mmse": 25.0,
        "etiv": 1520.0,
        "nwbv": 0.715,
        "asf": 1.150,
        "query": "",
        "preset_mri_path": None,
        "preset_mri_name": None,
    }


def _init_session_state() -> None:
    """Initialize all persistent session and widget state keys cleanly."""
    defaults: dict[str, Any] = {
        "api_url": DEFAULT_API_URL,
        "timeout_seconds": float(DEFAULT_TIMEOUT_SECONDS),
        "health_data": None,
        "health_error": None,
        "health_checked": False,
        "last_assessment": None,
        "session_id": None,
        "chat_history": [],
        "input_mri_bytes": None,
        "input_mri_name": None,
        "heatmap_bytes": None,
        "is_running": False,
        "auto_infer_agents": True,
        "agent_tabular": True,
        "agent_cv": True,
        "agent_rag": True,
        **_default_form_values(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset: dict[str, Any]) -> None:
    """Populate assessment widgets from a held-out OASIS sample preset."""
    tab = preset["tabular_data"]
    st.session_state["patient_id"] = preset["patient_id"]
    st.session_state["include_tabular"] = True
    st.session_state["age"] = float(tab["Age"])
    st.session_state["sex"] = str(tab["M/F"])
    st.session_state["educ"] = float(tab["EDUC"])
    st.session_state["ses"] = float(tab["SES"])
    st.session_state["mmse"] = float(tab["MMSE"])
    st.session_state["etiv"] = float(tab["eTIV"])
    st.session_state["nwbv"] = float(tab["nWBV"])
    st.session_state["asf"] = float(tab["ASF"])
    st.session_state["query"] = preset.get("default_query", "")
    st.session_state["preset_mri_path"] = preset.get("mri_path")
    st.session_state["preset_mri_name"] = preset.get("mri_filename")


def _reset_form() -> None:
    """Reset form inputs and preset MRI path back to defaults."""
    for key, val in _default_form_values().items():
        st.session_state[key] = val


def _refresh_health() -> None:
    """Query `GET /health` from the configured FastAPI backend."""
    client = MediAssistClient(
        base_url=st.session_state["api_url"],
        timeout=float(st.session_state["timeout_seconds"]),
    )
    try:
        st.session_state["health_data"] = client.get_health()
        st.session_state["health_error"] = None
    except APIError as exc:
        st.session_state["health_data"] = None
        st.session_state["health_error"] = str(exc)
    finally:
        st.session_state["health_checked"] = True


def _render_sidebar() -> list[str] | None:
    """Render sidebar controls and return explicit `selected_agents` or None for auto-infer."""
    with st.sidebar:
        st.header("System Controls")
        st.text_input("FastAPI Backend URL", key="api_url")
        st.number_input(
            "API Timeout (seconds)",
            min_value=60.0,
            max_value=600.0,
            step=30.0,
            key="timeout_seconds",
            help="Use >= 300s when running cold 4-bit Mistral-7B RAG on 6 GB VRAM.",
        )

        if st.button("Check Backend Health", use_container_width=True):
            _refresh_health()

        if not st.session_state["health_checked"]:
            _refresh_health()

        health = st.session_state.get("health_data")
        health_err = st.session_state.get("health_error")
        if health is not None:
            status_label = str(health.get("status", "unknown")).upper()
            if status_label == "OK":
                st.success(f"Backend Status: {status_label}")
            else:
                st.warning(f"Backend Status: {status_label}")

            gpu_label = health.get("gpu_name") or (
                "CUDA Available" if health.get("cuda_available") else "CPU Mode"
            )
            st.caption(f"Compute: {gpu_label}")
            st.caption(
                f"Active Sessions: {health.get('active_sessions', 0)} | "
                f"Inference Busy: {'Yes' if health.get('inference_busy') else 'No'}"
            )
            artifacts = health.get("artifacts") or {}
            with st.expander("Artifact Readiness", expanded=False):
                for name, ready in artifacts.items():
                    icon = "[OK]" if ready else "[MISSING]"
                    st.write(f"{icon} `{name}`")
        else:
            st.error("Backend Status: OFFLINE")
            if health_err:
                st.caption(health_err)

        st.divider()
        st.subheader("Agent Routing")
        st.checkbox(
            "Auto-infer from provided inputs",
            key="auto_infer_agents",
            help="When enabled, LangGraph automatically selects agents matching your inputs.",
        )
        selected_agents: list[str] | None = None
        if not st.session_state["auto_infer_agents"]:
            st.checkbox("Tabular Staging (XGBoost)", key="agent_tabular")
            st.checkbox("Structural MRI (ResNet-18)", key="agent_cv")
            st.checkbox("Literature RAG (Mistral-7B)", key="agent_rag")
            selected_agents = [
                name
                for name, enabled in (
                    ("tabular", st.session_state["agent_tabular"]),
                    ("cv", st.session_state["agent_cv"]),
                    ("rag", st.session_state["agent_rag"]),
                )
                if enabled
            ]

        st.divider()
        st.subheader("Demo Presets (OASIS Test)")
        presets = _cached_sample_presets()
        if presets:
            labels = [p["label"] for p in presets]
            chosen_label = st.selectbox("Select held-out sample", labels, key="preset_selector")
            col_load, col_reset = st.columns(2)
            with col_load:
                if st.button("Load Sample", use_container_width=True):
                    chosen = next(p for p in presets if p["label"] == chosen_label)
                    _apply_preset(chosen)
                    st.toast(f"Loaded preset: {chosen['patient_id']}")
            with col_reset:
                if st.button("Reset Form", use_container_width=True):
                    _reset_form()
                    st.toast("Reset form to defaults.")
        else:
            st.caption("No local OASIS test CSV presets detected.")
            if st.button("Reset Form", use_container_width=True):
                _reset_form()

    return selected_agents


def _render_assessment_tab(selected_agents: list[str] | None) -> None:
    """Render Tab 1: clinical measurement inputs, MRI upload/preview, and run trigger."""
    st.subheader("Patient Clinical & Neuroimaging Inputs")

    st.text_input("Patient / Assessment ID", key="patient_id")
    st.text_area(
        "Clinical Question for Literature RAG (optional)",
        key="query",
        height=76,
        placeholder=(
            "Optional: ask a specific question (if left blank, RAG synthesizes a query "
            "from Tabular + MRI findings)."
        ),
    )

    col_tab, col_mri = st.columns(2)
    with col_tab:
        st.markdown("#### Cognitive & Demographic Features")
        st.checkbox(
            "Include cognitive & demographic measurements",
            key="include_tabular",
        )
        c1, c2 = st.columns(2)
        disabled_tab = not st.session_state["include_tabular"]
        with c1:
            st.number_input("Age (years)", min_value=18.0, max_value=110.0, step=1.0, key="age", disabled=disabled_tab)
            st.number_input("Education (EDUC, yrs)", min_value=0.0, max_value=30.0, step=1.0, key="educ", disabled=disabled_tab)
            st.number_input("MMSE (0–30)", min_value=0.0, max_value=30.0, step=1.0, key="mmse", disabled=disabled_tab)
            st.number_input("nWBV", min_value=0.40, max_value=1.00, step=0.005, format="%.3f", key="nwbv", disabled=disabled_tab)
        with c2:
            st.selectbox("Sex (M/F)", options=["M", "F"], key="sex", disabled=disabled_tab)
            st.number_input("SES (1–5)", min_value=1.0, max_value=5.0, step=1.0, key="ses", disabled=disabled_tab)
            st.number_input("eTIV (cm3)", min_value=800.0, max_value=2500.0, step=10.0, key="etiv", disabled=disabled_tab)
            st.number_input("ASF", min_value=0.50, max_value=2.00, step=0.01, format="%.3f", key="asf", disabled=disabled_tab)

    with col_mri:
        st.markdown("#### Structural Brain MRI Input")
        uploaded_file = st.file_uploader(
            "Upload Brain MRI Scan (.png, .jpg, .bmp, .nii, .nii.gz)",
            type=["png", "jpg", "jpeg", "bmp", "nii", "gz"],
        )

        active_mri_bytes: bytes | None = None
        active_mri_name: str | None = None

        if uploaded_file is not None:
            active_mri_bytes = uploaded_file.getvalue()
            active_mri_name = uploaded_file.name
        elif st.session_state.get("preset_mri_path"):
            preset_path = Path(st.session_state["preset_mri_path"])
            if preset_path.is_file():
                active_mri_bytes = preset_path.read_bytes()
                active_mri_name = st.session_state.get("preset_mri_name") or preset_path.name
                col_info, col_clear = st.columns([3, 1])
                with col_info:
                    st.info(f"Using sample MRI slice: `{active_mri_name}`")
                with col_clear:
                    if st.button("Clear Preset"):
                        st.session_state["preset_mri_path"] = None
                        st.session_state["preset_mri_name"] = None
                        active_mri_bytes = None
                        active_mri_name = None

        if active_mri_bytes is not None and active_mri_name is not None:
            if active_mri_name.lower().endswith(_IMAGE_PREVIEW_EXTS):
                st.image(active_mri_bytes, caption=f"MRI Input: {active_mri_name}", width=280)
            else:
                st.caption(
                    f"Volumetric MRI ready: `{active_mri_name}` ({len(active_mri_bytes):,} bytes)"
                )
        else:
            st.caption("No MRI scan attached (Tabular-only or RAG-only run will proceed).")

    rag_will_run = selected_agents is None or "rag" in selected_agents
    if rag_will_run:
        st.info(
            "Note: Running 4-bit NF4 Mistral-7B RAG takes ~2–3 minutes cold on an RTX 3060 "
            "(6 GB VRAM). Tabular + CV only takes ~2–5 seconds."
        )

    if st.button(
        "Run Multimodal Assessment",
        type="primary",
        disabled=bool(st.session_state["is_running"]),
    ):
        cleaned_pid = str(st.session_state["patient_id"]).strip()
        tabular_payload = (
            {
                "Age": float(st.session_state["age"]),
                "M/F": str(st.session_state["sex"]),
                "EDUC": float(st.session_state["educ"]),
                "SES": float(st.session_state["ses"]),
                "MMSE": float(st.session_state["mmse"]),
                "eTIV": float(st.session_state["etiv"]),
                "nWBV": float(st.session_state["nwbv"]),
                "ASF": float(st.session_state["asf"]),
            }
            if st.session_state["include_tabular"]
            else None
        )
        cleaned_query = str(st.session_state["query"]).strip() or None

        if not cleaned_pid:
            st.error("Patient / Assessment ID is required.")
            return
        if tabular_payload is None and active_mri_bytes is None and cleaned_query is None:
            st.error("Provide at least one clinical input: Tabular measurements, MRI scan, or a clinical query.")
            return

        client = MediAssistClient(
            base_url=st.session_state["api_url"],
            timeout=float(st.session_state["timeout_seconds"]),
        )
        st.session_state["is_running"] = True
        try:
            spinner_msg = (
                "Running sequential multimodal assessment on FastAPI backend..."
                if not rag_will_run
                else "Running multimodal assessment + 4-bit Mistral-7B RAG (up to ~3 min on RTX 3060)..."
            )
            with st.spinner(spinner_msg):
                result = client.run_assessment(
                    patient_id=cleaned_pid,
                    tabular_data=tabular_payload,
                    selected_agents=selected_agents,
                    query=cleaned_query,
                    mri_bytes=active_mri_bytes,
                    mri_filename=active_mri_name,
                )

                heatmap_bytes: bytes | None = None
                heatmap_url = result.get("heatmap_url")
                if isinstance(heatmap_url, str) and heatmap_url.strip():
                    try:
                        heatmap_bytes = client.fetch_heatmap_bytes(heatmap_url)
                    except APIError:
                        heatmap_bytes = None

            st.session_state["last_assessment"] = result
            st.session_state["session_id"] = result["session_id"]
            st.session_state["chat_history"] = list(result.get("chat_history") or [])
            st.session_state["input_mri_bytes"] = active_mri_bytes
            st.session_state["input_mri_name"] = active_mri_name
            st.session_state["heatmap_bytes"] = heatmap_bytes
            st.success(
                f"Assessment complete in {result.get('elapsed_seconds', 0):.2f}s — "
                "open the 'Clinical Report & Explainability' or 'Follow-Up Literature Chat' tab."
            )
        except APIError as exc:
            st.error(f"Assessment failed: {exc}")
        finally:
            st.session_state["is_running"] = False


def _render_report_tab() -> None:
    """Render Tab 2: KPIs, concordance warnings, Plotly charts, Grad-CAM, and report download."""
    assessment = st.session_state.get("last_assessment")
    if not isinstance(assessment, dict):
        st.info("Run an assessment in Tab 1 to view CDR staging, Grad-CAM overlays, and explainability charts.")
        return

    tab_out = assessment.get("tabular_output")
    cv_out = assessment.get("cv_output")
    rag_out = assessment.get("rag_output")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Patient ID", str(assessment.get("patient_id", "N/A")))
    with k2:
        cdr_display = (
            f"CDR {tab_out['predicted_cdr']:.1f}"
            if isinstance(tab_out, dict) and "predicted_cdr" in tab_out
            else "Skipped / N/A"
        )
        st.metric("Tabular Predicted CDR", cdr_display)
    with k3:
        conf_display = (
            f"{cv_out['confidence'] * 100:.1f}%"
            if isinstance(cv_out, dict) and "confidence" in cv_out
            else "Skipped / N/A"
        )
        st.metric("MRI CV Confidence", conf_display)
    with k4:
        st.metric("Runtime", f"{assessment.get('elapsed_seconds', 0):.2f} s")

    st.caption(
        f"Agent Status — Tabular: `{assessment.get('tabular_status', 'pending')}` | "
        f"CV: `{assessment.get('cv_status', 'pending')}` | "
        f"RAG: `{assessment.get('rag_status', 'pending')}`"
    )

    warnings = assessment.get("agent_warnings") or []
    if warnings:
        st.markdown("### Clinical Warnings & Multimodal Concordance")
        for warn in warnings:
            st.warning(str(warn))

    if isinstance(tab_out, dict):
        st.markdown("### Tabular Explainability (XGBoost + TreeSHAP)")
        c_prob, c_shap = st.columns(2)
        with c_prob:
            prob_fig = build_cdr_probabilities_figure(
                tab_out.get("class_probabilities") or {},
                predicted_cdr=tab_out.get("predicted_cdr"),
            )
            st.plotly_chart(prob_fig, use_container_width=True)
        with c_shap:
            shap_fig = build_shap_drivers_figure(tab_out.get("top_features") or [])
            if shap_fig is not None:
                st.plotly_chart(shap_fig, use_container_width=True)
            else:
                st.info("No TreeSHAP feature drivers returned.")

    if isinstance(cv_out, dict):
        st.markdown("### Structural MRI Explainability (ResNet-18 + Grad-CAM)")
        c_in, c_cam = st.columns(2)
        with c_in:
            in_bytes = st.session_state.get("input_mri_bytes")
            in_name = st.session_state.get("input_mri_name") or "Input MRI"
            if in_bytes and str(in_name).lower().endswith(_IMAGE_PREVIEW_EXTS):
                st.image(in_bytes, caption=f"Input MRI ({in_name})", use_container_width=True)
            else:
                st.info(f"Volumetric MRI uploaded ({in_name}); central slices evaluated by ResNet-18.")
        with c_cam:
            hm_bytes = st.session_state.get("heatmap_bytes")
            if hm_bytes:
                st.image(
                    hm_bytes,
                    caption="ResNet-18 layer4 Grad-CAM Overlay (highest-confidence slice)",
                    use_container_width=True,
                )
            else:
                st.info("Grad-CAM image unavailable from `/heatmaps` endpoint.")

        for finding in cv_out.get("predicted_findings") or []:
            st.write(f"- {finding}")

    if isinstance(rag_out, dict):
        st.markdown("### Literature Evidence Synthesis (RAG)")
        st.markdown(rag_out.get("answer") or "")
        chunks = rag_out.get("retrieved_chunks") or []
        if chunks:
            with st.expander(f"Retrieved Literature Sources ({len(chunks)})", expanded=False):
                for idx, chunk in enumerate(chunks, start=1):
                    meta = chunk.get("metadata") or {}
                    p_start = meta.get("page_start", "?")
                    p_end = meta.get("page_end", p_start)
                    pages = f"p.{p_start}" if p_start == p_end else f"p.{p_start}-{p_end}"
                    sim = meta.get("similarity", "n/a")
                    st.markdown(
                        f"**{idx}. `{chunk.get('source_document', 'unknown')}`** "
                        f"({pages}, similarity={sim})"
                    )
                    st.caption(str(chunk.get("text") or ""))

    final_report = assessment.get("final_report") or ""
    if final_report:
        with st.expander("Full Assembled Markdown Report", expanded=True):
            st.markdown(final_report)
        st.download_button(
            "Download Clinical Report (.md)",
            data=final_report,
            file_name=f"{assessment.get('patient_id', 'patient')}_mediassist_report.md",
            mime="text/markdown",
        )


def _render_chat_tab() -> None:
    """Render Tab 3: session-scoped literature follow-up chat via `/chat/{session_id}`."""
    session_id = st.session_state.get("session_id")
    assessment = st.session_state.get("last_assessment") or {}
    if not session_id:
        st.info("Complete an assessment in Tab 1 first to start a patient-contextual follow-up chat session.")
        return

    st.caption(
        f"Active Session: `{session_id}` | Patient: `{assessment.get('patient_id', 'N/A')}` | "
        "Grounded in indexed dementia literature via CPU BGE + 4-bit NF4 Mistral-7B."
    )

    messages_container = st.container()
    with messages_container:
        for turn in st.session_state.get("chat_history") or []:
            role = turn.get("role", "assistant")
            with st.chat_message(role):
                st.markdown(turn.get("content", ""))

    prompt = st.chat_input("Ask a literature-grounded follow-up question about this patient...")
    if prompt:
        client = MediAssistClient(
            base_url=st.session_state["api_url"],
            timeout=float(st.session_state["timeout_seconds"]),
        )
        with messages_container:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Retrieving literature & generating grounded reply (~2 min cold on RTX 3060)..."):
                        chat_resp = client.send_chat(session_id=session_id, message=prompt)
                    st.markdown(chat_resp.get("reply") or "")
                    if chat_resp.get("rag_status") == "failed":
                        warnings = chat_resp.get("agent_warnings") or []
                        if warnings:
                            st.warning(str(warnings[-1]))
                    st.session_state["chat_history"] = list(chat_resp.get("chat_history") or [])
                    rag_out = chat_resp.get("rag_output")
                    if isinstance(rag_out, dict):
                        assessment["rag_output"] = rag_out
                        assessment["rag_status"] = chat_resp.get("rag_status", assessment.get("rag_status"))
                        chunks = rag_out.get("retrieved_chunks") or []
                        if chunks:
                            with st.expander(f"Cited Sources ({len(chunks)})", expanded=False):
                                for ch in chunks:
                                    meta = ch.get("metadata") or {}
                                    st.write(
                                        f"- `{ch.get('source_document')}` "
                                        f"(p.{meta.get('page_start', '?')}-{meta.get('page_end', '?')}, "
                                        f"similarity={meta.get('similarity', 'n/a')})"
                                    )
                except APIError as exc:
                    st.error(f"Chat request failed: {exc}")


def main() -> None:
    """Entry point for the MediAssist AI Streamlit dashboard."""
    st.set_page_config(
        page_title="MediAssist AI — Dementia Staging Assistant",
        page_icon="🧠",
        layout="wide",
    )
    _init_session_state()

    st.title("MediAssist AI — Multimodal Dementia Staging Assistant")
    st.caption(
        "Academic Portfolio Decision-Support: Tabular XGBoost (TreeSHAP) + "
        "Brain MRI ResNet-18 (Grad-CAM) + Literature RAG (4-bit NF4 Mistral-7B)"
    )
    st.warning(PORTFOLIO_DISCLAIMER)

    selected_agents = _render_sidebar()

    tab_assess, tab_report, tab_chat = st.tabs(
        [
            "1. Patient Assessment",
            "2. Clinical Report & Explainability",
            "3. Follow-Up Literature Chat",
        ]
    )
    with tab_assess:
        _render_assessment_tab(selected_agents)
    with tab_report:
        _render_report_tab()
    with tab_chat:
        _render_chat_tab()


if __name__ == "__main__":
    main()
