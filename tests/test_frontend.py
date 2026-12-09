"""Unit and UI smoke tests for Module M9 Streamlit Frontend (`frontend/`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import (
    PORTFOLIO_DISCLAIMER,
    APIError,
    MediAssistClient,
    build_cdr_probabilities_figure,
    build_shap_drivers_figure,
    load_sample_presets,
    parse_shap_drivers,
)


def test_client_health_success_and_error_handling() -> None:
    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok", "active_sessions": 0})

    client_ok = MediAssistClient(
        base_url="http://127.0.0.1:8000/",
        transport=httpx.MockTransport(_ok_handler),
    )
    assert client_ok.get_health()["status"] == "ok"

    def _err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "Internal test error"})

    client_err = MediAssistClient(transport=httpx.MockTransport(_err_handler))
    with pytest.raises(APIError) as exc_info:
        client_err.get_health()
    assert exc_info.value.status_code == 500
    assert "Internal test error" in exc_info.value.detail

    def _conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client_conn = MediAssistClient(transport=httpx.MockTransport(_conn_handler))
    with pytest.raises(APIError) as exc_conn:
        client_conn.get_health()
    assert exc_conn.value.status_code is None
    assert "Could not connect" in exc_conn.value.detail


def test_client_run_assessment_multipart_and_heatmap_fetch() -> None:
    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/assess":
            captured["content_type"] = request.headers.get("content-type", "")
            captured["body"] = request.content
            return httpx.Response(
                200,
                json={
                    "session_id": "sess-123",
                    "patient_id": "P_TEST",
                    "agents_to_run": ["tabular", "cv"],
                    "tabular_status": "success",
                    "cv_status": "success",
                    "rag_status": "pending",
                    "heatmap_url": "/heatmaps/P_TEST_gradcam.png",
                    "elapsed_seconds": 1.25,
                    "disclaimer": PORTFOLIO_DISCLAIMER,
                },
            )
        if request.method == "GET" and request.url.path == "/heatmaps/P_TEST_gradcam.png":
            return httpx.Response(200, content=b"\x89PNGFAKE", headers={"content-type": "image/png"})
        return httpx.Response(404, json={"detail": "Not found"})

    client = MediAssistClient(transport=httpx.MockTransport(_handler))
    result = client.run_assessment(
        patient_id="P_TEST",
        tabular_data={"Age": 75, "M/F": "M", "MMSE": 24},
        selected_agents=["tabular", "cv"],
        query="Assess CDR stage",
        mri_bytes=b"\x89PNGINPUT",
        mri_filename="slice.png",
    )
    assert result["session_id"] == "sess-123"
    assert "multipart/form-data" in captured["content_type"]
    assert b"P_TEST" in captured["body"]
    assert b'"MMSE": 24' in captured["body"]
    assert b"slice.png" in captured["body"]
    assert b"\x89PNGINPUT" in captured["body"]

    hm_bytes = client.fetch_heatmap_bytes(result["heatmap_url"])
    assert hm_bytes == b"\x89PNGFAKE"


def test_client_send_chat_success_and_expired_404() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/valid-id":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["message"] == "Interpret CDR 0.5"
            return httpx.Response(
                200,
                json={
                    "session_id": "valid-id",
                    "patient_id": "P_TEST",
                    "reply": "CDR 0.5 corresponds to very mild dementia.",
                    "rag_status": "success",
                    "chat_history": [
                        {"role": "user", "content": "Interpret CDR 0.5"},
                        {"role": "assistant", "content": "CDR 0.5 corresponds to very mild dementia."},
                    ],
                },
            )
        return httpx.Response(404, json={"detail": "Session not found or expired."})

    client = MediAssistClient(transport=httpx.MockTransport(_handler))
    res = client.send_chat(session_id="valid-id", message="Interpret CDR 0.5")
    assert res["rag_status"] == "success"
    assert len(res["chat_history"]) == 2

    with pytest.raises(APIError) as exc_info:
        client.send_chat(session_id="missing-id", message="Hello")
    assert exc_info.value.status_code == 404


def test_parse_shap_drivers_and_plotly_figures() -> None:
    drivers = parse_shap_drivers(["MMSE=23 (+0.92)", "nWBV=0.713 (-0.18)", "bad_entry"])
    assert drivers == [("MMSE=23", 0.92), ("nWBV=0.713", -0.18)]

    probs_fig = build_cdr_probabilities_figure(
        {"0.0": 0.1, "0.5": 0.65, "1.0": 0.2, "2.0": 0.05, "3.0": 0.0},
        predicted_cdr=0.5,
    )
    bar_trace = probs_fig.data[0]
    assert list(bar_trace.x) == ["CDR 0.0", "CDR 0.5", "CDR 1.0", "CDR 2.0", "CDR 3.0"]
    assert list(bar_trace.marker.color) == ["#94a3b8", "#2563eb", "#94a3b8", "#94a3b8", "#94a3b8"]

    shap_fig = build_shap_drivers_figure(["MMSE=23 (+0.92)", "nWBV=0.713 (-0.18)"])
    assert shap_fig is not None
    # Reversed so top contributor renders at the top of the horizontal chart
    assert list(shap_fig.data[0].y) == ["nWBV=0.713", "MMSE=23"]
    assert list(shap_fig.data[0].marker.color) == ["#0d9488", "#dc2626"]
    assert build_shap_drivers_figure([]) is None


def test_load_sample_presets_real_and_missing(tmp_path: Path) -> None:
    assert load_sample_presets(tabular_csv=tmp_path / "missing.csv") == []

    presets = load_sample_presets()
    assert len(presets) >= 2
    for preset in presets:
        assert preset["patient_id"]
        assert set(preset["tabular_data"].keys()) == {
            "Age",
            "M/F",
            "EDUC",
            "SES",
            "MMSE",
            "eTIV",
            "nWBV",
            "ASF",
        }
        assert preset["mri_path"] is not None
        assert Path(preset["mri_path"]).is_file()


def test_streamlit_apptest_renders_dashboard_without_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_health(self: MediAssistClient) -> dict[str, Any]:
        return {
            "status": "ok",
            "artifacts": {
                "tabular_model": True,
                "imputation_stats": True,
                "cv_model": True,
                "vectorstore": True,
                "local_llm": True,
            },
            "cuda_available": True,
            "gpu_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
            "active_sessions": 0,
            "inference_busy": False,
            "disclaimer": PORTFOLIO_DISCLAIMER,
        }

    monkeypatch.setattr(MediAssistClient, "get_health", _mock_health)
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()

    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("not a medical device" in msg for msg in warnings)
    assert len(at.tabs) == 3
    assert len(at.sidebar.button) >= 1
