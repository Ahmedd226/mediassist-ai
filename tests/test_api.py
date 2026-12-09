"""Unit and integration tests for Module M8 FastAPI backend (`backend/api/main.py`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from typing import Any

from fastapi.testclient import TestClient

from backend.api.main import SessionStore, create_app
from backend.core.state import MedicalAssistantState
from backend.orchestrator.graph import PORTFOLIO_DISCLAIMER, build_graph


def _make_stub_graph(
    *,
    observed_paths: list[tuple[str, bool]] | None = None,
    sleep_seconds: float = 0.0,
    concurrency_tracker: dict[str, int] | None = None,
    lock_for_tracker: threading.Lock | None = None,
    heatmap_file: Path | None = None,
):
    """Build a lightweight stub LangGraph without loading real ML/GPU weights."""

    def _tabular(state: MedicalAssistantState) -> dict[str, Any]:
        return {
            "tabular_status": "success",
            "tabular_output": {
                "predicted_cdr": 0.5,
                "class_probabilities": {"0.0": 0.2, "0.5": 0.6, "1.0": 0.15, "2.0": 0.05, "3.0": 0.0},
                "top_features": ["MMSE (+0.45)", "Age (+0.12)"],
            },
        }

    def _cv(state: MedicalAssistantState) -> dict[str, Any]:
        mri_path = state.get("mri_path")
        if observed_paths is not None and isinstance(mri_path, str):
            p = Path(mri_path)
            observed_paths.append((mri_path, p.is_file() and p.stat().st_size > 0))

        if sleep_seconds > 0 and concurrency_tracker is not None and lock_for_tracker is not None:
            with lock_for_tracker:
                concurrency_tracker["active"] += 1
                concurrency_tracker["max"] = max(
                    concurrency_tracker["max"], concurrency_tracker["active"]
                )
            try:
                time.sleep(sleep_seconds)
            finally:
                with lock_for_tracker:
                    concurrency_tracker["active"] -= 1

        hm_path = str(heatmap_file) if heatmap_file is not None else "/tmp/stub_cam.png"
        return {
            "cv_status": "success",
            "cv_output": {
                "predicted_findings": ["CDR 0.5 pattern: Subtle structural changes."],
                "confidence": 0.72,
                "heatmap_path": hm_path,
            },
        }

    def _rag(state: MedicalAssistantState) -> dict[str, Any]:
        q = state.get("query") or "default clinical query"
        return {
            "rag_status": "success",
            "rag_output": {
                "answer": f"Grounded reply for '{q}' [O'Bryant et al. 2008].",
                "retrieved_chunks": [
                    {
                        "chunk_id": "stub-1",
                        "text": "CDR 0.5 reflects very mild dementia.",
                        "source_document": "O_Bryant_2008_CDR_SOB.pdf",
                        "metadata": {"page_start": 1, "page_end": 1, "similarity": 0.81},
                    }
                ],
            },
        }

    return build_graph(tabular_fn=_tabular, cv_fn=_cv, rag_fn=_rag)


def test_health_endpoint_schema_and_disclaimer(tmp_path: Path) -> None:
    app = create_app(graph=_make_stub_graph(), heatmap_dir=tmp_path)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()

    assert body["status"] in ("ok", "degraded")
    assert set(body["artifacts"].keys()) == {
        "tabular_model",
        "imputation_stats",
        "cv_model",
        "vectorstore",
        "local_llm",
    }
    assert all(isinstance(v, bool) for v in body["artifacts"].values())
    assert body["active_sessions"] == 0
    assert body["inference_busy"] is False
    assert body["disclaimer"] == PORTFOLIO_DISCLAIMER


def test_assess_json_and_multiturn_chat_flow(tmp_path: Path) -> None:
    heatmap_file = tmp_path / "patient_cam.png"
    heatmap_file.write_bytes(b"\x89PNG\r\n\x1a\nstub")
    app = create_app(graph=_make_stub_graph(heatmap_file=heatmap_file), heatmap_dir=tmp_path)
    client = TestClient(app)

    assess_resp = client.post(
        "/assess/json",
        json={
            "patient_id": "P_JSON_01",
            "mri_path": "dummy_scan.png",
            "tabular_data": {"Age": 75, "M/F": "F", "MMSE": 25},
            "query": "Interpret CDR staging",
        },
    )
    assert assess_resp.status_code == 200
    data = assess_resp.json()
    session_id = data["session_id"]
    assert data["patient_id"] == "P_JSON_01"
    assert data["agents_to_run"] == ["tabular", "cv", "rag"]
    assert data["heatmap_url"] == "/heatmaps/patient_cam.png"
    assert data["final_report"] is not None
    assert data["disclaimer"] == PORTFOLIO_DISCLAIMER

    chat1 = client.post(f"/chat/{session_id}", json={"message": "What does CDR 0.5 mean?"})
    assert chat1.status_code == 200
    c1 = chat1.json()
    assert c1["patient_id"] == "P_JSON_01"
    assert len(c1["chat_history"]) == 2
    assert "O'Bryant et al. 2008" in c1["reply"]

    chat2 = client.post(f"/chat/{session_id}", json={"message": "What about hippocampal atrophy?"})
    assert chat2.status_code == 200
    c2 = chat2.json()
    assert len(c2["chat_history"]) == 4

    missing_chat = client.post("/chat/doesnotexist", json={"message": "Hello?"})
    assert missing_chat.status_code == 404

    blank_chat = client.post(f"/chat/{session_id}", json={"message": "   "})
    assert blank_chat.status_code == 422


def test_assess_multipart_upload_and_temp_file_cleanup(tmp_path: Path) -> None:
    observed_paths: list[tuple[str, bool]] = []
    app = create_app(
        graph=_make_stub_graph(observed_paths=observed_paths),
        heatmap_dir=tmp_path,
    )
    client = TestClient(app)

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    resp = client.post(
        "/assess",
        data={
            "patient_id": "P_MULTI_01",
            "tabular_data": '{"Age": 72, "M/F": "M", "MMSE": 26}',
            "selected_agents": '["tabular", "cv", "rag"]',
            "query": "Summarize patient staging",
        },
        files={"mri_file": ("slice_01.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["patient_id"] == "P_MULTI_01"
    assert body["tabular_status"] == "success"
    assert body["cv_status"] == "success"
    assert body["rag_status"] == "success"

    assert len(observed_paths) == 1
    temp_path_str, existed_during_run = observed_paths[0]
    assert existed_during_run is True
    assert temp_path_str.endswith(".png")
    assert not Path(temp_path_str).exists()


def test_assess_multipart_validation_errors(tmp_path: Path) -> None:
    app = create_app(
        graph=_make_stub_graph(),
        heatmap_dir=tmp_path,
        max_upload_bytes=64,
    )
    client = TestClient(app)

    bad_ext = client.post(
        "/assess",
        data={"patient_id": "P_ERR"},
        files={"mri_file": ("payload.exe", b"MZ1234", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    oversized = client.post(
        "/assess",
        data={"patient_id": "P_ERR"},
        files={"mri_file": ("scan.nii.gz", b"x" * 128, "application/gzip")},
    )
    assert oversized.status_code == 413

    empty_file = client.post(
        "/assess",
        data={"patient_id": "P_ERR"},
        files={"mri_file": ("empty.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    bad_json = client.post(
        "/assess",
        data={"patient_id": "P_ERR", "tabular_data": "{not-json}"},
    )
    assert bad_json.status_code == 422

    blank_patient = client.post(
        "/assess",
        data={"patient_id": "   "},
    )
    assert blank_patient.status_code == 422


def test_heatmaps_endpoint_serving_and_path_traversal_guard(tmp_path: Path) -> None:
    hm_dir = tmp_path / "heatmaps"
    hm_dir.mkdir()
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"SECRET")
    inside = hm_dir / "valid_cam.png"
    png_payload = b"\x89PNG\r\n\x1a\nVALID_PNG_BYTES"
    inside.write_bytes(png_payload)

    app = create_app(graph=_make_stub_graph(), heatmap_dir=hm_dir)
    client = TestClient(app)

    ok_resp = client.get("/heatmaps/valid_cam.png")
    assert ok_resp.status_code == 200
    assert ok_resp.headers["content-type"].startswith("image/png")
    assert ok_resp.content == png_payload

    missing_resp = client.get("/heatmaps/missing_cam.png")
    assert missing_resp.status_code == 404

    non_png_resp = client.get("/heatmaps/secret.txt")
    assert non_png_resp.status_code == 400

    for malicious in ("%2e%2e%2fsecret.png", "..%5csecret.png"):
        trav_resp = client.get(f"/heatmaps/{malicious}")
        assert trav_resp.status_code in (400, 404)
        assert trav_resp.content != b"SECRET"


def test_session_store_lru_eviction(tmp_path: Path) -> None:
    store = SessionStore(max_sessions=2)
    app = create_app(
        graph=_make_stub_graph(),
        session_store=store,
        heatmap_dir=tmp_path,
    )
    client = TestClient(app)

    r1 = client.post("/assess/json", json={"patient_id": "P1", "query": "q1"})
    r2 = client.post("/assess/json", json={"patient_id": "P2", "query": "q2"})
    assert r1.status_code == 200 and r2.status_code == 200
    s1 = r1.json()["session_id"]
    s2 = r2.json()["session_id"]

    # Touch s1 so s2 becomes the least recently used session.
    touch = client.post(f"/chat/{s1}", json={"message": "refresh s1"})
    assert touch.status_code == 200

    r3 = client.post("/assess/json", json={"patient_id": "P3", "query": "q3"})
    assert r3.status_code == 200
    s3 = r3.json()["session_id"]

    assert store.size == 2
    assert client.post(f"/chat/{s2}", json={"message": "after eviction"}).status_code == 404
    assert client.post(f"/chat/{s1}", json={"message": "still alive"}).status_code == 200
    assert client.post(f"/chat/{s3}", json={"message": "still alive"}).status_code == 200


def test_inference_lock_serializes_concurrent_requests_without_blocking_health(
    tmp_path: Path,
) -> None:
    tracker = {"active": 0, "max": 0}
    tracker_lock = threading.Lock()
    app = create_app(
        graph=_make_stub_graph(
            sleep_seconds=0.15,
            concurrency_tracker=tracker,
            lock_for_tracker=tracker_lock,
        ),
        heatmap_dir=tmp_path,
    )
    client = TestClient(app)

    def _run_assess(pid: str):
        return client.post(
            "/assess/json",
            json={"patient_id": pid, "mri_path": "dummy.png", "selected_agents": ["cv"]},
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(_run_assess, "P_LOCK_1")
        f2 = pool.submit(_run_assess, "P_LOCK_2")
        f_health = pool.submit(client.get, "/health")

        res1 = f1.result(timeout=5)
        res2 = f2.result(timeout=5)
        res_health = f_health.result(timeout=5)

    assert res1.status_code == 200
    assert res2.status_code == 200
    assert res_health.status_code == 200
    assert tracker["max"] == 1


def test_cors_configured_origins(tmp_path: Path) -> None:
    app = create_app(graph=_make_stub_graph(), heatmap_dir=tmp_path)
    client = TestClient(app)

    allowed = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"

    disallowed = client.get("/health", headers={"Origin": "http://unauthorized.example"})
    assert disallowed.status_code == 200
    assert "access-control-allow-origin" not in disallowed.headers
