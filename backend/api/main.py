"""FastAPI backend service for MediAssist AI (Module M8).

Exposes the sequential VRAM-safe LangGraph clinical orchestrator (`backend.orchestrator`)
over HTTP endpoints with:
  - Multipart MRI upload streaming, extension allowlist, and size limits
  - Thread-safe bounded LRU session state for multi-turn RAG chat
  - Process-wide `threading.Lock` serializing GPU inference across concurrent requests
  - Read-only `/health` and path-traversal-guarded `/heatmaps/{filename}` endpoints
  - Environment-configurable CORS origins for the Streamlit frontend (M9)
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from backend.agents.cv_agent import DEFAULT_CV_MODEL_PATH, DEFAULT_HEATMAP_DIR
from backend.agents.tabular_agent import DEFAULT_IMPUTATION_PATH, DEFAULT_MODEL_PATH
from backend.core.config import settings
from backend.core.state import MedicalAssistantState
from backend.orchestrator.graph import (
    PORTFOLIO_DISCLAIMER,
    build_graph,
    run_assessment,
    run_chat_turn,
)

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:8501",
    "http://127.0.0.1:8501",
)
MAX_UPLOAD_BYTES: int = 100 * 1024 * 1024  # 100 MB
UPLOAD_CHUNK_BYTES: int = 1024 * 1024  # 1 MB streaming buffer
DEFAULT_MAX_SESSIONS: int = 50
ALLOWED_MRI_EXTENSIONS: tuple[str, ...] = (
    ".nii.gz",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".nii",
)
_ALLOWED_SINGLE_MRI_SUFFIXES: set[str] = {".png", ".jpg", ".jpeg", ".bmp", ".nii"}


def _parse_cors_origins(raw: str | None) -> list[str]:
    """Parse comma-separated CORS origins with safe localhost Streamlit defaults."""
    if not raw or not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


class SessionStore:
    """Thread-safe bounded LRU in-memory session store for patient assessments."""

    def __init__(self, max_sessions: int = DEFAULT_MAX_SESSIONS) -> None:
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")
        self._max_sessions = max_sessions
        self._store: OrderedDict[str, MedicalAssistantState] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, state: MedicalAssistantState) -> str:
        """Store a new assessment state under a generated UUID hex key and return it."""
        session_id = uuid.uuid4().hex
        with self._lock:
            self._store[session_id] = dict(state)  # type: ignore[assignment]
            self._store.move_to_end(session_id)
            while len(self._store) > self._max_sessions:
                evicted_id, _ = self._store.popitem(last=False)
                logger.info("SessionStore evicted oldest session_id=%s", evicted_id)
        return session_id

    def get(self, session_id: str) -> MedicalAssistantState | None:
        """Fetch a shallow copy of session state and refresh LRU recency, or None."""
        with self._lock:
            state = self._store.get(session_id)
            if state is None:
                return None
            self._store.move_to_end(session_id)
            return dict(state)  # type: ignore[return-value]

    def update(self, session_id: str, state: MedicalAssistantState) -> None:
        """Update an existing or new session state and enforce bounded capacity."""
        with self._lock:
            self._store[session_id] = dict(state)  # type: ignore[assignment]
            self._store.move_to_end(session_id)
            while len(self._store) > self._max_sessions:
                evicted_id, _ = self._store.popitem(last=False)
                logger.info("SessionStore evicted oldest session_id=%s", evicted_id)

    @property
    def size(self) -> int:
        """Current number of cached sessions."""
        with self._lock:
            return len(self._store)


class ArtifactStatus(BaseModel):
    """Availability flags for local models and vectorstore artifacts."""

    tabular_model: bool
    imputation_stats: bool
    cv_model: bool
    vectorstore: bool
    local_llm: bool


class HealthResponse(BaseModel):
    """System readiness and GPU availability payload for GET /health."""

    status: Literal["ok", "degraded"]
    artifacts: ArtifactStatus
    cuda_available: bool
    gpu_name: str | None
    active_sessions: int
    inference_busy: bool
    disclaimer: str


class AssessJSONRequest(BaseModel):
    """JSON request payload for POST /assess/json."""

    patient_id: str = Field(..., min_length=1)
    mri_path: str | None = None
    tabular_data: dict[str, Any] | None = None
    selected_agents: list[str] | None = None
    query: str | None = None

    @field_validator("patient_id")
    @classmethod
    def _validate_patient_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("patient_id must not be blank.")
        return cleaned


class AssessmentResponse(BaseModel):
    """Structured multimodal assessment response for POST /assess and /assess/json."""

    session_id: str
    patient_id: str
    agents_to_run: list[str]
    tabular_status: str
    cv_status: str
    rag_status: str
    tabular_output: dict[str, Any] | None = None
    cv_output: dict[str, Any] | None = None
    rag_output: dict[str, Any] | None = None
    heatmap_url: str | None = None
    agent_warnings: list[str] = Field(default_factory=list)
    final_report: str | None = None
    chat_history: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_seconds: float
    disclaimer: str


class ChatRequest(BaseModel):
    """Follow-up question payload for POST /chat/{session_id}."""

    message: str = Field(..., min_length=1)

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be blank.")
        return cleaned


class ChatResponse(BaseModel):
    """Literature-grounded follow-up chat response for POST /chat/{session_id}."""

    session_id: str
    patient_id: str
    reply: str
    rag_status: str
    rag_output: dict[str, Any] | None = None
    agent_warnings: list[str] = Field(default_factory=list)
    final_report: str | None = None
    chat_history: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_seconds: float
    disclaimer: str


def _extract_allowed_mri_extension(filename: str | None) -> str:
    """Validate uploaded MRI filename extension, handling compound `.nii.gz`."""
    if not filename or not filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded MRI file must include a non-empty filename.",
        )

    lowered = filename.strip().lower()
    if lowered.endswith(".nii.gz"):
        return ".nii.gz"

    suffix = Path(lowered).suffix
    if suffix in _ALLOWED_SINGLE_MRI_SUFFIXES:
        return suffix

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"Unsupported MRI file extension for '{filename}'. "
            f"Allowed: {', '.join(ALLOWED_MRI_EXTENSIONS)}."
        ),
    )


def _save_upload_to_temp(upload: UploadFile, max_bytes: int) -> Path:
    """Stream an uploaded MRI scan to a temp file while enforcing byte limits."""
    ext = _extract_allowed_mri_extension(upload.filename)
    tmp_file = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix="mediassist_mri_",
        suffix=ext,
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    total_bytes = 0

    try:
        while True:
            chunk = upload.file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                tmp_file.close()
                tmp_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Uploaded MRI file exceeds max allowed size ({max_bytes} bytes).",
                )
            tmp_file.write(chunk)

        tmp_file.close()
        if total_bytes == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded MRI file is empty.",
            )
        return tmp_path
    except HTTPException:
        raise
    except Exception as exc:
        tmp_file.close()
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded MRI file: {exc}",
        ) from exc


def _parse_tabular_form(raw: str | None) -> dict[str, Any] | None:
    """Parse optional `tabular_data` multipart form field from JSON string."""
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"tabular_data must be valid JSON: {exc.msg}",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="tabular_data JSON must decode to an object.",
        )
    return parsed


def _parse_agents_form(raw: str | None) -> list[str] | None:
    """Parse optional `selected_agents` form field from JSON array or CSV string."""
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"selected_agents JSON is invalid: {exc.msg}",
            ) from exc
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="selected_agents JSON must be an array of strings.",
            )
        items = [x.strip() for x in parsed if x.strip()]
        return items or None

    items = [part.strip() for part in text.split(",") if part.strip()]
    return items or None


def _build_heatmap_url(cv_output: dict[str, Any] | None) -> str | None:
    """Map an internal Grad-CAM heatmap file path to the public `/heatmaps/{name}` URL."""
    if not isinstance(cv_output, dict):
        return None
    raw_path = cv_output.get("heatmap_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    filename = Path(raw_path.strip()).name
    if not filename.lower().endswith(".png"):
        return None
    return f"/heatmaps/{filename}"


def _resolve_safe_heatmap_path(filename: str, heatmap_dir: Path) -> Path:
    """Validate PNG heatmap basename and block any directory traversal outside `heatmap_dir`."""
    if (
        not filename
        or "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or Path(filename).name != filename
        or not filename.lower().endswith(".png")
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid heatmap filename.",
        )

    base_dir = heatmap_dir.resolve()
    candidate = (base_dir / filename).resolve()
    if not candidate.is_relative_to(base_dir):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid heatmap path.",
        )
    if not candidate.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Heatmap '{filename}' not found.",
        )
    return candidate


def _build_assessment_response(
    session_id: str,
    state: MedicalAssistantState,
    elapsed_seconds: float,
) -> AssessmentResponse:
    """Convert final LangGraph assessment state into API response schema."""
    cv_output = state.get("cv_output")
    return AssessmentResponse(
        session_id=session_id,
        patient_id=state["patient_id"],
        agents_to_run=list(state.get("agents_to_run") or []),
        tabular_status=state.get("tabular_status", "pending"),
        cv_status=state.get("cv_status", "pending"),
        rag_status=state.get("rag_status", "pending"),
        tabular_output=dict(state["tabular_output"]) if state.get("tabular_output") else None,
        cv_output=dict(cv_output) if cv_output else None,
        rag_output=dict(state["rag_output"]) if state.get("rag_output") else None,
        heatmap_url=_build_heatmap_url(cv_output),
        agent_warnings=list(state.get("agent_warnings") or []),
        final_report=state.get("final_report"),
        chat_history=list(state.get("chat_history") or []),
        elapsed_seconds=round(elapsed_seconds, 3),
        disclaimer=PORTFOLIO_DISCLAIMER,
    )


def create_app(
    graph: Any = None,
    session_store: SessionStore | None = None,
    inference_lock: threading.Lock | None = None,
    heatmap_dir: Path | None = None,
    cors_origins: list[str] | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the MediAssist AI FastAPI application."""
    compiled_graph = graph if graph is not None else build_graph()
    store = session_store if session_store is not None else SessionStore(DEFAULT_MAX_SESSIONS)
    gpu_lock = inference_lock if inference_lock is not None else threading.Lock()
    resolved_heatmap_dir = Path(heatmap_dir) if heatmap_dir is not None else DEFAULT_HEATMAP_DIR
    resolved_origins = (
        list(cors_origins)
        if cors_origins is not None
        else _parse_cors_origins(os.getenv("CORS_ORIGINS"))
    )

    api = FastAPI(
        title="MediAssist AI Backend",
        description=(
            "Multimodal Alzheimer's/dementia CDR staging API powered by LangGraph, "
            "XGBoost, ResNet-18 Grad-CAM, and 4-bit NF4 Mistral-7B RAG. "
            "Portfolio decision-support only — not a medical device."
        ),
        version="0.8.0",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @api.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        """Report local model/vectorstore readiness, CUDA status, and lock state."""
        vs_dir = Path(settings.chroma_persist_dir)
        vectorstore_ready = vs_dir.is_dir() and any(vs_dir.iterdir())
        local_llm_dir = Path(settings.models_dir) / settings.llm_model_name.split("/")[-1]
        artifacts = ArtifactStatus(
            tabular_model=DEFAULT_MODEL_PATH.is_file(),
            imputation_stats=DEFAULT_IMPUTATION_PATH.is_file(),
            cv_model=DEFAULT_CV_MODEL_PATH.is_file(),
            vectorstore=vectorstore_ready,
            local_llm=(local_llm_dir / "config.json").is_file(),
        )
        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        overall_ok = (
            artifacts.tabular_model
            and artifacts.imputation_stats
            and artifacts.cv_model
            and artifacts.vectorstore
        )
        return HealthResponse(
            status="ok" if overall_ok else "degraded",
            artifacts=artifacts,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            active_sessions=store.size,
            inference_busy=gpu_lock.locked(),
            disclaimer=PORTFOLIO_DISCLAIMER,
        )

    @api.post("/assess", response_model=AssessmentResponse, tags=["Assessment"])
    def assess_multipart(
        patient_id: str = Form(...),
        tabular_data: str | None = Form(default=None),
        selected_agents: str | None = Form(default=None),
        query: str | None = Form(default=None),
        mri_file: UploadFile | None = File(default=None),
    ) -> AssessmentResponse:
        """Run multimodal assessment from multipart form fields and optional MRI upload."""
        cleaned_patient_id = patient_id.strip()
        if not cleaned_patient_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="patient_id must not be blank.",
            )

        parsed_tabular = _parse_tabular_form(tabular_data)
        parsed_agents = _parse_agents_form(selected_agents)
        cleaned_query = query.strip() if isinstance(query, str) and query.strip() else None

        tmp_mri_path: Path | None = None
        try:
            if mri_file is not None:
                tmp_mri_path = _save_upload_to_temp(mri_file, max_bytes=max_upload_bytes)

            logger.info(
                "POST /assess starting for patient_id=%s has_mri=%s has_tabular=%s",
                cleaned_patient_id,
                tmp_mri_path is not None,
                parsed_tabular is not None,
            )
            t0 = time.perf_counter()
            # Serialize GPU workloads across HTTP worker threads to prevent 6 GB VRAM OOM.
            with gpu_lock:
                final_state = run_assessment(
                    patient_id=cleaned_patient_id,
                    mri_path=str(tmp_mri_path) if tmp_mri_path is not None else None,
                    tabular_data=parsed_tabular,
                    selected_agents=parsed_agents,
                    query=cleaned_query,
                    graph=compiled_graph,
                )
            elapsed = time.perf_counter() - t0
            session_id = store.create(final_state)
            logger.info(
                "POST /assess completed patient_id=%s session_id=%s elapsed=%.2fs",
                cleaned_patient_id,
                session_id,
                elapsed,
            )
            return _build_assessment_response(session_id, final_state, elapsed)
        finally:
            if tmp_mri_path is not None:
                tmp_mri_path.unlink(missing_ok=True)
            if mri_file is not None:
                try:
                    mri_file.file.close()
                except Exception:
                    pass

    @api.post("/assess/json", response_model=AssessmentResponse, tags=["Assessment"])
    def assess_json(payload: AssessJSONRequest) -> AssessmentResponse:
        """Run multimodal assessment from JSON payload using an optional local `mri_path`."""
        logger.info(
            "POST /assess/json starting for patient_id=%s has_mri_path=%s has_tabular=%s",
            payload.patient_id,
            bool(payload.mri_path),
            payload.tabular_data is not None,
        )
        t0 = time.perf_counter()
        with gpu_lock:
            final_state = run_assessment(
                patient_id=payload.patient_id,
                mri_path=payload.mri_path,
                tabular_data=payload.tabular_data,
                selected_agents=payload.selected_agents,
                query=payload.query,
                graph=compiled_graph,
            )
        elapsed = time.perf_counter() - t0
        session_id = store.create(final_state)
        logger.info(
            "POST /assess/json completed patient_id=%s session_id=%s elapsed=%.2fs",
            payload.patient_id,
            session_id,
            elapsed,
        )
        return _build_assessment_response(session_id, final_state, elapsed)

    @api.post("/chat/{session_id}", response_model=ChatResponse, tags=["Chat"])
    def chat_follow_up(session_id: str, payload: ChatRequest) -> ChatResponse:
        """Execute a follow-up RAG turn using preserved patient assessment context."""
        if store.get(session_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found or expired.",
            )

        t0 = time.perf_counter()
        with gpu_lock:
            current_state = store.get(session_id)
            if current_state is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Session '{session_id}' expired while waiting for inference lock.",
                )
            updated_state = run_chat_turn(
                state=current_state,
                user_message=payload.message,
                graph=compiled_graph,
            )
            store.update(session_id, updated_state)
        elapsed = time.perf_counter() - t0

        history = list(updated_state.get("chat_history") or [])
        rag_output = updated_state.get("rag_output")
        reply = ""
        if history and isinstance(history[-1], dict) and history[-1].get("role") == "assistant":
            reply = str(history[-1].get("content") or "")
        elif isinstance(rag_output, dict):
            reply = str(rag_output.get("answer") or "")

        return ChatResponse(
            session_id=session_id,
            patient_id=updated_state["patient_id"],
            reply=reply,
            rag_status=updated_state.get("rag_status", "pending"),
            rag_output=dict(rag_output) if rag_output else None,
            agent_warnings=list(updated_state.get("agent_warnings") or []),
            final_report=updated_state.get("final_report"),
            chat_history=history,
            elapsed_seconds=round(elapsed, 3),
            disclaimer=PORTFOLIO_DISCLAIMER,
        )

    @api.get("/heatmaps/{filename}", tags=["Artifacts"])
    def get_heatmap(filename: str) -> FileResponse:
        """Serve a generated Grad-CAM overlay PNG securely by basename."""
        target = _resolve_safe_heatmap_path(filename, resolved_heatmap_dir)
        return FileResponse(path=target, media_type="image/png", filename=target.name)

    return api


app = create_app()
