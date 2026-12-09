"""HTTP client, sample preset loader, and Plotly explainability charts for M9 Streamlit UI."""

from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go

DEFAULT_API_URL: str = os.getenv("MEDIASSIST_API_URL", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT_SECONDS: float = float(os.getenv("API_TIMEOUT_SECONDS", "300"))
PORTFOLIO_DISCLAIMER: str = (
    "Disclaimer: MediAssist AI is an academic portfolio decision-support tool, "
    "not a medical device or clinical advice. All outputs must be reviewed by a "
    "qualified clinician."
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_TABULAR_TEST_CSV: Path = PROJECT_ROOT / "data" / "processed" / "tabular" / "test.csv"
DEFAULT_CV_TEST_CSV: Path = PROJECT_ROOT / "data" / "processed" / "cv" / "test_slices.csv"
DEFAULT_CV_BASE_DIR: Path = PROJECT_ROOT / "data" / "processed" / "cv"

CANONICAL_CDR_STAGES: tuple[str, ...] = ("0.0", "0.5", "1.0", "2.0", "3.0")
_SHAP_ITEM_RE = re.compile(r"^(.+?)\s*\(([+-]?\d+(?:\.\d+)?)\)$")


class APIError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        self.detail = detail
        prefix = f"HTTP {status_code}: " if status_code is not None else ""
        super().__init__(f"{prefix}{detail}")


def _extract_error_detail(response: httpx.Response) -> str:
    """Safely extract FastAPI `detail` error text or fall back to raw response text."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail") is not None:
            return str(payload["detail"])
    except Exception:
        pass
    text = (response.text or "").strip()
    return text[:300] if text else f"Request failed with status {response.status_code}."


def _guess_mri_content_type(filename: str) -> str:
    """Resolve MIME content type for supported 2D images and 3D NIfTI volumes."""
    lowered = filename.strip().lower()
    if lowered.endswith((".nii", ".nii.gz", ".img", ".hdr")):
        return "application/octet-stream"
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


class MediAssistClient:
    """Typed synchronous httpx wrapper around the MediAssist AI FastAPI backend."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout_override: float | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": timeout_override if timeout_override is not None else self.timeout,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            with httpx.Client(**client_kwargs) as client:
                response = client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIError(
                f"Request to {path} timed out after {client_kwargs['timeout']}s."
            ) from exc
        except httpx.RequestError as exc:
            raise APIError(f"Could not connect to backend ({self.base_url}): {exc}") from exc

        if not response.is_success:
            raise APIError(_extract_error_detail(response), status_code=response.status_code)
        return response

    def get_health(self) -> dict[str, Any]:
        """Fetch system readiness, artifact status, CUDA state, and lock status."""
        resp = self._request("GET", "/health", timeout_override=min(self.timeout, 10.0))
        return resp.json()

    def run_assessment(
        self,
        *,
        patient_id: str,
        tabular_data: dict[str, Any] | None = None,
        selected_agents: list[str] | None = None,
        query: str | None = None,
        mri_bytes: bytes | None = None,
        mri_filename: str | None = None,
    ) -> dict[str, Any]:
        """Submit multipart assessment (`POST /assess`) with optional tabular data and MRI."""
        form_data: dict[str, str] = {"patient_id": patient_id}
        if tabular_data is not None:
            form_data["tabular_data"] = json.dumps(tabular_data)
        if selected_agents is not None:
            form_data["selected_agents"] = json.dumps(selected_agents)
        if query is not None and query.strip():
            form_data["query"] = query.strip()

        files: dict[str, tuple[str, bytes, str]] | None = None
        if mri_bytes is not None and mri_filename:
            files = {
                "mri_file": (mri_filename, mri_bytes, _guess_mri_content_type(mri_filename))
            }

        resp = self._request("POST", "/assess", data=form_data, files=files)
        return resp.json()

    def send_chat(self, *, session_id: str, message: str) -> dict[str, Any]:
        """Send a literature-grounded follow-up question (`POST /chat/{session_id}`)."""
        resp = self._request(
            "POST",
            f"/chat/{session_id}",
            json={"message": message},
        )
        return resp.json()

    def fetch_heatmap_bytes(self, heatmap_url: str) -> bytes:
        """Fetch generated Grad-CAM PNG bytes from `/heatmaps/{filename}`."""
        normalized = heatmap_url if heatmap_url.startswith("/") else f"/{heatmap_url}"
        resp = self._request("GET", normalized, timeout_override=min(self.timeout, 15.0))
        return resp.content


def _pick_mri_slice_for_cdr(
    cv_df: pd.DataFrame | None,
    cv_base_dir: Path,
    target_cdr: float,
) -> tuple[str | None, str | None]:
    """Find a representative existing PNG MRI slice matching `target_cdr`, or fallback slice."""
    if cv_df is None or cv_df.empty:
        return None, None

    matched = cv_df[(cv_df["cdr"] - target_cdr).abs() < 1e-6]
    candidates = matched if not matched.empty else cv_df

    if "session_id" in candidates.columns and not candidates.empty:
        first_session = candidates.iloc[0]["session_id"]
        sess_rows = candidates[candidates["session_id"] == first_session].reset_index(drop=True)
        mid_idx = len(sess_rows) // 2
        ordered_indices = [mid_idx] + [i for i in range(len(sess_rows)) if i != mid_idx]
        for idx in ordered_indices:
            full_path = cv_base_dir / str(sess_rows.iloc[idx]["slice_path"])
            if full_path.is_file():
                return str(full_path), full_path.name

    for _, row in candidates.iterrows():
        full_path = cv_base_dir / str(row["slice_path"])
        if full_path.is_file():
            return str(full_path), full_path.name

    return None, None


def load_sample_presets(
    tabular_csv: Path = DEFAULT_TABULAR_TEST_CSV,
    cv_csv: Path = DEFAULT_CV_TEST_CSV,
    cv_base_dir: Path = DEFAULT_CV_BASE_DIR,
) -> list[dict[str, Any]]:
    """Load one held-out OASIS-2 test row (+ paired OASIS-1 MRI slice) per CDR stage."""
    if not tabular_csv.is_file():
        return []

    tab_df = pd.read_csv(tabular_csv)
    if tab_df.empty or "CDR" not in tab_df.columns:
        return []

    cv_df = pd.read_csv(cv_csv) if cv_csv.is_file() else None
    presets: list[dict[str, Any]] = []

    for cdr_val in sorted(tab_df["CDR"].dropna().unique().tolist()):
        row = tab_df[tab_df["CDR"] == cdr_val].iloc[0]
        mri_id = str(row.get("MRI ID") or f"OASIS_CDR_{cdr_val}")
        mri_path, mri_filename = _pick_mri_slice_for_cdr(cv_df, cv_base_dir, float(cdr_val))

        sex_str = "M" if int(row["sex_male"]) == 1 else "F"
        tabular_data = {
            "Age": float(row["Age"]),
            "M/F": sex_str,
            "EDUC": float(row["EDUC"]),
            "SES": float(row["SES"]),
            "MMSE": float(row["MMSE"]),
            "eTIV": float(row["eTIV"]),
            "nWBV": float(row["nWBV"]),
            "ASF": float(row["ASF"]),
        }
        mri_tag = mri_filename if mri_filename else "No MRI preset"
        presets.append(
            {
                "label": f"CDR {float(cdr_val):.1f} — Tabular: {mri_id} | MRI: {mri_tag}",
                "patient_id": mri_id,
                "true_cdr": float(cdr_val),
                "tabular_data": tabular_data,
                "mri_path": mri_path,
                "mri_filename": mri_filename,
                "default_query": (
                    f"How should MMSE {tabular_data['MMSE']:g}, nWBV {tabular_data['nWBV']:.3f}, "
                    "and multimodal CDR staging findings be interpreted in dementia guidelines?"
                ),
            }
        )

    return presets


def parse_shap_drivers(top_features: list[str]) -> list[tuple[str, float]]:
    """Parse TreeSHAP strings like `'MMSE=23 (+0.92)'` into `(feature_label, shap_value)`."""
    parsed: list[tuple[str, float]] = []
    for item in top_features or []:
        match = _SHAP_ITEM_RE.match(str(item).strip())
        if match:
            parsed.append((match.group(1).strip(), float(match.group(2))))
    return parsed


def build_cdr_probabilities_figure(
    class_probabilities: dict[str, float],
    predicted_cdr: float | None = None,
) -> go.Figure:
    """Create an interactive Plotly bar chart for the 5 canonical CDR stage probabilities."""
    pred_key = f"{float(predicted_cdr):.1f}" if predicted_cdr is not None else None
    stages = list(CANONICAL_CDR_STAGES)
    probs_pct = [round(float(class_probabilities.get(s, 0.0)) * 100.0, 2) for s in stages]
    colors = ["#2563eb" if s == pred_key else "#94a3b8" for s in stages]

    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"CDR {s}" for s in stages],
                y=probs_pct,
                marker_color=colors,
                text=[f"{p:.1f}%" for p in probs_pct],
                textposition="outside",
                hovertemplate="%{x}<br>Probability: %{y:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Tabular XGBoost — 5-Stage CDR Probabilities",
        xaxis_title="Clinical Dementia Rating (CDR)",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 112]),
        margin=dict(l=30, r=20, t=50, b=35),
        height=340,
    )
    return fig


def build_shap_drivers_figure(top_features: list[str]) -> go.Figure | None:
    """Create an interactive horizontal diverging Plotly bar chart for TreeSHAP drivers."""
    drivers = parse_shap_drivers(top_features)
    if not drivers:
        return None

    ordered = list(reversed(drivers))
    labels = [label for label, _ in ordered]
    values = [val for _, val in ordered]
    colors = ["#dc2626" if val >= 0 else "#0d9488" for val in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{val:+.2f}" for val in values],
                textposition="outside",
                hovertemplate="%{y}<br>TreeSHAP log-odds contribution: %{x:+.3f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#475569")
    max_abs = max((abs(v) for v in values), default=0.5)
    pad = max(0.25, max_abs * 0.35)
    fig.update_layout(
        title="Top TreeSHAP Feature Drivers (Predicted CDR)",
        xaxis_title="SHAP Contribution (+ increases predicted CDR odds)",
        xaxis=dict(range=[-(max_abs + pad), max_abs + pad]),
        margin=dict(l=30, r=25, t=50, b=35),
        height=340,
    )
    return fig
