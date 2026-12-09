"""Static, YAML, and Docker Compose CLI validation tests for Module M10."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_dockerignore_excludes_secrets_models_and_large_data() -> None:
    content = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in content.splitlines() if line.strip() and not line.strip().startswith("#")}
    for expected in (".git", ".venv/", ".env", "*.env", "models/", "data/", "docs/", "MEDIASSIST_AGENT_PROMPT.md"):
        assert expected in lines


def test_dockerfile_multistage_targets_non_root_and_healthchecks() -> None:
    dockerfile_text = (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS base" in dockerfile_text
    assert "FROM base AS backend" in dockerfile_text
    assert "FROM base AS frontend" in dockerfile_text
    assert dockerfile_text.count("USER appuser") == 2
    assert "EXPOSE 8000" in dockerfile_text
    assert "EXPOSE 8501" in dockerfile_text
    assert dockerfile_text.count("HEALTHCHECK ") == 2

    frontend_section = dockerfile_text.split("FROM base AS frontend", maxsplit=1)[1]
    assert "torch" not in frontend_section
    assert "bitsandbytes" not in frontend_section
    assert "transformers" not in frontend_section
    assert "streamlit==" in frontend_section
    assert "plotly==" in frontend_section


def test_docker_compose_yaml_services_volumes_gpu_and_env() -> None:
    compose = yaml.safe_load((ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services.keys()) == {"backend", "frontend"}

    backend = services["backend"]
    assert backend["build"]["target"] == "backend"
    assert "8000:8000" in backend["ports"]
    assert "../models:/app/models:ro" in backend["volumes"]
    assert "../data/vectorstore:/app/data/vectorstore:ro" in backend["volumes"]
    assert "../data/processed:/app/data/processed:rw" in backend["volumes"]
    assert "hf_cache:/app/home" not in backend["volumes"]
    assert "hf_cache:/home/appuser/.cache/huggingface" in backend["volumes"]
    devices = backend["deploy"]["resources"]["reservations"]["devices"]
    assert devices[0]["driver"] == "nvidia"
    assert "gpu" in devices[0]["capabilities"]

    frontend = services["frontend"]
    assert frontend["build"]["target"] == "frontend"
    assert "8501:8501" in frontend["ports"]
    assert frontend["environment"]["MEDIASSIST_API_URL"] == "http://backend:8000"
    assert frontend["environment"]["API_TIMEOUT_SECONDS"] == "300"
    assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"
    assert "hf_cache" in compose["volumes"]


def test_docker_compose_cli_config_validates_gpu_and_cpu_override() -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker CLI not installed on PATH")

    gpu_proc = subprocess.run(
        ["docker", "compose", "-f", "docker/docker-compose.yml", "config"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert gpu_proc.returncode == 0, gpu_proc.stderr

    cpu_proc = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "docker/docker-compose.yml",
            "-f",
            "docker/docker-compose.cpu.yml",
            "config",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_proc.returncode == 0, cpu_proc.stderr
    cpu_parsed = yaml.safe_load(cpu_proc.stdout)
    reservations = cpu_parsed["services"]["backend"]["deploy"]["resources"]["reservations"]
    assert not reservations.get("devices")


def test_env_example_and_readme_hygiene() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "HF_TOKEN=",
        "LLM_MODEL_NAME=",
        "CHROMA_PERSIST_DIR=",
        "CORS_ORIGINS=",
        "MEDIASSIST_API_URL=",
        "API_TIMEOUT_SECONDS=",
    ):
        assert key in env_example
    # Never commit a real HuggingFace token in .env.example
    assert re.search(r"hf_[A-Za-z0-9]{20,}", env_example) is None

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "not a medical device" in readme.lower()
    for module_tag in [f"**M{i}**" for i in range(1, 11)]:
        assert module_tag in readme
