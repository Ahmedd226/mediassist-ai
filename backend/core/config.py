# backend/core/config.py — final, with env-var overrides
"""
Configuration management for the MediAssist AI application.
This module defines paths, model parameters, and database settings.
It loads variables from a .env file and provides typed access with sane defaults.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load environment variables from a .env file into os.environ
load_dotenv()

# --- Directory Paths Setup ---
# Resolve BASE_DIR dynamically relative to this file's location.
# Assuming structure: /project_root/backend/core/config.py
# .parent (core) -> .parent (backend) -> .parent (project_root)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"                     # Where source PDFs/documents live
VECTORSTORE_DIR = DATA_DIR / "vectorstore"          # Where ChromaDB persists its database
MODELS_DIR = BASE_DIR / "models"                    # Local path for downloaded models


# --- Environment Variable Helper Functions ---
# These functions safely fetch environment variables and cast them to the correct types,
# falling back to the provided default values if the env var is missing.

def _env_str(key: str, default: str) -> str:
    """Fetch a string environment variable."""
    return os.getenv(key, default)


def _env_bool(key: str, default: bool) -> bool:
    """Fetch a boolean environment variable, handling common truthy string values."""
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes")


def _env_int(key: str, default: int) -> int:
    """Fetch an integer environment variable."""
    val = os.getenv(key)
    return int(val) if val is not None else default


# --- Application Settings ---
# frozen=True makes the config immutable after instantiation to prevent accidental overwrites.
@dataclass(frozen=True)
class Settings:
    # --- LLM Configuration ---
    # default_factory with lambda ensures the env vars are read dynamically when the class is instantiated.
    llm_model_name: str = field(
        default_factory=lambda: _env_str("LLM_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.3")
    )
    # Quantization settings for running large models on consumer hardware (e.g., bitsandbytes config)
    llm_load_in_4bit: bool = field(default_factory=lambda: _env_bool("LLM_LOAD_IN_4BIT", True))
    llm_quant_type: str = field(default_factory=lambda: _env_str("LLM_QUANT_TYPE", "nf4"))
    llm_compute_dtype: str = field(default_factory=lambda: _env_str("LLM_COMPUTE_DTYPE", "bfloat16"))
    llm_double_quant: bool = field(default_factory=lambda: _env_bool("LLM_DOUBLE_QUANT", True))

    # --- Embedding Model Configuration ---
    # Used for vectorizing text chunks for the RAG pipeline.
    embedding_model_name: str = field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 384))

    # --- Text Splitter / Chunking Configuration ---
    # Defines how medical documents are split before being embedded.
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 400))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 80))

    # --- Vector Database (ChromaDB) Configuration ---
    chroma_collection_name: str = field(
        default_factory=lambda: _env_str("CHROMA_COLLECTION_NAME", "medical_literature")
    )
    chroma_persist_dir: str = field(
        default_factory=lambda: _env_str("CHROMA_PERSIST_DIR", str(VECTORSTORE_DIR))
    )

    # --- Dynamic Directory Overrides ---
    # Allows overriding standard directories via environment variables if needed.
    raw_data_dir: Path = field(default_factory=lambda: Path(_env_str("RAW_DATA_DIR", str(RAW_DATA_DIR))))
    models_dir: Path = field(default_factory=lambda: Path(_env_str("MODELS_DIR", str(MODELS_DIR))))


# Global singleton instance. Other modules should import this `settings` object.
settings = Settings()