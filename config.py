"""
config.py — Centralised configuration loaded from environment variables.
All keys are read once at import time; missing required keys raise at startup.
"""
import os
from dotenv import load_dotenv

# Load .env if present (development convenience)
load_dotenv()


def _require(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "See .env.example for setup instructions."
        )
    return value


# ── IBM watsonx.ai credentials ────────────────────────────────────────────────
WATSONX_APIKEY: str = _require("WATSONX_APIKEY")
WATSONX_URL: str = _require("WATSONX_URL")
WATSONX_PROJECT_ID: str = _require("WATSONX_PROJECT_ID")

# Default to Granite 13B Instruct; override via env var
GRANITE_MODEL_ID: str = os.environ.get(
    "GRANITE_MODEL_ID", "ibm/granite-13b-instruct-v2"
)

# ── Local RAG settings ────────────────────────────────────────────────────────
DOCS_DIR: str = os.environ.get("DOCS_DIR", "data/startup_docs")
VECTOR_STORE_DIR: str = os.environ.get("VECTOR_STORE_DIR", "vector_store")

# Number of document chunks to retrieve for context
RAG_TOP_K: int = int(os.environ.get("RAG_TOP_K", "5"))

# Chunk size / overlap for document splitting (characters)
CHUNK_SIZE: int = int(os.environ.get("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.environ.get("CHUNK_OVERLAP", "100"))

# ── App settings ──────────────────────────────────────────────────────────────
APP_PORT: int = int(os.environ.get("PORT", "8000"))
APP_HOST: str = os.environ.get("APP_HOST", "0.0.0.0")
DEBUG: bool = os.environ.get("DEBUG", "false").lower() == "true"

# ── LLM generation parameters ────────────────────────────────────────────────
LLM_MAX_NEW_TOKENS: int = int(os.environ.get("LLM_MAX_NEW_TOKENS", "2000"))
LLM_TEMPERATURE: float = float(os.environ.get("LLM_TEMPERATURE", "0.3"))
LLM_TOP_P: float = float(os.environ.get("LLM_TOP_P", "0.9"))
