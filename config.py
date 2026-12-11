"""
config.py
---------
Centralized configuration. Loads secrets from .env locally, and falls back to
st.secrets when deployed on Streamlit Community Cloud (which doesn't use .env
files — it injects secrets.toml into st.secrets instead).

WHY both paths: this lets the same codebase run identically on a student's
laptop (via .env) and on Streamlit Cloud (via st.secrets) without any code
changes at deploy time.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # no-op if .env doesn't exist (e.g. on Streamlit Cloud)


def _get_secret(key: str, default: str = "") -> str:
    """Try .env / environment first, then st.secrets (Streamlit Cloud)."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        return st.secrets.get(key, default)
    except Exception:
        return default


# --- API keys ---
GEMINI_API_KEY = _get_secret("GEMINI_API_KEY")

# --- Gemini model ---
# Keep the model configurable so a provider deprecation does not require code
# changes. The current default is the model required for new API users.
GEMINI_TEXT_MODEL = _get_secret("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")

# --- Embeddings ---
# WHY local sentence-transformers instead of Gemini's embedding endpoint:
# 1. Gemini's free tier shares one quota bucket across embedding + generation
#    calls. Embedding every chunk of every uploaded doc would burn through
#    that quota before a single question gets asked.
# 2. Local embeddings are free, deterministic, and work fully offline once
#    the model is cached — no rate limits, no network flakiness during a demo.
# 3. all-MiniLM-L6-v2 is small (~80MB), fast on CPU, and good enough quality
#    for retrieval over lecture-note-scale documents.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
USAGE_DB_PATH = os.path.join(DATA_DIR, "usage_log.db")

for _dir in (DATA_DIR, UPLOADS_DIR, CHROMA_DIR):
    os.makedirs(_dir, exist_ok=True)

# --- Chunking defaults (tunable from the UI in later phases) ---
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200

# --- Retrieval defaults ---
DEFAULT_TOP_K = 10

# --- Theme accent color (kept in one place so modules can reuse it in
# custom HTML/CSS snippets, e.g. Plotly chart color scales) ---
ACCENT_COLOR = "#4F46E5"

# --- Supported languages for translation (Phase 10) ---
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
    "French": "fr",
}
