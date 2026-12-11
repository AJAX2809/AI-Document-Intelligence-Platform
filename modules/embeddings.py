"""
modules/embeddings.py
----------------------
Local embedding generation via sentence-transformers (all-MiniLM-L6-v2).

WHY @st.cache_resource: the model is ~80MB and takes a couple seconds to load
from disk into memory. cache_resource ensures it's loaded exactly once per
Streamlit server process (not once per session, not once per script rerun),
which matters because Streamlit reruns the whole script on every interaction.
"""

import streamlit as st

from config import EMBEDDING_MODEL_NAME


@st.cache_resource(show_spinner="Loading embedding model...")
def _load_model():
    # Imported here (not at module top) so `torch` only loads the first time
    # an embedding is actually requested, not on every `import modules.embeddings`
    # — which happens transitively via rag.py on almost every page.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts and return plain Python lists (not numpy arrays),
    since ChromaDB's client expects JSON-serializable vectors.
    """
    if not texts:
        return []
    model = _load_model()
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vectors.tolist()


def embed_one(text: str) -> list[float]:
    """Convenience wrapper for embedding a single string (e.g. a user query)."""
    return embed([text])[0]