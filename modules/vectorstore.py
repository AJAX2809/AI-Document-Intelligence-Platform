"""
modules/vectorstore.py
-----------------------
Persistent local ChromaDB client with a SINGLE collection for all documents.

WHY one collection with doc_id metadata instead of one collection per doc:
- Multi-document chat (Phase 6) needs to query across a user-selected subset
  of documents in one call. Chroma's `where` metadata filter makes this a
  single query with `doc_id IN [...]` instead of N separate collection
  queries that would then need manual merging/re-ranking.
- A single collection also means one persistent store to manage, back up,
  and reason about, rather than a collection sprawl that grows unbounded as
  users upload more files.
"""

import os

# Must be set before chromadb is imported; avoids posthog telemetry crashes.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import streamlit as st
import chromadb

from config import CHROMA_DIR

COLLECTION_NAME = "documents"


@st.cache_resource(show_spinner=False)
def _get_client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def _get_collection():
    client = _get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_document(doc_id: str, chunks: list[dict], embeddings: list[list[float]], metadata: dict) -> None:
    """
    Store all chunks for one document. Each chunk gets its own vector entry,
    tagged with doc_id (+ doc_name, page, file_type) in metadata so it can be
    filtered on later.

    `chunks` is the list from chunking.py: [{"chunk_id","text","page"}, ...]
    `metadata` is document-level info to attach to every chunk (e.g. doc_name).
    """
    if not chunks:
        return

    collection = _get_collection()
    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_id": doc_id,
            "doc_name": metadata.get("doc_name", ""),
            "file_type": metadata.get("file_type", ""),
            "page": c["page"],
        }
        for c in chunks
    ]

    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


def query(query_embedding: list[float], doc_ids: list[str], top_k: int = 5) -> list[dict]:
    """
    Retrieve the top_k most similar chunks, restricted to the given doc_ids.

    Returns a list of {"text", "doc_id", "doc_name", "page", "distance"},
    sorted by relevance (ascending distance = most similar first).
    """
    if not doc_ids:
        return []

    collection = _get_collection()

    where_filter = {"doc_id": {"$in": doc_ids}} if len(doc_ids) > 1 else {"doc_id": doc_ids[0]}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
    )

    out = []
    if not results["ids"] or not results["ids"][0]:
        return out

    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        out.append(
            {
                "text": results["documents"][0][i],
                "doc_id": meta.get("doc_id"),
                "doc_name": meta.get("doc_name"),
                "page": meta.get("page"),
                "distance": results["distances"][0][i],
            }
        )
    return out


def delete_document(doc_id: str) -> None:
    """Remove all chunks belonging to a document (used if a user removes an upload)."""
    collection = _get_collection()
    collection.delete(where={"doc_id": doc_id})


def collection_count() -> int:
    """Total number of chunk vectors currently stored (used in analytics)."""
    return _get_collection().count()
