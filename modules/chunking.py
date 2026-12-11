"""
modules/chunking.py
--------------------
Wraps LangChain's RecursiveCharacterTextSplitter. We only use LangChain for
this one utility (not its chains/agents) — it's the most battle-tested
implementation of recursive splitting with overlap, and reusing it avoids
re-implementing sentence/paragraph-boundary-aware splitting from scratch.

WHY chunk_size=800 / overlap=120 as defaults: ~800 chars (~150-200 tokens)
keeps each chunk small enough that top_k=5 retrieved chunks fit comfortably
in Gemini's context window alongside the question, while still containing
enough surrounding context to be a coherent standalone unit. The 120-char
overlap (~15%) reduces the chance that a fact gets split exactly at a chunk
boundary and becomes unretrievable from either side.
"""

import re
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

_PAGE_MARKER_RE = re.compile(r"\[\[PAGE (\d+)\]\]")


def _page_for_offset(text: str, offset: int) -> int:
    """Given a character offset into `text`, find the most recent [[PAGE n]]
    marker before it, so each chunk can be tagged with the page it came from."""
    last_page = 1
    for m in _PAGE_MARKER_RE.finditer(text):
        if m.start() > offset:
            break
        last_page = int(m.group(1))
    return last_page


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split raw extracted text (which contains [[PAGE n]] markers from
    ingestion.py) into overlapping chunks, each tagged with its source page.

    Returns a list of {"chunk_id": str, "text": str, "page": int}.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Split on the raw text (page markers included) so we can recover offsets,
    # then strip the markers back out of the chunk content before returning.
    raw_chunks = splitter.split_text(text)

    results = []
    cursor = 0
    for raw_chunk in raw_chunks:
        offset = text.find(raw_chunk, cursor)
        if offset == -1:
            offset = cursor  # fallback if find fails due to overlap weirdness
        page = _page_for_offset(text, offset)
        clean = _PAGE_MARKER_RE.sub("", raw_chunk).strip()
        if clean:
            results.append({"chunk_id": str(uuid.uuid4()), "text": clean, "page": page})
        cursor = max(offset, cursor)

    return results
