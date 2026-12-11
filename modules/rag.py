"""
modules/rag.py
---------------
Core retrieval-augmented generation: retrieve relevant chunks, build a
grounded prompt, call Gemini.

This module uses a MULTI-QUERY retrieval strategy: the user's original question
is sent to Gemini to generate 2-3 paraphrased variants, and ALL variants
(including the original) are used for vector search. Results are merged and
de-duplicated, significantly improving recall — especially for vague, short,
or misspelled queries that a single embedding lookup would miss.

The generation prompt is tuned to prefer synthesizing answers from whatever
context is available, rather than refusing outright. When information is
genuinely absent, it will say so, but it will not refuse just because the
context is imperfect or partial.
"""

import streamlit as st
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted

from config import GEMINI_API_KEY, GEMINI_TEXT_MODEL, DEFAULT_TOP_K
from modules.embeddings import embed_one, embed
from modules import vectorstore

_configured = False


class GeminiQuotaError(RuntimeError):
    """Raised when Gemini rejects a request because the project quota is exhausted."""


def _ensure_configured():
    global _configured
    if not _configured:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env locally, or to "
                "Streamlit secrets when deployed."
            )
        genai.configure(api_key=GEMINI_API_KEY)
        _configured = True


def _generate_sub_queries(query: str) -> list[str]:
    """
    Use Gemini to rephrase the user query into 2-3 alternative search queries.
    This improves retrieval recall — different phrasings surface different
    chunks from the vector store.
    
    Returns a list of alternative queries (not including the original).
    Falls back to an empty list if rephrasing fails (so retrieval still works
    with just the original query).
    """
    try:
        model = _get_model()
        response = model.generate_content(
            f"""Generate 3 alternative search queries for finding relevant information in a document.
The queries should rephrase the original question using different words and angles.
Return ONLY the queries, one per line, no numbering, no explanations.

Original question: {query}

Alternative queries:""",
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=200,
            ),
        )
        lines = [
            line.strip()
            for line in response.text.strip().split("\n")
            if line.strip() and len(line.strip()) > 5
        ]
        return lines[:3]
    except Exception:
        # If rephrasing fails for any reason, just proceed with the original query.
        return []


def retrieve(query: str, doc_ids: list[str], top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Multi-query retrieval: embed the original query + generated sub-queries,
    run each against the vector store, merge and de-duplicate results,
    then return the top_k most relevant unique chunks.
    """
    if not doc_ids:
        return []

    # Generate alternative query phrasings for broader coverage.
    sub_queries = _generate_sub_queries(query)
    all_queries = [query] + sub_queries

    # Collect all results from all query variants.
    seen_chunk_ids = set()
    all_results = []

    for q in all_queries:
        query_vec = embed_one(q)
        results = vectorstore.query(query_vec, doc_ids=doc_ids, top_k=top_k)
        for chunk in results:
            # De-duplicate by chunk text (since chunk_ids aren't returned by
            # vectorstore.query, we use text content as the identity key).
            chunk_key = chunk["text"][:100]
            if chunk_key not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_key)
                all_results.append(chunk)

    # Sort by distance (ascending = most similar) and take top_k.
    all_results.sort(key=lambda c: c.get("distance", 999))

    # Filter out chunks with very high distance (likely irrelevant noise).
    # Cosine distance > 1.5 means the chunk is almost unrelated.
    filtered = [c for c in all_results if c.get("distance", 0) < 1.5]

    return filtered[:top_k]


def build_prompt(
    chunks: list[dict],
    query: str,
    chat_history: list[dict] | None = None,
) -> str:
    """
    Build a grounded prompt. Each chunk is labeled with its source document
    and page so Gemini can cite them inline (e.g. "(Source: report.pdf, p.3)"),
    and so we can cross-check/display the same citations in the UI.
    
    Chat history is included (if available) so follow-up questions and
    conversational context are preserved.
    """
    if not chunks:
        context_block = "(no relevant context found)"
    else:
        context_block = "\n\n".join(
            f"[Chunk {i+1} | Source: {c['doc_name']} | Page: {c['page']}]\n{c['text']}"
            for i, c in enumerate(chunks)
        )

    # Format recent chat history (last 6 messages) for conversational context.
    history_block = ""
    if chat_history:
        recent = chat_history[-6:]
        history_lines = []
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            # Truncate long messages in history to save context window space.
            content = msg["content"][:500]
            history_lines.append(f"{role}: {content}")
        history_block = "\n".join(history_lines)

    history_section = ""
    if history_block:
        history_section = f"""
CONVERSATION HISTORY (for context on follow-up questions):
{history_block}
"""

    return f"""You are a helpful, thorough document research assistant. Your job is to answer questions using the document excerpts provided below.

DOCUMENT CONTEXT:
{context_block}
{history_section}
INSTRUCTIONS:
- Use the document context above as your PRIMARY source of information.
- Synthesize a comprehensive answer from the available context. Combine information from multiple chunks when relevant.
- When you reference a specific fact, cite it inline like (Source: <doc_name>, p.<page>).
- If the context contains relevant information, even if partial, provide the best answer you can and note any gaps.
- If the question is broad (e.g. "what is this about"), give an overview by synthesizing information from ALL the provided chunks.
- Only say you cannot answer if the context truly contains ZERO relevant information about the topic.
- Be detailed and informative. Users prefer thorough answers over brief ones.
- Use bullet points, headings, or numbered lists when organizing multiple points.

QUESTION: {query}

ANSWER:"""


@st.cache_resource(show_spinner=False)
def _get_model():
    """Reuse one GenerativeModel instance per server process instead of
    constructing a new one on every ask_gemini() call — model construction
    itself is cheap, but this avoids repeated attribute/config overhead on
    every quiz/flashcard/summary/chat call, which add up across a session."""
    _ensure_configured()
    return genai.GenerativeModel(GEMINI_TEXT_MODEL)


def _response_text(response) -> str:
    """Read model text even when response.text would fail (empty/blocked parts)."""
    try:
        text = response.text
        if text:
            return text
    except (ValueError, AttributeError):
        pass
    parts = []
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            piece = getattr(part, "text", None)
            if piece:
                parts.append(piece)
    if parts:
        return "".join(parts)
    raise ValueError(
        "Gemini returned an empty response. Try fewer questions/cards or a shorter document."
    )


def ask_gemini(
    prompt: str,
    temperature: float = 0.4,
    *,
    max_output_tokens: int = 2048,
    json_mode: bool = False,
) -> str:
    """Send a prompt to Gemini and return the plain text response."""
    model = _get_model()
    config = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if json_mode:
        # Forces a JSON object/array instead of markdown fences or chatty preambles.
        config["response_mime_type"] = "application/json"
    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(**config),
        )
    except ResourceExhausted as exc:
        raise GeminiQuotaError(
            "Gemini API quota is exhausted. Wait for the retry window or check "
            "your Google AI Studio plan and billing details, then try again."
        ) from exc
    return _response_text(response)


def answer_question(
    query: str,
    doc_ids: list[str],
    top_k: int = DEFAULT_TOP_K,
    chat_history: list[dict] | None = None,
) -> dict:
    """
    End-to-end convenience function used by the chat UI:
    retrieve -> build prompt -> call Gemini -> return answer + sources.
    """
    chunks = retrieve(query, doc_ids, top_k=top_k)
    prompt = build_prompt(chunks, query, chat_history=chat_history)
    answer = ask_gemini(prompt)
    return {"answer": answer, "sources": chunks}