"""
modules/graph.py
-----------------
Extracts (entity, relation, entity) triples from document text via Gemini,
then renders them two ways:
  1. A network graph (streamlit-agraph) — good for exploring connections.
  2. A hierarchical mind map (networkx tree layout rendered as agraph too,
     but with a root node and radial/tree structure) — good for a top-down
     study overview.

WHY cap at ~20 nodes: knowledge graphs with 50+ nodes become an unreadable
hairball, especially in a small embedded Streamlit component. Capping
entity count forces Gemini to prioritize the most important/central
entities, which is what a student actually wants from a study aid.
"""

import json
import re

import networkx as nx

from modules.rag import ask_gemini

MAX_CHARS_FOR_GRAPH = 20000
MAX_NODES = 20

_TRIPLE_PROMPT = """Extract the most important relationships from the document below as (entity, relation, entity) triples.

Respond with STRICT JSON ONLY, no markdown fences, no preamble, in exactly this shape:
[
  {{"source": "Entity A", "relation": "relates to", "target": "Entity B"}}
]

Rules:
- Extract at most {max_nodes} distinct entities total (prioritize the most central/important ones).
- Keep entity names short (1-4 words).
- Keep relation labels short (1-3 words), e.g. "causes", "part of", "developed by".

DOCUMENT:
{text}

JSON:"""


def _strip_code_fences(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    return raw


def extract_triples(text: str) -> list[dict]:
    """Returns a list of {"source", "relation", "target"}, capped to MAX_NODES entities."""
    truncated = text[:MAX_CHARS_FOR_GRAPH]
    prompt = _TRIPLE_PROMPT.format(max_nodes=MAX_NODES, text=truncated)

    raw_output = ask_gemini(prompt, temperature=0.3)
    try:
        triples = json.loads(_strip_code_fences(raw_output))
    except json.JSONDecodeError:
        # Single retry with a stricter instruction, mirroring quiz.py's pattern.
        retry_prompt = (
            "Return ONLY valid JSON, no markdown fences, no other text.\n\n" + prompt
        )
        raw_output = ask_gemini(retry_prompt, temperature=0.1)
        triples = json.loads(_strip_code_fences(raw_output))

    if not isinstance(triples, list):
        raise ValueError("Triple extraction did not return a list.")

    # Enforce the node cap defensively even if Gemini overshoots.
    entities_seen = set()
    capped = []
    for t in triples:
        if not all(k in t for k in ("source", "relation", "target")):
            continue
        entities_seen.update([t["source"], t["target"]])
        if len(entities_seen) > MAX_NODES:
            break
        capped.append(t)
    return capped


def build_networkx_graph(triples: list[dict]) -> nx.DiGraph:
    """Build a directed graph from triples for both the network view and mind map."""
    g = nx.DiGraph()
    for t in triples:
        g.add_node(t["source"])
        g.add_node(t["target"])
        g.add_edge(t["source"], t["target"], label=t["relation"])
    return g


def to_agraph_elements(triples: list[dict], mode: str = "network"):
    """
    Convert triples into streamlit-agraph Node/Edge objects.
    mode="network": free-form force-directed layout, good for exploring links.
    mode="mindmap": same data, but the most-connected node is treated as the
                    root and given a distinct color/size so the UI can lay it
                    out hierarchically (streamlit-agraph's config handles the
                    tree physics; we just mark the root here).
    """
    from streamlit_agraph import Node, Edge

    g = build_networkx_graph(triples)
    nodes = []
    edges = []

    if mode == "mindmap" and g.number_of_nodes() > 0:
        root = max(g.degree, key=lambda x: x[1])[0]
    else:
        root = None

    for n in g.nodes:
        is_root = n == root
        nodes.append(
            Node(
                id=n,
                label=n,
                size=30 if is_root else 18,
                color="#6C5CE7" if is_root else "#B2A4FF",
            )
        )
    for u, v, data in g.edges(data=True):
        edges.append(Edge(source=u, target=v, label=data.get("label", "")))

    return nodes, edges
