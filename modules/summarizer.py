"""
modules/summarizer.py
----------------------
Summarization (4 styles) and structured study-note generation.

Long documents are covered in full with a map-reduce pass: the text is split
into sequential sections (preferring PDF page boundaries), each section is
summarized, then those section summaries are merged into one final result.
Short documents still use a single Gemini call.
"""

import math
import re

from modules.rag import GeminiQuotaError, ask_gemini

# Target size of each map-pass window. Staying well under a single-call dump
# keeps latency and quota reasonable while still covering every page.
TARGET_SECTION_CHARS = 10000
MAX_SECTIONS = 16
MAX_OUTPUT_TOKENS = 1096

_PAGE_MARKER_RE = re.compile(r"\[\[PAGE (\d+)\]\]")

_MAP_PROMPT = """This is section {index} of {total} from a longer document (pages {pages}).
Write a faithful summary of THIS section only. Include specific names, findings,
methods, and numbers. Do not refer to other sections.

SECTION:
{text}

SUMMARY:"""

_NOTES_MAP_PROMPT = """This is section {index} of {total} from a longer document (pages {pages}).
Turn THIS section into structured study notes in Markdown:
- Headings for topics in this section
- Bullet points for key facts
- Bold key terms with short definitions

Do not mention other sections. Cover only what is in the text below.

SECTION:
{text}

STUDY NOTES:"""

_SUMMARY_PROMPTS = {
    "short": (
        "Summarize the following document in 3-5 concise sentences, capturing only "
        "the most important overall point.\n\nDOCUMENT:\n{text}\n\nSUMMARY:"
    ),
    "detailed": (
        "Write a detailed, multi-paragraph summary of the following document, covering "
        "all major sections and important supporting details.\n\nDOCUMENT:\n{text}\n\nSUMMARY:"
    ),
    "bullet": (
        "Summarize the following document as a clean bulleted list of key points, grouped "
        "under short section headings where relevant. Use Markdown.\n\nDOCUMENT:\n{text}\n\nSUMMARY:"
    ),
    "executive": (
        "Write an executive summary of the following document suitable for a busy decision-maker: "
        "lead with the key takeaway, then 3-5 supporting points, then any recommended action if "
        "applicable. Use Markdown with a bold headline.\n\nDOCUMENT:\n{text}\n\nSUMMARY:"
    ),
}

_REDUCE_INTRO = (
    "The text below is a set of section summaries covering an entire document "
    "from beginning to end. Combine them into one coherent result. "
    "Preserve important details from every section; do not drop later sections.\n\n"
)

_NOTES_REDUCE_PROMPT = """The notes below cover consecutive sections of one document from start to finish.
Merge them into a single set of structured study notes for a student.

Format strictly as Markdown with:
- A top-level heading for each major topic/section (deduplicate overlapping headings)
- Bullet points for key facts under each heading
- A **Key Terms** subsection at the end of each topic defining important terms in bold
- A final "## Summary" section with the 3 most important takeaways from the WHOLE document

SECTION NOTES:
{text}

STUDY NOTES:"""


def _pages_from_text(text: str) -> list[tuple[int, str]]:
    """Split ingestion output on [[PAGE n]] markers. Falls back to one block."""
    text = text or ""
    parts = _PAGE_MARKER_RE.split(text)
    if len(parts) == 1:
        return [(1, text.strip())]

    pages: list[tuple[int, str]] = []
    preamble = parts[0].strip()
    i = 1
    while i < len(parts) - 1:
        try:
            num = int(parts[i])
        except ValueError:
            num = len(pages) + 1
        body = parts[i + 1].strip()
        pages.append((num, body))
        i += 2
    if preamble:
        if pages:
            first_num, first_body = pages[0]
            pages[0] = (first_num, f"{preamble}\n{first_body}".strip())
        else:
            pages = [(1, preamble)]
    return [p for p in pages if p[1]]


def _pack_pages(pages: list[tuple[int, str]]) -> list[dict]:
    """Group consecutive pages into windows targeting TARGET_SECTION_CHARS."""
    buckets: list[dict] = []
    current_texts: list[str] = []
    current_pages: list[int] = []
    current_len = 0

    def flush():
        nonlocal current_texts, current_pages, current_len
        if not current_texts:
            return
        buckets.append(
            {
                "text": "\n\n".join(current_texts),
                "pages": f"{current_pages[0]}–{current_pages[-1]}",
            }
        )
        current_texts, current_pages, current_len = [], [], 0

    for num, body in pages:
        extra = len(body) + 2
        if current_texts and current_len + extra > TARGET_SECTION_CHARS:
            flush()
        current_texts.append(body)
        current_pages.append(num)
        current_len += extra
        # A single huge page still becomes its own section.
        if current_len >= TARGET_SECTION_CHARS * 2:
            flush()
    flush()
    return buckets


def _rebalance(sections: list[dict], max_n: int) -> list[dict]:
    if len(sections) <= max_n:
        return sections
    group_size = math.ceil(len(sections) / max_n)
    merged = []
    for i in range(0, len(sections), group_size):
        group = sections[i : i + group_size]
        merged.append(
            {
                "text": "\n\n".join(s["text"] for s in group),
                "pages": f"{group[0]['pages'].split('–')[0]}–{group[-1]['pages'].split('–')[-1]}",
            }
        )
    return merged


def split_document_sections(text: str) -> list[dict]:
    """Return [{text, pages}, ...] covering the full document in order."""
    pages = _pages_from_text(text)
    sections = _pack_pages(pages)
    return _rebalance(sections, MAX_SECTIONS)


def _ask(prompt: str) -> str:
    return ask_gemini(prompt, temperature=0.3, max_output_tokens=MAX_OUTPUT_TOKENS)


def _notify(callback, done: int, total: int, message: str) -> None:
    if callback:
        callback(done, total, message)


def _map_sections(sections: list[dict], prompt_template: str, callback=None, phase_offset: int = 0, phase_total: int | None = None) -> list[str]:
    total = phase_total or len(sections)
    outputs = []
    for i, section in enumerate(sections, start=1):
        _notify(
            callback,
            phase_offset + i,
            total,
            f"Reading pages {section['pages']} ({i} of {len(sections)})…",
        )
        prompt = prompt_template.format(
            index=i,
            total=len(sections),
            pages=section["pages"],
            text=section["text"],
        )
        outputs.append(_ask(prompt))
    return outputs


def _join_mapped(mapped: list[str]) -> str:
    parts = []
    for i, block in enumerate(mapped, start=1):
        parts.append(f"--- Section {i} ---\n{block.strip()}")
    return "\n\n".join(parts)


def _reduce(mapped: list[str], final_prompt: str, callback=None, done: int = 0, total: int = 1) -> str:
    combined = _join_mapped(mapped)
    # If the mapped notes/summaries themselves are huge, reduce in batches first.
    if len(combined) > TARGET_SECTION_CHARS * 2 and len(mapped) > 2:
        mid = []
        batch_size = max(2, math.ceil(len(mapped) / 2))
        batches = [mapped[i : i + batch_size] for i in range(0, len(mapped), batch_size)]
        for b_i, batch in enumerate(batches, start=1):
            _notify(callback, done, total, f"Combining batch {b_i} of {len(batches)}…")
            batch_text = _join_mapped(batch)
            mid.append(
                _ask(
                    "Combine these consecutive section summaries into one shorter summary. "
                    "Keep important facts from every section.\n\n" + batch_text
                )
            )
        combined = _join_mapped(mid)

    _notify(callback, total, total, "Writing the final result…")
    return _ask(final_prompt.format(text=combined))


def summarize(text: str, style: str = "short", progress_callback=None) -> dict:
    """
    style: one of "short", "detailed", "bullet", "executive"
    Returns {"summary": str, "truncated": bool, "sections": int, "used_map_reduce": bool}
    """
    if style not in _SUMMARY_PROMPTS:
        raise ValueError(f"Unknown summary style: {style}")

    sections = split_document_sections(text)
    used_map_reduce = len(sections) > 1

    if not used_map_reduce:
        _notify(progress_callback, 1, 1, "Generating summary…")
        prompt = _SUMMARY_PROMPTS[style].format(text=sections[0]["text"] if sections else "")
        summary = _ask(prompt)
        return {
            "summary": summary,
            "truncated": False,
            "sections": max(1, len(sections)),
            "used_map_reduce": False,
        }

    total_steps = len(sections) + 1
    mapped = _map_sections(sections, _MAP_PROMPT, progress_callback, phase_total=total_steps)
    final_prompt = _REDUCE_INTRO + _SUMMARY_PROMPTS[style]
    summary = _reduce(mapped, final_prompt, progress_callback, done=len(sections), total=total_steps)
    return {
        "summary": summary,
        "truncated": False,
        "sections": len(sections),
        "used_map_reduce": True,
    }


def generate_study_notes(text: str, progress_callback=None) -> dict:
    """
    Structured study notes: headings + key concepts + definitions, formatted
    as Markdown so it renders nicely with st.markdown directly.
    """
    sections = split_document_sections(text)
    used_map_reduce = len(sections) > 1

    if not used_map_reduce:
        _notify(progress_callback, 1, 1, "Generating study notes…")
        single_notes_prompt = """Turn the following document into structured study notes for a student reviewing it before an exam.

Format strictly as Markdown with:
- A top-level heading for each major topic/section
- Bullet points for key facts under each heading
- A **Key Terms** subsection at the end of each topic defining important terms in bold
- A final "## Summary" section with the 3 most important takeaways

DOCUMENT:
{text}

STUDY NOTES:"""
        notes = _ask(single_notes_prompt.format(text=sections[0]["text"] if sections else ""))
        return {
            "notes": notes,
            "truncated": False,
            "sections": max(1, len(sections)),
            "used_map_reduce": False,
        }

    total_steps = len(sections) + 1
    mapped = _map_sections(sections, _NOTES_MAP_PROMPT, progress_callback, phase_total=total_steps)
    notes = _reduce(mapped, _NOTES_REDUCE_PROMPT, progress_callback, done=len(sections), total=total_steps)
    return {
        "notes": notes,
        "truncated": False,
        "sections": len(sections),
        "used_map_reduce": True,
    }
