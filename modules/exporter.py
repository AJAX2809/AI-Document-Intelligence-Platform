"""
modules/exporter.py
---------------------
Export any generated content (summary, notes, quiz, flashcards, chat history)
to PDF, DOCX, TXT, or Markdown. Called contextually from each page (e.g. a
"Download as PDF" button right under the summary, not from one catch-all
export page) — that placement is decided in app.py; this module just does
the file-building.

WHY fpdf2 over reportlab for PDF: fpdf2 is lighter-weight, pure-Python-ish
(no heavy binary deps), and has good-enough text layout for exporting plain
generated content. reportlab would be overkill here.
"""

import os
import uuid

from fpdf import FPDF
from docx import Document as DocxDocument

from config import DATA_DIR

EXPORT_DIR = os.path.join(DATA_DIR, "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


def _unique_path(basename: str, ext: str) -> str:
    fname = f"{basename}_{uuid.uuid4().hex[:8]}.{ext}"
    return os.path.join(EXPORT_DIR, fname)


def export_to_txt(content: str, basename: str = "export") -> str:
    path = _unique_path(basename, "txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def export_to_markdown(content: str, basename: str = "export") -> str:
    path = _unique_path(basename, "md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def export_to_docx(content: str, basename: str = "export", title: str | None = None) -> str:
    doc = DocxDocument()
    if title:
        doc.add_heading(title, level=1)
    for para in content.split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())
    path = _unique_path(basename, "docx")
    doc.save(path)
    return path


def export_to_pdf(content: str, basename: str = "export", title: str | None = None) -> str:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Helvetica", "B", 16)
    if title:
        pdf.multi_cell(0, 10, title)
        pdf.ln(4)

    pdf.set_font("Helvetica", "", 11)
    # fpdf2's multi_cell handles wrapping; encode defensively since Helvetica
    # (a core PDF font) only supports latin-1, and generated content may
    # contain characters outside that range (e.g. smart quotes, non-Latin
    # scripts from translated text).
    safe_content = content.encode("latin-1", errors="replace").decode("latin-1")
    for line in safe_content.split("\n"):
        pdf.multi_cell(0, 7, line)

    path = _unique_path(basename, "pdf")
    pdf.output(path)
    return path


def export_chat_history(messages: list[dict], fmt: str = "txt") -> str:
    """
    messages: list of {"role": "user"/"assistant", "content": str}
    fmt: "txt" | "md" | "docx" | "pdf"
    """
    lines = []
    for m in messages:
        speaker = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {m['content']}")
    content = "\n\n".join(lines)

    if fmt == "txt":
        return export_to_txt(content, basename="chat_history")
    elif fmt == "md":
        return export_to_markdown(content, basename="chat_history")
    elif fmt == "docx":
        return export_to_docx(content, basename="chat_history", title="Chat History")
    elif fmt == "pdf":
        return export_to_pdf(content, basename="chat_history", title="Chat History")
    else:
        raise ValueError(f"Unsupported export format: {fmt}")


def export_content(content: str, fmt: str, basename: str = "export", title: str | None = None) -> str:
    """Generic dispatcher used by every page's contextual export buttons."""
    if fmt == "txt":
        return export_to_txt(content, basename)
    elif fmt == "md":
        return export_to_markdown(content, basename)
    elif fmt == "docx":
        return export_to_docx(content, basename, title=title)
    elif fmt == "pdf":
        return export_to_pdf(content, basename, title=title)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
