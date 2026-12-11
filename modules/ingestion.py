"""
modules/ingestion.py
---------------------
Text extraction from PDF, DOCX, PPTX, TXT, and images (OCR).

WHY two PDF libraries (pymupdf + pdfplumber): pymupdf (fitz) is fast and
great for raw text + rendering pages to images (needed for OCR fallback and
for page-level citation numbers). pdfplumber is better at preserving table
structure. We use pymupdf as the primary extractor and pdfplumber only when
we need table-aware text — this keeps normal extraction fast while still
giving decent table handling when it matters.

Every extractor returns a dict:
{
    "text": str,               # full extracted text, with [[PAGE n]] markers
    "num_pages": int,
    "used_ocr": bool,
    "pages": [ {"page": n, "text": "..."} , ... ]   # per-page breakdown
}
The per-page breakdown is what lets rag.py cite page numbers later.
"""

import io
import os
import shutil
import platform

# WHY these imports are NOT at module level: app.py imports `ingestion` at
# startup regardless of which page is active. Deferring these into each
# function means opening the "Analytics" or "Quiz" page doesn't pay the cost
# of loading pymupdf/pdfplumber/pytesseract/docx/pptx at all.


def _configure_tesseract():
    """
    Point pytesseract at the local Tesseract binary. WHY not a hardcoded
    Windows path: that breaks immediately on Streamlit Community Cloud
    (Linux) and on any teammate's Mac. We only override the path if
    Tesseract isn't already on PATH (the normal case on Linux/Cloud once
    packages.txt installs it); on Windows we fall back to the standard
    install location if `shutil.which` can't find it.
    """
    import pytesseract

    if shutil.which("tesseract"):
        return  # already resolvable on PATH — Linux/Streamlit Cloud/Mac via brew
    if platform.system() == "Windows":
        default_win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(default_win_path):
            pytesseract.pytesseract.tesseract_cmd = default_win_path


# Minimum characters per page before we consider a PDF page "scanned" (i.e.
# no real text layer) and fall back to OCR for that page.
OCR_FALLBACK_THRESHOLD = 20


def extract_pdf(file_path: str) -> dict:
    """
    Extract text from a PDF. Auto-detects scanned pages (pages with little/no
    extractable text layer) and OCRs just those pages via pytesseract, rather
    than OCR-ing the whole document — this keeps extraction fast for the
    common case of a normal text-based PDF while still handling scans.
    """
    import fitz  # pymupdf, imported here so non-PDF pages never pay this cost

    doc = fitz.open(file_path)
    pages_out = []
    used_ocr = False

    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()

        if len(text) < OCR_FALLBACK_THRESHOLD:
            # Likely a scanned/image-only page -> rasterize and OCR it.
            import pytesseract
            from PIL import Image

            _configure_tesseract()
            used_ocr = True
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img).strip()

        pages_out.append({"page": i, "text": text})

    doc.close()

    full_text = "\n\n".join(f"[[PAGE {p['page']}]]\n{p['text']}" for p in pages_out)

    return {
        "text": full_text,
        "num_pages": len(pages_out),
        "used_ocr": used_ocr,
        "pages": pages_out,
    }


def extract_pdf_tables(file_path: str) -> list:
    """
    Optional helper (used by summarizer/rag when table-heavy docs are
    detected) — pulls tables page by page using pdfplumber, which handles
    table grid detection better than pymupdf.
    """
    import pdfplumber  # heavier import, only needed for the rare table-extraction path

    tables = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                tables.append({"page": i, "table": table})
    return tables


def extract_docx(file_path: str) -> dict:
    """
    Extract text from a .docx. Word docs don't have a fixed "page" concept
    (pagination depends on the renderer), so we use paragraph blocks as the
    citation unit instead, numbered sequentially like pseudo-pages.
    """
    from docx import Document as DocxDocument

    doc = DocxDocument(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

    # Also pull table cell text so tabular content isn't silently dropped.
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                paragraphs.append(row_text)

    pages_out = [{"page": i + 1, "text": p} for i, p in enumerate(paragraphs)]
    full_text = "\n\n".join(f"[[PAGE {p['page']}]]\n{p['text']}" for p in pages_out)

    return {
        "text": full_text,
        "num_pages": len(pages_out),
        "used_ocr": False,
        "pages": pages_out,
    }


def extract_pptx(file_path: str) -> dict:
    """Extract text from a .pptx, one 'page' per slide (title + body + notes)."""
    from pptx import Presentation

    prs = Presentation(file_path)
    pages_out = []

    for i, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append(f"[Speaker notes: {slide.notes_slide.notes_text_frame.text.strip()}]")
        pages_out.append({"page": i, "text": "\n".join(parts)})

    full_text = "\n\n".join(f"[[PAGE {p['page']}]]\n{p['text']}" for p in pages_out)

    return {
        "text": full_text,
        "num_pages": len(pages_out),
        "used_ocr": False,
        "pages": pages_out,
    }


def extract_txt(file_path: str) -> dict:
    """
    Extract plain text. There's no notion of 'pages' in a .txt file, so we
    synthesize pseudo-pages by splitting on blank-line-separated blocks,
    which keeps citations meaningful without a real pagination source.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()] or [raw.strip()]
    pages_out = [{"page": i + 1, "text": b} for i, b in enumerate(blocks)]
    full_text = "\n\n".join(f"[[PAGE {p['page']}]]\n{p['text']}" for p in pages_out)

    return {
        "text": full_text,
        "num_pages": len(pages_out),
        "used_ocr": False,
        "pages": pages_out,
    }


def extract_image_ocr(file_path: str) -> dict:
    """Extract text from a standalone image (png/jpg) via Tesseract OCR."""
    import pytesseract
    from PIL import Image

    _configure_tesseract()
    img = Image.open(file_path)
    text = pytesseract.image_to_string(img).strip()
    pages_out = [{"page": 1, "text": text}]

    return {
        "text": f"[[PAGE 1]]\n{text}",
        "num_pages": 1,
        "used_ocr": True,
        "pages": pages_out,
    }


# --- Dispatcher used by app.py ---

_EXTRACTOR_BY_EXT = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".pptx": extract_pptx,
    ".txt": extract_txt,
    ".png": extract_image_ocr,
    ".jpg": extract_image_ocr,
    ".jpeg": extract_image_ocr,
}


def extract_document(file_path: str) -> dict:
    """Route to the correct extractor based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    extractor = _EXTRACTOR_BY_EXT.get(ext)
    if extractor is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return extractor(file_path)