"""
modules/translator.py
------------------------
Free translation via deep-translator's GoogleTranslator wrapper (uses
Google Translate's public web endpoint, no API key required — distinct from
the paid Google Cloud Translation API).

WHY chunk before translating: GoogleTranslator (free tier) has an ~5000
character request limit. Long summaries/notes are split into paragraph-sized
pieces, translated individually, and rejoined, so translation doesn't
silently fail or truncate on longer content.
"""

from deep_translator import GoogleTranslator

from config import SUPPORTED_LANGUAGES

MAX_CHARS_PER_REQUEST = 4500


def _chunk_for_translation(text: str) -> list[str]:
    if len(text) <= MAX_CHARS_PER_REQUEST:
        return [text]

    chunks = []
    current = ""
    for para in text.split("\n\n"):
        if len(current) + len(para) + 2 > MAX_CHARS_PER_REQUEST:
            if current:
                chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def translate_text(text: str, target_language_name: str) -> str:
    """
    target_language_name: one of the keys in config.SUPPORTED_LANGUAGES
    (e.g. "Tamil", "Hindi", "French", "English").
    """
    if target_language_name not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {target_language_name}")

    target_code = SUPPORTED_LANGUAGES[target_language_name]
    if target_code == "en":
        # Assume source content is already predominantly English-generated
        # (our LLM outputs default to English) — skip a wasted round trip.
        pass

    translator = GoogleTranslator(source="auto", target=target_code)
    chunks = _chunk_for_translation(text)
    translated_chunks = [translator.translate(c) for c in chunks]
    return "\n\n".join(translated_chunks)
