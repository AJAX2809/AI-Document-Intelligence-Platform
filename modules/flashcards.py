"""
modules/flashcards.py
----------------------
Generates flashcards (front/back pairs) as JSON.

Uses sampled document text, Gemini JSON mode, and a lenient parser so a
truncated or slightly messy reply still yields usable cards.
"""

from modules.llm_json import generate_json_list, sample_document_text

_BASE_PROMPT = """Generate {num_cards} flashcards based ONLY on the document excerpts below.

Return a JSON array in exactly this shape:
[
  {{"front": "a term or question", "back": "the definition or answer"}}
]
Keep each "front" short (a term, name, or short question) and each "back" concise (1-3 sentences).

DOCUMENT:
{text}
"""

_RETRY_SHAPE = '[{"front":"...","back":"..."}]'


def generate_flashcards(text: str, num_cards: int = 10) -> list[dict]:
    """Returns a list of {"front", "back"}. Raises ValueError if nothing valid is produced."""
    excerpt = sample_document_text(text)
    prompt = _BASE_PROMPT.format(num_cards=num_cards, text=excerpt)
    raw_items = generate_json_list(
        prompt,
        retry_shape=_RETRY_SHAPE,
        temperature=0.3,
        max_output_tokens=1024,
    )
    cards = _validate_cards(raw_items)
    if not cards:
        raise ValueError(
            "Could not generate valid flashcards. Try fewer cards or a shorter document."
        )
    return cards[:num_cards]


def _validate_cards(cards) -> list[dict]:
    """Keep cards that have both sides; skip the rest instead of failing all."""
    valid = []
    if not isinstance(cards, list):
        return valid
    for c in cards:
        if not isinstance(c, dict):
            continue
        front = str(c.get("front") or c.get("question") or c.get("term") or "").strip()
        back = str(c.get("back") or c.get("answer") or c.get("definition") or "").strip()
        if front and back:
            valid.append({"front": front, "back": back})
    return valid
