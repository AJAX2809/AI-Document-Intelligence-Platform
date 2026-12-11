"""
modules/llm_json.py
--------------------
Shared helpers for quiz/flashcard generation: sample a long document instead of
dumping it all, parse messy/truncated JSON, and retry cheaply.
"""

import json
import re

from modules.rag import ask_gemini

# First ~20k chars of a report is often cover + TOC; sampling start/middle/end
# is cheaper and more representative. Keep this well under the old 20k cap so
# the model has room to emit complete JSON.
DEFAULT_MAX_CHARS = 9000


def sample_document_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Return up to max_chars of text, spread across start / middle / end."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    third = max_chars // 3
    start = text[:third]
    mid_start = max(0, (len(text) - third) // 2)
    middle = text[mid_start : mid_start + third]
    end = text[-third:]
    return f"{start}\n\n[...]\n\n{middle}\n\n[...]\n\n{end}"


def extract_json(raw: str):
    """Parse a JSON value from model output, even with fences or extra prose."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise json.JSONDecodeError("Model returned an empty response", cleaned, 0)
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    array_start = cleaned.find("[")
    obj_start = cleaned.find("{")
    if array_start == -1 and obj_start == -1:
        raise json.JSONDecodeError("No JSON object or array found", cleaned, 0)

    if array_start != -1 and (obj_start == -1 or array_start < obj_start):
        array_end = cleaned.rfind("]")
        if array_end > array_start:
            try:
                return json.loads(cleaned[array_start : array_end + 1])
            except json.JSONDecodeError:
                recovered = recover_json_array(cleaned[array_start:])
                if recovered:
                    return recovered
        recovered = recover_json_array(cleaned[array_start:])
        if recovered:
            return recovered
        raise json.JSONDecodeError("Could not parse JSON array", cleaned, array_start)

    obj_end = cleaned.rfind("}")
    if obj_end > obj_start:
        return json.loads(cleaned[obj_start : obj_end + 1])
    raise json.JSONDecodeError("Could not parse JSON object", cleaned, obj_start)


def recover_json_array(fragment: str) -> list | None:
    """Pull complete objects out of a truncated `[ {...}, {...` payload."""
    decoder = json.JSONDecoder()
    items = []
    i = fragment.find("[")
    if i == -1:
        return None
    i += 1
    n = len(fragment)
    while i < n:
        while i < n and fragment[i] in " \n\r\t,":
            i += 1
        if i >= n or fragment[i] == "]":
            break
        try:
            obj, offset = decoder.raw_decode(fragment, i)
        except json.JSONDecodeError:
            break
        items.append(obj)
        i += offset
    return items or None


def generate_json_list(
    prompt: str,
    *,
    retry_shape: str,
    temperature: float = 0.3,
    max_output_tokens: int = 4096,
) -> list:
    """
    Ask Gemini for a JSON list (JSON mime type), parse leniently, and if needed
    retry once with only the bad output — not the full document again.
    """
    first = ask_gemini(
        prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        json_mode=True,
    )
    try:
        parsed = extract_json(first)
        if isinstance(parsed, list) and parsed:
            return parsed
    except (json.JSONDecodeError, ValueError):
        parsed = None

    retry_prompt = (
        "Your previous reply was not a valid JSON array. "
        "Return ONLY a valid JSON array in this shape:\n"
        f"{retry_shape}\n\n"
        "Previous reply:\n"
        f"{(first or '')[:2500]}"
    )
    second = ask_gemini(
        retry_prompt,
        temperature=0.1,
        max_output_tokens=max_output_tokens,
        json_mode=True,
    )
    try:
        parsed = extract_json(second)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Gemini did not return a readable JSON list after retry. "
            "Try fewer questions/cards or a shorter document."
        ) from exc
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Model did not return a non-empty JSON list.")
    return parsed
