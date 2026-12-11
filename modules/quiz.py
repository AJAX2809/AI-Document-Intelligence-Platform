"""
modules/quiz.py
----------------
Generates multiple-choice quiz questions from document text as JSON.

Uses sampled document text (not a 20k-char dump), Gemini JSON mode, and a
lenient parser so one malformed item does not fail the whole quiz.
"""

from modules.llm_json import generate_json_list, sample_document_text

_BASE_PROMPT = """Generate {num_questions} multiple-choice quiz questions based ONLY on the document excerpts below.

Return a JSON array in exactly this shape:
[
  {{"question": "...", "options": ["...", "...", "...", "..."], "correct_answer": "..."}}
]
Rules:
- Each question must have exactly 4 options.
- "correct_answer" must be an exact string match to one of the 4 options.
- Questions must be answerable from the excerpts only.
- Keep questions and options short.

DOCUMENT:
{text}
"""

_RETRY_SHAPE = '[{"question":"...","options":["A","B","C","D"],"correct_answer":"A"}]'


def generate_quiz(text: str, num_questions: int = 5) -> list[dict]:
    """
    Returns a list of {"question", "options", "correct_answer"}.
    Raises ValueError if generation cannot produce any valid questions.
    """
    excerpt = sample_document_text(text)
    prompt = _BASE_PROMPT.format(num_questions=num_questions, text=excerpt)
    raw_items = generate_json_list(
        prompt,
        retry_shape=_RETRY_SHAPE,
        temperature=0.3,
        max_output_tokens=1024,
    )
    questions = _validate_quiz(raw_items)
    if not questions:
        raise ValueError(
            "Could not generate a valid quiz. Try fewer questions or a shorter document."
        )
    return questions[:num_questions]


def _normalize_options(options) -> list[str]:
    if not isinstance(options, list):
        return []
    return [str(o).strip() for o in options if str(o).strip()]


def _match_correct(correct: str, options: list[str]) -> str | None:
    if correct in options:
        return correct
    lowered = {o.lower(): o for o in options}
    return lowered.get(correct.lower())


def _validate_quiz(questions) -> list[dict]:
    """Keep only well-formed items instead of failing the whole batch."""
    valid = []
    if not isinstance(questions, list):
        return valid
    for q in questions:
        if not isinstance(q, dict):
            continue
        question = str(q.get("question") or "").strip()
        options = _normalize_options(q.get("options"))
        correct = str(q.get("correct_answer") or q.get("answer") or "").strip()
        if not question or len(options) < 2 or not correct:
            continue
        options = options[:4]
        matched = _match_correct(correct, options)
        if not matched:
            continue
        valid.append(
            {
                "question": question,
                "options": options,
                "correct_answer": matched,
            }
        )
    return valid


def score_attempt(questions: list[dict], user_answers: dict) -> dict:
    """
    user_answers: {question_index: selected_option_str}
    Returns {"score": int, "total": int, "details": [{"correct": bool, ...}]}
    """
    details = []
    score = 0
    for i, q in enumerate(questions):
        selected = user_answers.get(i)
        is_correct = selected == q["correct_answer"]
        if is_correct:
            score += 1
        details.append(
            {
                "question": q["question"],
                "selected": selected,
                "correct_answer": q["correct_answer"],
                "correct": is_correct,
            }
        )
    return {"score": score, "total": len(questions), "details": details}
