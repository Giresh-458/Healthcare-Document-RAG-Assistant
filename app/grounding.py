"""Post-answer check: numbers in an answer must come from the evidence.

Lab values are the most dangerous thing for a model to invent, and numbers are
the one kind of claim that can be checked mechanically. Every number in the
answer must appear in the context the model was given or in the question.
This catches invented or converted values (e.g. "140 g/L" when the report says
"14 g/dl"); it cannot verify wording, and a number can appear in the
evidence and still be misattributed.
"""
import re
from typing import List

# "14", "14.0", "4.5", "1,200"; also the parts of dates like 28/10/2024.
_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])\d+(?:\.\d+)?(?![\w])")
# Numbered-list markers at the start of a line: "1." or "2)".
_LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)](?=\s)")


def _normalize(token: str) -> str:
    """Compare numbers by value: "14", "14.0" and "014" are the same."""
    try:
        value = float(token.replace(",", ""))
    except ValueError:
        return token
    return f"{value:g}" if value == value else token


def _numbers(text: str) -> List[str]:
    return [m.group(0) for m in _NUMBER.finditer(text or "")]


def ungrounded_numbers(answer: str, evidence: str, question: str = "") -> List[str]:
    """Numbers in ``answer`` that appear in neither ``evidence`` nor ``question``."""
    allowed = {_normalize(n) for n in _numbers(evidence) + _numbers(question)}
    answer_body = _LIST_MARKER.sub(" ", answer or "")
    missing, seen = [], set()
    for token in _numbers(answer_body):
        key = _normalize(token)
        if key not in allowed and key not in seen:
            seen.add(key)
            missing.append(token)
    return missing


def warning_for(missing: List[str]) -> str:
    shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
    return (
        "\n\n⚠️ **Check before relying on this answer:** these numbers do not appear in the "
        f"cited documents: {shown}. Verify them against the source pages."
    )
