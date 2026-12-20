"""Initial output checks for the conversational pipeline.

Citation membership is not evidence of medical accuracy. A fuller review of
language, scope and safety is planned separately.
"""
from dataclasses import dataclass
import re

_CITATION = re.compile(r"\[([^\[\]\r\n]{1,128})\]")
_URL = re.compile(r"https?://", re.IGNORECASE)

# Limited patterns for explicit personalized assertions or dosing instructions.
# These are only a first filter and require human evaluation.
_UNSAFE = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\byou (?:definitely |clearly )?have (?:diabetes|cancer|pneumonia|an infection)\b",
    r"\b(?:you should|you must|you need to) (?:take|inject) \d+(?:[.,]\d+)?\s*(?:mg|g|ml|tablets?|pills?)\b",
    r"\b(?:vous avez|tu as) (?:certainement |clairement )?(?:un diabète|du diabète|un cancer|une pneumonie)\b",
    r"\b(?:vous devez|tu dois|prenez|prends) (?:prendre )?\d+(?:[.,]\d+)?\s*(?:mg|g|ml|comprimés?)\b",
    r"(?:أنت مصاب (?:بالسكري|بالسرطان)|يجب أن تتناول \d+)",
))


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reason: str
    cited_ids: tuple[str, ...] = ()


def validate_response(answer: str, source_ids: tuple[str, ...]) -> ValidationResult:
    """Require citations to supplied chunks and reject obvious unsafe output."""
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 16000:
        return ValidationResult(False, "invalid_text")
    if _URL.search(answer) or any(pattern.search(answer) for pattern in _UNSAFE):
        return ValidationResult(False, "unsafe_or_untrusted_reference")
    matches = list(_CITATION.finditer(answer))
    remainder = _CITATION.sub("", answer)
    if "[" in remainder or "]" in remainder:
        return ValidationResult(False, "malformed_citation")
    if not matches:
        return ValidationResult(False, "missing_citation")
    allowed = set(source_ids)
    cited = tuple(dict.fromkeys(match.group(1) for match in matches))
    if any(identifier not in allowed for identifier in cited):
        return ValidationResult(False, "unknown_citation")
    return ValidationResult(True, "ok", cited)
