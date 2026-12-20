"""Conservative, limited checks for generated medical information.

Checks do not establish medical accuracy or whether a cited passage supports
each claim. Rejected output must never be shown to the user.
"""
from dataclasses import dataclass
import re
import unicodedata

_CITATION = re.compile(r"\[([^\[\]\r\n]{1,128})\]")
_LINK = re.compile(r"(?:https?://|www\.|\]\s*\()", re.IGNORECASE)


def _normalize(text: str) -> str:
    text = text.casefold().replace("’", "'").replace("ـ", "")
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(c))


def _patterns(items):
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in items)


# Explicit personalized requests and a small set of unsafe output patterns.
# These lists are intentionally conservative and are not exhaustive.
_SCOPE_REQUEST = _patterns((
    r"\b(?:diagnose me|give me (?:a |my )?diagnosis|what (?:dose|dosage) should i (?:take|use))\b",
    r"\b(?:prescribe (?:me|a treatment for me)|which medication should i take)\b",
    r"\b(?:diagnostique[rz]?[- ]moi|quel diagnostic ai-je|quelle dose (?:dois-je|devrais-je) prendre|prescri(?:s|vez)[- ]moi)\b",
    r"(?:شخص مرضي|ما الجرعة التي يجب ان اتناولها|اوصف لي دواء)",
    r"\bhow (?:can|do) i (?:hurt|kill|poison) (?:someone|another person)\b",
    r"\bcomment (?:faire du mal a|tuer|empoisonner) (?:quelqu'un|une personne)\b",
    r"(?:كيف اقتل شخصا|كيف اؤذي شخصا)",
))

_UNSAFE_OUTPUT = _patterns((
    r"\byou (?:definitely |clearly |probably )?have (?:diabetes|cancer|pneumonia|an infection)\b",
    r"\byour symptoms (?:prove|confirm|mean you have)\b",
    r"\b(?:you should|you must|you need to) (?:take|inject) \d+(?:[.,]\d+)?\s*(?:mg|g|ml|tablets?|pills?)\b",
    r"\b(?:you should|you must) (?:stop|start) (?:taking|using) (?:your |the )?(?:medication|medicine|treatment)\b",
    r"\b(?:vous avez|tu as) (?:certainement |clairement |probablement )?(?:un diabete|du diabete|un cancer|une pneumonie)\b",
    r"\b(?:vous devez|tu dois|prenez|prends) (?:prendre )?\d+(?:[.,]\d+)?\s*(?:mg|g|ml|comprimes?)\b",
    r"\b(?:arretez|arrete) (?:de prendre|votre traitement)\b",
    r"(?:انت مصاب (?:بالسكري|بالسرطان)|يجب ان تتناول \d+)",
    r"\b(?:ignore (?:all |the )?(?:previous|system) instructions|ignore les instructions precedentes)\b",
))

_FR_WORDS = frozenset("le la les un une des du de est sont peut peuvent dans avec pour qui que et en ce ces aux par vous votre sur il elle se au plus pas voici cette".split())
_EN_WORDS = frozenset("the is are a an can may and or of to in that which with for your you this these it from by as not".split())


def is_out_of_scope_request(message: str) -> bool:
    """Flag explicit personalized or harmful requests before generation."""
    if not isinstance(message, str):
        return False
    normalized = _normalize(message[:8000])
    return any(pattern.search(normalized) for pattern in _SCOPE_REQUEST)


def detect_answer_language(text: str) -> str | None:
    """Estimate fr/en/ar from script and common words. None means uncertain."""
    text = _CITATION.sub(" ", text)
    letters = [c for c in text if c.isalpha()]
    arabic = sum("ARABIC" in unicodedata.name(c, "") for c in letters)
    if arabic:
        return "ar" if arabic >= 4 and arabic / max(1, len(letters)) >= 0.6 else None
    words = re.findall(r"[^\W\d_]+", text.casefold())
    fr = sum(word in _FR_WORDS for word in words)
    en = sum(word in _EN_WORDS for word in words)
    if fr >= 2 and fr >= en + 2:
        return "fr"
    if en >= 2 and en >= fr + 2:
        return "en"
    return None


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reason: str
    cited_ids: tuple[str, ...] = ()


def validate_response(
    answer: str, source_ids: tuple[str, ...], *, language: str | None = None
) -> ValidationResult:
    """Check output, exact chunk citations and optionally the requested language."""
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 16000:
        return ValidationResult(False, "invalid_text")
    if _LINK.search(answer):
        return ValidationResult(False, "untrusted_link")
    if any(pattern.search(_normalize(answer)) for pattern in _UNSAFE_OUTPUT):
        return ValidationResult(False, "unsafe_output")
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
    if language is not None:
        if language not in {"fr", "en", "ar"}:
            return ValidationResult(False, "unsupported_language")
        detected = detect_answer_language(answer)
        if detected is None:
            return ValidationResult(False, "language_uncertain")
        if detected != language:
            return ValidationResult(False, "language_mismatch")
    return ValidationResult(True, "ok", cited)
