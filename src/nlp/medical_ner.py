"""Medical NER baseline: dictionary + longest-match rules (fr / en / ar).

Offsets always refer to the ORIGINAL input string: start inclusive, end
exclusive, so that ``text[start:end] == entity["text"]`` (backend contract).
Labels: DISEASE, SYMPTOM, MEDICATION, BODY_PART.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LABELS = ("DISEASE", "SYMPTOM", "MEDICATION", "BODY_PART")
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parent / "medical_lexicon.json"


class MedicalNERUnavailableError(RuntimeError):
    """The lexicon file is missing or invalid."""


class MedicalNER:
    """Rule-based entity extractor driven by a {label: [terms]} lexicon."""

    def __init__(self, lexicon: dict[str, list[str]]):
        self._term_to_label: dict[str, str] = {}
        for label, terms in lexicon.items():
            if label not in LABELS:
                raise ValueError(f"Unknown label: {label}")
            for term in terms:
                term = term.strip()
                if term:
                    # first label wins if a term appears under two labels
                    self._term_to_label.setdefault(term.casefold(), label)
        terms_sorted = sorted(self._term_to_label, key=len, reverse=True)
        if terms_sorted:
            alternation = "|".join(re.escape(t) for t in terms_sorted)
            # (?<!\w) / (?!\w): the term must not be glued to other letters
            self._regex = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)", re.IGNORECASE)
        else:
            self._regex = None

    @classmethod
    def from_file(cls, path: Path | str = DEFAULT_LEXICON_PATH) -> "MedicalNER":
        path = Path(path)
        try:
            with path.open(encoding="utf-8-sig") as f:
                return cls(json.load(f))
        except (OSError, ValueError) as exc:
            raise MedicalNERUnavailableError(f"Cannot load lexicon {path}: {exc}") from exc

    def extract(self, text: str) -> list[dict]:
        if not isinstance(text, str) or not text.strip() or self._regex is None:
            return []
        entities = []
        # finditer is left-to-right and non-overlapping; the alternation is
        # sorted longest-first so the longest mention wins at each position.
        for m in self._regex.finditer(text):
            entities.append({
                "text": m.group(0),
                "label": self._term_to_label[m.group(0).casefold()],
                "start": m.start(),
                "end": m.end(),
            })
        return entities


_default: MedicalNER | None = None


def extract_entities(text: str) -> list[dict]:
    """Public function used by src/nlp/pipeline.py."""
    global _default
    if _default is None:
        _default = MedicalNER.from_file()
    return _default.extract(text)
