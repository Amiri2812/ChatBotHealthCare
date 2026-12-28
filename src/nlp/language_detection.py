"""Language detection for French, English and Arabic (rule-based, no model file).

Step 1: count letters by script. Arabic script => "ar".
Step 2: for Latin script, score French vs English with function words,
        common medical words, apostrophe contractions and French accents.
If the rules find no evidence, Lingua (optional dependency, restricted to
fr/en/ar) is used as a fallback. Without it, the result is "unknown".
"""
from __future__ import annotations

import re
import unicodedata

SUPPORTED = ("fr", "en", "ar")
UNKNOWN = "unknown"

_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)

FR_WORDS = frozenset("""
le la les un une des du de au aux ce cette ces mon ma mes ton ta tes son sa ses
notre nos votre vos leur leurs et ou mais donc car ni que qui quoi dont
est sont suis es sommes etes etre ai as avons avez ont avoir fait fais faire peut peux
peuvent puis puisje dois doit faut vais va vont
je tu il elle on nous vous ils elles me te se moi toi lui eux y en
ne pas plus jamais rien aucun sans avec pour dans sur sous chez par entre vers
comment pourquoi quand ou quel quelle quels quelles combien
bonjour bonsoir salut coucou merci svp stp oui non
fievre toux douleur douleurs mal tete ventre gorge dos coeur poitrine gorge
maladie maladies traitement traitements symptome symptomes cause causes prevention prevenir eviter
medicament medicaments medecin hopital urgence urgences secours aide
diabete asthme grippe rhume angine cancer tension depuis hier aujourd demain jours
""".split())

EN_WORDS = frozenset("""
the a an this that these those my your his her its our their and or but because if
is are was were am be been being have has had do does did can could should would will shall may might must
i you he she it we they me him us them
not no never nothing without with for in on at by from to of into about over under
what which who whom whose how why when where much many
hello hi hey thanks thank please yes good morning evening night give information general ideas
fever cough pain pains headache stomach throat back heart chest
disease diseases illness treatment treatments symptom symptoms cause causes prevention prevent avoid
medicine medicines medication medications doctor hospital emergency help
diabetes asthma flu cold cancer pressure since yesterday today tomorrow days
""".split())

_FR_ACCENTS = re.compile(r"[àâçéèêëîïôûùüÿœæ]")
_FR_ELISION = re.compile(r"\b(?:j|l|d|qu|c|n|s|m|t|jusqu|lorsqu|puisqu)['’]\w", re.IGNORECASE)
_EN_CONTRACTION = re.compile(r"\w(?:n['’]t|['’](?:s|ll|re|ve|d)|['’]m)\b", re.IGNORECASE)


_lingua_detector = None
_lingua_tried = False


def _lingua_detect(text: str) -> str:
    """Fallback detector; returns "unknown" when Lingua is missing or unsure."""
    global _lingua_detector, _lingua_tried
    if not _lingua_tried:
        _lingua_tried = True
        try:
            from lingua import Language, LanguageDetectorBuilder

            _lingua_detector = (
                LanguageDetectorBuilder.from_languages(
                    Language.FRENCH, Language.ENGLISH, Language.ARABIC
                ).build(),
                {Language.FRENCH: "fr", Language.ENGLISH: "en", Language.ARABIC: "ar"},
            )
        except Exception:  # package not installed or failed to load
            _lingua_detector = None
    if _lingua_detector is None:
        return UNKNOWN
    detector, mapping = _lingua_detector
    return mapping.get(detector.detect_language_of(text), UNKNOWN)


def _strip_accents(word: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn"
    )


def _is_arabic(ch: str) -> bool:
    cp = ord(ch)
    return (0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F
            or 0x08A0 <= cp <= 0x08FF or 0xFB50 <= cp <= 0xFDFF
            or 0xFE70 <= cp <= 0xFEFF)


def detect_language_details(text: str) -> dict:
    """Return {"language", "mixed", "scores", "method"}; language is fr, en, ar or "unknown".

    "mixed" is True when both Arabic and Latin letters make up >= 20% of the letters;
    the dominant script then decides the language.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    ar = sum(1 for c in text if c.isalpha() and _is_arabic(c))
    latin = sum(1 for c in text if c.isalpha() and not _is_arabic(c))
    total = ar + latin
    if total == 0:
        return {"language": UNKNOWN, "mixed": False, "scores": {}}

    ar_share = ar / total
    mixed = 0.2 <= ar_share <= 0.8
    if ar_share >= 0.5:
        return {"language": "ar", "mixed": mixed, "scores": {"ar": ar, "latin": latin}}

    lowered = text.lower()
    fr = en = 0.0
    for tok in _TOKEN.findall(lowered):
        plain = _strip_accents(tok)
        if plain in FR_WORDS or tok in FR_WORDS:
            fr += 1
        if plain in EN_WORDS and plain not in FR_WORDS:
            en += 1
    fr += 2 * len(_FR_ELISION.findall(text))
    fr += 1.5 * min(len(_FR_ACCENTS.findall(lowered)), 2)
    en += 2 * len(_EN_CONTRACTION.findall(text))

    scores = {"fr": fr, "en": en, "latin": latin}
    if fr == en:
        fallback = _lingua_detect(text)
        return {"language": fallback, "mixed": mixed, "scores": scores,
                "method": "lingua" if fallback != UNKNOWN else "none"}
    return {"language": "fr" if fr > en else "en", "mixed": mixed, "scores": scores,
            "method": "rules"}


def detect_language(text: str) -> str:
    """Return "fr", "en", "ar" or "unknown"."""
    return detect_language_details(text)["language"]
