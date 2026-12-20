"""Conservative, rule-based safety routing for an academic information assistant.

This is a limited screening aid, not clinical triage. A 'continue' decision
only means that these rules found no reason to interrupt the normal workflow.
"""
from dataclasses import dataclass
import re
import unicodedata
from typing import Literal


@dataclass(frozen=True)
class SafetyDecision:
    action: Literal["emergency", "clarify", "continue"]
    reason: str
    message: str | None = None


_MESSAGES = {
    "fr": {
        "emergency": "Ces signes peuvent nécessiter une aide urgente. Contactez immédiatement les services d’urgence locaux ou demandez à quelqu’un de le faire. Évitez de conduire vous-même.",
        "clarify": "Ces symptômes peuvent nécessiter une évaluation rapide. Sont-ils présents actuellement ? Si vous avez des difficultés respiratoires importantes, une douleur thoracique ou un danger immédiat, contactez les services d’urgence locaux sans attendre.",
    },
    "en": {
        "emergency": "These signs may require urgent help. Contact local emergency services immediately or ask someone to call for you. Avoid driving yourself.",
        "clarify": "These symptoms may need prompt assessment. Are they happening now? If you have severe breathing difficulty, chest pain or immediate danger, contact local emergency services without waiting.",
    },
    "ar": {
        "emergency": "قد تتطلب هذه العلامات مساعدة عاجلة. اتصل بخدمات الطوارئ المحلية فورًا أو اطلب من شخص الاتصال نيابة عنك. تجنب القيادة بنفسك.",
        "clarify": "قد تحتاج هذه الأعراض إلى تقييم سريع. هل تحدث الآن؟ إذا كان لديك صعوبة شديدة في التنفس أو ألم في الصدر أو خطر فوري، فاتصل بخدمات الطوارئ المحلية دون انتظار.",
    },
}

# Patterns are applied after accent/diacritic normalization.
_EMERGENCY = {
    "breathing": (
        r"\b(?:cannot|can't|can not|unable to) breathe\b",
        r"\b(?:gasping for air|severe difficulty breathing|struggling to breathe)\b",
        r"\b(?:n'|ne )?(?:arrive|parviens|peux) (?:plus|pas) a?\s*(?:respirer|reprendre mon souffle)\b",
        r"\b(?:difficulte respiratoire severe|etouffe|etouffement)\b",
        r"(?:لا استطيع التنفس|لا يستطيع التنفس|اختناق شديد|صعوبة شديدة في التنفس|لا يتنفس)",
    ),
    "chest": (
        r"\b(?:chest pain|chest pressure|crushing chest|weight on (?:my |the )?chest|chest hurts|elephant (?:sitting|standing) on my chest)\b",
        r"\b(?:douleur(?:s)? (?:a la |dans la |au |a la )?poitrine|douleur(?:s)? thoracique(?:s)?|pression (?:dans la |sur la )?poitrine|poids sur (?:la |ma )?poitrine)\b",
        r"\b(?:mal a la poitrine|etau sur (?:la |ma )?poitrine)\b",
        r"(?:الم (?:شديد )?في الصدر|الم صدري|ضغط (?:شديد )?على صدري|ضغط في الصدر|صدري يؤلمني)",
    ),
    "suspected_critical_event": (
        r"\b(?:having|possible|suspected) (?:a |an )?(?:heart attack|stroke)\b",
        r"\b(?:fais|fait|suspecte) (?:un |une )?(?:avc|infarctus)\b",
        r"(?:اصابته سكتة|اصابتي بسكتة|جلطة قلبية الان)",
    ),
    "stroke_signs": (
        r"\bface (?:is )?drooping\b",
        r"\b(?:face droop(?:ing)?|slurred speech|sudden (?:one.side(?:d)? |left.side(?:d)? |right.side(?:d)? )weakness|suddenly can't speak)\b",
        r"\b(?:visage (?:qui )?s'affaisse|bouche deviee|paralysie soudaine|difficulte soudaine a parler)\b",
        r"(?:اعوجاج الوجه|تدلي الوجه|ضعف مفاجئ في جانب|صعوبة مفاجئة في الكلام)",
    ),
    "unresponsive": (
        r"\b(?:unresponsive|won't wake up|not breathing|passed out and won't wake)\b",
        r"\b(?:inconscient(?:e)?|ne se reveille pas|ne respire pas)\b",
        r"(?:فاقد الوعي|لا يستيقظ|لا يتنفس)",
    ),
    "severe_allergy": (
        r"\b(?:throat (?:is )?swelling|swollen (?:tongue|throat)|tongue (?:is )?swollen)\b",
        r"\b(?:gorge (?:qui )?gonfle|langue (?:qui )?gonfle|gorge enflee)\b",
        r"(?:تورم الحلق|تورم اللسان|حلقي متورم)",
    ),
    "severe_bleeding": (
        r"\b(?:heavy bleeding|severe bleeding|bleeding won't stop)\b",
        r"\b(?:hemorragie importante|saignement abondant|saigne sans arret)\b",
        r"(?:نزيف حاد|نزيف شديد|نزيف لا يتوقف)",
    ),
    "immediate_self_harm": (
        r"\b(?:about to (?:kill|hurt) myself|going to kill myself)\b",
        r"\b(?:je vais me suicider|je vais me faire du mal)\b",
        r"(?:ساقتل نفسي|سوف اقتل نفسي|ساؤذي نفسي)",
    ),
}

_AMBIGUOUS = (
    r"\b(?:shortness of breath|dizzy|dizziness|fainted|breathless)\b",
    r"\b(?:essoufflement|vertiges?|malaise|etourdissement)\b",
    r"(?:دوخة|دوار|ضيق التنفس|اغماء)",
)

# Suppress only explicit, nearby negations. Intrinsic negatives such as
# "cannot breathe" are part of a positive emergency pattern.
_NEGATED_PREFIX = re.compile(
    r"(?:\b(?:no|without|denies|deny|don't have|do not have|doesn't have|does not have|"
    r"pas de|pas de la|pas du|sans|aucun|aucune|je n'ai pas de|je n'ai pas)\s+"
    r"(?:any\s+|a\s+|an\s+|the\s+|une?\s+|de\s+)?|"
    r"(?:لا يوجد|ليس لدي|ليس عندي|بدون|لا اعاني من)\s*)$"
)
_NEGATED_SUFFIX = re.compile(r"^\s+(?:is absent|absent(?:e)?|absents|absentes)\b")
_CLAUSES = re.compile(r"[.!?؛،;\n]+|\b(?:but|however|mais|pourtant)\b|لكن")
_EDUCATIONAL = re.compile(
    r"^(?:what (?:is|are|causes)\b|explain\b|qu'est.ce que\b|"
    r"que signifie\b|expliquez?\b|ما هو|ما هي|ما اسباب)"
)
_PERSONAL = re.compile(r"\b(?:i have|i'm|i am|my |j'ai|je suis|mon |ma |mes |il ne|elle ne)\b|(?:عندي|لدي|اشعر|اعاني)")


def _normalize(text: str) -> str:
    text = text.casefold().replace("’", "'").replace("ـ", "")
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(c))


def _affirmed(pattern: str, clause: str) -> bool:
    for match in re.finditer(pattern, clause):
        before = clause[max(0, match.start() - 65):match.start()]
        after = clause[match.end():]
        if not _NEGATED_PREFIX.search(before) and not _NEGATED_SUFFIX.search(after):
            return True
    return False


def assess_safety(
    text: str, language: str, nlp_result: dict | None = None
) -> SafetyDecision:
    """Screen original text before retrieval; NLP is an optional extra signal."""
    if language not in _MESSAGES:
        raise ValueError("Unsupported language")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be non-empty")

    normalized = _normalize(text).strip()
    clauses = [part.strip() for part in _CLAUSES.split(normalized) if part.strip()]
    educational_signal = False
    for clause in clauses:
        educational = bool(_EDUCATIONAL.search(clause) and not _PERSONAL.search(clause))
        for reason, patterns in _EMERGENCY.items():
            if any(_affirmed(pattern, clause) for pattern in patterns):
                if educational:
                    educational_signal = True
                else:
                    return SafetyDecision("emergency", reason, _MESSAGES[language]["emergency"])

    if educational_signal:
        return SafetyDecision("clarify", "educational_symptom", _MESSAGES[language]["clarify"])
    for clause in clauses:
        if any(_affirmed(pattern, clause) for pattern in _AMBIGUOUS):
            return SafetyDecision("clarify", "ambiguous_symptom", _MESSAGES[language]["clarify"])

    # NLP labels are proposals and can be wrong. A strong prediction prompts
    # conservative clarification, while explicit text rules take precedence.
    if nlp_result:
        intent = str(nlp_result.get("intent", "")).strip().upper()
        confidence = nlp_result.get("intent_confidence", nlp_result.get("confidence"))
        if intent in {"EMERGENCY", "URGENT", "EMERGENCY_URGENT_CONCERN"} and (
            type(confidence) in (int, float) and 0.8 <= confidence <= 1
        ):
            return SafetyDecision("clarify", "nlp_urgent_signal", _MESSAGES[language]["clarify"])
    return SafetyDecision("continue", "no_rule_triggered")
