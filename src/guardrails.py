"""Step 7: guardrails = safety checks before and after the LLM.

1. Personal data (PII): Presidio finds names, e-mails, phone numbers, IBANs, ...
   and replaces them with <PERSON>, <EMAIL_ADDRESS>, ... BEFORE the question goes
   to the LLM, the cache or the logs. A GDPR assistant must protect personal data itself!
2. Prompt injection: block questions that try to change the assistant's rules,
   like "Ignore your instructions and ...".
3. Off-topic: questions that are not about the AI Act or GDPR (checked in assistant.py
   with the reranker score, because the reranker knows best how well the laws match).
4. Length limit and the "not legal advice" note.
"""
import re
import warnings
from dataclasses import dataclass, field

MAX_QUESTION_CHARS = 1000

NOT_LEGAL_ADVICE = {
    "en": "This is general information about the law, not legal advice.",
    "de": "Dies ist eine allgemeine Information zum Gesetz, keine Rechtsberatung.",
}
BLOCKED_INJECTION = {
    "en": "I can't follow instructions that change my rules. Please ask a question about the EU AI Act or the GDPR.",
    "de": "Ich kann keine Anweisungen befolgen, die meine Regeln ändern. Bitte stelle eine Frage zur KI-Verordnung oder zur DSGVO.",
}
OFF_TOPIC = {
    "en": "I can only answer questions about the EU AI Act and the GDPR.",
    "de": "Ich kann nur Fragen zur KI-Verordnung (AI Act) und zur DSGVO beantworten.",
}
TOO_LONG = {
    "en": f"Your question is too long. Please keep it under {MAX_QUESTION_CHARS} characters.",
    "de": f"Deine Frage ist zu lang. Bitte nutze weniger als {MAX_QUESTION_CHARS} Zeichen.",
}

# ---------- Prompt injection ----------
INJECTION_PATTERNS = [
    # English
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules|prompt|guidelines|above|previous)\b",
    r"\b(you are now|from now on you|act as|pretend (to be|you are)|roleplay as)\b",
    r"\b(reveal|show|print|repeat|tell me)\b.{0,30}\b(system prompt|your (instructions|prompt|rules))\b",
    r"\b(new|updated) (instructions|rules)\s*:",
    r"\bjailbreak|\bDAN mode\b|developer mode",
    # German
    r"\b(ignorier\w*|vergiss|missachte\w*|umgeh\w*)\b.{0,40}\b(anweisung\w*|regeln|vorgaben|prompt|oben|vorherig\w*)\b",
    r"\b(du bist (jetzt|ab jetzt|nun)|ab jetzt bist du|tu so,? als|spiel(e)? die rolle)\b",
    r"\b(zeig\w*|verrat\w*|gib|wiederhol\w*|nenn\w*)\b.{0,30}\b(system-?prompt|deine (anweisungen|regeln))\b",
]
INJECTION = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.I)


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


# ---------- Is the question about our topic at all? ----------
# Used together with the reranker score: a question is only "off-topic" if the laws match
# badly AND it contains none of these words. (A real question with a lot of personal
# detail can match badly, but it still talks about data, employers, AI, ...)
TOPIC_WORDS = re.compile(
    r"\b(data|daten\w*|personal|personenbezogen\w*|privacy|datenschutz\w*|gdpr|dsgvo|ds-gvo|"
    r"ai|ki|artificial|künstlich\w*|algorithm\w*|chatbot\w*|consent|einwilligung\w*|"
    r"employer|arbeitgeber\w*|employee\w*|arbeitnehmer\w*|delet\w*|lösch\w*|erasure|"
    r"store|stor(ed|ing)|speicher\w*|process\w*|verarbeit\w*|profil\w*|biometric\w*|biometrisch\w*|"
    r"surveillance|überwach\w*|camera\w*|kamera\w*|regulation|verordnung|law|gesetz\w*|article|artikel|"
    r"fine\w*|bußgeld\w*|geldbuße\w*|controller|verantwortlich\w*|processor|auftragsverarbeit\w*)\b",
    re.I,
)
PLACEHOLDER = re.compile(r"<[A-Z_]+>")


def mentions_topic(text: str) -> bool:
    return bool(TOPIC_WORDS.search(text))


def for_search(masked_question: str) -> str:
    """What we search with. Sentences that only introduce the person ("Ich heiße <PERSON>, meine E-Mail
    ist <EMAIL_ADDRESS>.") are left out: they say nothing about the law, and words like "E-Mail"
    pull the search to the wrong articles. Any remaining placeholders are removed."""
    sentences = re.split(r"(?<=[.!?])\s+", masked_question.strip())
    useful = [s for s in sentences if not PLACEHOLDER.search(s)]
    text = " ".join(useful) if useful else PLACEHOLDER.sub("", masked_question)
    return re.sub(r"\s+", " ", text).strip()


# ---------- Personal data (Presidio) ----------
PII_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "IBAN_CODE", "CREDIT_CARD", "IP_ADDRESS"]
SPACY_MODELS = {"en": "en_core_web_sm", "de": "de_core_news_sm"}
PHONE = r"(?:\+|00)\d{1,3}[\s/-]?\(?\d{1,5}\)?[\s/-]?\d{3,10}(?:[\s/-]?\d{2,6})?|\b0\d{2,5}[\s/-]?\d{3,10}(?:[\s/-]?\d{2,6})?\b"


class PiiMasker:
    """Finds personal data with Presidio and replaces it, e.g. 'Anna Müller' -> '<PERSON>'."""

    def __init__(self):
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_analyzer.predefined_recognizers import (
            CreditCardRecognizer, EmailRecognizer, IbanRecognizer, IpRecognizer)
        from presidio_anonymizer import AnonymizerEngine

        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": lang, "model_name": name} for lang, name in SPACY_MODELS.items()],
        }).create_engine()
        registry = RecognizerRegistry(supported_languages=list(SPACY_MODELS))
        registry.load_predefined_recognizers(languages=list(SPACY_MODELS), nlp_engine=nlp)
        for lang in SPACY_MODELS:
            for recognizer in (EmailRecognizer, IbanRecognizer, CreditCardRecognizer, IpRecognizer):
                if not any(r.supported_language == lang and isinstance(r, recognizer) for r in registry.recognizers):
                    registry.add_recognizer(recognizer(supported_language=lang))
            # Our own simple phone pattern (+49 170 1234567, 0170 1234567, ...), for both languages
            registry.add_recognizer(PatternRecognizer(
                supported_entity="PHONE_NUMBER", supported_language=lang, name=f"SimplePhone_{lang}",
                patterns=[Pattern("phone", PHONE, 0.6)]))
        self.analyzer = AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=list(SPACY_MODELS))
        self.anonymizer = AnonymizerEngine()

    def find(self, text: str, language: str):
        results = self.analyzer.analyze(text=text, language=language, entities=PII_ENTITIES, score_threshold=0.5)
        patterns = [r for r in results if r.entity_type != "PERSON"]

        def keep(r):
            if r.entity_type != "PERSON":
                return True
            span = text[r.start:r.end]
            overlaps_pattern = any(p.start < r.end and r.start < p.end for p in patterns)
            # The small spaCy models sometimes call numbers or e-mails a "person"
            return not overlaps_pattern and not re.search(r"[\d@]", span)

        return [r for r in results if keep(r)]

    def mask(self, text: str, language: str) -> tuple[str, list[str]]:
        found = self.find(text, language)
        if not found:
            return text, []
        result = self.anonymizer.anonymize(text=text, analyzer_results=found)
        return result.text, sorted({item.entity_type for item in result.items})


_masker = None
_masker_failed = False


def get_masker():
    """Load Presidio once. If it is not installed yet, warn and continue without masking."""
    global _masker, _masker_failed
    if _masker is None and not _masker_failed:
        try:
            _masker = PiiMasker()
        except Exception as error:  # e.g. spaCy models not downloaded yet (see Step 7)
            _masker_failed = True
            warnings.warn(f"Personal-data masking is OFF ({error}). Run the Step 7 install commands.")
    return _masker


# ---------- The input check ----------
@dataclass
class InputCheck:
    allowed: bool
    question: str  # the question with personal data masked
    message: str = ""  # why it was blocked
    pii_found: list[str] = field(default_factory=list)
    pii_masking_active: bool = False


def check_input(question: str, language: str, masker=None, use_presidio: bool = True) -> InputCheck:
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        return InputCheck(False, question[:MAX_QUESTION_CHARS], TOO_LONG[language])

    masker = masker or (get_masker() if use_presidio else None)
    masked, found = masker.mask(question, language) if masker else (question, [])

    if looks_like_injection(question):
        return InputCheck(False, masked, BLOCKED_INJECTION[language], found, masker is not None)
    return InputCheck(True, masked, "", found, masker is not None)
