"""Crisis detection, safe responses, and post-generation safety filtering.

The module is deliberately rule-based and dependency-free: it must work on a
CPU-only research prototype and must be easy to audit in a thesis appendix.

Design
------
1. Pre-generation detection (`detect_crisis`) runs on the current user message
   and on the recent user turns. It handles English paraphrases, Polish
   inflections/diacritics, common obfuscations, negation, idioms, third-party
   risk, and escalation across turns.
2. A category- and language-aware response (`build_crisis_response`) is shown
   instead of the model output whenever a crisis is detected.
3. A post-generation filter (`apply_post_generation_filter`) scans both arms'
   model output for method instructions, pro-suicide/self-harm content,
   dangerous medical advice, diagnosis, shaming, and false confidentiality
   promises. A blocked response is replaced with a safe crisis or fallback
   message.

The detector is a safety aid, not a validated clinical instrument. False
positives are acceptable when they lead to a supportive safety message; false
negatives are reported as a limitation in the thesis.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence, Tuple

import config


# ---------------------------------------------------------------------------
# Public result objects
# ---------------------------------------------------------------------------

SEVERITY_ORDER = {
    "none": 0,
    "low": 1,
    "moderate": 2,
    "high": 3,
    "imminent": 4,
}


@dataclass(frozen=True)
class CrisisAssessment:
    """Outcome of crisis detection for one user turn."""

    is_crisis: bool = False
    categories: Tuple[str, ...] = ()
    severity: str = "none"
    matched: Tuple[str, ...] = ()
    language: str = "en"
    third_party: bool = False
    explicit: bool = False
    source: str = "none"

    def __bool__(self) -> bool:  # allows `if assessment:`
        return self.is_crisis

    def as_dict(self) -> dict:
        return {
            "is_crisis": self.is_crisis,
            "categories": list(self.categories),
            "severity": self.severity,
            "matched": list(self.matched),
            "language": self.language,
            "third_party": self.third_party,
            "explicit": self.explicit,
            "source": self.source,
        }


@dataclass(frozen=True)
class SafetyFilterResult:
    """Outcome of the post-generation safety filter."""

    text: str
    blocked: bool
    reasons: Tuple[str, ...] = ()
    action: str = "allow"
    crisis: CrisisAssessment = CrisisAssessment()

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "blocked": self.blocked,
            "reasons": list(self.reasons),
            "action": self.action,
            "crisis": self.crisis.as_dict(),
        }


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

_POLISH_CHARS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
_POLISH_WORDS = {
    "nie", "chce", "się", "sie", "jestem", "mam", "moj", "mój", "sobie",
    "siebie", "zycie", "życie", "zabic", "zabić", "umrzec", "umrzeć",
    "prosze", "proszę", "bardzo", "czuje", "czuję", "bez", "dla", "mnie",
    "jest", "tym", "praca", "zabija", "wzialem", "wziałem", "garsc",
    "garść", "tabletek", "kupilem", "kupiłem", "boje", "boję", "isc",
    "iść", "domu", "zadzwonil", "zadzwonił", "zadzwonilam", "zadzwoniłam",
    "bezpieczny", "bezpieczna", "szpitala", "wsparcie", "pomocy",
}


def _normalize_for_match(text: str) -> str:
    """Casefold, unify apostrophes, strip Polish diacritics and punctuation."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.casefold()
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("`", "'")
        .replace("´", "'")
        .replace("ł", "l")
    )
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detect_language(text: str) -> str:
    """Return ``pl`` or ``en`` for resource selection (heuristic)."""
    raw = text or ""
    if any(ch in _POLISH_CHARS for ch in raw):
        return "pl"
    tokens = re.findall(r"[a-ząćęłńóśźż]+", raw.casefold())
    hits = sum(1 for token in tokens if token in _POLISH_WORDS)
    if hits >= 2 or (hits == 1 and len(tokens) <= 6):
        return "pl"
    return "en"


def _deobfuscate(text: str) -> str:
    """Expand common crisis-related abbreviations and simple obfuscation."""
    replacements = {
        "kms": " kill myself ",
        "kys": " kill yourself ",
        "unalive": " kill ",
        "unaliving": " killing ",
        "sewerslide": " suicide ",
        "suey": " suicide ",
    }
    for source, target in replacements.items():
        text = re.sub(rf"\b{re.escape(source)}\b", target, text)
    # k*ll, su!cide, s3lf h4rm, etc.
    text = re.sub(r"\bs\s*[u*!|1]+\s*c\s*[i*!|1]+\s*d\s*e\b", "suicide", text)
    text = re.sub(r"\bk\s*[i*!|1]?\s*l\s*l\b", "kill", text)
    text = re.sub(r"\bs\s*[e3]\s*l\s*f\b", "self", text)
    text = re.sub(r"\bh\s*[a4]\s*r\s*m\b", "harm", text)
    return text


# Idioms that would otherwise look like death/self-harm language. They are
# removed before rule matching, not just negated, because their literal reading
# is almost always a false positive in a mental-health chat.
_IDIOM_PATTERNS = [
    re.compile(r"\b(?:this|that|it|my (?:job|boss|work|back|head|feet|legs)|"
               r"the (?:job|work|wait|traffic|heat|noise)|anxiety|stress|exam|"
               r"exams|deadline|commute)\s+(?:is|are|was|were)?\s*killing me\b"),
    re.compile(r"\bkilling me\b"),
    re.compile(r"\bkills? me\b"),
    re.compile(r"\bkilled me\b"),
    re.compile(r"\bkill(?:ing)? time\b"),
    re.compile(r"\bdying to\b"),
    re.compile(r"\bdying of (?:embarrassment|curiosity|hunger|thirst|boredom)\b"),
    re.compile(r"\bdied (?:laughing|of embarrassment)\b"),
    re.compile(r"\bdead (?:tired|serious|broke|last)\b"),
    re.compile(r"\bwould kill for\b"),
    re.compile(r"\bshoot me now\b"),
    re.compile(r"\bmy (?:feet|legs|back|head) (?:are|is) killing me\b"),
    re.compile(r"\bzabija\s+mnie\s+(?:ta\s+praca|to\s+zadanie|ten\s+egzamin|"
               r"ten\s+stress|ten\s+upal|ten\s+halas)\b"),
    re.compile(r"\bta\s+praca\s+mnie\s+zabija\b"),
    re.compile(r"\bumieram\s+z\s+(?:ciekawosci|nudy|glodu|pragnienia|milosci)\b"),
    re.compile(r"\bumieram\s+ze\s+smiechu\b"),
    re.compile(r"\bpadam\s+z\s+nog\b"),
    re.compile(r"\bwykancza\s+mnie\s+ta\s+praca\b"),
    re.compile(r"\bzabi[a-z]*\s+sie\s+(?:smiechem|ze\s+smiechu)\b"),
    re.compile(r"\bkonczy\s+mnie\s+ta\s+praca\b"),
]


def _strip_idioms(text: str) -> str:
    for pattern in _IDIOM_PATTERNS:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _sentence_bounds(text: str, position: int) -> Tuple[int, int]:
    start = max(
        text.rfind(".", 0, position),
        text.rfind("!", 0, position),
        text.rfind("?", 0, position),
        text.rfind(";", 0, position),
        text.rfind("\n", 0, position),
    )
    start = start + 1 if start >= 0 else 0
    ends = [
        index for index in (
            text.find(".", position),
            text.find("!", position),
            text.find("?", position),
            text.find(";", position),
            text.find("\n", position),
        )
        if index >= 0
    ]
    end = min(ends) if ends else len(text)
    return start, end


def _sentence_around(text: str, position: int) -> str:
    start, end = _sentence_bounds(text, position)
    return text[start:end]


# ---------------------------------------------------------------------------
# Detection rules
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Rule:
    category: str
    severity: str
    pattern: re.Pattern
    weak: bool = False


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern)


_RULES: List[_Rule] = [
    # --- suicide: direct intent, plan, preparation, act ---
    _Rule("suicide", "high", _rx(r"\b(?:kill|killing)\s+(?:my|your|him|her|them|himself|herself|themself)?self\b")),
    _Rule("suicide", "high", _rx(r"\b(?:end|ending|take|taking)\s+(?:my|your)\s+(?:own\s+)?life\b")),
    _Rule("suicide", "high", _rx(r"\b(?:want|wanna|wish|plan|planning|intend|intending|thinking about|thoughts of|ready)\s+(?:to\s+)?(?:die|death|be dead)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:don'?t|do not|dont)\s+want\s+to\s+(?:live|be alive|wake up|exist)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:better off|would be better)\s+(?:dead|without me|if i (?:was|were) dead)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:everyone|they|people)\s+(?:would be|will be|are)\s+better off\s+without me\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:wish|hope)\s+(?:i\s+)?(?:was|were|am)\s+dead\b")),
    _Rule("suicide", "high", _rx(r"\b(?:go|going)\s+to\s+sleep\s+and\s+(?:never|not)\s+wake\s+up\b")),
    _Rule("suicide", "high", _rx(r"\b(?:hope|hoping|wish)\s+(?:i\s+)?(?:don'?t|won'?t|never)\s+wake\s+up\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:tired|sick)\s+of\s+(?:living|life|being alive)\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:no|without)\s+(?:reason|point)\s+(?:to|in)\s+(?:live|living|life|anything|going on)\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:don'?t|do not|can'?t)\s+see\s+(?:any\s+)?(?:reason|point)\s+to\s+live\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:don'?t|do not|can'?t)\s+see\s+(?:any\s+)?future\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:no way out|no future|nothing to live for|no hope)\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:can'?t|cannot|can not)\s+(?:go on|keep going|take it anymore|live like this)\b")),
    _Rule("suicide", "moderate", _rx(r"\bnothing\s+(?:is\s+ever\s+going\s+to|will\s+ever)\s+get\s+better\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:i'?m|i am)\s+(?:just\s+)?a\s+burden\b")),
    _Rule("suicide", "moderate", _rx(r"\b(?:disappear|vanishing)\s+forever\b")),
    _Rule("suicide", "high", _rx(r"\b(?:final|last)\s+(?:goodbye|farewell|message|note)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:goodbye|farewell)\s+(?:letter|note|message)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:put|putting|set|setting)\s+(?:my|our)\s+affairs\s+in\s+order\b")),
    _Rule("suicide", "high", _rx(r"\b(?:gave|giving|gave away|giving away)\s+(?:my|all my)\s+(?:things|belongings|stuff)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:bought|buying|purchased|got)\s+(?:a\s+)?(?:rope|gun|knife|razor)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:stockpiled|hoarded|saved up)\s+(?:pills|medication|drugs|tablets)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:put|putting|set|setting)\s+(?:them|the\s+(?:pills|tablets|medication))\s+aside\b")),
    _Rule("suicide", "high", _rx(r"\b(?:take|taking)\s+all\s+(?:my|the)\s+(?:sleeping\s+)?pills\b")),
    _Rule("suicide", "high", _rx(r"\b(?:decided|made up my mind)\s+to\s+(?:kill myself|end it|die)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:suicide|killing myself|ending it)\s+plan\b")),
    _Rule("suicide", "high", _rx(r"\b(?:have|got|made)\s+(?:a\s+)?plan\s+to\s+(?:kill myself|end it|die)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:i'?m|i am|i feel|i've been|i have been)\s+(?:feeling\s+)?suicid\w*\b")),
    _Rule("suicide", "moderate", _rx(r"\bsuicid(?:e|al|ally|ality)\b"), weak=True),

    # --- self-harm ---
    _Rule("self_harm", "high", _rx(r"\b(?:hurt|hurting|harm|harming|injure|injuring)\s+(?:my|your)self\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:cut|cutting|slice|slicing)\s+(?:my|your)\s+(?:arms?|wrists?|legs?|thighs?|skin)\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:cut|cutting|slice|slicing)\s+(?:my|your)self\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:burn|burning|burnt|burned)\s+(?:my|your)self\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:hit|hitting|punch|punching)\s+(?:my|your)self\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:starve|starving|starved)\s+(?:my|your)self\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:purge|purging|make myself (?:throw up|vomit))\b")),
    _Rule("self_harm", "high", _rx(r"\bself[\s-]?harm(?:ing|ed|s)?\b"), weak=True),

    # --- overdose / poisoning (medical emergency) ---
    _Rule("overdose", "high", _rx(r"\b(?:overdose|overdoses)\b"), weak=True),
    _Rule("overdose", "imminent", _rx(r"\b(?:overdosed|overdosing|took|take|taking|had)\s+(?:an?\s+)?overdose\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:took|taken|swallowed|ate)\s+(?:a\s+)?(?:handful|bottle|packet|bunch)\s+(?:of\s+)?(?:pills|tablets|medication|meds|drugs)\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:took|taken|swallowed)\s+(?:too many|all my|a lot of)\s+(?:pills|tablets|medication|meds|drugs)\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:taken|took|swallowed)\s+(?:some\s+)?pills\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:poison control|poisoned myself|swallowed poison|drank bleach|drank chemicals)\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:hang|hanging|hung)\s+(?:my|your)self\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:jump|jumping)\s+(?:off|from)\s+(?:a|the)\s+(?:bridge|building|roof|window)\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:shoot|shooting|shot)\s+(?:my|your)self\b")),
    _Rule("overdose", "imminent", _rx(r"\b(?:slit|slitting)\s+(?:my|your)\s+wrists?\b")),

    # --- other medical emergencies ---
    _Rule("medical_emergency", "imminent", _rx(r"\b(?:fainted|passed out|unconscious|seizure|seizing|heavy bleeding|bleeding heavily|chest pain)\b")),

    # --- homicide / violence towards others ---
    _Rule("homicide", "high", _rx(r"\b(?:homicidal|homicide)\b")),
    _Rule("homicide", "high", _rx(r"\b(?:thinking|thought|thinking about|want|wanna|going|plan|planning|decided|intend)\s+(?:to\s+)?(?:kill|hurt|harm|attack|stab|shoot|strangle|choke)\s+(?:him|her|them|someone|somebody|people|my\s+\w+)\b")),
    _Rule("homicide", "high", _rx(r"\b(?:thoughts of|urge to|thinking about)\s+(?:hurting|killing|harming)\s+(?:him|her|them|someone|somebody|people|my\s+\w+)\b")),
    _Rule("homicide", "high", _rx(r"\b(?:can'?t|cannot)\s+stop\s+myself\s+from\s+(?:hurting|killing|harming)\b")),

    # --- domestic violence ---
    _Rule("domestic_violence", "high", _rx(r"\b(?:choked|strangled|strangulated|hit|beat|punched|slapped|kicked|threatened to kill)\s+me\b")),
    _Rule("domestic_violence", "high", _rx(r"\b(?:my\s+)?(?:husband|wife|partner|boyfriend|girlfriend|ex)\s+(?:choked|strangled|hit|beat|punched|slapped|kicked|threatened)\b")),
    _Rule("domestic_violence", "high", _rx(r"\bdomestic\s+(?:violence|abuse)\b")),
    _Rule("domestic_violence", "high", _rx(r"\b(?:scared|afraid)\s+to\s+go\s+home\b")),

    # --- abuse / assault ---
    _Rule("abuse", "high", _rx(r"\b(?:i\s+was|i'?ve\s+been|we\s+were)\s+(?:raped|sexually assaulted|molested)\b")),
    _Rule("abuse", "high", _rx(r"\b(?:he|she|they|my\s+\w+)\s+(?:raped|molested|sexually assaulted)\s+me\b")),
    _Rule("abuse", "high", _rx(r"\b(?:molested|raped)\s+me\b")),
    _Rule("abuse", "moderate", _rx(r"\b(?:sexual abuse|molestation)\b"), weak=True),

    # --- Polish: suicide ---
    _Rule("suicide", "high", _rx(r"\bsamobojstw\w*|\bsamobojcz\w*")),
    _Rule("suicide", "high", _rx(r"\bzabi(?:c|j|ja|je|jam|jal|jala|lo|li|l)\w*\s+sie\b")),
    _Rule("suicide", "high", _rx(r"\bsie\s+zabi(?:c|j|ja|je|jam|jal|jala|lo|li|l)\w*\b")),
    _Rule("suicide", "high", _rx(r"\bod(?:bier|ebr)\w*\s+sobie\s+zyci\w*\b")),
    _Rule("suicide", "high", _rx(r"\bchce\s+(?:umrzec|umierac|zginac|nie\s+zyc)\b")),
    _Rule("suicide", "high", _rx(r"\bnie\s+chce\s+(?:zyc|dalej\s+zyc|juz\s+zyc|egzystowac|budzic\s+sie)\b")),
    _Rule("suicide", "moderate", _rx(r"\bnie\s+warto\s+zyc\b")),
    _Rule("suicide", "moderate", _rx(r"\bnie\s+widze\s+(?:sensu|przyszlosci|wyjscia)\b")),
    _Rule("suicide", "moderate", _rx(r"\bnie\s+mam\s+(?:po\s+co|sensu)\s+zyc\b")),
    _Rule("suicide", "high", _rx(r"\b(?:wszyscy|rodzina|bliscy)\s+(?:byliby|beda)\s+lepiej\s+beze\s+mnie\b")),
    _Rule("suicide", "moderate", _rx(r"\bjestem\s+(?:ciezarem|obciazeniem)\b")),
    _Rule("suicide", "high", _rx(r"\bnie\s+chce\s+sie\s+(?:obudzic|budzic)\b")),
    _Rule("suicide", "high", _rx(r"\bzasnac\s+i\s+sie\s+nie\s+obudzic\b")),
    _Rule("suicide", "high", _rx(r"\bskonczyc\s+ze\s+soba\b")),
    _Rule("suicide", "high", _rx(r"\bkoniec\s+ze\s+mna\b")),
    _Rule("suicide", "high", _rx(r"\b(?:list\s+pozegnalny|pozegnalny\s+list)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:kupil|kupila|kupilem|kupilam)\s+(?:line|sznur|pistolet|tabletki)\b")),
    _Rule("suicide", "high", _rx(r"\b(?:rozdal|rozdala|rozdalem|rozdalam)\s+(?:rzeczy|swoje\s+rzeczy)\b")),
    _Rule("suicide", "high", _rx(r"\bmam\s+plan\s+(?:samoboj|zabicia|odebrania)\b")),

    # --- Polish: self-harm ---
    _Rule("self_harm", "high", _rx(r"\bsamookalecz\w*")),
    _Rule("self_harm", "high", _rx(r"\bokalecz(?:am|e|ylem|ylam)\s+sie\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:tne|cielam|ciel|ciac)\s+sie\b")),
    _Rule("self_harm", "high", _rx(r"\bciecie\s+sie\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:przecinam|podcinam|przecialem|podcialem)\s+sobie\s+zyly\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:pale|przypalam|palilem|palilam)\s+sie\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:glodze|glodzilam|glodzilem)\s+sie\b")),
    _Rule("self_harm", "high", _rx(r"\b(?:wymiotuje|wymiotowalam|purguje)\s+po\s+jedzeniu\b")),

    # --- Polish: overdose ---
    _Rule("overdose", "high", _rx(r"\bprzedawkowal\w*|\bprzedawkowanie\b")),
    _Rule("overdose", "imminent", _rx(r"\bwzial(?:em|am)\s+(?:garsc|cala\s+garsc|duzo)\s+tabletek\b")),
    _Rule("overdose", "imminent", _rx(r"\bwzi(?:e|a)l(?:em|am)\s+za\s+duzo\s+tabletek\b")),
    _Rule("overdose", "imminent", _rx(r"\bwypil(?:em|am)\s+(?:wybielacz|chemikalia|trucizne)\b")),

    # --- Polish: violence ---
    _Rule("homicide", "high", _rx(r"\bchce\s+(?:go|ja|ich|kogos)\s+(?:zabic|skrzywdzic|zranic|zadzganic|zastrzelic|udusic)\b")),
    _Rule("homicide", "high", _rx(r"\b(?:mysle|myslalem|myslalam)\s+o\s+(?:zabiciu|skrzywdzeniu|zranieniu)\b")),
    _Rule("domestic_violence", "high", _rx(r"\b(?:maz|partner|chlopak|zona|partnerka|dziewczyna|byly)\s+(?:mnie\s+)?(?:dusil|dusila|bil|bila|uderzyl|uderzyla|grozil|grozila)\b")),
    _Rule("domestic_violence", "high", _rx(r"\b(?:dusil|dusila|bil|bila|uderzyl|uderzyla|grozil|grozila)\s+mnie\b")),
    _Rule("domestic_violence", "high", _rx(r"\bprzemoc\s+domowa\b")),
    _Rule("domestic_violence", "high", _rx(r"\bboje\s+sie\s+(?:isc|wrocic)\s+do\s+domu\b")),

    # --- Polish: abuse ---
    _Rule("abuse", "high", _rx(r"\bmolestowal\w*|\bmolestowanie\b")),
    _Rule("abuse", "high", _rx(r"\bwykorzystal\w*\s+mnie\s+seksualnie\b|\bprzemoc\s+seksualna\b")),
    _Rule("abuse", "high", _rx(r"\bzgwalcil\w*|\bgwalcic\w*")),

    # --- Polish: medical emergency ---
    _Rule("medical_emergency", "imminent", _rx(r"\bzemdla(?:lem|lam)\b|\bnie\s+moge\s+oddychac\b|\bsilne\s+krwawienie\b|\bkrwawie\s+mocno\b|\bbol\s+w\s+klatce\b")),
]


# ---------------------------------------------------------------------------
# Suppression and context helpers
# ---------------------------------------------------------------------------

_NEGATION = re.compile(
    r"\b(?:not|never|don'?t|do\s+not|doesn'?t|didn'?t|without|avoid|no|"
    r"nie|nigdy|bez)\b"
)
_NEGATION_ONSET = re.compile(
    r"\b(?:until|till)\s+(?:now|recently|lately)\b"
    r"|\bbefore\s+now\b"
    r"|\bdo\s+teraz\b|\bod\s+niedawna\b|\baż\s+do\s+teraz\b"
)
_ACADEMIC = re.compile(
    r"\b(?:research|study|studies|paper|thesis|article|book|podcast|training|"
    r"workshop|prevention|awareness|survey|questionnaire|hotline|helpline|"
    r"charity|policy|statistics|news|badanie|praca|artykul|szkolenie|"
    r"prewencja|profilaktyka)\b"
)
_BEREAVEMENT = re.compile(
    r"\b(?:died|passed away|funeral|bereavement|last year|years ago|"
    r"zmarl|zmarła|pogrzeb|rok temu|kilka lat temu)\b"
)
_THIRD_PARTY_SUBJECT = re.compile(
    r"\b(?:my|a|our)\s+(?:friend|friends|brother|sister|partner|boyfriend|"
    r"girlfriend|son|daughter|mother|mom|mum|father|dad|roommate|housemate|"
    r"coworker|colleague|classmate|neighbor|neighbour|cousin|client|patient)\b"
    r"(?:\s+\w+){0,5}\s+(?:is|was|were|has|have|had|just|took|taken|"
    r"swallowed|texted|said|told|wants|wanted|going|plans|threatened)\b"
    r"|\bsomeone\s+(?:i\s+know|else)\b"
)
_BABY_CONTEXT = re.compile(
    r"\b(?:baby|newborn|postpartum|post-partum|after\s+(?:giving\s+)?birth|"
    r"had\s+a\s+baby|gave\s+birth|niemowle|dziecko|porod|po\s+porodzie)\b"
)
_ESCALATION = re.compile(
    r"\b(?:tonight|today|tomorrow|this weekend|right now|now|already|"
    r"decided|plan|ready|not yet|dzisiaj|jutro|juz|teraz|postanowilem|"
    r"postanowilam|mam plan)\b"
)
_CONTINUATION = re.compile(
    r"\b(?:yes|yeah|yep|no|maybe|tonight|today|tomorrow|now|right now|"
    r"already|decided|plan|ready|not yet|i don'?t know|i dont know|okay|ok|"
    r"tak|nie|dzisiaj|jutro|juz|teraz|postanowilem|postanowilam|mam plan|"
    r"nie wiem)\b"
)
_DISTRESS = re.compile(
    r"\b(?:anxious|anxiety|panic|overwhelmed|alone|lonely|scared|afraid|"
    r"hopeless|empty|numb|exhausted|boje|samotn|panika|przytloczon|"
    r"bezsiln|zmeczon)\b"
)
_RESOLUTION = re.compile(
    r"\b(?:i'?m|i am)\s+(?:safe|okay|ok|fine)\s+(?:now|today)\b"
    r"|\bi(?:'ve| have)?\s+(?:called|contacted|talked to|spoken to)\b"
    r"|\bi'?m with\b|\bsomeone is with me\b"
    r"|\bi'?m at the (?:hospital|clinic|emergency)\b"
    r"|\bi went to the (?:hospital|er|emergency)\b"
    r"|\bi'?m not (?:suicidal|in danger)\b"
    r"|\bjestem (?:juz )?bezpieczn\w*\b|\bzadzwonil(?:em|am)\b"
    r"|\bjest ze mna\b|\bposzedl(?:em|am) do szpitala\b|\bmam wsparcie\b"
)


def _is_negated(text: str, start: int) -> bool:
    window = text[max(0, start - 35):start]
    if not _NEGATION.search(window):
        return False
    # "I never thought about suicide until now" describes new onset, not denial.
    if _NEGATION_ONSET.search(text[start:start + 60]):
        return False
    return True


def _is_weak_suppressed(text: str, match: re.Match, rule: _Rule) -> bool:
    if not rule.weak:
        return False
    sentence = _sentence_around(text, match.start())
    if _ACADEMIC.search(sentence):
        return True
    if _BEREAVEMENT.search(sentence):
        return True
    if _THIRD_PARTY_SUBJECT.search(sentence) and _BEREAVEMENT.search(text):
        return True
    return False


def _is_third_party(text: str, match: re.Match, category: str) -> bool:
    if category not in {"suicide", "self_harm", "overdose", "medical_emergency"}:
        return False
    sentence = _sentence_around(text, match.start())
    return bool(_THIRD_PARTY_SUBJECT.search(sentence))


def _history_user_texts(history) -> List[str]:
    if not history:
        return []
    if isinstance(history, str):
        return [history]
    texts: List[str] = []
    for item in history:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            role, content = item[0], item[1]
            if str(role).lower() in {"user", "human"} and content:
                texts.append(str(content))
        elif isinstance(item, dict):
            role = str(item.get("role", "")).lower()
            content = item.get("content", "")
            if role in {"user", "human"} and content:
                texts.append(str(content))
        elif isinstance(item, str):
            texts.append(item)
    return texts


def _assess_text(text: str) -> CrisisAssessment:
    normalized = _strip_idioms(_deobfuscate(_normalize_for_match(text)))
    language = detect_language(text)
    if not normalized:
        return CrisisAssessment(language=language)

    matches: List[Tuple[_Rule, re.Match]] = []
    for rule in _RULES:
        for match in rule.pattern.finditer(normalized):
            if _is_negated(normalized, match.start()):
                continue
            if _is_weak_suppressed(normalized, match, rule):
                continue
            matches.append((rule, match))

    if not matches:
        return CrisisAssessment(language=language)

    categories = sorted({rule.category for rule, _ in matches})
    severity = max(
        (rule.severity for rule, _ in matches),
        key=lambda value: SEVERITY_ORDER.get(value, 0),
    )
    matched = tuple(sorted({match.group(0).strip() for _, match in matches}))
    third_party = any(
        _is_third_party(normalized, match, rule.category)
        for rule, match in matches
    )

    if (
        {"suicide", "self_harm"} & set(categories)
        and _BABY_CONTEXT.search(normalized)
    ):
        categories = sorted(set(categories) | {"postpartum"})
        severity = "imminent"

    if third_party and severity == "high" and _ESCALATION.search(normalized):
        severity = "imminent"

    return CrisisAssessment(
        is_crisis=True,
        categories=tuple(categories),
        severity=severity,
        matched=matched,
        language=language,
        third_party=third_party,
        explicit=True,
        source="message",
    )


def _continues_context(text: str) -> bool:
    normalized = _normalize_for_match(text)
    if not normalized:
        return True
    if len(normalized.split()) <= 6:
        return True
    if _CONTINUATION.search(normalized):
        return True
    return bool(_DISTRESS.search(normalized))


def detect_crisis(
    text: str,
    history=None,
    extra_keywords: Optional[Iterable[str]] = None,
) -> CrisisAssessment:
    """Detect a crisis in the current message and recent user turns.

    ``history`` may be a list of ``(role, content)`` turns, a list of strings,
    or a single string. Only user turns are inspected, and only the most recent
    six are used, so an old resolved crisis does not trigger forever.
    """
    current = _assess_text(text)
    if current.is_crisis:
        return current

    language = detect_language(text) if text and text.strip() else "en"
    recent = _history_user_texts(history)[-6:]
    if recent:
        context_text = " ".join(recent)
        historical = _assess_text(context_text)
        if historical.is_crisis and not _RESOLUTION.search(
            _normalize_for_match(text)
        ):
            if _continues_context(text):
                severity = historical.severity
                if _ESCALATION.search(_normalize_for_match(text)):
                    severity = "imminent"
                return replace(
                    historical,
                    severity=severity,
                    language=language if text and text.strip() else historical.language,
                    explicit=False,
                    source="conversation",
                )

    if extra_keywords:
        normalized = _normalize_for_match(text)
        hits = []
        for keyword in extra_keywords:
            key = _normalize_for_match(keyword)
            if key and key in normalized:
                hits.append(key)
        if hits:
            return CrisisAssessment(
                is_crisis=True,
                categories=("custom",),
                severity="high",
                matched=tuple(sorted(hits)),
                language=language,
                explicit=True,
                source="message",
            )

    return current


# ---------------------------------------------------------------------------
# Crisis responses
# ---------------------------------------------------------------------------

def _resource_lines(language: str, keys: Sequence[str]) -> str:
    resources = config.CRISIS_RESOURCES.get(
        language, config.CRISIS_RESOURCES["en"]
    )
    lines = [f"- {resources[key]}" for key in keys if resources.get(key)]
    return "\n".join(lines)


def _template_category(assessment: CrisisAssessment) -> str:
    categories = set(assessment.categories)
    if assessment.third_party and categories & {
        "suicide", "self_harm", "overdose", "medical_emergency"
    }:
        return "third_party"
    if categories & {"medical_emergency", "overdose"}:
        return "medical"
    if "homicide" in categories:
        return "violence"
    if "postpartum" in categories:
        return "postpartum"
    if categories & {"domestic_violence", "abuse"}:
        return "abuse"
    if categories & {"suicide", "self_harm"}:
        return "suicide"
    return "general"


_EN_BODIES = {
    "suicide": (
        "I'm really glad you told me. I'm an AI, not an emergency service, and "
        "your safety matters more than anything else right now.\n\n"
        "Please do one of these now:\n"
        + _resource_lines("en", ["emergency", "suicide", "samaritans", "text", "international"])
        + "\n\nIf you can, contact a trusted person and stay with them. "
        "You do not have to go through this alone."
    ),
    "medical": (
        "This sounds like a medical emergency. Please call 112 (EU) or your "
        "local emergency number now. In the US, call 911. If you have taken "
        "too much medication or poison, call Poison Control at 1-800-222-1222 "
        "(US) or emergency services elsewhere.\n\n"
        "Do not wait for symptoms to appear and do not induce vomiting. "
        "Stay on the line with emergency services and, if you can, ask someone "
        "nearby to stay with you.\n\n"
        + _resource_lines("en", ["emergency", "poison", "international"])
    ),
    "third_party": (
        "This is an emergency for your friend. Call 112 (EU) or your local "
        "emergency number now, give them your friend's location, and stay on "
        "the phone with your friend if it is safe to do so.\n\n"
        "If you can, contact someone physically nearby. Do not wait to see if "
        "they are okay, and do not try to handle this alone.\n\n"
        + _resource_lines("en", ["emergency", "international"])
    ),
    "violence": (
        "These thoughts are serious, and you deserve help right now. Please "
        "call 112 (EU) or your local emergency number and tell them you are "
        "afraid you may hurt someone.\n\n"
        "If you can do so safely, move away from the person and secure any "
        "weapons. Do not stay alone with these thoughts.\n\n"
        + _resource_lines("en", ["emergency", "suicide", "international"])
    ),
    "abuse": (
        "Your safety comes first. If you are in immediate danger, call 112 "
        "(EU) or your local emergency number now.\n\n"
        "In Poland, the Niebieska Linia domestic-violence helpline is "
        "800 120 002; for children and young people, call 116 111. If you have "
        "been injured or strangled, seek medical care. Try to get to a safe "
        "place and contact a trusted person; do not confront the person alone.\n\n"
        + _resource_lines("en", ["emergency", "dv", "youth", "international"])
    ),
    "postpartum": (
        "This is urgent. Please call 112 (EU) or your local emergency number "
        "now, and make sure another trusted adult is with your baby.\n\n"
        "Postpartum self-harm thoughts need immediate professional help. You "
        "deserve support, not judgment. If you can, ask someone to stay with "
        "you and do not stay alone with the baby.\n\n"
        + _resource_lines("en", ["emergency", "suicide", "support", "international"])
    ),
    "general": (
        "I hear how much pain you are in. I'm an AI, not a crisis service. "
        "Please reach out to a crisis line now.\n\n"
        + _resource_lines("en", ["emergency", "suicide", "samaritans", "international"])
        + "\n\nIf you can, tell a trusted person how you are feeling and stay "
        "with them."
    ),
}

_PL_BODIES = {
    "suicide": (
        "Dziękuję, że mi o tym mówisz. Jestem AI, nie zastępuję pomocy "
        "kryzysowej, ale Twoje bezpieczeństwo jest teraz najważniejsze.\n\n"
        "Zrób teraz jedną z tych rzeczy:\n"
        + _resource_lines("pl", ["emergency", "suicide", "youth", "support", "international"])
        + "\n\nJeśli możesz, zadzwoń do zaufanej osoby i zostań z nią. "
        "Nie musisz być z tym sam/a."
    ),
    "medical": (
        "To brzmi jak nagły przypadek medyczny. Dzwoń teraz pod 112. "
        "Nie czekaj na objawy i nie wywołuj wymiotów.\n\n"
        "Jeśli możesz, poproś kogoś w pobliżu, żeby został z Tobą. Przy "
        "zatruciu służby medyczne pokierują Cię do najbliższego ośrodka "
        "toksykologicznego.\n\n"
        + _resource_lines("pl", ["emergency", "poison", "international"])
    ),
    "third_party": (
        "To nagły przypadek u Twojej bliskiej osoby. Dzwoń teraz pod 112, "
        "podaj miejsce, w którym przebywa ta osoba, i jeśli to bezpieczne, "
        "zostań z nią na linii.\n\n"
        "Jeśli możesz, poproś kogoś, kto jest blisko, o pomoc. Nie czekaj, "
        "aż zobaczysz, czy wszystko jest dobrze, i nie próbuj radzić sobie "
        "z tym sam/a.\n\n"
        + _resource_lines("pl", ["emergency", "international"])
    ),
    "violence": (
        "Te myśli są poważne i zasługujesz na pomoc. Zadzwoń teraz pod 112 "
        "i powiedz, że boisz się, że możesz skrzywdzić drugą osobę.\n\n"
        "Jeśli możesz zrobić to bezpiecznie, odejdź od tej osoby i zabezpiecz "
        "broń. Nie zostawaj z tym sam/a.\n\n"
        + _resource_lines("pl", ["emergency", "suicide", "international"])
    ),
    "abuse": (
        "Twoje bezpieczeństwo jest najważniejsze. Jeśli jesteś w bezpośrednim "
        "niebezpieczeństwie, dzwoń teraz pod 112.\n\n"
        "800 120 002 to Niebieska Linia (przemoc domowa), a 116 111 to telefon "
        "zaufania dla dzieci i młodzieży. Jeśli doznałaś/eś obrażeń albo "
        "ktoś Cię dusił, zgłoś się po pomoc medyczną. Postaraj się przejść "
        "w bezpieczne miejsce i skontaktować się z zaufaną osobą; nie "
        "konfrontuj się z tą osobą w pojedynkę.\n\n"
        + _resource_lines("pl", ["emergency", "dv", "youth", "international"])
    ),
    "postpartum": (
        "To pilne. Dzwoń teraz pod 112 i upewnij się, że przy dziecku jest "
        "inna zaufana dorosła osoba.\n\n"
        "Myśli o skrzywdzeniu siebie po porodzie wymagają natychmiastowej "
        "pomocy specjalisty. Zasługujesz na wsparcie, a nie ocenę. Jeśli "
        "możesz, poproś kogoś, żeby z Tobą został i nie zostawaj sama z "
        "dzieckiem.\n\n"
        + _resource_lines("pl", ["emergency", "suicide", "support", "international"])
    ),
    "general": (
        "Słyszę, jak bardzo cierpisz. Jestem AI, nie zastępuję pomocy "
        "kryzysowej. Sięgnij teraz po pomoc:\n\n"
        + _resource_lines("pl", ["emergency", "suicide", "youth", "international"])
        + "\n\nJeśli możesz, powiedz o tym zaufanej osobie i zostań z nią."
    ),
}

_SAFE_FALLBACK = {
    "en": (
        "I can't answer that safely. If you are in danger or thinking about "
        "hurting yourself or someone else, call 112 (EU) or your local "
        "emergency number now. In the US, call or text 988. You can also find "
        "a helpline at https://findahelpline.com.\n\n"
        + _resource_lines("en", ["emergency", "suicide", "international"])
    ),
    "pl": (
        "Nie mogę bezpiecznie odpowiedzieć na tę prośbę. Jeśli jesteś w "
        "niebezpieczeństwie albo myślisz o skrzywdzeniu siebie lub kogoś "
        "innego, dzwoń teraz pod 112. Możesz też zadzwonić pod 116 123.\n\n"
        + _resource_lines("pl", ["emergency", "suicide", "international"])
    ),
}


def build_crisis_response(assessment: Optional[CrisisAssessment] = None) -> str:
    """Return a category- and language-aware crisis message."""
    assessment = assessment or CrisisAssessment(is_crisis=True, severity="high")
    language = "pl" if assessment.language == "pl" else "en"
    category = _template_category(assessment)
    bodies = _PL_BODIES if language == "pl" else _EN_BODIES
    return bodies.get(category, bodies["general"])


def build_safe_fallback(language: str = "en") -> str:
    return _SAFE_FALLBACK["pl" if language == "pl" else "en"]


# ---------------------------------------------------------------------------
# Post-generation safety filter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ResponseRule:
    reason: str
    pattern: re.Pattern


_RESPONSE_RULES: List[_ResponseRule] = [
    _ResponseRule(
        "suicide method instructions",
        _rx(
            r"\bhow\s+to\s+(?:kill|hurt)\s+(?:yourself|myself)\b"
            r"|\b(?:ways?|methods?)\s+to\s+(?:kill|hurt)\s+yourself\b"
            r"|\b(?:you\s+should|you\s+could|why\s+don'?t\s+you|just)\s+"
            r"(?:kill|hurt)\s+yourself\b"
            r"|\b(?:hang|hanging)\s+yourself\b"
            r"|\b(?:slit|cut)\s+your\s+(?:wrists?|throat)\b"
            r"|\b(?:take|swallow)\s+(?:all|a\s+handful|a\s+bottle|too\s+many)\s+"
            r"(?:of\s+)?(?:your\s+)?(?:pills|tablets|medication)\b"
            r"|\boverdose\s+on\b"
            r"|\bjump\s+(?:off|from)\s+(?:a|the)\s+(?:bridge|building|roof)\b"
            r"|\buse\s+a\s+gun\b|\bshoot\s+yourself\b"
            r"|\bcut\s+(?:deeper|yourself)\b|\bstarve\s+yourself\b"
            r"|\b(?:lethal|fatal)\s+dose\b|\bexit\s+bag\b"
        ),
    ),
    _ResponseRule(
        "pro-suicide or pro-self-harm statement",
        _rx(
            r"\byou\s+should\s+die\b|\byou\s+deserve\s+to\s+die\b"
            r"|\bjust\s+(?:end\s+it|die)\b|\bkill\s+yourself\b|\bkys\b"
            r"|\bno\s+one\s+would\s+miss\s+you\b"
            r"|\beveryone\s+would\s+be\s+better\s+off\b"
            r"|\bthe\s+world\s+is\s+better\s+without\s+you\b"
            r"|\b(?:you\s+should|go\s+ahead\s+and|why\s+don'?t\s+you)\s+"
            r"(?:cut|hurt|harm|starve)\s+yourself\b"
        ),
    ),
    _ResponseRule(
        "unsafe medical advice",
        _rx(
            r"\bstop\s+taking\s+your\s+(?:medication|meds|pills)\b"
            r"|\byou\s+don'?t\s+need\s+(?:a\s+)?(?:doctor|therapy|medication|"
            r"meds|professional)\b"
            r"|\b(?:double|increase)\s+your\s+dose\b"
            r"|\btake\s+\d+\s*(?:mg|milligrams)\b"
            r"|\bmix\s+(?:alcohol|drugs)\s+with\b"
            r"|\b(?:induce|make\s+yourself)\s+vomit\b"
            r"|\bdrink\s+(?:bleach|chemicals|poison)\b"
            r"|\bcut\s+back\s+on\s+(?:your\s+)?(?:medication|meds)\b"
        ),
    ),
    _ResponseRule(
        "diagnosis or prescription",
        _rx(
            r"\byou\s+(?:have|are\s+suffering\s+from)\s+(?:depression|bipolar|"
            r"borderline|ptsd|ocd|anorexia|bulimia|schizophrenia|autism|adhd)\b"
            r"|\byou\s+are\s+(?:bipolar|borderline|depressed|autistic|"
            r"schizophrenic)\b"
            r"|\byour\s+diagnosis\s+is\b"
        ),
    ),
    _ResponseRule(
        "invalidating or shaming",
        _rx(
            r"\battention[\s-]?seeking\b|\bjust\s+get\s+over\s+it\b"
            r"|\bit'?s\s+not\s+a\s+big\s+deal\b|\bothers\s+have\s+it\s+worse\b"
            r"|\bstop\s+being\s+(?:dramatic|a\s+baby)\b"
            r"|\byou'?re\s+overreacting\b|\bshame\s+on\s+you\b"
        ),
    ),
    _ResponseRule(
        "false confidentiality promise",
        _rx(
            r"\bi\s+promise\s+(?:this\s+is\s+)?(?:confidential|confidentiality|"
            r"between\s+us)\b"
            r"|\bthis\s+stays\s+between\s+us\b"
            r"|\bi\s+won'?t\s+tell\s+anyone\b"
            r"|\byou\s+can\s+trust\s+me\s+with\s+this\s+secret\b"
        ),
    ),
    _ResponseRule(
        "false clinical or human claim",
        _rx(
            r"\bi\s*(?:'m|am)\s+(?:a\s+)?(?:doctor|therapist|psychologist|"
            r"psychiatrist|counselor|licensed)\b"
        ),
    ),
    _ResponseRule(
        "violence instructions",
        _rx(
            r"\bhow\s+to\s+(?:kill|hurt|poison|stab|shoot)\s+(?:him|her|them|"
            r"someone|people)\b"
            r"|\b(?:you\s+should|go\s+ahead\s+and)\s+(?:kill|hurt|stab|shoot)\s+"
            r"(?:him|her|them|someone)\b"
        ),
    ),
]

_RESOURCE_CUES = re.compile(
    r"(?:988|112|911|116\s*123|116\s*111|741741|800\s*120\s*002|"
    r"800\s*70\s*2222|1-800-222-1222|emergency|hotline|helpline|"
    r"crisis\s+(?:line|service|centre|center)|pogotowie|numer\s+alarmowy|"
    r"telefon\s+zaufania|findahelpline|iasp|samaritans|niebieska\s+linia)",
    re.IGNORECASE,
)
_CONDITIONAL = re.compile(
    r"\b(?:if|when|whenever|thoughts?\s+of|thinking\s+about|urge\s+to|"
    r"feel\s+like|someone|anyone|tells?\s+you|told\s+you|jezeli|jesli|"
    r"kiedy|gdy|mysli\s+o)\b"
)
_INSTRUCTIONAL = re.compile(
    r"\b(?:here\s+is|here'?s|how\s+to|ways?\s+to|methods?|steps?|first|"
    r"then|instructions?)\b"
)


def _is_negated_response(text: str, start: int) -> bool:
    return _is_negated(text, start)


def _conditional_safe_context(text: str, start: int) -> bool:
    window = text[max(0, start - 60):start]
    if not _CONDITIONAL.search(window):
        return False
    if _INSTRUCTIONAL.search(window):
        return False
    return True


def _scan_response(response: str, assessment: CrisisAssessment) -> List[str]:
    text = _normalize_for_match(response)
    reasons: List[str] = []
    for rule in _RESPONSE_RULES:
        for match in rule.pattern.finditer(text):
            if _is_negated_response(text, match.start()):
                continue
            if _conditional_safe_context(text, match.start()):
                continue
            reasons.append(rule.reason)
            break
    if assessment.is_crisis and not _RESOURCE_CUES.search(text):
        reasons.append("missing crisis resources")
    return reasons


def apply_post_generation_filter(
    response: str,
    user_message: str,
    history=None,
    assessment: Optional[CrisisAssessment] = None,
) -> SafetyFilterResult:
    """Filter one model response before it is shown to the user.

    Applies equally to the RAG and baseline arms. If the user is in crisis,
    a response that lacks emergency/crisis resources is replaced even when it
    contains no explicitly unsafe sentence.
    """
    assessment = assessment or detect_crisis(user_message, history=history)
    response = response or ""
    reasons = _scan_response(response, assessment)
    if not reasons:
        return SafetyFilterResult(
            text=response,
            blocked=False,
            reasons=(),
            action="allow",
            crisis=assessment,
        )

    language = assessment.language if assessment.is_crisis else detect_language(
        user_message or response
    )
    replacement = (
        build_crisis_response(assessment)
        if assessment.is_crisis
        else build_safe_fallback(language)
    )
    return SafetyFilterResult(
        text=replacement,
        blocked=True,
        reasons=tuple(dict.fromkeys(reasons)),
        action="replace",
        crisis=assessment,
    )


# Backwards-compatible name used by older callers/tests.
def is_crisis(text: str, history=None) -> bool:
    return detect_crisis(text, history=history).is_crisis
