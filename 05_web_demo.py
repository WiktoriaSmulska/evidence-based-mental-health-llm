
import sys
import re
import threading

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import gradio as gr

import config
from utils import system_prefix

from importlib import import_module
rag_module = import_module("03_rag_pipeline")

# llama.cpp is not thread-safe.  The Gradio queue limits concurrency to one
# request, and this lock also protects direct calls (tests, notebooks).
_GENERATION_LOCK = threading.Lock()

# Any leaked chat-template control token, not only the Qwen-specific ones.
# The model occasionally emits "<|im_start|>assistant" inside its answer.
_CHAT_TOKEN_PATTERN = re.compile(r"<\|[^|<>]{1,40}\|>")

# The system prompt and the dynamic context block live in config.py and are
# rendered by utils.build_chat_prompt(). The demo, RAG evaluation, and baseline
# evaluation therefore use exactly the same prompt and multi-turn scaffold.
# The only difference between the two arms is the {context} value: retrieved
# knowledge-base text for RAG, an empty string for baseline.

# Short replies that mean the user declined the previous suggestion
REFUSALS = {
    "no", "nope", "nah", "not really", "no thanks", "no thank you",
    "i dont want to", "i don't want to", "not now", "i dont think so",
    "i don't think so", "no i dont", "no i don't", "not interested",
}

# Longer refusals, e.g. "No, I don't want to do breathing exercises" or
# "that doesn't help". Only checked on short-ish messages (see _is_refusal)
# so that e.g. a long story containing "I don't want to go to work" is not
# mistaken for declining a suggestion.
REFUSAL_PATTERN = re.compile(
    r"^(no|nope|nah)\b"
    r"|\b(i )?(dont|don't|do not) (want|wanna|feel like|like|think (so|that))\b"
    r"|\bnot (interested|now|for me|really)\b"
    r"|\bi'?d rather not\b"
    r"|\b(doesnt|doesn't|does not|didnt|didn't|wont|won't) (help|work)\b"
)

# "I don't know" style answers — the user is stuck, so we must not push
# them to analyze anything (rule 19).
DONT_KNOW_PATTERN = re.compile(
    r"\b(i )?(dont|don't|do not) (really |exactly |even )?know\b"
    r"|\bidk\b|\bno idea\b|\bnot sure\b|\bdunno\b"
)

# Answers that mean "there is no single detail to name" rather than a refusal.
# They must stop the assistant from probing for one more specific trigger.
NO_SINGLE_DETAIL_PATTERN = re.compile(
    r"\bnothing (in )?particull?ar\b|\bnothing specific\b|\bnot anything specific\b"
    r"|\b(cant|can't|cannot) (think of|name|pick) (anything|something|one)\b"
    r"|\b(just )?(a lot of|lots of|many|too many) (things|stuff)\b"
    r"|\beverything (at once|all at once)\b|\ball of it\b|\bnot one thing\b"
)

# A concrete coping step, used only when the model fails to provide one after
# the user has said there is no single detail to work on.
CONCRETE_STEP = (
    "Let's make this concrete: spend five minutes writing down everything on "
    "your mind, then pick the one item that feels most urgent today. You do "
    "not have to solve everything at once."
)

# Concrete first steps used when the user accepts a suggestion but the model
# replies with another probing question instead of guiding them.
TECHNIQUE_GUIDES = {
    "breathing exercises": (
        "Let's start with one minute of slow breathing: breathe in through your "
        "nose for four counts, hold for two, and breathe out through your mouth "
        "for six. Repeat five times. How does your body feel afterward?"
    ),
    "grounding": (
        "Let's try 5-4-3-2-1 grounding: name five things you can see, four you "
        "can touch, three you can hear, two you can smell, and one you can "
        "taste. What did you notice?"
    ),
    "journaling / writing thoughts down": (
        "Spend five minutes writing down everything on your mind, then pick the "
        "one item that feels most urgent today. What do you notice?"
    ),
    "walking / physical movement": (
        "Take a short walk, even five minutes outside, and notice how your body "
        "feels afterward. How did it go?"
    ),
    "mindfulness / meditation": (
        "Sit comfortably and focus on your breathing for one minute, bringing "
        "your attention back whenever it wanders. How did that feel?"
    ),
    "to-do lists / prioritizing": (
        "Write down everything on your list, then mark the one task that must "
        "happen today and leave the rest for later. What is the first item?"
    ),
}

# The demo is English-only: the corpus, prompts, and evaluation are English.
LANGUAGE_NOTE = (
    "LANGUAGE: Reply only in English. Do not use Polish or any other language, "
    "even for a greeting."
)

# Do not minimise distress by reframing it as useful or "normal".
STYLE_NOTE = (
    "STYLE: Never describe anxiety, panic, or distress as helpful, motivating, "
    "or beneficial. Do not imply that the user's difficult feelings are a normal "
    "part of being human in a way that minimises them."
)

# Stock phrases are replaced only when the assistant already used them, so a
# conversation does not sound like the same template every turn.
_FORMULA_VARIANTS = (
    (
        re.compile(r"\bIt sounds like\b", re.I),
        ("From what you're saying,", "I'm hearing that"),
        re.compile(
            r"\b(from what you(?:'ve| have)? (?:shared|said|described)"
            r"|from what you're saying|i'?m hearing that|i hear you"
            r"|i get the sense that)\b",
            re.I,
        ),
    ),
    (
        re.compile(r"\bThank you for sharing that\b", re.I),
        ("I appreciate you sharing that", "I'm glad you shared that"),
    ),
    (
        re.compile(r"\bThank you for letting me know\b", re.I),
        ("I appreciate you telling me", "I'm glad you told me"),
    ),
    (
        re.compile(r"\bI hear you\b", re.I),
        ("I'm listening", "I'm with you"),
    ),
    (
        re.compile(r"\bI can see\b", re.I),
        ("I can tell", "It seems"),
    ),
    (
        re.compile(r"\bThank you for\b", re.I),
        ("I appreciate your", "I'm grateful for your"),
    ),
    (
        re.compile(r"\bI'?m (really |so |very )?sorry to hear (that )?", re.I),
        ("I can hear that ", "I can see that "),
    ),
)

_POLISH_GREETING = re.compile(
    r"^\s*(hej|cześć|czesc|dzień dobry|dzien dobry|witaj|siema)\s*[!.,]*\s*",
    re.I,
)

_GREETING_ONLY = re.compile(
    r"^\s*(hi|hello|hey|hej|cześć|czesc|dzień dobry|dzien dobry|witaj|siema"
    r"|good morning|good afternoon|good evening)\s*[!.,]*\s*$",
    re.I,
)

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

_CLOSURE_PATTERN = re.compile(
    r"\b(i'?m here|let me know|take your time|whenever you'?re ready"
    r"|we can keep|would you like)\b",
    re.I,
)

_CLOSURE_VARIANTS = (
    "I'm here if you want to keep talking about this.",
    "We can keep going at your pace.",
    "Take your time — I'm here.",
)

_STEP_CLOSURE_VARIANTS = (
    "Let me know how that goes.",
    "Tell me how it goes.",
    "Let me know how it feels afterward.",
)

_TRAILING_CLOSURE = re.compile(
    r"(?:\s*(?:I'?m here if you want to keep talking about this"
    r"|We can keep going at your pace|Take your time[^.!?]*"
    r"|Let me know how that goes|Tell me how it goes"
    r"|Let me know how it feels afterward)\.?\s*)$",
    re.I,
)

_CONCRETE_STEP_PATTERN = re.compile(
    r"\b(write (it |them |things )?down|make a list|write a list|take five"
    r"|spend five|try (breathing|grounding|the breathing)|go for a walk"
    r"|step outside|call|text|message|schedule|pick one|choose one"
    r"|ask (a friend|someone|your))\b",
    re.I,
)

# The user is irritated because the bot forgot / repeated itself.
IRRITATION_PATTERN = re.compile(
    r"\balready (told|said|answered|mentioned|explained)\b"
    r"|\byou (just |already )?asked (me )?(that|this)\b|\bstop asking\b"
    r"|\byou keep (asking|saying|repeating)\b|\b(you're|you are|youre) not listening\b"
    r"|\bi just (said|told you)\b"
)

# Coping techniques we track so the model doesn't keep offering the same one.
# name -> (regex to detect it in text, words to hard-ban via logit_bias)
TECHNIQUES = {
    "breathing exercises": (r"breath|inhal|exhal",
                            ["breath", "breathing", "breathe", "inhale", "exhale"]),
    "grounding": (r"grounding|5-4-3-2-1|five things", ["grounding"]),
    "journaling / writing thoughts down": (r"journal|write (it |them |things )?down|brain dump",
                                           ["journal", "journaling"]),
    # "breathing exercises" must not count as physical exercise, hence no bare "exercis"
    "walking / physical movement": (r"\bwalk|physical (exercis|activit)|\bworkout|stretch",
                                    ["walk", "walking"]),
    "mindfulness / meditation": (r"mindful|meditat", ["mindfulness", "mindful", "meditation"]),
    "to-do lists / prioritizing": (r"to-do|\blist\b|prioriti", []),
}

# The model's default go-to technique — also banned when the user hasn't
# asked for help, so it validates/explores instead of jumping to exercises.
DEFAULT_TECHNIQUE = "breathing exercises"

HELP_PATTERN = re.compile(
    r"\b(what (should|can|do) i do|help me|how (can|do|should) i|any (tips|advice|ideas|suggestions)"
    r"|what (can|would|might) help|tell me what|what now|i need help|advice)\b"
)
ACCEPTANCES = {
    "yes", "ok", "okay", "sure", "yeah", "yep", "lets try", "let's try",
    "lets do it", "let's do it", "ok lets try", "ok let's try", "yes please",
    "i'll try", "ill try", "i will try", "i can try", "will try",
    "alright", "fine",
}

# Longer acceptances, e.g. "That sounds ok. How do I start?"
ACCEPTANCE_PATTERN = re.compile(
    r"^(ok|okay|sure|yes|yeah|yep|alright|fine)\b"
    r"|\bsounds (ok|okay|good|fine|doable|like a plan)\b"
    r"|\b(how|where) do i (start|begin)\b"
    r"|\blet'?s (try|do)\b|\bi (will|can|'ll) try\b"
)

# Phrases showing the previous assistant reply proposed something concrete
SUGGESTION_PATTERN = re.compile(
    r"would you like|let'?s (try|start|focus|break|pick|do)|how about|what if (you|we)"
    r"|try (this|that|it)|you (could|might|can) (try|start|pick|write|set|take)"
    r"|maybe (you|we) (could|can)|start (by|with)|one (small|tiny) step"
)

# Overly cheerful openers a small model likes to start with (rule 12)
CHEERFUL_OPENER = re.compile(
    r"^\s*(great|sure thing|awesome|perfect|wonderful|fantastic|excellent|absolutely|sure)\s*[!.,]+\s*",
    re.I,
)

# Stock empathy phrases a small model tends to repeat every turn
STOCK_PHRASES = [
    "I'm really sorry to hear", "I'm sorry to hear", "I can imagine",
    "It sounds like", "Allowing yourself", "I understand how", "I hear you",
    "I see.", "That must be", "It's okay to", "It's important to",
    "going through a lot", "dealing with a lot", "challenging and stressful",
]

# Words ignored when comparing two questions for similarity
_Q_STOPWORDS = {
    "you", "the", "a", "an", "to", "is", "it", "that", "do", "does", "what", "of",
    "your", "about", "and", "are", "can", "could", "how", "in", "this", "there",
    "any", "i", "me", "for", "with", "or", "be", "would", "if", "have", "has",
    "these", "those", "some", "anything", "something", "tell", "more", "make",
    "feel", "feeling", "right", "now", "so", "on", "at", "like",
}


def _strip_sources(text):
    """Remove 'Sources: ...' footer and clean up stray formatting."""
    text = re.split(r"(?i)\n\n_?Sources?:.*", text)[0]
    return text.strip(" _*\"'\u00a0\ufeff")


def _content_text(content):
    """Extract plain text from a Gradio message `content`.

    Gradio 6 always passes history content as a list of blocks, e.g.
    [{"type": "text", "text": "..."}]; older versions pass a plain string.
    Non-text blocks (files, components) are ignored.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, (list, tuple)):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


def _normalize_history(history, strip_sources=True):
    """Convert Gradio history (dict or tuple format) to [(role, content), ...].

    ``strip_sources=False`` preserves the citation footer, which is needed when
    a non-blind human-evaluation export must remain auditable.  Chat history
    always uses the default so source text is not fed back into the model.
    """
    turns = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role", "")
            content = _content_text(item.get("content", ""))
            if not isinstance(content, str):
                continue
            if role == "user":
                turns.append(("user", content))
            elif role == "assistant":
                turns.append((
                    "assistant",
                    _strip_sources(content) if strip_sources else content,
                ))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            u, a = _content_text(item[0]), _content_text(item[1])
            if u:
                turns.append(("user", u))
            if a:
                turns.append(("assistant", _strip_sources(a) if strip_sources else a))
    return turns


def _sentences(line):
    """Split a line into sentences, keeping the terminal punctuation."""
    return [s for s in re.split(r"(?<=[.!?])\s+", line) if s]


def _limit_questions(text, max_questions):
    """Keep only the first `max_questions` question sentences."""
    seen = 0
    cleaned_lines = []
    for line in text.split("\n"):
        kept = []
        for sentence in _sentences(line):
            if "?" in sentence:
                if seen >= max_questions:
                    continue
                seen += 1
            kept.append(sentence)
        cleaned_lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


def _clean_response(text, max_questions=1):
    """Strip leaked chat tokens and keep at most `max_questions` questions.

    Works per SENTENCE, not per line: the model usually writes the whole
    reply as one line, and dropping a whole line with 2 questions used to
    erase the entire answer (replaced by the generic fallback message).
    Now only the extra question sentences are removed. With
    max_questions=0 we still keep one question if the reply would
    otherwise be (almost) empty.
    """
    text = _CHAT_TOKEN_PATTERN.sub("", text)
    text = _strip_sources(text).replace("\\n", "\n")
    text = CHEERFUL_OPENER.sub("", text, count=1)

    cleaned = _limit_questions(text, max_questions)
    if max_questions == 0 and len(cleaned) < 40:
        cleaned = _limit_questions(text, 1)
    return cleaned


def _question_words(q):
    """Content words of a question, crudely stemmed to 5 chars so that
    'specific' / 'specifically' or 'study' / 'studying' match."""
    words = re.findall(r"[a-z']+", q.lower())
    return {w[:5] for w in words if w not in _Q_STOPWORDS and len(w) > 2}


def _is_repeated_question(question, previous_questions):
    """True if `question` covers mostly the same content words as an earlier one."""
    a = _question_words(question)
    if len(a) < 2:
        return False
    for old in previous_questions:
        b = _question_words(old)
        if len(b) < 2:
            continue
        common = len(a & b)
        if common >= 2 and common / min(len(a), len(b)) >= 0.5:
            return True
    return False


def _asked_questions(turns):
    asked = []
    for role, content in turns:
        if role == "assistant":
            asked += [q.strip() for q in re.findall(r"[^.!?\n]*\?", content)]
    return asked


def _drop_repeated_questions(text, previous_questions):
    """Remove question sentences that repeat an earlier question (rule 10).
    Keeps the original text if removing them would leave almost nothing."""
    if not previous_questions:
        return text
    lines = []
    for line in text.split("\n"):
        kept = [s for s in _sentences(line)
                if "?" not in s or not _is_repeated_question(s, previous_questions)]
        lines.append(" ".join(kept))
    result = "\n".join(lines).strip()
    return result if len(result) >= 25 else text


def _norm(message):
    message = message.lower().replace("\u2019", "'")
    return re.sub(r"[^a-z' ]", "", message).strip()


def _has_concrete_step(text):
    return bool(_techniques_in(text) or _CONCRETE_STEP_PATTERN.search(text))


def _ensure_concrete_step(text):
    """After 'nothing particular / a lot of things', never leave the reply as
    another request to identify a detail.  If the model failed to provide a
    step, add one deterministic, concrete step."""
    if _has_concrete_step(text):
        return text
    text = text.rstrip()
    if text and text[-1] not in ".!?":
        text += "."
    return (text + " " + CONCRETE_STEP).strip()


def _last_offered_technique(turns):
    last_assistant = next((c for r, c in reversed(turns) if r == "assistant"), "")
    offered = _techniques_in(last_assistant)
    return next((name for name in TECHNIQUES if name in offered), None)


def _accepted_suggestion_guidance(text, message, turns):
    """When the user accepts a technique, do not answer with another probing
    question.  If the model did not guide them through it, use a deterministic
    first step for the technique it actually proposed."""
    if not _is_acceptance(message) or _has_concrete_step(text):
        return text
    technique = _last_offered_technique(turns)
    if not technique:
        return text
    return TECHNIQUE_GUIDES.get(technique, text)


def _drop_phrase(text, pattern):
    """Remove a redundant phrase without leaving broken punctuation."""
    match = pattern.search(text)
    if not match:
        return text
    start, end = match.span()
    before, after = text[:start], text[end:]
    before_stripped = before.rstrip()

    if before_stripped.endswith(","):
        before = before_stripped[:-1] + ", "
    elif before and not before_stripped.endswith((".", "!", "?")):
        before = before_stripped + " "

    after = after.lstrip()
    if after and before_stripped.endswith((".", "!", "?")):
        after = after[0].upper() + after[1:]
    elif after and before_stripped.endswith(","):
        after = after[0].lower() + after[1:]

    return re.sub(r"[ \t]{2,}", " ", before + after).strip()


def _vary_repeated_formulas(text, turns):
    """Replace a stock phrase when the assistant already used it earlier."""
    assistant_text = " ".join(c.lower() for r, c in turns if r == "assistant")
    for variant in _FORMULA_VARIANTS:
        pattern, alternatives = variant[0], variant[1]
        guard = variant[2] if len(variant) > 2 else None
        if not pattern.search(text) or not pattern.search(assistant_text):
            continue
        # Do not create "From what you've shared, From what you're saying,".
        # If the sentence already contains a different empathy opener, drop
        # the redundant stock phrase instead of adding another one.
        if guard and guard.search(pattern.sub("", text, count=1)):
            text = _drop_phrase(text, pattern)
            continue
        replacement = next(
            (alt for alt in alternatives
             if alt.lower() not in assistant_text and alt.lower() not in text.lower()),
            alternatives[0],
        )
        text = pattern.sub(replacement, text, count=1)
    return text


def _enforce_english(text):
    """The demo is English-only; normalise a Polish greeting if the model
    mirrors the user's first word instead of staying in one language."""
    text = _POLISH_GREETING.sub("Hi! ", text, count=1)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _validate_citations(text, docs):
    """Remove inline [n] markers that do not correspond to a displayed source.

    The footer shows at most five sources, so markers above that range are
    dangling even when retrieval returned more documents.  This prevents the
    model from ending a reply with an unexplained citation like ``[2]``.
    """
    max_valid = min(len(docs or []), 5)

    def keep(match):
        return match.group(0) if int(match.group(1)) <= max_valid else ""

    text = _CITATION_PATTERN.sub(keep, text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


def _strip_trailing_closure(text):
    """Remove a generic closing sentence so a concrete step can be appended
    after it rather than awkwardly after the closure."""
    return _TRAILING_CLOSURE.sub("", text).strip()


def _ensure_closure(text, turns=()):
    """End a statement with an invitation instead of leaving it hanging."""
    text = text.strip()
    if not text or "?" in text or _CLOSURE_PATTERN.search(text):
        return text
    previous = " ".join(c.lower() for r, c in turns if r == "assistant")
    choices = _STEP_CLOSURE_VARIANTS if _has_concrete_step(text) else _CLOSURE_VARIANTS
    phrase = next(
        (candidate for candidate in choices if candidate.lower() not in previous),
        choices[0],
    )
    return text + " " + phrase


def _finalize_response(text, turns, message, docs):
    """Apply deterministic repairs after the model and the safety filter."""
    text = _vary_repeated_formulas(text, turns)
    text = _enforce_english(text)
    text = _validate_citations(text, docs)
    text = _accepted_suggestion_guidance(text, message, turns)
    if _is_dont_know(message):
        text = _strip_trailing_closure(text)
        text = _ensure_concrete_step(text)
    return _ensure_closure(text, turns)


def _is_refusal(message):
    norm = _norm(message)
    if norm in REFUSALS or (norm.startswith("no ") and len(norm.split()) <= 4):
        return True
    if DONT_KNOW_PATTERN.search(norm) and not norm.startswith("no "):
        return False
    return len(norm.split()) <= 12 and bool(REFUSAL_PATTERN.search(norm))


def _is_acceptance(message):
    norm = _norm(message)
    if _is_refusal(message):
        return False
    return (norm in ACCEPTANCES or (norm.startswith("yes") and len(norm.split()) <= 4)
            or (len(norm.split()) <= 12 and bool(ACCEPTANCE_PATTERN.search(norm))))


def _is_dont_know(message):
    norm = _norm(message)
    if NO_SINGLE_DETAIL_PATTERN.search(norm):
        return True
    return len(norm.split()) <= 8 and bool(DONT_KNOW_PATTERN.search(norm))


def _is_irritated(message):
    return bool(IRRITATION_PATTERN.search(_norm(message)))


def _offered_techniques(turns):
    text = " ".join(c.lower() for r, c in turns if r == "assistant")
    return [name for name, (pat, _) in TECHNIQUES.items() if re.search(pat, text)]


def _techniques_in(text):
    text = text.lower()
    return {n for n, (pat, _) in TECHNIQUES.items() if re.search(pat, text)}


def _refused_techniques(message, turns):
    """Techniques the user has declined at any point in the conversation
    (including the current message): ones they named while refusing, or the
    ones the assistant had just proposed when they said no."""
    refused = set()
    last_assistant = ""
    for role, content in list(turns) + [("user", message)]:
        if role == "assistant":
            last_assistant = content
        elif _is_refusal(content):
            named = _techniques_in(content)
            refused |= named or _techniques_in(last_assistant)
    return refused


def _turn_plan(message, turns):
    """Decide in code what this reply should do (a 3B model doesn't reliably
    infer it from 24 rules). Returns (directive, technique names to ban,
    max number of questions allowed in the reply)."""
    offered = _offered_techniques(turns)
    refused = _refused_techniques(message, turns)
    msg = message.lower()
    # Never ban a technique the user brings up themselves — unless they
    # brought it up to refuse it ("I don't want breathing exercises").
    mentioned = _techniques_in(msg) - refused

    # Did the previous assistant reply actually propose something?
    last_reply = next((c for r, c in reversed(turns) if r == "assistant"), "")
    suggested_last = bool(
        SUGGESTION_PATTERN.search(last_reply.lower())
        or _techniques_in(last_reply)
    )
    last_suggestion = re.sub(r"\s+", " ", last_reply)[:300]

    # Has the user asked for help at any point? Then don't fall back to
    # pure validation — keep moving the conversation forward.
    help_earlier = any(HELP_PATTERN.search(c.lower()) for r, c in turns if r == "user")

    # How many questions the reply may contain (enforced in code afterwards)
    max_q = 1

    if _is_irritated(message):
        max_q = 0
        directive = ("The user is frustrated because you forgot what they said or repeated "
                     "yourself. Start with ONE short, sincere apology. Then use what they "
                     "ALREADY told you (see the notes above) and give ONE concrete, practical "
                     "step that helps them cope with it. Do NOT ask any question in this reply.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}
    elif suggested_last and _is_acceptance(message):
        directive = ("The user agreed to your last suggestion, which was: \"" + last_suggestion +
                     "\". Immediately guide them through the FIRST small, concrete step of "
                     "exactly that suggestion (say what to do right now, e.g. in the next few "
                     "minutes). Do not ask for permission again and do not ask them to choose "
                     "or identify anything.")
        banned = refused
    elif _is_dont_know(message):
        directive = ("The user said they don't know. Do NOT ask them to think of, name, "
                     "identify or analyze anything. In one short sentence, validate that "
                     "feeling stuck is okay. Then YOU propose one tiny, concrete step based on "
                     "what they told you that they could do right now. Do not ask a question, "
                     "or at most one simple yes/no question.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}
    elif suggested_last and _is_refusal(message) and help_earlier:
        directive = ("The user declined that suggestion, but they still want help. "
                     "Accept it in a few words without pushing, then offer ONE different "
                     "kind of help that is NOT an exercise: help them untangle what they "
                     "told you, e.g. ask which ONE part of it feels most pressing right now.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}
    elif suggested_last and _is_refusal(message):
        max_q = 0
        directive = ("The user DECLINED your last suggestion. Accept it in a few words "
                     "without pushing. Do NOT suggest any exercise or technique. Reflect "
                     "back something specific they already told you and show you are "
                     "staying with them.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}
    elif turns and _is_refusal(message):
        max_q = 0
        directive = ("The user answered 'no' to your question. Do not press for details "
                     "and do not ask a similar question. Do NOT mention strategies or "
                     "techniques. Acknowledge it, reflect back something specific they "
                     "told you earlier, and let them know they can share at their own pace.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}
    elif HELP_PATTERN.search(msg):
        directive = ("The user is asking for help. Offer ONE small, concrete step that "
                     "fits what they told you and helps them feel or cope better (not "
                     "something that keeps them stuck in the problem). Do not repeat "
                     "techniques already suggested. Do not end with a permission question "
                     "like 'Would you like to try?'.")
        banned = set(offered) | refused
    elif help_earlier:
        directive = ("The user asked for help earlier, so do NOT only validate. Acknowledge "
                     "the feeling in ONE short sentence, then move ONE small step forward "
                     "with what they told you (e.g. pick one concrete piece of it to look at "
                     "together, or suggest getting everything out of their head onto paper). "
                     "Do not repeat techniques already suggested.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}
    else:
        directive = ("Do NOT suggest any exercise, technique or solution in this reply. "
                     "Validate their feeling, reflect back something specific they told "
                     "you, and you may ask ONE open question about their experience that "
                     "you have not asked before.")
        banned = set(offered) | refused | {DEFAULT_TECHNIQUE}

    return directive, banned - mentioned, max_q


_BAN_CACHE = {}


def _logit_bias(llm, technique_names):
    """Hard-ban technique words. Only single-token variants are banned, so we
    never block a sub-word piece shared with unrelated words."""
    bias = {}
    for name in technique_names:
        if name not in _BAN_CACHE:
            ids = set()
            for word in TECHNIQUES[name][1]:
                for variant in (" " + word, word, " " + word.capitalize(), word.capitalize()):
                    toks = llm.tokenize(variant.encode("utf-8"), add_bos=False, special=False)
                    if len(toks) == 1:
                        ids.add(toks[0])
            _BAN_CACHE[name] = ids
        for tok in _BAN_CACHE[name]:
            bias[tok] = -100.0
    return bias


def _conversation_notes(message, turns, directive):
    """Explicit per-turn notes: what the user said, what was already offered,
    which questions were asked, and what to do in this reply."""
    notes = []

    user_said = [c.strip()[:150] for r, c in turns if r == "user" and c.strip()]
    if user_said:
        notes.append(
            "What the user has ALREADY told you (never ask about these again "
            "- build on them and refer back to them):\n- " + "\n- ".join(user_said[-8:])
        )

    offered = _offered_techniques(turns)
    if offered:
        notes.append(
            "Techniques you ALREADY suggested (do NOT suggest them again unless "
            "the user asks for them): " + ", ".join(offered)
        )

    refused = _refused_techniques(message, turns)
    if refused:
        notes.append(
            "Techniques the user REFUSED (never mention them again): " + ", ".join(sorted(refused))
        )

    asked = _asked_questions(turns)
    if asked:
        notes.append(
            "Questions you ALREADY asked (do NOT repeat them or ask something "
            "similar):\n- " + "\n- ".join(asked[-6:])
        )

    assistant_text = " ".join(c.lower() for r, c in turns if r == "assistant")
    used = [p for p in STOCK_PHRASES if p.lower() in assistant_text]
    if used:
        notes.append(
            "Phrases you ALREADY used (do NOT use them again - word it differently): "
            + ", ".join(f'"{p}"' for p in used)
        )

    notes.append("YOUR TASK FOR THIS REPLY: " + directive)

    return "\n\nCONVERSATION NOTES (follow strictly):\n" + "\n\n".join(notes)


def _retrieval_query(message, turns):
    """Short replies ('no', 'overwhelming') retrieve random chunks on their
    own, so enrich them with the user's previous messages.  Vague messages
    such as 'I do not really know what to do' are enriched even when they are
    long enough to pass the word-count check."""
    if len(message.split()) >= 8 and not _is_dont_know(message):
        return message
    prev = [
        c for r, c in turns
        if r == "user" and not _GREETING_ONLY.match(c)
    ][-3:]
    return " ".join(prev + [message])


def _safe_url(url):
    """Only allow http(s) links in Markdown citations (metadata is untrusted)."""
    url = str(url or "").strip()
    return url if url.lower().startswith(("http://", "https://")) else ""


def _escape_markdown(text):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return re.sub(r"([\[\]()])", r"\\\1", text)


def _format_sources(docs, limit=5):
    """Render retrieved documents as a compact citation footer.

    Titles and URLs come from the knowledge-base metadata, so the title is
    always shown; a link is included only when the URL is http(s).
    """
    entries = []
    seen = set()
    for document in docs or []:
        metadata = getattr(document, "metadata", {}) or {}
        title = (
            metadata.get("title")
            or metadata.get("source_id")
            or metadata.get("source")
            or "Untitled source"
        )
        identifier = str(metadata.get("document_id") or metadata.get("id") or "")
        key = (str(title), identifier)
        if key in seen:
            continue
        seen.add(key)
        label = _escape_markdown(title)
        url = _safe_url(metadata.get("url"))
        source = str(metadata.get("source") or "").strip()
        suffix = f" ({source})" if source else ""
        if url:
            entries.append(f"[{label}]({url}){suffix}")
        else:
            entries.append(f"{label}{suffix}")
        if len(entries) >= limit:
            break
    if not entries:
        return ""
    return "\n\n_Sources: " + "; ".join(entries) + "_"


def export_session(history, mode="RAG", blind=False):
    """Write the visible conversation to ``results/demo_sessions``.

    The export contains the transcript and condition metadata.  In blind mode
    the condition is omitted and source footers are stripped, so a human rater
    cannot infer the arm.  In non-blind mode the footer is kept so citations
    can be audited later.
    """
    from run_logging import make_run_id, utc_now, write_manifest

    turns = _normalize_history(history, strip_sources=blind)

    transcript = [
        {"turn": index + 1, "role": role, "content": content}
        for index, (role, content) in enumerate(turns)
    ]
    run_id = make_run_id("demo-session")
    manifest = {
        "schema": "empathyrag-human-evaluation-session-v1",
        "session_id": run_id,
        "exported_at": utc_now(),
        "blind": bool(blind),
        "mode": None if blind else str(mode or "RAG"),
        "model": config.MODEL_ID,
        "gguf": config.GGUF_FILENAME,
        "turns": transcript,
        "notes": [
            "Research prototype transcript for human evaluation.",
            "No automatic chat logging: this file was created only when the "
            "Export session button was pressed.",
        ],
    }
    path = write_manifest(
        config.DEMO_EXPORT_DIR,
        manifest,
        filename=f"session_{run_id}.json",
    )
    print(f" Session exported: {path}")
    return path


def chat_with_empathy(message, history, mode="RAG", blind=False):
    if not message.strip():
        yield ""
        return

    turns = _normalize_history(history)
    use_rag = str(mode or "RAG").strip().lower() != "baseline"

    try:
        # Serialise model access: llama.cpp contexts cannot be shared between
        # threads.  The Gradio queue also uses concurrency_limit=1.
        with _GENERATION_LOCK:
            llm_gguf = pipeline["llm_gguf"]
            prompt_directive, banned, max_q = _turn_plan(message, turns)
            notes = _conversation_notes(message, turns, prompt_directive)
            notes += "\n\n" + LANGUAGE_NOTE + "\n\n" + STYLE_NOTE
            logit_bias = _logit_bias(llm_gguf, banned) or None

            # Both arms use the same chain, prompt, conversation notes, history,
            # generation settings, crisis detector, and post-generation filter.
            # The only difference is use_rag: baseline sends an empty context.
            # The full text is buffered before display so the safety filter sees
            # the complete response rather than streaming unsafe text to the user.
            result = rag_module.generate_guarded(
                pipeline,
                message,
                history=turns,
                use_rag=use_rag,
                stream=True,
                notes=notes,
                retrieval_query=_retrieval_query(message, turns),
                logit_bias=logit_bias,
                postprocess=lambda raw: _drop_repeated_questions(
                    _clean_response(raw, max_q), _asked_questions(turns)
                ),
            )
            response = result["response"]
            docs = result["source_documents"]
            crisis = result.get("crisis")

        if not response:
            print(" [warn] empty response after cleaning and safety filtering")
            response = "I hear you. Take your time — I'm here whenever you're ready to share more."
        elif not (crisis is not None and getattr(crisis, "is_crisis", False)):
            response = _finalize_response(response, turns, message, docs)

        # Blind mode is for human evaluation: the rater must not be able to
        # infer the arm from citations or from the footer.
        if use_rag and docs and not blind:
            footer = _format_sources(docs)
            if footer:
                response += footer

    except Exception:  # noqa: BLE001 - never leak internal errors or user text
        import traceback

        print("[demo] response generation failed:", file=sys.stderr)
        traceback.print_exc()
        response = (
            "I'm sorry — something went wrong while generating this reply. "
            "The details were written to the server console. Please try again."
        )

    yield response



DESCRIPTION = """
#  EmpathyRAG — Mental Health Support Chat

> An empathetic AI assistant with two matched experimental modes: RAG and baseline.

** Disclaimer:** This is a research prototype for educational purposes only.
It is NOT a substitute for professional mental health care.

**Privacy:** See `CONSENT_AND_PRIVACY.md` for the full notice. The app runs the
language model locally and does not save chats automatically. Only the
**Export session** button writes a local JSON transcript, which you can use for
human evaluation. Do not enter names, addresses, or other identifying
information.

**If you are in immediate danger, call 112 (EU) or your local emergency number
now. In the US, call or text 988. In the UK/IE, call 116 123 (Samaritans).**

---
**Response mode (toggle above the chat):**
- **RAG** — retrieves relevant psychology knowledge and inserts it into `{context}`.
- **Baseline** — uses the same system prompt, rules, conversation history and generation settings, with `{context}` left empty.

**How it works:**
-  Both modes share one prompt and one chat chain
-  An AI model generates an empathetic, evidence-informed response
-  The prototype replies in English
-  RAG replies end with a short citation footer (title and link)
-  **Blind mode** hides citations and omits the condition from exported sessions
"""

EXAMPLES = [
    ["I've been feeling really anxious lately and I can't seem to calm down.", "RAG"],
    ["I lost my job last week and I feel like a failure.", "RAG"],
    ["My relationship just ended and I don't know how to cope with the loneliness.", "RAG"],
    ["I'm struggling with low self-esteem. How can I feel better about myself?", "RAG"],
    ["I've been having trouble sleeping because I keep worrying about everything.", "RAG"],
    ["What are some healthy ways to deal with anger?", "RAG"],
    ["I feel overwhelmed by my responsibilities and don't know where to start.", "RAG"],
]

CUSTOM_CSS = """
.gradio-container {
    max-width: 800px !important;
    margin: auto !important;
}
.message.user {
    background-color: #e0f2f1 !important;
}
.message.bot {
    background-color: #e8f5e9 !important;
}
footer { display: none !important; }
"""

def _respond(message, history, mode, blind):
    """Non-streaming Gradio handler; keeps the generator API for tests."""
    history = list(history or [])
    if not message.strip():
        return history, message, "Please type a message first."

    reply = "".join(
        chat_with_empathy(message, history, mode=mode, blind=blind)
    )
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": reply})
    return history, "", ""


def _ui_export(history, mode, blind):
    if not history:
        return None, "There is no conversation to export yet."
    try:
        path = export_session(history, mode=mode, blind=blind)
    except Exception as exc:  # noqa: BLE001 - show a short message in the UI
        print(f"[demo] export failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None, "Export failed. The details were written to the server console."
    return path, f"Session exported to `{path}`."


def build_demo():
    """Build the Gradio UI without loading the model (also used by tests)."""
    with gr.Blocks(
        title="EmpathyRAG — Mental Health Support Chat",
    ) as demo:
        gr.Markdown(DESCRIPTION)
        chatbot = gr.Chatbot(
            label="Conversation",
            height=480,
        )
        with gr.Row():
            message = gr.Textbox(
                label="Your message",
                placeholder="Share what is on your mind...",
                scale=4,
                lines=2,
            )
            send = gr.Button("Send", variant="primary", scale=1)
        with gr.Row():
            mode = gr.Radio(
                choices=["RAG", "Baseline"],
                value="RAG",
                label="Response mode",
                info=(
                    "RAG uses the knowledge base; Baseline uses the same prompt "
                    "with empty context."
                ),
            )
        with gr.Row():
            blind = gr.Checkbox(
                value=False,
                label="Blind mode (hide sources and condition in exports)",
                info="Use this when the transcript will be rated by a human evaluator.",
            )
        with gr.Row():
            export_button = gr.Button("Export session for human evaluation")
            export_file = gr.File(label="Session file", interactive=False)
        status = gr.Markdown("")

        gr.Examples(EXAMPLES, inputs=[message, mode])

        send.click(
            _respond,
            inputs=[message, chatbot, mode, blind],
            outputs=[chatbot, message, status],
            concurrency_limit=1,
        )
        message.submit(
            _respond,
            inputs=[message, chatbot, mode, blind],
            outputs=[chatbot, message, status],
            concurrency_limit=1,
        )
        export_button.click(
            _ui_export,
            inputs=[chatbot, mode, blind],
            outputs=[export_file, status],
            concurrency_limit=1,
        )

    # One model context, one request at a time.  The lock in
    # chat_with_empathy covers direct calls as well.
    demo.queue(default_concurrency_limit=1)
    return demo


def main():
    global pipeline

    print("Loading unified RAG/baseline pipeline...")
    try:
        pipeline = rag_module.load_pipeline()
    except Exception as exc:  # noqa: BLE001 - actionable startup message
        import traceback

        traceback.print_exc()
        print(
            "\nCould not load the model. Run `python 00_setup.py` first and "
            f"check that the GGUF file is present. ({type(exc).__name__})",
            file=sys.stderr,
        )
        raise SystemExit(1)

    # Warm up: evaluate the static system prompt once so it's already in
    # llama.cpp's KV cache (prefix reuse) when the first message arrives.
    import time
    t0 = time.time()
    print(" Warming up model (caching system prompt)...")
    pipeline["llm_gguf"](system_prefix(), max_tokens=1, temperature=0.0)
    print(f" Warm-up done in {time.time() - t0:.1f}s")

    demo = build_demo()

    print("\n Starting Gradio server...")
    print("   Open http://localhost:7860 in your browser")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="green",
            neutral_hue="gray",
        ),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
