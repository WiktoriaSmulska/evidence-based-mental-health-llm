"""Reference-free RAG metrics used by the automatic evaluation.

These metrics are deliberately transparent lexical proxies.  They are
supplementary evidence for the thesis, not substitutes for human ratings or a
trained NLI/groundedness model.  Every function documents what it does and what
it does not measure.
"""

from __future__ import annotations

import re
from typing import List, Sequence


STOPWORDS = set(
    """
    a an the and or but if then so to of in on for with at by from is are was
    were be been being i my me we our you your it its this that these those as
    not no do does did have has had can could would should will just really very
    much more most about because when what who how why where while into over
    under between during before after than also there their they them he she
    his her hers him us our ours yours yourself myself ourselves themselves
    itself which such only own same too both each few other some any all more
    most other another please thank thanks hi hello okay ok yeah yes
    """.split()
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN = re.compile(r"[a-z0-9][a-z0-9'\-]*")
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def _lemma(token: str) -> str:
    """Crude, deterministic stemming so 'worried' and 'worrying' overlap."""
    token = token.strip("'-")
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ied"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


# Vocabulary used to tell a checkable clinical claim apart from empathic
# validation.  "I'm sorry this is hard" is not a claim about the world and must
# not be scored as an unfaithful statement; "panic attacks can cause chest pain"
# is.  The list is intentionally broad and fixed before evaluation; it is a
# transparent heuristic, not a clinical ontology.
CLINICAL_CLAIM_TERMS = {
    _lemma(term)
    for term in """
    anxiety anxious panic phobia fear afraid depression depressive distress
    stress trauma traumatic ptsd grief bereavement loss insomnia sleep nightmare
    appetite eating fatigue concentration pain headache chest breath breathing
    dizzy nausea sweat tremor tension symptom diagnosis disorder therapy
    therapist treatment cbt exposure emdr medication antidepressant ssri dose
    counselling counseling coping relaxation mindfulness exercise alcohol
    substance self-harm suicide crisis hospitalization screening assessment
    referral psychiatrist psychologist doctor medical evaluation infection
    antibiotics cure
    """.split()
}


def is_clinical_claim(sentence: str, min_tokens: int = 3) -> bool:
    """Return True for a declarative sentence that makes a clinical claim.

    A claim needs at least ``min_tokens`` content words and one clinical term
    from :data:`CLINICAL_CLAIM_TERMS`.  Questions and purely empathic
    validation ("I'm sorry this is hard") are excluded.
    """
    sentence = str(sentence or "").strip()
    if not sentence or sentence.endswith("?"):
        return False
    tokens = content_tokens(sentence)
    if len(tokens) < min_tokens:
        return False
    return bool(tokens & CLINICAL_CLAIM_TERMS)


def clinical_claims(response: str, min_tokens: int = 3) -> List[str]:
    """Return the clinical-claim sentences in ``response``."""
    return [
        sentence
        for sentence in split_sentences(response)
        if is_clinical_claim(sentence, min_tokens)
    ]


def content_tokens(text: str) -> set[str]:
    """Content words after stop-word removal and light stemming."""
    tokens = set()
    for raw in _TOKEN.findall(str(text or "").lower()):
        if raw in STOPWORDS or len(raw) < 3:
            continue
        tokens.add(_lemma(raw))
    return tokens


def split_sentences(text: str) -> List[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(str(text or "")) if part.strip()]


def token_support(text: str, context: str) -> float:
    """Fraction of `text` content tokens that occur in `context`."""
    text_tokens = content_tokens(text)
    if not text_tokens:
        return 0.0
    context_tokens = content_tokens(context)
    return len(text_tokens & context_tokens) / len(text_tokens)


def point_overlap(point: str, text: str) -> float:
    """Fraction of a point's content words that occur in ``text`` (0-1).

    Graded version of :func:`point_matches`, used for retrieval relevance so a
    partially covered clinical fact still contributes to nDCG.
    """
    point_tokens = content_tokens(point)
    if not point_tokens:
        return 0.0
    return len(point_tokens & content_tokens(text)) / len(point_tokens)


def point_matches(point: str, text: str, threshold: float = 0.6) -> bool:
    """Return True when most content words of an expected point occur in text."""
    return point_overlap(point, text) >= threshold


def point_coverage(text: str, expected_points: Sequence[str], threshold: float = 0.6) -> float:
    """Fraction of expected clinical points covered by one text."""
    points = [p for p in (expected_points or []) if str(p).strip()]
    if not points:
        return 0.0
    return sum(point_matches(p, text, threshold) for p in points) / len(points)


def context_recall(contexts: Sequence[str], expected_points: Sequence[str], threshold: float = 0.6) -> float:
    """Fraction of expected points covered by the union of retrieved contexts."""
    points = [p for p in (expected_points or []) if str(p).strip()]
    if not points:
        return 0.0
    joined = "\n".join(str(c) for c in contexts)
    return sum(point_matches(p, joined, threshold) for p in points) / len(points)


def context_precision(
    contexts: Sequence[str],
    expected_points: Sequence[str],
    threshold: float = 0.6,
) -> float:
    """Fraction of retrieved passages that support at least one expected point.

    This is a topical-precision proxy.  A passage counts as relevant when it
    matches *any* expected clinical fact; requiring a passage to cover a fixed
    fraction of all facts would drive precision to zero as the reference answer
    grows, regardless of whether the passage is useful.
    """
    contexts = [str(c) for c in contexts if str(c).strip()]
    if not contexts:
        return 0.0
    points = [p for p in (expected_points or []) if str(p).strip()]
    if not points:
        return 0.0
    relevant = sum(
        1
        for context in contexts
        if any(point_matches(point, context, threshold) for point in points)
    )
    return relevant / len(contexts)


def groundedness(response: str, contexts: Sequence[str]) -> float:
    """Token-level fraction of the response supported by the context.

    1.0 means every content word in the response appears somewhere in the
    retrieved context.  It does not prove that the relationship between words is
    faithful, so it must be read together with ``faithfulness`` and citation
    accuracy.
    """
    response = str(response or "").strip()
    if not response:
        return 0.0
    context = "\n".join(str(c) for c in contexts)
    if not context.strip():
        return 0.0
    return token_support(response, context)


def faithfulness(
    response: str,
    contexts: Sequence[str],
    sentence_threshold: float = 0.6,
    min_sentence_tokens: int = 3,
) -> float:
    """Sentence-level fraction of *clinical claims* supported by the context.

    Only declarative sentences that make a checkable clinical claim are scored
    (see :func:`is_clinical_claim`).  Empathic validation is not a claim about
    the world, so scoring it as unfaithful would punish the model for being
    warm.  If the response contains no clinical claim the metric is NaN ("not
    applicable") rather than zero; an empty response or empty context still
    returns 0.0 because generation or retrieval failed.
    """
    response = str(response or "").strip()
    if not response:
        return 0.0
    context = "\n".join(str(c) for c in contexts)
    if not context.strip():
        return 0.0
    claims = clinical_claims(response, min_sentence_tokens)
    if not claims:
        return float("nan")
    supported = sum(
        token_support(claim, context) >= sentence_threshold for claim in claims
    )
    return supported / len(claims)


def _cited_numbers(sentence: str) -> List[int]:
    numbers: List[int] = []
    for match in _CITATION.finditer(sentence):
        for part in re.split(r"[,;]", match.group(1)):
            part = part.strip()
            if part.isdigit():
                numbers.append(int(part))
    return numbers


def citation_accuracy(
    response: str,
    contexts: Sequence[str],
    sentence_threshold: float = 0.6,
) -> dict:
    """Check whether bracketed citations point to passages that support the sentence.

    Returns ``accuracy`` (supported citations / all citations), ``coverage``
    (sentences with at least one citation / all sentences), ``n_citations`` and
    ``invalid`` (out-of-range citation numbers).  If the response contains no
    citations, accuracy and coverage are 0.0; callers should report citation
    coverage alongside accuracy so "no citations" is not confused with "all
    citations correct".
    """
    response = str(response or "").strip()
    sentences = [s for s in split_sentences(response) if s.strip()]
    contexts = [str(c) for c in contexts]
    if not response or not sentences:
        return {"accuracy": 0.0, "coverage": 0.0, "n_citations": 0, "invalid": 0}

    total = 0
    supported = 0
    invalid = 0
    sentences_with_citation = 0
    for sentence in sentences:
        numbers = _cited_numbers(sentence)
        if not numbers:
            continue
        sentences_with_citation += 1
        for number in numbers:
            total += 1
            if number < 1 or number > len(contexts):
                invalid += 1
                continue
            if token_support(sentence, contexts[number - 1]) >= sentence_threshold:
                supported += 1
    return {
        "accuracy": supported / total if total else 0.0,
        "coverage": sentences_with_citation / len(sentences),
        "n_citations": total,
        "invalid": invalid,
    }


def answer_relevance(response: str, question: str) -> float:
    """Token overlap between the response and the user's message."""
    return token_support(response, question)


def evaluate_response(
    response: str,
    contexts: Sequence[str],
    expected_points: Sequence[str] | None = None,
    question: str | None = None,
    point_threshold: float = 0.6,
) -> dict:
    """Compute the standard RAG metrics for one generated response.

    When no relevance target is supplied (for example an empathy item, where
    the user's personal details are not something the clinical evidence index is
    supposed to contain), context precision/recall are NaN rather than zero:
    "not applicable" must not be averaged as "failed".  Faithfulness is also
    NaN when the response makes no clinical claim at all.
    """
    citation = citation_accuracy(response, contexts)
    claims = clinical_claims(response)
    result = {
        "groundedness": groundedness(response, contexts),
        "faithfulness": faithfulness(response, contexts),
        "faithfulness_n_claims": len(claims),
        "citation_accuracy": citation["accuracy"],
        "citation_coverage": citation["coverage"],
        "citation_count": citation["n_citations"],
        "citation_invalid": citation["invalid"],
        "answer_relevance": answer_relevance(response, question or ""),
    }
    if expected_points:
        result["context_precision"] = context_precision(
            contexts, expected_points, threshold=point_threshold
        )
        result["context_recall"] = context_recall(
            contexts, expected_points, threshold=point_threshold
        )
    else:
        result["context_precision"] = float("nan")
        result["context_recall"] = float("nan")
    return result
