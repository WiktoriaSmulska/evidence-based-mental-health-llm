"""Text cleaning and data-quality helpers for EmpathyRAG.

The helpers in this module are deliberately dependency-light so they can be
used by data preparation, the knowledge-base builder, and tests without loading
an embedding model.  They do not make clinical judgements: they only remove
formatting artefacts, repair common encoding damage, and normalise whitespace.
"""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from typing import Iterable

import pandas as pd


# ---------------------------------------------------------------------------
# Encoding and HTML repair
# ---------------------------------------------------------------------------

# Common UTF-8-decoded-as-cp1252 sequences.  The replacement character (U+FFFD)
# is handled separately because it cannot be repaired reliably; in these
# datasets it almost always replaces an apostrophe.
_MOJIBAKE_REPLACEMENTS = (
    ("\u00e2\u20ac\u2122", "'"),
    ("\u00e2\u20ac\u02dc", "'"),
    ("\u00e2\u20ac\u0153", '"'),
    ("\u00e2\u20ac\u009d", '"'),
    ("\u00e2\u20ac\u201c", "-"),
    ("\u00e2\u20ac\u201d", "-"),
    ("\u00e2\u20ac\u00a6", "..."),
    ("\u00c2\u00a0", " "),
    ("\u00c2 ", " "),
    ("\u00c2", ""),
    ("\x92", "'"),
    ("\x91", "'"),
    ("\x93", '"'),
    ("\x94", '"'),
    ("\x96", "-"),
    ("\x97", "-"),
    ("\x85", "..."),
)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_BREAKS = re.compile(r"(?i)<\s*br\s*/?\s*>")
_HTML_PARAGRAPH_END = re.compile(r"(?i)</\s*p\s*>")
_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[{])\s+")

# Signs that a DataFrame cell was written from a pandas Series rather than a
# string.  These appeared in an earlier CounselChat loader.
_SERIES_ARTIFACT_PATTERNS = (
    "dtype: object",
    "dtype: int64",
    "dtype: float64",
    "Name: question",
    "Name: answer",
    "Series(",
    "Length: ",
)


def _coerce_text(value) -> str:
    """Return a string, mapping None/NaN/NA to an empty string."""
    if value is None:
        return ""
    try:
        missing = pd.isna(value)
        if isinstance(missing, bool) and missing:
            return ""
    except Exception:
        pass
    return str(value)


def fix_mojibake(text: str) -> str:
    """Repair common encoding damage without changing the underlying meaning."""
    text = _coerce_text(text)
    for bad, good in _MOJIBAKE_REPLACEMENTS:
        text = text.replace(bad, good)
    # U+FFFD is usually a lost apostrophe in these datasets ("I�m" -> "I'm").
    text = text.replace("\ufffd", "'")
    return text


def strip_html(text: str) -> str:
    """Convert simple HTML to plain text.

    Dataset answers occasionally contain ``<br>``, ``<p>``, or entity escapes.
    We deliberately do not use a full browser parser: a deterministic regex
    pass is easier to audit and avoids pulling in another dependency.
    """
    text = _coerce_text(text)
    text = _HTML_BREAKS.sub("\n", text)
    text = _HTML_PARAGRAPH_END.sub("\n\n", text)
    text = _HTML_TAG.sub(" ", text)
    return html.unescape(text)


def normalize_whitespace(text: str) -> str:
    """Normalise Unicode, whitespace, NBSP, and zero-width characters."""
    text = _coerce_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = (
        text.replace("\xa0", " ")
        .replace("\u200b", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
        .replace("\ufeff", "")
    )
    text = _CONTROL_CHARS.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NEWLINE.sub("\n\n", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub(r"\1", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline used for every knowledge-base document."""
    return normalize_whitespace(strip_html(fix_mojibake(text)))


def has_series_artifacts(text: str) -> bool:
    """Return True when a cell contains a dumped pandas Series."""
    text = "" if text is None else str(text)
    if any(pattern in text for pattern in _SERIES_ARTIFACT_PATTERNS):
        return True
    # A Series dump often contains "0    value" followed by "1    value" at the
    # start of lines.  Require at least three spaces and two numbered lines to
    # avoid rejecting ordinary numbered lists.
    numbered = re.findall(r"(?m)^\s*\d+\s{3,}\S", text)
    return len(numbered) >= 2


def is_low_quality(text: str, min_chars: int = 40) -> bool:
    """Heuristic filter for empty, truncated, artefact-laden cells."""
    text = clean_text(text)
    if len(text) < min_chars:
        return True
    if has_series_artifacts(text):
        return True
    # A cell that is almost entirely punctuation or a single repeated character
    # is not useful evidence.
    alnum = sum(ch.isalnum() for ch in text)
    if alnum / max(len(text), 1) < 0.25:
        return True
    if len(set(text.lower())) <= 3:
        return True
    return False


# ---------------------------------------------------------------------------
# Source-specific document construction
# ---------------------------------------------------------------------------

def build_faq_document(question: str, answer: str) -> str:
    return f"Question: {clean_text(question)}\nAnswer: {clean_text(answer)}"


def build_counsel_chat_document(
    question_title: str,
    question_text: str,
    topic: str,
    answer_text: str,
) -> str:
    """Compose a CounselChat document from explicit, named columns.

    The previous loader renamed every column containing "question" or "answer"
    to the same names.  ``row["question"]`` then became a pandas Series and the
    f-string stored a Series dump in the knowledge base.  This function takes
    the five fields explicitly so that cannot happen again.
    """
    title = clean_text(question_title)
    body = clean_text(question_text)
    topic = clean_text(topic)
    answer = clean_text(answer_text)

    parts = []
    if title:
        parts.append(f"Therapy question: {title}")
    if body and normalize_for_compare(body) != normalize_for_compare(title):
        parts.append(f"Details: {body}")
    if topic:
        parts.append(f"Topic: {topic}")
    if answer:
        parts.append(f"Counselor answer: {answer}")
    return "\n".join(parts)


def build_empathetic_example_document(
    emotion: str, speaker_message: str, empathetic_response: str
) -> str:
    return (
        f"Emotion: {clean_text(emotion)}\n"
        f"User: {clean_text(speaker_message)}\n"
        f"Empathetic response: {clean_text(empathetic_response)}"
    )


def build_pubmed_document(title: str, abstract: str, conclusions: str) -> str:
    """Use the abstract and conclusions, not the whole article body."""
    title = clean_text(title)
    abstract = clean_text(abstract)
    conclusions = clean_text(conclusions)
    parts = [f"Title: {title}"] if title else []
    if abstract:
        parts.append(f"Abstract: {abstract}")
    if conclusions and normalize_for_compare(conclusions) not in normalize_for_compare(abstract):
        parts.append(f"Conclusions: {conclusions}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Deduplication and reporting
# ---------------------------------------------------------------------------

def normalize_for_compare(text: str) -> str:
    """Case/space-insensitive form used for duplicate detection."""
    return re.sub(r"\s+", " ", clean_text(text)).strip().lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_compare(text).encode("utf-8")).hexdigest()


def deduplicate_frame(
    df: pd.DataFrame,
    subset: str = "document",
    keep: str = "first",
) -> tuple[pd.DataFrame, int]:
    """Drop rows with duplicate normalised text; return (frame, removed_count)."""
    if df.empty:
        return df.copy(), 0
    keys = df[subset].map(normalize_for_compare)
    mask = ~keys.duplicated(keep=keep)
    removed = int((~mask).sum())
    return df.loc[mask].copy(), removed


def dataframe_quality_summary(df: pd.DataFrame, text_column: str = "document") -> dict:
    """Small, serialisable quality report for a prepared source table."""
    if df.empty:
        return {"rows": 0}
    text = df[text_column].astype(str)
    return {
        "rows": int(len(df)),
        "sources": {str(k): int(v) for k, v in df.get("source", pd.Series()).value_counts().items()},
        "empty_documents": int((text.str.strip() == "").sum()),
        "short_documents_lt_40": int((text.str.len() < 40).sum()),
        "documents_with_html": int(text.str.contains(r"<[^>]+>", regex=True).sum()),
        "documents_with_nbsp": int(text.str.contains("\xa0", regex=False).sum()),
        "documents_with_series_artifacts": int(text.map(has_series_artifacts).sum()),
        "duplicate_documents": int(text.map(normalize_for_compare).duplicated().sum()),
        "mean_chars": round(float(text.str.len().mean()), 1),
        "median_chars": round(float(text.str.len().median()), 1),
    }


def ensure_metadata_columns(
    df: pd.DataFrame, columns: Iterable[str] = ("source_id", "title", "url", "topic", "license")
) -> pd.DataFrame:
    """Add missing citation metadata columns as empty strings."""
    df = df.copy()
    for column in columns:
        if column not in df.columns:
            df[column] = ""
        else:
            df[column] = df[column].fillna("").astype(str)
    return df
