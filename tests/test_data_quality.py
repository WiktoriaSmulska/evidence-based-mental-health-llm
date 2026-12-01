"""Tests for the P1 text-cleaning and source-composition helpers."""

import unittest

from data_quality import (
    build_counsel_chat_document,
    build_faq_document,
    build_pubmed_document,
    clean_text,
    dataframe_quality_summary,
    deduplicate_frame,
    has_series_artifacts,
    is_low_quality,
)
import pandas as pd


class TextCleaningTests(unittest.TestCase):
    def test_removes_nbsp_and_html(self):
        raw = "Hello&nbsp;world<br>Second line&nbsp;here"
        cleaned = clean_text(raw)
        self.assertNotIn("\xa0", cleaned)
        self.assertNotIn("<br>", cleaned)
        self.assertIn("Hello world", cleaned)
        self.assertIn("Second line here", cleaned)

    def test_repairs_common_mojibake(self):
        raw = "I\u00e2\u20ac\u2122m anxious and I\ufffdm tired"
        cleaned = clean_text(raw)
        self.assertIn("I'm anxious", cleaned)
        self.assertNotIn("\u00e2", cleaned)

    def test_collapses_whitespace_and_control_characters(self):
        raw = "  one\x00   two\n\n\nthree  "
        self.assertEqual(clean_text(raw), "one two\n\nthree")

    def test_series_artifact_detection(self):
        corrupted = (
            "Therapy Q: 0    Do I have too many issues?\n"
            "1    Another question\n"
            "Name: question, dtype: object\n"
            "Counselor: 0    An answer\n"
            "Name: answer, dtype: object"
        )
        self.assertTrue(has_series_artifacts(corrupted))
        self.assertTrue(is_low_quality(corrupted, min_chars=10))
        self.assertFalse(has_series_artifacts("A normal therapeutic answer."))

    def test_series_artifact_not_triggered_by_short_numbered_list(self):
        text = "1  First step\n2  Second step"
        self.assertFalse(has_series_artifacts(text))


class DocumentBuilderTests(unittest.TestCase):
    def test_counsel_chat_uses_explicit_columns(self):
        document = build_counsel_chat_document(
            "Do I have too many issues?",
            "I have a long history of depression.",
            "depression",
            "It sounds like you have been carrying a lot.",
        )
        self.assertIn("Therapy question: Do I have too many issues?", document)
        self.assertIn("Details: I have a long history of depression.", document)
        self.assertIn("Topic: depression", document)
        self.assertIn("Counselor answer: It sounds like", document)
        self.assertNotIn("Series", document)
        self.assertNotIn("dtype:", document)

    def test_counsel_chat_does_not_duplicate_title_as_body(self):
        document = build_counsel_chat_document(
            "Same title", "Same title", "anxiety", "An answer."
        )
        self.assertEqual(document.count("Same title"), 1)

    def test_faq_document(self):
        document = build_faq_document("What is anxiety?", "Anxiety is a normal response.")
        self.assertTrue(document.startswith("Question: What is anxiety?"))
        self.assertIn("Answer: Anxiety is a normal response.", document)

    def test_pubmed_document_uses_abstract_and_conclusions(self):
        document = build_pubmed_document(
            "A systematic review",
            "Abstract text about CBT.",
            "Conclusion text about CBT.",
        )
        self.assertIn("Title: A systematic review", document)
        self.assertIn("Abstract: Abstract text about CBT.", document)
        self.assertIn("Conclusions: Conclusion text about CBT.", document)


class DeduplicationTests(unittest.TestCase):
    def test_deduplicate_frame_normalises_case_and_space(self):
        frame = pd.DataFrame(
            {
                "document": ["Hello  world", " hello world ", "Different"],
                "source": ["a", "a", "b"],
            }
        )
        result, removed = deduplicate_frame(frame)
        self.assertEqual(len(result), 2)
        self.assertEqual(removed, 1)

    def test_quality_summary(self):
        frame = pd.DataFrame(
            {
                "document": [
                    "A long enough document about anxiety and coping.",
                    "A long enough document about anxiety and coping.",
                    "Short",
                ],
                "source": ["faq", "faq", "faq"],
            }
        )
        summary = dataframe_quality_summary(frame)
        self.assertEqual(summary["rows"], 3)
        self.assertEqual(summary["duplicate_documents"], 1)
        self.assertEqual(summary["short_documents_lt_40"], 1)


if __name__ == "__main__":
    unittest.main()
