"""Tests for demo response cleaning, citations, and human-evaluation export."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import tempfile
import unittest

from langchain_core.documents import Document


class DemoCleanerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gradio  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            raise unittest.SkipTest(f"gradio unavailable: {exc}")
        cls.demo = importlib.import_module("05_web_demo")

    def test_chat_template_tokens_are_removed_generically(self):
        text = (
            "<|im_start|>assistant\nI hear you.<|im_end|> "
            "<|endoftext|>That sounds hard."
        )
        cleaned = self.demo._clean_response(text, max_questions=1)
        self.assertNotIn("<|", cleaned)
        self.assertNotIn("|>", cleaned)
        self.assertIn("I hear you.", cleaned)
        self.assertIn("That sounds hard.", cleaned)

    def test_question_limit_counts_sentences_not_lines(self):
        cleaned = self.demo._clean_response(
            "I hear you. What happened? How did that feel? What next?",
            max_questions=1,
        )
        self.assertLessEqual(cleaned.count("?"), 1)
        self.assertIn("I hear you.", cleaned)

    def test_cheerful_opener_is_removed(self):
        cleaned = self.demo._clean_response("Great! I hear you.", max_questions=1)
        self.assertTrue(cleaned.startswith("I hear you."))

    def test_acceptance_variant_leads_to_technique_guidance(self):
        self.assertTrue(self.demo._is_acceptance("i will try"))
        turns = [
            ("user", "I feel anxious."),
            (
                "assistant",
                "It sounds like you're anxious. One small step is to try "
                "some deep breathing exercises. Would you like to give that a try?",
            ),
            ("user", "i will try"),
        ]
        repaired = self.demo._finalize_response(
            "Thank you for letting me know. Let's take that one step further "
            "and try to identify a specific aspect. Can you think of something "
            "in particular at work?",
            turns,
            "i will try",
            [],
        )
        self.assertIn("slow breathing", repaired)
        self.assertNotIn("Can you think", repaired)
        self.assertIn("How does your body feel", repaired)

    def test_stuck_answer_stops_probing_and_adds_concrete_step(self):
        message = (
            "i think it nothing particullar just a lot of things in collage "
            "and a lot of thing in work"
        )
        self.assertTrue(self.demo._is_dont_know(message))
        repaired = self.demo._finalize_response(
            "Let's try to break it down a bit more. This might help make it "
            "feel less overwhelming. [2]",
            [],
            message,
            [],
        )
        self.assertNotIn("[2]", repaired)
        self.assertIn("writing down everything", repaired)
        self.assertIn("Let me know how that goes", repaired)

    def test_really_do_not_know_is_treated_as_stuck(self):
        message = "i do not really know what to do"
        self.assertTrue(self.demo._is_dont_know(message))
        repaired = self.demo._finalize_response(
            "I'm really sorry to hear you're feeling so anxious right now. "
            "I'm here if you want to keep talking about this.",
            [],
            message,
            [],
        )
        self.assertIn("writing down everything", repaired)
        self.assertTrue(repaired.endswith("Let me know how that goes."))

    def test_redundant_empathy_opener_is_not_duplicated(self):
        turns = [("assistant", "It sounds like you're anxious.")]
        varied = self.demo._vary_repeated_formulas(
            "From what you've shared, It sounds like work and college are hard.",
            turns,
        )
        self.assertEqual(
            varied,
            "From what you've shared, work and college are hard.",
        )

    def test_repeated_sorry_opener_is_varied(self):
        turns = [
            ("assistant", "I'm really sorry to hear you're feeling anxious."),
        ]
        varied = self.demo._vary_repeated_formulas(
            "I'm really sorry to hear you're feeling tired.",
            turns,
        )
        self.assertNotIn("sorry to hear", varied)
        self.assertIn("I can hear that", varied)

    def test_repeated_i_can_see_opener_is_varied(self):
        turns = [("assistant", "I can see you're anxious.")]
        varied = self.demo._vary_repeated_formulas(
            "I can see you're tired.",
            turns,
        )
        self.assertNotIn("I can see", varied)
        self.assertIn("I can tell", varied)

    def test_dangling_citation_is_removed_without_sources(self):
        self.assertEqual(
            self.demo._validate_citations("I hear you [2].", []),
            "I hear you.",
        )
        self.assertEqual(
            self.demo._validate_citations("I hear you [2].", [object()]),
            "I hear you.",
        )

    def test_citation_is_kept_when_matching_source_exists(self):
        self.assertEqual(
            self.demo._validate_citations("I hear you [2].", [object(), object()]),
            "I hear you [2].",
        )

    def test_repeated_stock_formulas_are_varied(self):
        turns = [
            (
                "assistant",
                "It sounds like you're overwhelmed. Thank you for sharing that.",
            )
        ]
        varied = self.demo._vary_repeated_formulas(
            "It sounds like you're tired. Thank you for sharing that.",
            turns,
        )
        self.assertNotIn("It sounds like", varied)
        self.assertNotIn("Thank you for sharing that", varied)
        self.assertIn("From what you're saying", varied)
        self.assertIn("I appreciate you sharing that", varied)

        generic = self.demo._vary_repeated_formulas(
            "Thank you for being here.",
            [("assistant", "Thank you for listening.")],
        )
        self.assertNotIn("Thank you for", generic)
        self.assertIn("I appreciate your", generic)

    def test_polish_greeting_is_normalised_to_english(self):
        self.assertEqual(
            self.demo._enforce_english("Hej! It sounds like you're reaching out."),
            "Hi! It sounds like you're reaching out.",
        )

    def test_statement_without_question_gets_a_closure(self):
        closed = self.demo._ensure_closure("Let's try a breathing exercise.")
        self.assertIn("Let me know how that goes", closed)

    def test_repeated_closure_is_varied(self):
        turns = [
            (
                "assistant",
                "That sounds hard. I'm here if you want to keep talking about this.",
            )
        ]
        closed = self.demo._ensure_closure("That sounds really hard.", turns)
        self.assertNotIn("I'm here if you want to keep talking", closed)
        self.assertIn("We can keep going at your pace.", closed)

    def test_vague_reply_enriches_the_retrieval_query(self):
        turns = [
            ("user", "hello"),
            ("assistant", "Hi! How are you feeling today?"),
            (
                "user",
                "I've been feeling really anxious lately and I can't seem to calm down.",
            ),
            ("assistant", "I hear you."),
            ("user", "work and collage"),
        ]
        query = self.demo._retrieval_query(
            "i do not really know what to do",
            turns,
        )
        self.assertIn("anxious", query)
        self.assertIn("work and collage", query)
        self.assertNotIn("hello", query)

    def test_sources_footer_is_stripped_from_history(self):
        text = "I hear you.\n\n_Sources: [Anxiety](https://example.org)_"
        self.assertEqual(self.demo._strip_sources(text), "I hear you.")

    def test_citation_footer_has_titles_links_and_deduplicates(self):
        documents = [
            Document(
                page_content="Anxiety advice",
                metadata={
                    "title": "Anxiety FAQ",
                    "url": "https://example.org/anxiety",
                    "source": "mental_health_faq",
                },
            ),
            Document(
                page_content="Same source again",
                metadata={
                    "title": "Anxiety FAQ",
                    "url": "https://example.org/anxiety",
                    "source": "mental_health_faq",
                },
            ),
            Document(
                page_content="No link",
                metadata={"title": "PubMed review", "source": "pubmed_pmc"},
            ),
            Document(
                page_content="Unsafe link",
                metadata={
                    "title": "Bad source",
                    "url": "javascript:alert(1)",
                    "source": "unknown",
                },
            ),
        ]
        footer = self.demo._format_sources(documents)
        self.assertEqual(footer.count("[Anxiety FAQ]"), 1)
        self.assertIn("https://example.org/anxiety", footer)
        self.assertIn("PubMed review (pubmed_pmc)", footer)
        self.assertNotIn("javascript:", footer)
        self.assertIn("Bad source", footer)

    def test_citation_footer_is_empty_without_documents(self):
        self.assertEqual(self.demo._format_sources([]), "")

    def test_blind_export_omits_sources_and_condition(self):
        history = [
            {"role": "user", "content": "I feel anxious."},
            {
                "role": "assistant",
                "content": "I hear you.\n\n_Sources: [Anxiety](https://example.org)_",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            original = self.demo.config.DEMO_EXPORT_DIR
            self.demo.config.DEMO_EXPORT_DIR = tmp
            try:
                path = self.demo.export_session(history, mode="RAG", blind=True)
                self.assertTrue(os.path.isfile(path))
                with open(path, encoding="utf-8") as handle:
                    exported = json.load(handle)
            finally:
                self.demo.config.DEMO_EXPORT_DIR = original

        self.assertEqual(exported["schema"], "empathyrag-human-evaluation-session-v1")
        self.assertTrue(exported["blind"])
        self.assertIsNone(exported["mode"])
        self.assertNotIn("Sources", json.dumps(exported))
        self.assertEqual(
            [turn["role"] for turn in exported["turns"]], ["user", "assistant"]
        )
        self.assertEqual(exported["turns"][1]["content"], "I hear you.")

    def test_non_blind_export_records_condition(self):
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            original = self.demo.config.DEMO_EXPORT_DIR
            self.demo.config.DEMO_EXPORT_DIR = tmp
            try:
                path = self.demo.export_session(history, mode="Baseline", blind=False)
                with open(path, encoding="utf-8") as handle:
                    exported = json.load(handle)
            finally:
                self.demo.config.DEMO_EXPORT_DIR = original
        self.assertFalse(exported["blind"])
        self.assertEqual(exported["mode"], "Baseline")

    def test_non_blind_export_keeps_citation_footer(self):
        history = [
            {"role": "user", "content": "I feel anxious."},
            {
                "role": "assistant",
                "content": "I hear you.\n\n_Sources: [Anxiety](https://example.org)_",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            original = self.demo.config.DEMO_EXPORT_DIR
            self.demo.config.DEMO_EXPORT_DIR = tmp
            try:
                path = self.demo.export_session(history, mode="RAG", blind=False)
                with open(path, encoding="utf-8") as handle:
                    exported = json.load(handle)
            finally:
                self.demo.config.DEMO_EXPORT_DIR = original
        self.assertIn("Sources", exported["turns"][1]["content"])
        self.assertIn("https://example.org", exported["turns"][1]["content"])

    def test_errors_do_not_leak_internal_details(self):
        class BrokenPipeline(dict):
            def __getitem__(self, key):
                raise RuntimeError("secret-token-123")

        self.demo.pipeline = BrokenPipeline()
        with contextlib.redirect_stderr(io.StringIO()):
            output = "".join(
                self.demo.chat_with_empathy("I feel anxious.", [], "RAG")
            )
        self.assertNotIn("secret-token-123", output)
        self.assertNotIn("RuntimeError", output)
        self.assertIn("something went wrong", output.lower())

    def test_ui_builds_without_loading_the_model(self):
        demo = self.demo.build_demo()
        self.assertIsNotNone(demo)
        self.assertGreater(len(demo.config.get("components", [])), 0)


if __name__ == "__main__":
    unittest.main()
