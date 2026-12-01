"""Regression tests for the shared RAG/baseline prompt."""

import unittest

import config
from utils import build_chat_prompt


class FakeLLM:
    """Minimal tokenizer interface used by ``build_chat_prompt``."""

    _gen_kwargs = {"max_tokens": 128}

    def n_ctx(self):
        return 2048

    def tokenize(self, data):
        # Approximate a real tokenizer: roughly four characters per token.
        return [0] * (len(data) // 4 + 1)


class PromptTests(unittest.TestCase):
    def test_rag_prompt_places_context_before_and_citation_note_after_question(self):
        prompt = build_chat_prompt(
            FakeLLM(),
            "I feel anxious.",
            [],
            "[1] mental_health_faq | Anxiety\nAnxiety can cause physical symptoms.",
        )
        self.assertEqual(prompt.count("<|im_start|>system"), 1)
        self.assertIn("BACKGROUND KNOWLEDGE", prompt)
        self.assertIn("[1] mental_health_faq", prompt)
        self.assertIn(config.CONTEXT_USAGE_NOTE, prompt)
        self.assertLess(prompt.index("USER MESSAGE:"), prompt.index(config.CONTEXT_USAGE_NOTE))
        # The note must be part of the user turn, not a second system turn.
        user_start = prompt.index("<|im_start|>user")
        assistant_start = prompt.index("<|im_start|>assistant")
        self.assertTrue(user_start < prompt.index(config.CONTEXT_USAGE_NOTE) < assistant_start)

    def test_baseline_prompt_has_no_context_or_citation_note(self):
        prompt = build_chat_prompt(FakeLLM(), "I feel anxious.", [], "")
        self.assertNotIn("BACKGROUND KNOWLEDGE", prompt)
        self.assertNotIn(config.CONTEXT_USAGE_NOTE, prompt)
        self.assertIn("USER MESSAGE: I feel anxious.", prompt)

    def test_history_is_preserved_in_order(self):
        prompt = build_chat_prompt(
            FakeLLM(),
            "And now?",
            [("user", "Earlier message"), ("assistant", "I hear you")],
            "",
        )
        self.assertIn("Earlier message", prompt)
        self.assertIn("I hear you", prompt)
        self.assertLess(prompt.index("Earlier message"), prompt.index("And now?"))


if __name__ == "__main__":
    unittest.main()
