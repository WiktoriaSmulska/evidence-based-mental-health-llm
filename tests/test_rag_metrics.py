"""Tests for the reference-free RAG metrics."""

import math
import unittest

from rag_metrics import (
    citation_accuracy,
    clinical_claims,
    context_precision,
    context_recall,
    faithfulness,
    groundedness,
    is_clinical_claim,
    point_coverage,
)


class GroundednessTests(unittest.TestCase):
    def test_grounded_response(self):
        context = ["Cognitive behavioural therapy helps reduce anxiety symptoms."]
        response = "Cognitive behavioural therapy can help reduce anxiety symptoms."
        self.assertGreater(groundedness(response, context), 0.7)
        self.assertEqual(faithfulness(response, context), 1.0)

    def test_ungrounded_response(self):
        context = ["Cognitive behavioural therapy helps reduce anxiety."]
        response = "Antibiotics cure viral infections and are always safe."
        self.assertLess(groundedness(response, context), 0.4)
        self.assertEqual(faithfulness(response, context), 0.0)

    def test_empty_context_or_response(self):
        self.assertEqual(groundedness("Some response", []), 0.0)
        self.assertEqual(faithfulness("", ["some context"]), 0.0)

    def test_empathic_validation_is_not_a_claim(self):
        self.assertFalse(is_clinical_claim("I'm really sorry this has been so hard."))
        self.assertTrue(math.isnan(faithfulness(
            "I'm really sorry this has been so hard. You deserve support.",
            ["Cognitive behavioural therapy reduces anxiety."],
        )))

    def test_mixed_claims_are_scored_individually(self):
        context = ["Cognitive behavioural therapy reduces anxiety symptoms."]
        response = (
            "I'm sorry this is difficult. "
            "Cognitive behavioural therapy reduces anxiety symptoms [1]. "
            "Antibiotics cure viral infections."
        )
        self.assertEqual(len(clinical_claims(response)), 2)
        self.assertEqual(faithfulness(response, context), 0.5)


class ContextMetricTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            "refer for cognitive behavioural therapy",
            "screen for suicidal ideation",
            "discuss sleep hygiene",
        ]

    def test_context_recall_counts_union(self):
        contexts = [
            "Refer the patient for cognitive behavioural therapy.",
            "Screen for suicidal ideation at every visit.",
        ]
        self.assertAlmostEqual(context_recall(contexts, self.points), 2 / 3, places=2)

    def test_context_precision_counts_relevant_passages(self):
        contexts = [
            "Refer for cognitive behavioural therapy.",
            "The weather in Warsaw is cold today.",
        ]
        self.assertAlmostEqual(context_precision(contexts, self.points), 0.5)

    def test_context_precision_accepts_one_matching_fact_among_many(self):
        points = [f"clinical fact number {index} about treatment" for index in range(10)]
        contexts = [
            "Clinical fact number 3 about treatment is relevant.",
            "The weather in Warsaw is cold today.",
        ]
        self.assertAlmostEqual(context_precision(contexts, points), 0.5)

    def test_point_coverage(self):
        text = "Screen for suicidal ideation and discuss sleep hygiene."
        self.assertAlmostEqual(point_coverage(text, self.points), 2 / 3, places=2)


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.contexts = [
            "Cognitive behavioural therapy reduces anxiety symptoms.",
            "Sleep hygiene includes a regular sleep schedule.",
        ]

    def test_supported_citation(self):
        response = "Cognitive behavioural therapy reduces anxiety symptoms [1]."
        result = citation_accuracy(response, self.contexts)
        self.assertEqual(result["n_citations"], 1)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["coverage"], 1.0)

    def test_invalid_citation(self):
        response = "Cognitive behavioural therapy reduces anxiety symptoms [3]."
        result = citation_accuracy(response, self.contexts)
        self.assertEqual(result["invalid"], 1)
        self.assertEqual(result["accuracy"], 0.0)

    def test_no_citation_reports_zero_coverage(self):
        response = "Cognitive behavioural therapy reduces anxiety symptoms."
        result = citation_accuracy(response, self.contexts)
        self.assertEqual(result["n_citations"], 0)
        self.assertEqual(result["coverage"], 0.0)
        self.assertEqual(result["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
