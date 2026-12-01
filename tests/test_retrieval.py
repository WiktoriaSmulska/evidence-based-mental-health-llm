"""Tests for the dual-index retrieval layer and retrieval metrics."""

import unittest

from langchain_core.documents import Document

from retrieval import (
    DualIndexRetriever,
    format_context_documents,
    hit_rate_at_k,
    ndcg_at_k,
    reciprocal_rank_at_k,
    retrieval_metrics_for_ranking,
)


class FakeEmbeddings:
    """Deterministic 4-dimensional embeddings for MMR tests."""

    DIMENSIONS = ("anxiety", "sleep", "depression", "work")

    def _vector(self, text):
        lowered = str(text).lower()
        return [1.0 if word in lowered else 0.0 for word in self.DIMENSIONS]

    def embed_query(self, text):
        return self._vector(text)

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]


class FakeStore:
    def __init__(self, rows):
        # rows: list of (Document, distance)
        self.rows = list(rows)
        self.embeddings = FakeEmbeddings()

    def similarity_search_with_score(self, query, k=4):
        query_vector = self.embeddings.embed_query(query)
        scored = []
        for document, distance in self.rows:
            vector = self.embeddings.embed_query(document.page_content)
            overlap = sum(a * b for a, b in zip(query_vector, vector))
            scored.append((document, float(distance) - 0.01 * overlap))
        return sorted(scored, key=lambda item: item[1])[:k]


class FakeReranker:
    """Promotes depression text regardless of the embedding order."""

    def predict(self, pairs):
        return [1.0 if "depression" in text.lower() else 0.0 for _, text in pairs]


def doc(text, source="pubmed_pmc", title="", chunk_uid=None):
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "title": title or text[:40],
            "chunk_uid": chunk_uid or text[:12],
            "source_id": chunk_uid or text[:12],
        },
    )


class DualIndexRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.evidence = FakeStore(
            [
                (doc("Anxiety is a common response to stress.", title="Anxiety review"), 0.05),
                (doc("Sleep problems often accompany anxiety.", title="Sleep review"), 0.15),
                (doc("Anxiety is a common response to stress.", title="Duplicate"), 0.06),
                (doc("Depression treatment guidelines.", title="Depression guideline"), 0.60),
                (doc("Anxiety FAQ answer: anxiety is treatable.", source="mental_health_faq", title="Anxiety FAQ"), 0.30),
            ]
        )
        self.style = FakeStore(
            [
                (doc("I hear you. That sounds really hard.", source="empathetic_dialogues"), 0.10),
                (doc("It makes sense that you feel overwhelmed.", source="counsel_chat"), 0.20),
            ]
        )

    def test_deduplicates_and_orders_by_weighted_score(self):
        retriever = DualIndexRetriever(
            self.evidence,
            self.style,
            k=2,
            fetch_k=10,
            min_score=0.0,
            enable_mmr=False,
        )
        documents, trace = retriever.retrieve_with_trace("anxiety")
        self.assertEqual(len(documents), 2)
        self.assertEqual(trace["duplicates_removed"], 1)
        self.assertEqual(trace["returned"], 2)
        self.assertLessEqual(
            documents[0].metadata["retrieval_score"],
            1.0,
        )
        self.assertGreaterEqual(
            documents[0].metadata["retrieval_score"],
            documents[1].metadata["retrieval_score"],
        )

    def test_similarity_threshold(self):
        retriever = DualIndexRetriever(
            self.evidence,
            k=4,
            fetch_k=10,
            min_score=0.90,
            enable_mmr=False,
        )
        documents, trace = retriever.retrieve_with_trace("anxiety")
        self.assertTrue(all(document.metadata["similarity"] >= 0.90 for document in documents))
        self.assertGreaterEqual(trace["before_threshold"], trace["returned"])

    def test_source_filter(self):
        retriever = DualIndexRetriever(
            self.evidence,
            self.style,
            k=4,
            fetch_k=10,
            min_score=0.0,
            enable_mmr=False,
        )
        documents, _ = retriever.retrieve_with_trace(
            "anxiety", source_filter=["mental_health_faq"]
        )
        self.assertTrue(all(document.metadata["source"] == "mental_health_faq" for document in documents))

    def test_default_excludes_styles(self):
        retriever = DualIndexRetriever(
            self.evidence,
            self.style,
            k=4,
            fetch_k=10,
            min_score=0.0,
            enable_mmr=False,
            include_style=False,
        )
        documents, trace = retriever.retrieve_with_trace("anxiety")
        sources = {document.metadata["source"] for document in documents}
        self.assertNotIn("empathetic_dialogues", sources)
        self.assertNotIn("counsel_chat", sources)
        self.assertTrue(trace["stores"]["evidence"] > 0)
        self.assertNotIn("style", trace["stores"])

    def test_include_style_probe(self):
        retriever = DualIndexRetriever(
            self.evidence,
            self.style,
            k=4,
            fetch_k=10,
            min_score=0.0,
            enable_mmr=False,
            include_style=True,
        )
        _, trace = retriever.retrieve_with_trace("anxiety")
        self.assertIn("style", trace["stores"])
        self.assertGreater(trace["stores"]["style"], 0)

    def test_history_enrichment_only_for_short_queries(self):
        retriever = DualIndexRetriever(self.evidence, k=2, fetch_k=5, min_score=0.0)
        history = [("user", "I have been waking up at night"), ("assistant", "That sounds hard.")]
        self.assertIn("waking up", retriever.enrich_query("I feel awful", history))
        long_query = "I have been feeling anxious every day for several weeks now and cannot sleep"
        self.assertEqual(retriever.enrich_query(long_query, history), long_query)

    def test_trace_has_ids_titles_and_scores(self):
        retriever = DualIndexRetriever(self.evidence, k=2, fetch_k=5, min_score=0.0, enable_mmr=False)
        _, trace = retriever.retrieve_with_trace("anxiety")
        result = trace["results"][0]
        for key in ("rank", "id", "source", "title", "score", "similarity"):
            self.assertIn(key, result)

    def test_reranker_scores_the_whole_candidate_pool(self):
        retriever = DualIndexRetriever(
            self.evidence, k=2, fetch_k=5, min_score=0.0, enable_mmr=True
        )
        retriever._reranker = FakeReranker()
        documents, trace = retriever.retrieve_with_trace("anxiety", use_reranker=True)
        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].metadata["title"], "Depression guideline")
        self.assertIn("rerank_score", trace["results"][0])

    def test_context_format_includes_labels(self):
        documents = [doc("Anxiety text", title="Anxiety review")]
        formatted = format_context_documents(documents)
        self.assertIn("[1] pubmed_pmc", formatted)
        self.assertIn("Anxiety review", formatted)
        self.assertIn("Anxiety text", formatted)


class RetrievalMetricTests(unittest.TestCase):
    def test_hit_rate_and_mrr(self):
        retrieved = ["a", "b", "c"]
        self.assertEqual(hit_rate_at_k(retrieved, {"b"}, 3), 1.0)
        self.assertEqual(hit_rate_at_k(retrieved, {"b"}, 1), 0.0)
        self.assertEqual(reciprocal_rank_at_k(retrieved, {"c"}, 3), 1 / 3)
        self.assertEqual(reciprocal_rank_at_k(retrieved, {"c"}, 2), 0.0)

    def test_ndcg(self):
        self.assertAlmostEqual(ndcg_at_k([1, 0, 0], 3), 1.0)
        self.assertAlmostEqual(ndcg_at_k([0, 1, 0], 3), 1 / 1.5849625007211563)
        self.assertEqual(ndcg_at_k([0, 0, 0], 3), 0.0)

    def test_ndcg_graded(self):
        perfect = ndcg_at_k([2, 1, 0], 3)
        self.assertAlmostEqual(perfect, 1.0)

    def test_ranking_metrics_use_inclusive_threshold(self):
        # A gain exactly at the threshold is relevant; a boundary bug here
        # previously discarded many legitimate clinical matches.
        metrics = retrieval_metrics_for_ranking(
            ["a", "b"], [0.50, 0.49], k_values=(1, 2), relevance_threshold=0.50
        )
        self.assertEqual(metrics["hit_rate@1"], 1.0)
        self.assertEqual(metrics["mrr@1"], 1.0)
        self.assertEqual(metrics["ndcg@1"], 1.0)
        # The second item is below the threshold and must not add gain.
        self.assertEqual(metrics["hit_rate@2"], 1.0)
        self.assertAlmostEqual(metrics["ndcg@2"], 1.0)


if __name__ == "__main__":
    unittest.main()
