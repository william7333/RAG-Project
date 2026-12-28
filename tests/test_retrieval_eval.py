import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.metrics.traditional import score_ranking
from evaluation.runner import aggregate, relevance
from rag.embeddings import query


class RetrievalTests(unittest.TestCase):
    def test_second_place_single_gold(self):
        metrics = score_ranking(["B", "A"], {"A": 2}, 5)
        self.assertEqual(metrics["recall"], 1)
        self.assertEqual(metrics["precision"], .2)
        self.assertEqual(metrics["rr"], .5)
        self.assertAlmostEqual(metrics["ndcg"], 1 / math.log2(3))

    def test_grades_and_cutoff(self):
        scores = score_ranking(["B", "X", "A"], {"A": 2, "B": 1}, 2)
        self.assertEqual(scores["recall"], .5)
        self.assertEqual(scores["precision"], .5)
        self.assertEqual(scores["rr"], 1)
        self.assertAlmostEqual(scores["ndcg"], 1 / (3 + 1 / math.log2(3)))

    def test_no_matches_and_duplicate_ids(self):
        self.assertFalse(any(score_ranking([], {"A": 2}, 5).values()))
        with self.assertRaises(ValueError):
            score_ranking(["A", "A"], {"A": 2}, 5)

    def test_unanswerable_excluded_from_quality(self):
        rows = [{"metrics": None, "latency_ms": 2},
                {"metrics": score_ranking(["A"], {"A": 2}, 5), "latency_ms": 4}]
        self.assertIsNone(aggregate(rows[:1])["metrics"])
        report = aggregate(rows, bootstrap=True)
        self.assertEqual(report["scored"], 1)
        self.assertEqual(report["metrics"]["mrr@5"], 1)
        self.assertEqual(report["ci95"]["precision@5"], [.2, .2])
        self.assertEqual(report["latency_ms"]["mean"], 3)

    def test_inconsistent_gold(self):
        with self.assertRaises(ValueError):
            relevance({"question_id": "Q", "is_answerable": True,
                       "reference_document_ids": ["A"], "relevant_documents": []})

    @patch.object(query, "create_openai_client")
    def test_query_batch_index_and_cache(self, factory):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(query, "CACHE_DIR", Path(tmp)))
        response = factory.return_value.__enter__.return_value.embeddings.create.return_value
        response.data = [SimpleNamespace(index=i, embedding=[i+1.] * 3072) for i in (1, 0)]
        response.usage.prompt_tokens = 12
        self.assertEqual(query.prepare_query_cache(["A", "B", "A"])["input_tokens"], 12)
        self.assertEqual(query.embed_query("A")[0], 1)
        self.assertEqual(query.prepare_query_cache(["A", "B"])["new_queries"], 0)
        factory.assert_called_once()
