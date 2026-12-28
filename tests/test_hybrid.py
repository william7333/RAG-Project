import unittest
from unittest.mock import Mock, patch

from rag.retrievers.hybrid import reciprocal_rank_fusion, search_hybrid
from rag.retrievers.results import SearchHit, SearchResult


def hits(*ids):
    return [
        SearchHit(rank, cid, 100 / rank, f"{cid} 본문", {"name": cid})
        for rank, cid in enumerate(ids, 1)
    ]


class HybridTests(unittest.TestCase):
    def test_combines_by_id_without_using_raw_scores(self):
        bm25 = hits("CH089", "CH001", "CH002")
        vector = hits("CH001", "CH002", "CH079")
        bm25[0].score = 100000
        result = reciprocal_rank_fusion(bm25, vector)
        self.assertEqual([h.document_id for h in result], ["CH001", "CH002", "CH089", "CH079"])
        self.assertAlmostEqual(result[0].score, 1/62 + 1/61)
        self.assertAlmostEqual(result[2].score, 1/61)
        self.assertEqual((result[0].bm25_rank, result[0].vector_rank), (2, 1))
        self.assertIsNone(result[2].vector_rank)
        self.assertIsNone(result[3].bm25_rank)
        self.assertEqual(result[0].page_content, "CH001 본문")
        self.assertEqual(bm25[0].score, 100000)

    def test_ties_and_empty_lists(self):
        tied = reciprocal_rank_fusion(hits("B", "A"), hits("A", "B"))
        self.assertEqual([(h.rank, h.document_id) for h in tied], [(1, "A"), (2, "B")])
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual(reciprocal_rank_fusion([], hits("A"), rank_constant=1)[0].score, 0.5)

    def test_duplicate_in_one_list_contributes_once(self):
        result = reciprocal_rank_fusion(hits("A", "A"), [])
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].score, 1/61)

    @patch("rag.retrievers.hybrid.search_bm25")
    @patch("rag.retrievers.hybrid.search_vector")
    def test_larger_window_before_final_cutoff(self, vector, bm25):
        client = Mock()
        vector.return_value = SearchResult("vector", "질문", 2, 4, hits("A", "C"))
        bm25.return_value = SearchResult("bm25", "질문", 2, 3, hits("B", "C"))
        result = search_hybrid(client, " 질문 ", 1, rank_window_size=2, num_candidates=10)
        vector.assert_called_once_with(client, "질문", 2, num_candidates=10)
        bm25.assert_called_once_with(client, "질문", 2)
        self.assertEqual(result.strategy, "hybrid")
        self.assertEqual([h.document_id for h in result.documents], ["C"])
        self.assertGreaterEqual(result.latency_ms, 7)

    @patch("rag.retrievers.vector.embed_query")
    def test_invalid_request_before_embedding(self, embed):
        client = Mock()
        for kwargs in ({"top_k": 0}, {"rank_window_size": 3}, {"rank_constant": 0},
                       {"rank_window_size": 20, "num_candidates": 10}):
            with self.assertRaises(ValueError):
                search_hybrid(client, "아린", **kwargs)
        embed.assert_not_called()
        client.search.assert_not_called()
