import unittest
from unittest.mock import Mock

from rag.retrievers.bm25 import search_bm25


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.response = {
            "timed_out": False,
            "_shards": {"failed": 0},
            "hits": {"hits": []},
        }
        self.client.search.return_value = self.response

    def test_request_and_empty_results(self):
        result = search_bm25(self.client, "  미레나의 소속  ")
        args = self.client.search.call_args.kwargs
        self.assertEqual(args["index"], "arcadia_characters")
        self.assertEqual(args["size"], 5)
        self.assertEqual(args["query"]["match"]["page_content"]["query"], "미레나의 소속")
        self.assertEqual(args["sort"], [{"_score": "desc"}, {"metadata.character_id": "asc"}])
        self.assertEqual(args["source_includes"], ["page_content", "metadata"])
        self.assertEqual(result.documents, [])
        self.assertEqual(result.strategy, "bm25")

    def test_preserves_rank_score_and_content(self):
        self.response["hits"]["hits"] = [
            {"_id": cid, "_score": score, "_source": {"page_content": name, "metadata": {"name": name}}}
            for cid, score, name in [("CH005", 4.2, "미레나"), ("CH001", 3.1, "아린")]
        ]
        result = search_bm25(self.client, "미레나", top_k=3)
        self.assertEqual(self.client.search.call_args.kwargs["size"], 3)
        self.assertEqual([(h.rank, h.document_id, h.score) for h in result.documents],
                         [(1, "CH005", 4.2), (2, "CH001", 3.1)])
        self.assertEqual(result.documents[0].page_content, "미레나")
        self.assertEqual(result.documents[1].metadata["name"], "아린")
        self.assertGreaterEqual(result.latency_ms, 0)

    def test_invalid_input(self):
        for query, k in [("  ", 5), ("아린", 0), ("아린", -1), ("아린", 1.5)]:
            with self.assertRaises(ValueError):
                search_bm25(self.client, query, k)
        self.client.search.assert_not_called()

    def test_rejects_partial_results(self):
        for timeout, failures in [(True, 0), (False, 1)]:
            self.response["timed_out"] = timeout
            self.response["_shards"]["failed"] = failures
            with self.assertRaises(RuntimeError):
                search_bm25(self.client, "아린")
