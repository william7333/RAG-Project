import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag.embeddings import query
from rag.retrievers.vector import search_vector


class VectorTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(query, "CACHE_DIR", Path(directory)))
        self.factory = self.enterContext(patch.object(query, "create_openai_client"))
        self.create = self.factory.return_value.__enter__.return_value.embeddings.create
        self.vector = [0.1] * 3072
        self.create.return_value.data = [SimpleNamespace(embedding=self.vector)]
        self.client = Mock()
        self.client.search.return_value = {
            "timed_out": False, "_shards": {"failed": 0},
            "hits": {"hits": [{
                "_id": "CH001", "_score": 0.83,
                "_source": {"page_content": "아린의 소개", "metadata": {"name": "아린"}},
            }]},
        }

    def test_knn_only_and_common_result(self):
        result = search_vector(self.client, " 아린 ")
        self.create.assert_called_once_with(
            model="text-embedding-3-large", dimensions=3072, input="아린", encoding_format="float"
        )
        args = self.client.search.call_args.kwargs
        self.assertNotIn("query", args)
        self.assertEqual(args["knn"], {
            "field": "embedding", "query_vector": self.vector, "k": 5, "num_candidates": 50,
        })
        self.assertEqual(args["size"], 5)
        self.assertEqual(result.strategy, "vector")
        self.assertEqual(result.documents[0].document_id, "CH001")
        self.assertEqual(result.documents[0].score, 0.83)

    def test_reuse_embedding_when_k_changes(self):
        search_vector(self.client, "아린")
        search_vector(self.client, "아린 ", 3, num_candidates=20)
        self.factory.assert_called_once()
        args = self.client.search.call_args.kwargs
        self.assertEqual(args["knn"]["num_candidates"], 20)
        self.assertEqual(args["knn"]["k"], 3)
        self.assertEqual(args["size"], 3)
        search_vector(self.client, "세리아")
        self.assertEqual(self.create.call_count, 2)

    def test_invalid_input_before_api_call(self):
        for text, k, candidates in [(" ", 5, 50), ("아린", 0, 50), ("아린", 5, 3), ("아린", 5, 10001)]:
            with self.assertRaises(ValueError):
                search_vector(self.client, text, k, num_candidates=candidates)
        self.factory.assert_not_called()
        self.client.search.assert_not_called()

    def test_invalid_embedding_is_not_cached(self):
        self.create.return_value.data = [SimpleNamespace(embedding=[1.0])]
        with self.assertRaises(ValueError):
            search_vector(self.client, "아린")
        self.assertFalse(list(query.CACHE_DIR.iterdir()))
        self.client.search.assert_not_called()
