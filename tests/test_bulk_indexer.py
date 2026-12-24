import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag.embeddings.embedding import DIMENSIONS, MODEL
from rag.ingestion import bulk_indexer
from rag.ingestion.loader import load_documents


class BulkIndexerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "cache.json"
        self.docs = load_documents()[:2]
        self.rows = [
            {
                "document_id": doc.id,
                "content_sha256": hashlib.sha256(doc.page_content.encode()).hexdigest(),
                "embedding": [float(i)] * DIMENSIONS,
            }
            for i, doc in enumerate(self.docs, 1)
        ]

    def prepare(self, **changes):
        cache = dict(model=MODEL, dimensions=DIMENSIONS, complete=True,
                     document_count=2, embeddings=self.rows)
        cache.update(changes)
        self.path.write_text(json.dumps(cache), encoding="utf-8")
        return bulk_indexer.prepare_sources(self.docs, self.path)

    def test_join_by_id_not_position(self):
        self.rows.reverse()
        sources = self.prepare()
        self.assertEqual(sources["CH001"]["embedding"][0], 1)
        self.assertEqual(set(sources["CH001"]), {"page_content", "metadata", "embedding"})

    def test_reject_bad_cache(self):
        for changes in ({"complete": False}, {"model": "other"}, {"dimensions": 1},
                        {"embeddings": self.rows[:1]}, {"embeddings": self.rows[:1] * 2}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.prepare(**changes)
        self.rows[0]["embedding"] = [0.0] * DIMENSIONS
        with self.assertRaisesRegex(ValueError, "CH001"):
            self.prepare()

    def test_reject_stale_content(self):
        self.docs[0].page_content += " 변경"
        with self.assertRaisesRegex(ValueError, "본문"):
            self.prepare()

    @patch.object(bulk_indexer, "ensure_index")
    @patch.object(bulk_indexer.helpers, "streaming_bulk")
    def test_partial_failure_reports_id(self, bulk, ensure):
        bulk.return_value = [
            (True, {"index": {"_id": "CH001"}}),
            (False, {"index": {"_id": "CH002", "status": 400, "error": {"reason": "mapping"}}}),
        ]
        with self.assertRaisesRegex(RuntimeError, "CH002.*mapping"):
            bulk_indexer.index_documents(Mock(), self.prepare())

    @patch.object(bulk_indexer.helpers, "scan")
    def test_verify_rejects_wrong_vector_and_unexpected_id(self, scan):
        client = Mock()
        client.count.return_value = {"count": 2}
        sources = self.prepare()
        wrong = dict(sources["CH001"], embedding=sources["CH002"]["embedding"])
        scan.return_value = [{"_id": "CH001", "_source": wrong}]
        with self.assertRaisesRegex(ValueError, "벡터"):
            bulk_indexer.verify_index(client, sources)
        scan.return_value = [{"_id": "CH099"}]
        with self.assertRaisesRegex(ValueError, "CH099"):
            bulk_indexer.verify_index(client, sources)
