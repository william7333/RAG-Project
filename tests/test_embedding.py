import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from rag.embeddings import embedding


def fake_response(*, input, **kwargs):
    items = [
        SimpleNamespace(index=i, embedding=[float(text)] * embedding.DIMENSIONS)
        for i, text in enumerate(input)
    ]
    return SimpleNamespace(data=items[::-1], usage=SimpleNamespace(prompt_tokens=len(input)))


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "embeddings.json"
        self.docs = [Document(id=str(i), page_content=str(i)) for i in range(1, 22)]
        self.factory = self.enterContext(patch.object(embedding, "create_openai_client"))
        self.create = self.factory.return_value.__enter__.return_value.embeddings.create
        self.create.side_effect = fake_response
        self.enterContext(patch.object(embedding.tiktoken, "encoding_for_model"))
        self.enterContext(patch("builtins.print"))

    def test_dry_run_does_not_write_or_call_api(self):
        embedding.generate_embeddings(self.docs, self.path, dry_run=True)
        self.factory.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_resume_and_invalidate_changed_content(self):
        self.create.side_effect = [fake_response(input=[d.page_content for d in self.docs[:20]]),
                                   RuntimeError("interrupted")]
        with self.assertRaises(RuntimeError):
            embedding.generate_embeddings(self.docs, self.path)
        partial = json.loads(self.path.read_text())
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["embeddings"][0]["embedding"][0], 1)
        self.create.side_effect = fake_response
        embedding.generate_embeddings(self.docs, self.path)
        self.assertEqual(self.create.call_args.kwargs["input"], ["21"])
        self.factory.reset_mock()
        embedding.generate_embeddings(self.docs, self.path)
        self.factory.assert_not_called()
        self.docs[0].page_content = "42"
        embedding.generate_embeddings(self.docs, self.path)
        self.assertEqual(self.create.call_args.kwargs["input"], ["42"])

    def test_reject_invalid_vectors(self):
        for vector in ([1], [0] * 3072, [float("nan")] * 3072):
            self.assertFalse(embedding.valid_vector(vector))
