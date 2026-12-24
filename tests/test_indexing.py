import unittest
from unittest.mock import Mock

from rag.ingestion.indexing import INDEX_NAME, ensure_index, index_definition


class IndexTests(unittest.TestCase):
    def test_existing_index_is_reused_and_incompatible_settings_fail(self):
        client = Mock()
        client.indices.exists.return_value = True
        definition = index_definition()
        settings = definition["settings"]
        settings["number_of_shards"] = "1"
        mappings = definition["mappings"]
        client.indices.get.return_value = {
            INDEX_NAME: {"settings": {"index": settings}, "mappings": mappings}
        }
        self.assertFalse(ensure_index(client))
        mappings["properties"]["embedding"]["index_options"]["type"] = "flat"
        with self.assertRaisesRegex(ValueError, "embedding.index_options.type"):
            ensure_index(client)
        client.indices.create.assert_not_called()
        client.indices.delete.assert_not_called()
