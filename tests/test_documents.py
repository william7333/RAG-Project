import json
import tempfile
import unittest
from pathlib import Path

from rag.ingestion.loader import SOURCE, load_documents


class DocumentTests(unittest.TestCase):
    def test_one_document_per_character(self):
        characters = json.loads(SOURCE.read_text(encoding="utf-8"))["characters"]
        documents = load_documents()
        self.assertEqual(len(documents), 100)
        for character, doc in zip(characters, documents, strict=True):
            self.assertEqual(doc.id, character["character_id"])
            self.assertEqual(doc.metadata["character_id"], doc.id)
            self.assertEqual(doc.metadata["relationships"], character["relationships"])
            self.assertIn(character["detailed_description"], doc.page_content)
            self.assertIn(character["species"], doc.page_content)
            for skill in character["skills"]:
                self.assertIn(skill, doc.page_content)

    def test_rejects_invalid_input(self):
        character = json.loads(SOURCE.read_text(encoding="utf-8"))["characters"][0]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "characters.json"
            for count, rows in (
                (2, [character]),
                (2, [character, character]),
                (1, [dict(character, character_id="")]),
                (1, [dict(character, detailed_description=" ")]),
            ):
                source.write_text(json.dumps({"character_count": count, "characters": rows}))
                with self.assertRaises(ValueError):
                    load_documents(source)
