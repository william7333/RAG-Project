import os
import unittest
from unittest.mock import patch

from rag.openai_client import ENV_FILE, create_openai_client


class OpenAIClientTests(unittest.TestCase):
    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-env"})
    @patch("rag.openai_client.dotenv_values")
    def test_environment_takes_priority(self, read_env):
        with create_openai_client() as client:
            self.assertEqual(client.api_key, "test-env")
        read_env.assert_not_called()

    @patch.dict(os.environ, clear=True)
    @patch("rag.openai_client.dotenv_values")
    def test_reads_project_env(self, read_env):
        read_env.return_value = {"OPENAI_API_KEY": "test-file"}
        with create_openai_client() as client:
            self.assertEqual(client.api_key, "test-file")
        read_env.assert_called_once_with(ENV_FILE)

    @patch.dict(os.environ, clear=True)
    @patch("rag.openai_client.dotenv_values")
    def test_rejects_missing_or_blank_key(self, read_env):
        for values in ({}, {"OPENAI_API_KEY": "  "}):
            read_env.return_value = values
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                create_openai_client()
