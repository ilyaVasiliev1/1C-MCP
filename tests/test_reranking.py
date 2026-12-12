import io, json, tempfile, sqlite3
from pathlib import Path
import unittest
from unittest.mock import patch
from mcp_1c import settings
from mcp_1c.reranking import rerank
from mcp_1c.query_embeddings import QueryEmbeddingUnavailable


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(settings.load)
        root = Path(self.tmp.name)
        settings.save_values(
            root / "settings.toml",
            {
                "paths": {"data_dir": "./data"},
                "search": {"rerank_enabled": True},
                "voyage": {"rerank_token_budget": 100000, "api_key": "test-key"},
            },
        )
        settings.load(root / "settings.toml")

    def test_response_scores_and_no_truncation_or_credential_url(self):
        def response(request, timeout):
            payload = json.loads(request.data)
            self.assertFalse(payload["truncation"])
            self.assertNotIn("test-key", request.full_url)
            return io.BytesIO(
                json.dumps(
                    {
                        "model": "rerank-3-lite",
                        "results": [
                            {"index": 1, "relevance_score": 0.9},
                            {"index": 0, "relevance_score": 0.1},
                        ],
                        "usage": {"total_tokens": 10},
                    }
                ).encode()
            )

        with patch("mcp_1c.reranking.urlopen", side_effect=response):
            rows, usage = rerank("вопрос", ["первый", "второй"])
        self.assertEqual(rows[0]["index"], 1)
        self.assertEqual(usage["api_tokens"], 10)

    def test_unknown_reservation_retained_and_budget_blocks(self):
        with patch("mcp_1c.reranking.urlopen", side_effect=TimeoutError):
            with self.assertRaises(QueryEmbeddingUnavailable):
                rerank("вопрос", ["документ"])
        with sqlite3.connect(settings.data_dir() / "runtime/rerank-usage.sqlite") as db:
            self.assertEqual(
                db.execute("SELECT state FROM attempts").fetchone()[0], "unknown"
            )
        settings._VALUES["voyage"]["rerank_token_budget"] = 1
        with patch("mcp_1c.reranking.urlopen") as request:
            with self.assertRaises(QueryEmbeddingUnavailable):
                rerank("вопрос", ["документ"])
            request.assert_not_called()
