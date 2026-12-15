import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from mcp_1c import settings, voyage
from mcp_1c.query_embeddings import QueryEncoder, QueryEmbeddingUnavailable


class LocalTests(unittest.TestCase):
    def test_local_query_uses_no_paid_ledger_or_api_key(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text("{}")
            with (
                patch.object(voyage, "local_enabled", return_value=True),
                patch.object(settings, "embedding_allowed", return_value=True),
            ):
                encoder = QueryEncoder(root)
                with patch(
                    "mcp_1c.query_embeddings.embed",
                    return_value=(
                        [[1.0] + [0.0] * 1023],
                        {"model": "voyage-4-nano", "tokens": 3, "seconds": 0.1},
                    ),
                ):
                    vector, usage = encoder.encode("test")
                self.assertEqual(len(vector), 1024)
                self.assertFalse(usage["api_request"])
                self.assertEqual(usage["list_price_usd"], 0)
                self.assertIsNone(encoder.db)
                with patch(
                    "mcp_1c.query_embeddings.embed", side_effect=RuntimeError("offline")
                ):
                    with self.assertRaises(QueryEmbeddingUnavailable):
                        encoder.encode("test")
                encoder.close()

    def test_private_client_sends_nano_and_no_external_key(self):
        with tempfile.TemporaryDirectory() as d:
            token = Path(d) / "token"
            token.write_text("a" * 64)
            values = {
                "voyage.local_url": "http://local:8080/v1/embeddings",
                "voyage.local_token_file": str(token),
                "voyage.query_model": "voyage-4-nano",
                "voyage.document_model": "voyage-4-nano",
            }

            def response(request, timeout):
                self.assertEqual(request.full_url, values["voyage.local_url"])
                self.assertEqual(json.loads(request.data)["model"], "voyage-4-nano")
                return io.BytesIO(
                    json.dumps(
                        {
                            "model": "voyage-4-nano",
                            "data": [{"index": 0, "embedding": [1.0] + [0.0] * 1023}],
                            "usage": {"total_tokens": 3},
                        }
                    ).encode()
                )

            with (
                patch.object(
                    settings,
                    "get",
                    side_effect=lambda k, default=None: values.get(k, default),
                ),
                patch.object(settings, "embedding_allowed", return_value=True),
                patch.object(
                    settings,
                    "voyage_api_key",
                    side_effect=AssertionError("external key"),
                ),
                patch.object(voyage, "urlopen", side_effect=response),
            ):
                _, usage = voyage.embed(["test"], "query", encoding="json")
                self.assertEqual(usage["actual_billed_usd"], 0)
                result, usage = voyage.embed(
                    ["first", "second"], "document", encoding="json"
                )
                self.assertEqual(len(result), 2)
                self.assertEqual(usage["tokens"], 6)
                self.assertEqual(usage["attempts"], 2)
