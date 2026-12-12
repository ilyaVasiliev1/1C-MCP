import base64
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from mcp_1c import voyage


class VoyageTests(unittest.TestCase):
    def test_compatible_document_model_is_selected_without_changing_query_model(self):
        def respond(request, timeout):
            model = json.loads(request.data)["model"]
            return io.BytesIO(
                json.dumps(
                    {
                        "model": model,
                        "data": [{"index": 0, "embedding": [1.0] + [0.0] * 1023}],
                        "usage": {"total_tokens": 3},
                    }
                ).encode()
            )

        def config(key, default=None):
            return "voyage-4" if key == "voyage.document_model" else default

        with (
            patch.object(voyage.settings, "get", side_effect=config),
            patch.object(voyage.settings, "embedding_allowed", return_value=True),
            patch.object(voyage.settings, "voyage_api_key", return_value="dummy"),
            patch.object(voyage, "urlopen", side_effect=respond),
        ):
            _, doc = voyage.embed(["text"], "document", encoding="json", max_attempts=1)
            _, query = voyage.embed(
                ["question"], "query", encoding="json", max_attempts=1
            )
        self.assertEqual(doc["model"], "voyage-4")
        self.assertEqual(query["model"], "voyage-4-lite")

    def test_base64_float32_and_secret_not_in_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "key"
            key.write_text("pa-not-a-real-test-key", encoding="utf-8")
            vector = [1.0] + [0.0] * 1023
            data = {
                "model": voyage.MODEL,
                "data": [
                    {
                        "index": 0,
                        "embedding": base64.b64encode(
                            struct.pack("<1024f", *vector)
                        ).decode(),
                    }
                ],
                "usage": {"total_tokens": 3},
            }

            def respond(request, timeout):
                self.assertNotIn("pa-", request.full_url)
                self.assertFalse(json.loads(request.data)["truncation"])
                return io.BytesIO(json.dumps(data).encode())

            with (
                patch.object(
                    voyage.settings,
                    "voyage_api_key",
                    return_value=key.read_text(encoding="utf-8"),
                ),
                patch.object(voyage, "urlopen", side_effect=respond),
            ):
                with patch.object(
                    voyage.settings, "embedding_allowed", return_value=True
                ):
                    result, usage = voyage.embed(["test"], "document", max_attempts=1)
            self.assertEqual(result, [vector])
            self.assertEqual(usage["tokens"], 3)
