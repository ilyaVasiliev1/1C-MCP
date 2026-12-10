from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from onec_mcp import settings, update
from onec_mcp.search import Search
from onec_mcp.incremental import initialize, enable, run_delta
import test_incremental


class PackageLifecycleTests(unittest.TestCase):
    def test_text_setup_and_bsl_delta_without_tokenizer_or_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            helper = test_incremental.IncrementalGraphTests()
            source, _ = helper.setup_source(root)
            state = root / "workspace/data/update"
            state.mkdir(parents=True)
            original_get = settings.get

            def configured(key, default=None):
                return (
                    False if key == "reference.enabled" else original_get(key, default)
                )

            with (
                patch.object(update, "ROOT", root / "workspace"),
                patch.object(update, "STATE", state),
                patch.object(update, "POINTER", state / "current.json"),
                patch.object(settings, "get", side_effect=configured),
                patch("onec_mcp.voyage.urlopen") as network,
                patch.object(
                    update,
                    "publish",
                    side_effect=lambda b: update.atomic_json(update.POINTER, b),
                ),
            ):
                initial = update.initial_state({"base": str(source)}, project="fixture")
                result = update.execute(
                    {"base": str(source)}, workers=1, initial=initial
                )
                self.assertTrue(result["success"])
                self.assertEqual(result["embedding"]["api_tokens"], 0)
                active = update.current()
                search = Search(active["index"], follow_current=False)
                try:
                    hit = search.search("Работа", "hybrid", graph=False)
                    self.assertTrue(hit["hits"])
                    self.assertEqual(hit["query_embedding"]["api_tokens"], 0)
                    self.assertIn(
                        "Процедура Работа()",
                        search.read(hit["hits"][0]["document_id"])["text"],
                    )
                finally:
                    search.close()
                slot = state / "b"
                initialize(active, slot / "graph")
                active = enable(active, slot)
                delta = root / "delta"
                helper.write(
                    delta,
                    "CommonModules/B/Ext/Module.bsl",
                    "Процедура Замена() Экспорт\n X = 42;\nКонецПроцедуры\n",
                )
                result = run_delta(
                    active, {"base": str(delta)}, allow_api=False, publish=False
                )
                self.assertTrue(result["success"])
                self.assertEqual(result["vectors"]["api_tokens"], 0)
                bundle = result["bundle"]
                search = Search(bundle["index"], follow_current=False)
                try:
                    self.assertFalse(
                        search.search("Работа", "exact", graph=False)["hits"]
                    )
                    hit = search.search("Замена", "exact", graph=False)["hits"]
                    self.assertTrue(hit)
                    self.assertIn("X = 42;", search.read(hit[0]["document_id"])["text"])
                finally:
                    search.close()
                self.assertFalse(helper.calls(Path(bundle["graph"])))
                network.assert_not_called()

    def test_api_disabled_before_credentials_or_network(self):
        from onec_mcp import voyage

        with (
            patch.object(settings, "embedding_allowed", return_value=False),
            patch.object(voyage, "urlopen") as network,
        ):
            for kind in ("query", "document"):
                with self.assertRaisesRegex(RuntimeError, "disabled"):
                    voyage.embed(["text"], kind)
            network.assert_not_called()

    def test_bad_tokenizer_download_is_rejected_without_executing_code(self):
        import io
        from onec_mcp.embedding_readiness import ensure_tokenizer

        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "urllib.request.urlopen", return_value=io.BytesIO(b"invalid tokenizer")
            ),
        ):
            target = Path(temp) / "tokenizer"
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                ensure_tokenizer(target)
            self.assertFalse((target / "provenance.json").exists())
            self.assertFalse((target / "tokenizer.json").exists())

    def test_missing_profile_returns_a_clear_cli_error(self):
        import subprocess, sys, json

        with tempfile.TemporaryDirectory() as temp:
            reply = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "onec_mcp",
                    "--config",
                    str(Path(temp) / "missing.toml"),
                    "check",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(reply.returncode, 2)
            self.assertFalse(json.loads(reply.stderr)["ok"])
            self.assertNotIn("Traceback", reply.stderr)
