import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from mcp_1c import settings
from mcp_1c.search import Search
from mcp_1c.query_embeddings import QueryEncoder
import test_search


class StorageTests(unittest.TestCase):
    def test_data_directory_is_relative_to_profile(self):
        previous = settings.CONFIG_PATH
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                profile = root / "settings.toml"
                profile.write_text('[paths]\ndata_dir="./1c"\n', encoding="utf-8")
                settings.load(profile)
                self.assertEqual(settings.data_dir(), (root / "1c").resolve())
                self.assertEqual(
                    settings.index_path(), (root / "1c/knowledge/index").resolve()
                )
                self.assertEqual(
                    settings.connection_file(),
                    profile.resolve(),
                )
        finally:
            settings.load(previous)

    def test_relative_artifacts_work_after_folder_move(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = root / "before"
            before.mkdir()
            index = test_search.fixture(before)
            path = index / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["ready_manifest"] = "../ready.json"
            manifest["embeddings"] = "../full"
            manifest["corpora"] = {
                k: "../" + Path(v).name for k, v in manifest["corpora"].items()
            }
            path.write_text(json.dumps(manifest), encoding="utf-8")
            after = root / "after"
            shutil.move(before, after)
            with patch.object(settings, "data_dir", return_value=after):
                search = Search(after / "index")
                try:
                    hit = search.search("Продажи", "exact", graph=False)["hits"][0]
                    self.assertTrue(search.read(hit["document_id"])["text"])
                finally:
                    search.close()
                encoder = QueryEncoder(after / "index")
                try:
                    self.assertEqual(encoder.remaining(), 1000)
                finally:
                    encoder.close()
