import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

class LiveDatabaseTests(unittest.TestCase):
    def test_explicit_database_path_and_no_silent_fallback(self):
        from onec_mcp import live_server

        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "connection.json"
            with patch.object(live_server, "CONNECTION", config):
                for value in ({}, {"database_path": "relative/db"}):
                    config.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        live_server.database_path()
                config.write_text(json.dumps({"database_path": temp}), encoding="utf-8")
                self.assertEqual(live_server.database_path(), Path(temp).resolve())

    def test_server_refuses_database_open_in_file_client(self):
        from onec_mcp import live_server

        with tempfile.TemporaryDirectory() as temp:
            database = Path(temp)
            (database / "1Cv8.1CD").touch()
            with (
                patch.object(live_server, "database_path", return_value=database),
                patch.object(live_server, "file_users", return_value=[123]),
            ):
                with self.assertRaisesRegex(ValueError, "Close file-mode clients"):
                    live_server.configure()
