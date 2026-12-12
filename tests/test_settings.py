import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from mcp_1c import settings
from mcp_1c.live_1c import read_settings, save_settings
from mcp_1c.neo4j import query


class SettingsTests(unittest.TestCase):
    def test_onec_execution_defaults_and_validation(self):
        with patch.object(settings, "_VALUES", {}):
            self.assertEqual(settings.onec_options()["query_max_rows"], 200)
            self.assertEqual(settings.onec_options()["bsl_max_chars"], 20000)
            self.assertEqual(settings.onec_options()["request_timeout_seconds"], 60)
        for key in settings.ONEC_LIMIT_DEFAULTS:
            for value in (0, -1, True, 1.5, "100"):
                with patch.object(settings, "_VALUES", {"onec": {key: value}}):
                    with self.assertRaisesRegex(ValueError, "onec." + key):
                        settings.onec_options()
        for value in (0, -1, True, float("nan"), float("inf")):
            with patch.object(
                settings, "_VALUES", {"onec": {"request_timeout_seconds": value}}
            ):
                with self.assertRaisesRegex(ValueError, "request_timeout_seconds"):
                    settings.onec_options()

    def test_saving_connection_preserves_limits_and_timeouts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "settings.toml"
            settings.save_values(
                path, {"onec": {"query_max_rows": 500, "request_timeout_seconds": 90}}
            )
            save_settings(
                path,
                {
                    "base_url": "http://example.test/test/hs/agent",
                    "username": "reader",
                    "password": "fake",
                },
            )
            options = settings.onec_options(path)
            self.assertEqual(options["query_max_rows"], 500)
            self.assertEqual(options["request_timeout_seconds"], 90)

    def test_connection_save_keeps_other_services_and_escapes_password(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "settings.toml"
            settings.save_values(
                path,
                {
                    "paths": {"data_dir": "./1c"},
                    "voyage": {"api_key": "fake-key", "queries_enabled": False},
                    "neo4j": {"password": "fake-neo"},
                },
            )
            connection = {
                "base_url": "https://example.test/base/hs/agent",
                "username": "Agent",
                "password": 'сложный "пароль"\\with\nnewline',
            }
            save_settings(path, connection)
            self.assertEqual(read_settings(path), connection)
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["voyage"]["api_key"], "fake-key")
            self.assertEqual(data["neo4j"]["password"], "fake-neo")
            self.assertEqual(data["paths"]["data_dir"], "./1c")

    def test_services_share_one_profile_and_docker_secret_is_derived(self):
        previous = settings.CONFIG_PATH
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile = root / "settings.toml"
            settings.save_values(
                profile,
                {
                    "paths": {"data_dir": "./1c"},
                    "onec": {
                        "url": "https://example.test/base/hs/agent",
                        "username": "Agent",
                        "password": "fake-onec",
                    },
                    "neo4j": {"username": "neo4j", "password": "fake-neo/a"},
                    "voyage": {"api_key": "fake-voyage", "queries_enabled": True},
                },
            )
            try:
                settings.load(profile)
                self.assertEqual(settings.connection_file(), profile.resolve())
                self.assertEqual(settings.onec_connection()["username"], "Agent")
                self.assertEqual(settings.voyage_api_key(), "fake-voyage")
                settings.sync_runtime_credentials()
                derived = root / "1c/runtime/neo4j_auth"
                self.assertEqual(
                    derived.read_text(encoding="utf-8"), "neo4j/fake-neo/a\n"
                )
                first = derived.stat().st_mtime_ns
                settings.sync_runtime_credentials()
                self.assertEqual(derived.stat().st_mtime_ns, first)

                def respond(request, timeout):
                    self.assertNotIn("fake-neo", request.full_url)
                    self.assertTrue(
                        request.get_header("Authorization").startswith("Basic ")
                    )
                    return io.BytesIO(
                        json.dumps(
                            {
                                "results": [
                                    {"columns": ["value"], "data": [{"row": [42]}]}
                                ],
                                "errors": [],
                            }
                        ).encode()
                    )

                with patch("mcp_1c.neo4j.urlopen", side_effect=respond):
                    self.assertEqual(query("RETURN 42 AS value"), [{"value": 42}])
                self.assertFalse((root / "1c/.secrets").exists())
            finally:
                settings.load(previous)

    def test_graph_credentials_are_optional_for_plain_1c_connection(self):
        previous = settings.CONFIG_PATH
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "settings.toml"
            settings.save_values(p, {"neo4j": {"password": ""}})
            try:
                settings.load(p)
                settings.sync_runtime_credentials()
                self.assertFalse((Path(temp) / "1c").exists())
            finally:
                settings.load(previous)

    def test_all_services_apply_changes_on_profile_reload(self):
        previous = settings.CONFIG_PATH
        with tempfile.TemporaryDirectory() as temp:
            profile = Path(temp) / "settings.toml"
            values = {
                "onec": {
                    "url": "https://example.test/base/hs/agent",
                    "username": "Agent",
                    "password": "old-onec",
                },
                "voyage": {"api_key": "old-voyage"},
            }
            settings.save_values(profile, values)
            try:
                settings.load(profile)
                values["onec"]["password"] = "new-onec"
                values["voyage"]["api_key"] = "new-voyage"
                settings.save_values(profile, values)
                self.assertEqual(settings.onec_connection()["password"], "old-onec")
                self.assertEqual(settings.voyage_api_key(), "old-voyage")
                settings.load(profile)
                self.assertEqual(settings.onec_connection()["password"], "new-onec")
                self.assertEqual(settings.voyage_api_key(), "new-voyage")
            finally:
                settings.load(previous)
