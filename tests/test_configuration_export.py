"""Local discovery, credential boundaries and exporter failure semantics."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from mcp_1c import settings
from mcp_1c.common import write_json_atomic
from mcp_1c.configuration_export import (
    Exporter,
    connection_fields,
    discover_bases,
    select_base,
)


class ExportTests(unittest.TestCase):
    def test_large_valid_export_progress_is_not_treated_as_an_auth_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            e = self.fake_exporter(Path(tmp))
            e.work.mkdir(parents=True)

            def spawn(argv, **kwargs):
                kwargs["stdout"].write(b"[INFO] exported metadata\n" * 70000)
                kwargs["stdout"].flush()
                return Mock(pid=os.getpid(), returncode=0, poll=Mock(return_value=0))

            with patch(
                "mcp_1c.configuration_export.subprocess.Popen", side_effect=spawn
            ):
                self.assertGreater(
                    len(e.call(["config", "export", "--base=baseline", "target"])),
                    1024 * 1024,
                )

    def fake_exporter(self, root):
        e = Exporter.__new__(Exporter)
        e.root = root
        e.work = root / "runtime/configuration-export-work"
        e.database = root / "database"
        e.binary = Path("/unused/ibcmd")
        e.server = None
        e.username = "export-user"
        e.password = "test-secret"
        e.timeout = 5
        e.threads = 2
        e.scope = "main"
        e.metrics = []
        return e

    def test_connection_parser_preserves_quoted_semicolons_and_ignores_passwords(self):
        fields = connection_fields(
            'File="C:/bases/a;b";Usr="someone";Pwd="never-return";'
        )
        self.assertEqual(fields, {"file": "C:/bases/a;b"})

    def test_discovery_lists_all_sources_without_credentials_or_automatic_selection(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            (base / "1Cv8.1CD").touch()
            registry = root / "ibases.v8i"
            registry.write_text(
                f'[Local]\nConnect=File="{base}";Usr="someone";Pwd="never-return";\n[Server]\nConnect=Srvr="srv";Ref="accounting";\n[Web]\nConnect=ws="https://user:never-return@example.test/base?token=never-return";\n',
                encoding="utf-8-sig",
            )
            with (
                patch("mcp_1c.configuration_export.running_bases", return_value=[]),
                patch(
                    "mcp_1c.configuration_export.discover_platforms", return_value=[]
                ),
            ):
                result = discover_bases(lists=[registry])
            self.assertEqual(
                {r["kind"] for r in result["bases"]}, {"file", "client_server", "web"}
            )
            self.assertNotIn("never-return", json.dumps(result))
            self.assertEqual(
                next(r for r in result["bases"] if r["kind"] == "web")["location"],
                "https://example.test/base",
            )

    def test_selection_preserves_profile_and_uses_private_file(self):
        previous = settings.CONFIG_PATH
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                base = root / "db"
                base.mkdir()
                (base / "1Cv8.1CD").touch()
                binary = root / "ibcmd"
                binary.touch()
                profile = root / "settings.toml"
                settings.save_values(
                    profile,
                    {
                        "paths": {"data_dir": "./data"},
                        "onec": {"username": "Agent", "password": "http-secret"},
                        "export": {"timeout_seconds": 900},
                    },
                )
                with patch(
                    "mcp_1c.configuration_export.running_bases", return_value=[]
                ):
                    select_base(
                        base, "ExportUser", "export-secret", binary, profile=profile
                    )
                self.assertEqual(settings.get("onec.password"), "http-secret")
                self.assertEqual(settings.get("export.timeout_seconds"), 900)
                self.assertIsNone(settings.get("export.scope"))
                self.assertEqual(profile.stat().st_mode & 0o777, 0o600)
        finally:
            settings.load(previous)

    def test_multiple_platforms_require_explicit_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1Cv8.1CD").touch()
            with (
                patch("mcp_1c.configuration_export.running_bases", return_value=[]),
                patch(
                    "mcp_1c.configuration_export.discover_platforms",
                    return_value=[{"binary": "a"}, {"binary": "b"}],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "explicitly"):
                    select_base(root, "", "")

    def test_password_is_sent_to_stdin_and_redacted_from_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            e = self.fake_exporter(Path(tmp))
            e.work.mkdir(parents=True)
            observed = {}

            def spawn(argv, **kwargs):
                observed["argv"] = argv
                observed["stdin"] = kwargs["stdin"].read()
                kwargs["stdout"].write(b"authentication failed test-secret")
                kwargs["stdout"].flush()
                return Mock(pid=os.getpid(), returncode=1, poll=Mock(return_value=1))

            with patch(
                "mcp_1c.configuration_export.subprocess.Popen", side_effect=spawn
            ):
                with self.assertRaises(RuntimeError) as error:
                    e.call(["config", "generation-id"])
            self.assertNotIn("test-secret", " ".join(observed["argv"]))
            self.assertEqual(observed["stdin"], b"test-secret\n")
            self.assertNotIn("test-secret", str(error.exception))
            self.assertIn("[REDACTED]", str(error.exception))

    def test_reused_pid_is_never_killed_during_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            e = self.fake_exporter(Path(tmp))
            e.work.mkdir(parents=True)
            write_json_atomic(
                e.work / "process.json", {"pid": 123, "created": 1, "argv": ["old"]}
            )
            process = Mock(create_time=Mock(return_value=2))
            with patch(
                "mcp_1c.configuration_export.psutil.Process", return_value=process
            ):
                e.recover_work()
            process.terminate.assert_not_called()
            self.assertFalse(e.work.exists())
