"""Exercise the installed preparation CLI independently of live services."""

from contextlib import closing

import json
import io
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest
import zipfile
import sqlite3

from mcp_1c.common import MD_NS


class ProcessingCommandsTests(unittest.TestCase):
    def invoke(self, profile, *arguments):
        return subprocess.run(
            [sys.executable, "-m", "mcp_1c", "--config", str(profile), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def fixture(self, root):
        profile = root / "settings.toml"
        # Preparation must not need or synchronize service credentials.
        profile.write_text('[paths]\ndata_dir="./data"\n[neo4j]\npassword=""\n')
        source = root / "source"
        source.mkdir()
        (source / "Configuration.xml").write_text(
            f'<MetaDataObject xmlns="{MD_NS}"><Configuration uuid="config">'
            "<Properties><Name>Test</Name></Properties></Configuration></MetaDataObject>"
        )
        return profile, source

    def test_parallel_parse_uses_profile_directory_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile, source = self.fixture(root)
            arguments = (
                "parse-configuration",
                "--source",
                str(source),
                "--workers",
                "2",
            )
            first = self.invoke(profile, *arguments)
            self.assertEqual(first.returncode, 0, first.stderr)
            result = json.loads(first.stdout)
            output = root / "data/processing/configuration/base"
            self.assertEqual(Path(result["output"]), output.resolve())
            manifest = (output / "manifest.jsonl").read_bytes()
            self.assertTrue(result["success"])
            self.assertFalse((root / "data/runtime/neo4j_auth").exists())
            second = self.invoke(profile, *arguments)
            self.assertEqual(second.returncode, 2)
            self.assertEqual((output / "manifest.jsonl").read_bytes(), manifest)
            self.assertTrue((source / "Configuration.xml").exists())

    def test_parse_failure_is_reported_without_claiming_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile, source = self.fixture(root)
            (source / "broken.xml").write_text("<broken>")
            response = self.invoke(
                profile,
                "parse-configuration",
                "--source",
                str(source),
                "--workers",
                "1",
            )
            self.assertEqual(response.returncode, 2)
            self.assertFalse(json.loads(response.stdout)["success"])
            summary = json.loads(
                (root / "data/processing/configuration/base/summary.json").read_text()
            )
            self.assertEqual(summary["statuses"]["error"], 1)

    def test_invalid_inputs_do_not_create_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile, source = self.fixture(root)
            for arguments in [
                (
                    "parse-configuration",
                    "--source",
                    str(source),
                    "--namespace",
                    "../escape",
                ),
                ("parse-configuration", "--source", str(source), "--workers", "0"),
                (
                    "parse-reference",
                    "--source",
                    str(source),
                    "--version",
                    "../../escape",
                ),
                (
                    "parse-reference",
                    "--source",
                    str(source),
                    "--version",
                    "8.3.27.2342",
                ),
            ]:
                response = self.invoke(profile, *arguments)
                self.assertEqual(response.returncode, 2, response.stdout)
            self.assertFalse((root / "data").exists())

    def test_reference_command_builds_and_validates_all_three_books(self):
        def block(data):
            return (
                b"\r\n%08x %08x %08x \r\n" % (len(data), len(data), 0x7FFFFFFF) + data
            )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile, source = self.fixture(root)
            for name in ("shcntx", "shquery", "shlang"):
                stream = io.BytesIO()
                with zipfile.ZipFile(stream, "w") as archive:
                    archive.writestr(
                        "tables/example.html",
                        "<html><body><h1>Тема</h1><p>Описание</p></body></html>",
                    )
                header = b"\0" * 20 + "FileStorage".encode("utf-16-le") + b"\0\0"
                header_address = 16 + 31 + 12
                data_address = header_address + 31 + len(header)
                container = (
                    b"\0" * 16
                    + block(
                        struct.pack("<III", header_address, data_address, 0x7FFFFFFF)
                    )
                    + block(header)
                    + block(stream.getvalue())
                )
                (source / f"{name}_ru.hbk").write_bytes(container)
            response = self.invoke(
                profile,
                "parse-reference",
                "--source",
                str(source),
                "--version",
                "8.3.27.2342",
                "--workers",
                "1",
            )
            self.assertEqual(response.returncode, 0, response.stderr)
            result = json.loads(response.stdout)
            self.assertTrue(result["success"])
            self.assertEqual(result["pages"], 3)
            output = root / "data/processing/reference/8.3.27.2342"
            self.assertTrue((output / "corpus.sqlite").is_file())
            validation = json.loads((output / "validation.json").read_text())
            self.assertTrue(validation["success"])

    def test_graph_command_builds_csv_without_service_access_and_keeps_existing_result(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile, source = self.fixture(root)
            (source / "ConfigDumpInfo.xml").write_text(
                '<ConfigDumpInfo><Metadata id="config" name="Configuration.Test"/></ConfigDumpInfo>'
            )
            parsed = self.invoke(
                profile,
                "parse-configuration",
                "--source",
                str(source),
                "--workers",
                "1",
            )
            self.assertEqual(parsed.returncode, 0, parsed.stderr)
            response = self.invoke(profile, "build-graph")
            self.assertEqual(response.returncode, 0, response.stderr)
            result = json.loads(response.stdout.splitlines()[-1])
            output = root / "data/processing/graph"
            self.assertEqual(Path(result["output"]), output.resolve())
            self.assertTrue(result["success"])
            report_bytes = (output / "summary.json").read_bytes()
            report = json.loads(report_bytes)
            self.assertEqual(report["project"], "Test")
            self.assertEqual(report["status"], "complete")
            self.assertTrue((output / "csv/nodes.csv").is_file())
            self.assertTrue((output / "csv/relationships.csv").is_file())
            with closing(sqlite3.connect(output / "staging.sqlite")) as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM nodes").fetchone()[0],
                    report["nodes"],
                )
            again = self.invoke(profile, "build-graph")
            self.assertEqual(again.returncode, 2)
            self.assertEqual((output / "summary.json").read_bytes(), report_bytes)
            self.assertFalse((root / "data/runtime/neo4j_auth").exists())

    def test_graph_command_rejects_missing_or_unsuccessful_parse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile, source = self.fixture(root)
            response = self.invoke(profile, "build-graph")
            self.assertEqual(response.returncode, 2)
            self.assertFalse((root / "data/processing/graph").exists())
            parsed = root / "invalid-parse"
            parsed.mkdir()
            (parsed / "summary.json").write_text('{"success": false}')
            response = self.invoke(
                profile, "build-graph", "--parsed", str(parsed), "--project", "Test"
            )
            self.assertEqual(response.returncode, 2)
            self.assertFalse((root / "data/processing/graph").exists())
