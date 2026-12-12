"""Import boundary checks without a running Docker daemon or Neo4j."""

import csv
import json
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import Mock, patch
import uuid

from mcp_1c import settings
from mcp_1c.common import write_json_atomic
from mcp_1c.graph import GraphBuilder
from mcp_1c.neo4j import graph_lock
from mcp_1c.neo4j_import import ManagedNeo4j, prepared_graph, verify_graph
from test_graph_correctness import fixture


class ImportTests(unittest.TestCase):
    def test_missing_docker_object_is_case_insensitive(self):
        response = subprocess.CompletedProcess(
            ["docker", "inspect"],
            1,
            stdout="[]",
            stderr="error: no such object: import-job",
        )
        with patch("mcp_1c.neo4j_import.subprocess.run", return_value=response):
            self.assertIsNone(
                ManagedNeo4j.run(["docker", "inspect", "import-job"], missing=True)
            )

    def test_import_budget_too_small_is_rejected_before_docker(self):
        with (
            patch.object(
                settings,
                "get",
                side_effect=lambda key, default=None: (
                    1024 if key == "neo4j.memory_mb" else default
                ),
            ),
            patch.object(ManagedNeo4j, "run") as docker,
        ):
            with self.assertRaisesRegex(ValueError, "memory_mb"):
                ManagedNeo4j()
            docker.assert_not_called()

    def test_timeout_keeps_partial_progress_in_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "import.log"

            def timeout(args, **kwargs):
                kwargs["stdout"].write("partial import progress\n")
                raise subprocess.TimeoutExpired(args, 1)

            with patch("mcp_1c.neo4j_import.subprocess.run", side_effect=timeout):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    ManagedNeo4j.run(["docker", "run"], 1, log=log)
            self.assertIn("partial import progress", log.read_text())

    def graph(self, root):
        parsed = fixture(
            root,
            "base",
            {"A": "Procedure Recurse() Export\nRecurse();\nEndProcedure\n"},
        )
        output = root / "graph"
        report = GraphBuilder([parsed], output, "test").run()
        return output, report

    def responses(self, summary, bad_build=False, bad_edge=False):
        def q(statement, parameters=None, **kwargs):
            if "n:Project OR n:Build" in statement:
                return [
                    {"labels": ["Project"], "name": summary["project"]},
                    {
                        "labels": ["Build"],
                        "name": "wrong" if bad_build else summary["build_id"],
                    },
                ]
            if "n.kind AS kind,count" in statement:
                return [
                    {"kind": k, "count": v} for k, v in summary["node_kinds"].items()
                ]
            if "type(r) AS kind,count" in statement:
                return [
                    {"kind": k, "count": v}
                    for k, v in summary["relationship_types"].items()
                ]
            if "UNWIND labels(n)" in statement:
                return [
                    {"label": k, "count": v}
                    for k, v in summary["verification"]["labels"].items()
                ]
            if "n.logical_id AS logical_id" in statement:
                return parameters["rows"]
            rows = [dict(r) for r in parameters["rows"]]
            if bad_edge:
                rows[0]["target"] = "wrong-node"
            return rows

        return q

    def test_prepared_graph_has_controls_but_no_diagnostic_properties(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, summary = self.graph(Path(tmp))
            _, prepared = prepared_graph(output)
            self.assertEqual(prepared["build_id"], summary["build_id"])
            with (output / "csv/nodes.csv").open() as stream:
                header = next(csv.reader(stream))
            self.assertFalse(
                any("analysis_status" in c or "unresolved_" in c for c in header)
            )
            self.assertTrue(summary["verification"]["edges"])
            self.assertTrue((output / "analysis-summary.json").exists())

    def test_csv_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, _ = self.graph(Path(tmp))
            with (output / "csv/nodes.csv").open("a") as stream:
                stream.write("tampered\n")
            with self.assertRaisesRegex(ValueError, "CSV changed"):
                prepared_graph(output)

    def test_equal_counts_cannot_hide_wrong_build_or_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, summary = self.graph(Path(tmp))
            for bad_build, bad_edge in [(False, False), (True, False), (False, True)]:
                with patch(
                    "mcp_1c.neo4j_import.query",
                    side_effect=self.responses(summary, bad_build, bad_edge),
                ):
                    report = verify_graph(output, summary)
                self.assertEqual(report["success"], not (bad_build or bad_edge))

    def test_container_from_another_data_directory_is_rejected(self):
        managed = ManagedNeo4j.__new__(ManagedNeo4j)
        managed.root = Path("/expected/neo4j")
        managed.project = "test"
        managed.port = 12345
        container = {
            "Config": {
                "Labels": {
                    "com.docker.compose.project": "test",
                    "com.docker.compose.service": "neo4j",
                }
            },
            "Mounts": [
                {"Destination": "/data", "Type": "bind", "Source": "/other/data"},
                {
                    "Destination": "/logs",
                    "Type": "bind",
                    "Source": "/expected/neo4j/logs",
                },
            ],
        }
        with self.assertRaisesRegex(ValueError, "mounts"):
            managed.attest(container)

    def recovery_fixture(self, root, committed):
        managed = ManagedNeo4j.__new__(ManagedNeo4j)
        managed.target = {"project": "test"}
        managed.state = root / "state.json"
        managed.pointer = root / "pointer.json"
        old = {"publication_id": "b" * 32, "build_id": "same", "graph": "same/path"}
        new = {**old, "publication_id": "a" * 32}
        write_json_atomic(managed.pointer, new if committed else old)
        write_json_atomic(
            managed.state,
            {
                "publication_id": "a" * 32,
                "build_id": "same",
                "target": managed.target,
                "previous_pointer": old,
                "phase": "validating",
            },
        )
        for name in ["layout", "kill_job", "stop", "up", "job", "clean_backup"]:
            setattr(managed, name, Mock())
        return managed, old, new

    def test_same_path_and_build_with_old_publication_are_not_committed(self):
        with tempfile.TemporaryDirectory() as tmp:
            managed, old, _ = self.recovery_fixture(Path(tmp), False)
            result = managed.recover()
            self.assertFalse(result["committed"])
            self.assertEqual(json.loads(managed.pointer.read_text()), old)
            managed.job.assert_called_once()
            self.assertFalse(managed.state.exists())

    def test_committed_recovery_retries_cleanup_without_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            managed, _, new = self.recovery_fixture(Path(tmp), True)
            managed.clean_backup.side_effect = [RuntimeError("cleanup failed"), None]
            with patch(
                "mcp_1c.neo4j_import.query",
                return_value=[{"build_id": "same", "publication_id": "a" * 32}],
            ):
                with self.assertRaises(RuntimeError):
                    managed.recover()
                self.assertTrue(managed.state.exists())
                self.assertTrue(managed.recover()["committed"])
            self.assertEqual(json.loads(managed.pointer.read_text()), new)
            managed.job.assert_not_called()

    def test_mismatched_target_blocks_recovery_before_docker_operations(self):
        with tempfile.TemporaryDirectory() as tmp:
            managed, _, _ = self.recovery_fixture(Path(tmp), False)
            managed.target = {"project": "different"}
            with self.assertRaisesRegex(ValueError, "target/generation"):
                managed.recover()
            managed.layout.assert_not_called()

    def test_reader_cannot_enter_during_exclusive_maintenance(self):
        with patch.object(settings, "get", return_value="unit_" + uuid.uuid4().hex):
            with graph_lock(exclusive=True):
                with self.assertRaises(RuntimeError):
                    with graph_lock():
                        pass
