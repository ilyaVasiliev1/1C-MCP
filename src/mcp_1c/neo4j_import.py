"""Managed local Neo4j bulk import with attested targets and crash recovery."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urlparse
import uuid

from . import settings
from .common import write_json_atomic
from .configuration_processing import file_hash
from .neo4j import graph_lock, query

IMAGE = "neo4j:5.26-community@sha256:0bf0ec1c55ca60ea3841fe33615921909b3dd355cd77c1f37ef121fb7192cc88"
BACKUP = "/data/.mcp_1c-backup"


def prepared_graph(directory):
    directory = Path(directory).resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if (
        not summary.get("success")
        or summary.get("status") != "complete"
        or summary.get("csv_format_version") != 2
    ):
        raise ValueError("Run build-graph first: a complete CSV v2 graph is required")
    if not summary.get("verification") or not summary.get("csv_sha256"):
        raise ValueError("Graph verification manifest is missing")
    hashes = {
        n: file_hash(directory / "csv" / n) for n in ("nodes.csv", "relationships.csv")
    }
    if hashes != summary["csv_sha256"]:
        raise ValueError("Graph CSV changed after build-graph")
    return directory, summary


def verify_graph(directory, summary):
    """Verify identity, type/label distributions and deterministic content controls."""

    def q(statement, parameters=None):
        return query(statement, parameters, timeout=60, allow_maintenance=True)

    roots = q(
        "MATCH (n) WHERE n:Project OR n:Build RETURN labels(n) AS labels,n.name AS name"
    )
    projects = [r["name"] for r in roots if "Project" in r["labels"]]
    builds = [r["name"] for r in roots if "Build" in r["labels"]]
    kinds = {
        r["kind"]: r["count"]
        for r in q("MATCH (n) RETURN n.kind AS kind,count(*) AS count")
    }
    edges = {
        r["kind"]: r["count"]
        for r in q("MATCH ()-[r]->() RETURN type(r) AS kind,count(*) AS count")
    }
    labels = {
        r["label"]: r["count"]
        for r in q("MATCH (n) UNWIND labels(n) AS label RETURN label,count(*) AS count")
    }
    expected = summary["verification"]
    controls = q(
        "UNWIND $rows AS row OPTIONAL MATCH (n:GraphNode {id:row.id}) RETURN row.id AS id,n.logical_id AS logical_id,n.kind AS kind,n.namespace AS namespace",
        {"rows": expected["nodes"]},
    )
    edge_controls = (
        q(
            "UNWIND $rows AS row MATCH (a:GraphNode {id:row.source}),(b:GraphNode {id:row.target}) OPTIONAL MATCH (a)-[r {id:row.id}]->(b) RETURN row.id AS id,a.id AS source,b.id AS target,type(r) AS kind,r.confidence AS confidence",
            {"rows": expected["edges"]},
        )
        if expected["edges"]
        else []
    )
    checks = {
        "project": projects == [summary["project"]],
        "build_id": builds == [summary["build_id"]],
        "node_kinds": kinds == summary["node_kinds"],
        "relationship_types": edges == summary["relationship_types"],
        "labels": labels == expected["labels"],
        "node_count": sum(kinds.values()) == summary["nodes"],
        "relationship_count": sum(edges.values()) == summary["relationships"],
        "node_controls": sorted(controls, key=lambda r: r["id"])
        == sorted(expected["nodes"], key=lambda r: r["id"]),
        "edge_controls": sorted(edge_controls, key=lambda r: r["id"])
        == sorted(expected["edges"], key=lambda r: r["id"]),
    }
    report = {
        "success": all(checks.values()),
        "build_id": summary["build_id"],
        "checks": checks,
    }
    write_json_atomic(Path(directory) / "neo4j-validation.json", report)
    return report


class ManagedNeo4j:
    def __init__(self):
        self.root = settings.data_dir() / "neo4j"
        self.runtime = settings.data_dir() / "runtime"
        self.state = self.runtime / "neo4j-publication.json"
        self.pointer = self.runtime / "neo4j-current.json"
        self.project = settings.get("neo4j.project", "mcp_1c")
        url = urlparse(settings.neo4j_url())
        if (
            url.scheme != "http"
            or url.hostname != "127.0.0.1"
            or url.path not in {"", "/"}
            or url.username
            or url.query
        ):
            raise ValueError(
                "Native import requires managed Neo4j at http://127.0.0.1:PORT; remote graph reading remains supported"
            )
        if settings.neo4j_database() != "neo4j" or not re.fullmatch(
            r"[a-z0-9][a-z0-9_-]*", self.project
        ):
            raise ValueError("Use database neo4j and a valid lowercase neo4j.project")
        self.port = url.port or 80
        self.bolt = self.number("bolt_port", 17687, 1)
        self.memory = self.number("memory_mb", 4096, 2048)
        self.threads = self.number("threads", 2, 1)
        self.timeout = self.number("import_timeout_seconds", 1800, 1)
        self.startup = self.number("startup_timeout_seconds", 180, 1)
        if self.port > 65535 or self.bolt > 65535 or self.port == self.bolt:
            raise ValueError("Invalid or overlapping Neo4j ports")
        daemon = (
            os.environ.get("DOCKER_HOST")
            if not os.environ.get("DOCKER_CONTEXT")
            else None
        )
        daemon = daemon or self.run(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"]
        )
        if not daemon.startswith(("unix://", "npipe://")):
            raise ValueError(
                "Native import requires a local Docker daemon and local bind mounts"
            )
        info = self.run(
            ["docker", "info", "--format", "{{.ID}} {{.NCPU}} {{.MemTotal}}"]
        ).split()
        if self.threads > int(info[1]) or self.memory * 1024**2 > int(info[2]):
            raise ValueError("Neo4j memory_mb/threads exceed Docker engine resources")
        self.target = {
            "engine": info[0],
            "project": self.project,
            "data": str((self.root / "data").resolve()),
            "url": settings.neo4j_url(),
            "database": "neo4j",
            "image": IMAGE,
        }
        self.compose = [
            "docker",
            "compose",
            "--project-name",
            self.project,
            "-f",
            str(self.root / "compose.yaml"),
        ]
        self.job_name = self.project + "-graph-import"

    @staticmethod
    def number(key, default, minimum):
        value = settings.get("neo4j." + key, default)
        if type(value) is not int or value < minimum:
            raise ValueError("Invalid neo4j." + key)
        return value

    @staticmethod
    def run(args, timeout=30, log=None, missing=False):
        try:
            if log:
                with Path(log).open("a", encoding="utf-8") as stream:
                    result = subprocess.run(
                        args,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=timeout,
                    )
            else:
                result = subprocess.run(
                    args, capture_output=True, text=True, timeout=timeout
                )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "Neo4j command timed out; recovery is required if publication started"
            ) from exc
        if result.returncode:
            if missing and (
                "no such object" in (result.stderr or "").casefold()
                or "no such container" in (result.stderr or "").casefold()
            ):
                return None
            raise RuntimeError(
                "Neo4j Docker command failed; inspect the local import log"
            )
        return (result.stdout or "").strip()

    def inspect(self, name):
        value = self.run(["docker", "inspect", name], missing=True)
        return json.loads(value)[0] if value else None

    def attest(self, container, job=False):
        labels = container["Config"].get("Labels") or {}
        if not job and (
            labels.get("com.docker.compose.project") != self.project
            or labels.get("com.docker.compose.service") != "neo4j"
        ):
            raise ValueError("Neo4j container labels do not match this profile")
        mounts = {m["Destination"]: m for m in container["Mounts"]}
        for destination, name in [("/data", "data"), ("/logs", "logs")]:
            m = mounts.get(destination, {})
            if (
                m.get("Type") != "bind"
                or Path(m.get("Source", "")).resolve() != (self.root / name).resolve()
            ):
                raise ValueError(
                    "Neo4j container data/log mounts do not match data_dir"
                )
        if not job:
            bindings = container["HostConfig"]["PortBindings"].get("7474/tcp") or []
            if bindings != [{"HostIp": "127.0.0.1", "HostPort": str(self.port)}]:
                raise ValueError(
                    "Neo4j HTTP URL does not match the container publication"
                )
        if not hasattr(self, "image_id"):
            self.image_id = self.run(
                ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"]
            )
        if container["Image"] != self.image_id:
            raise ValueError(
                "Neo4j container image does not match the supported pinned version"
            )
        return container

    def container(self):
        ids = self.run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                "label=com.docker.compose.project=" + self.project,
                "--filter",
                "label=com.docker.compose.service=neo4j",
            ]
        ).split()
        candidates = [self.inspect(i) for i in ids]
        candidates = [
            c
            for c in candidates
            if c
            and c["Config"].get("Labels", {}).get("com.docker.compose.oneoff") != "True"
        ]
        if len(candidates) > 1:
            raise ValueError("Multiple managed Neo4j containers found")
        return self.attest(candidates[0]) if candidates else None

    def layout(self):
        owned = self.container()  # attest ownership before writing deployment files
        ids = self.run(["docker", "ps", "-q"]).split()
        if ids:
            mounts = self.run(
                [
                    "docker",
                    "inspect",
                    "--format",
                    '{"id":"{{.Id}}","mounts":{{json .Mounts}}}',
                    *ids,
                ]
            )
            for line in mounts.splitlines():
                entry = json.loads(line)
                if owned and entry["id"] == owned["Id"]:
                    continue
                if any(
                    m.get("Type") == "bind"
                    and Path(m.get("Source", "")).resolve()
                    == (self.root / "data").resolve()
                    for m in entry["mounts"]
                ):
                    raise ValueError(
                        "Neo4j data_dir is mounted by another running container"
                    )
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        user, _ = settings.neo4j_auth()
        if user != "neo4j":
            raise ValueError("Managed local Neo4j bootstrap requires username neo4j")
        settings.sync_runtime_credentials()
        for name in ("entrypoint.sh", "shell.sh"):
            shutil.copyfile(settings.assets() / "neo4j" / name, self.root / name)
        env = {
            "NEO4J_AUTH_FILE": "/run/mcp_1c/neo4j_auth",
            "NEO4J_server_memory_heap_initial__size": str(min(512, self.memory // 4))
            + "m",
            "NEO4J_server_memory_heap_max__size": str(self.memory * 3 // 8) + "m",
            "NEO4J_server_memory_pagecache_size": str(self.memory // 4) + "m",
            "NEO4J_dbms_usage__report_enabled": "false",
            "NEO4J_client_allow__telemetry": "false",
        }
        service = {
            "image": IMAGE,
            "restart": "unless-stopped",
            "entrypoint": ["tini", "-g", "--", "bash", "/opt/mcp_1c/entrypoint.sh"],
            "command": ["neo4j"],
            "ports": [f"127.0.0.1:{self.port}:7474", f"127.0.0.1:{self.bolt}:7687"],
            "volumes": [
                "./data:/data",
                "./logs:/logs",
                "./entrypoint.sh:/opt/mcp_1c/entrypoint.sh:ro",
                "./shell.sh:/opt/mcp_1c/shell.sh:ro",
            ],
            "tmpfs": ["/run/mcp_1c:rw,noexec,nosuid,size=1m,mode=0700"],
            "secrets": ["neo4j_auth"],
            "environment": env,
            "mem_limit": str(self.memory) + "m",
            "cpus": self.threads,
            "healthcheck": {
                "test": ["CMD", "bash", "/opt/mcp_1c/shell.sh", "RETURN 1 AS ok"],
                "interval": "2s",
                "timeout": "10s",
                "start_period": "5s",
                "retries": 30,
            },
        }
        write_json_atomic(
            self.root / "compose.yaml",
            {
                "name": self.project,
                "services": {"neo4j": service},
                "secrets": {"neo4j_auth": {"file": "../runtime/neo4j_auth"}},
            },
        )

    def up(self):
        self.run(
            self.compose + ["up", "-d", "--wait", "--wait-timeout", str(self.startup)],
            timeout=self.startup + 30,
            log=self.runtime / "neo4j-import.log",
        )
        container = self.container()
        if not container or not container["State"]["Running"]:
            raise RuntimeError("Managed Neo4j did not start")

    def stop(self):
        container = self.container()
        if container and container["State"]["Running"]:
            self.run(["docker", "stop", "--time", "15", container["Id"]], timeout=45)
        container = self.container()
        if container and container["State"]["Running"]:
            raise RuntimeError("Neo4j must be stopped before changing its store")

    def job(self, publication, command, csv=None, timeout=45):
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            self.job_name,
            "--network",
            "none",
            "--hostname",
            "localhost",
            "--label",
            "mcp_1c.publication=" + publication,
            "--memory",
            str(self.memory) + "m",
            "--cpus",
            str(self.threads),
            "-v",
            str(self.root / "data") + ":/data",
            "-v",
            str(self.root / "logs") + ":/logs",
        ]
        if csv:
            args += [
                "--user",
                "7474:7474",
                "-v",
                str(csv) + ":/graph-import:ro",
                "-e",
                "HEAP_SIZE=" + str(max(1024, self.memory // 4)) + "m",
            ]
        args += ["--entrypoint", command[0], IMAGE, *command[1:]]
        return self.run(args, timeout, log=self.runtime / "neo4j-import.log")

    def kill_job(self, publication):
        container = self.inspect(self.job_name)
        if container:
            self.attest(container, job=True)
            if (
                container["Config"].get("Labels", {}).get("mcp_1c.publication")
                != publication
            ):
                raise ValueError("Import job belongs to another publication")
            self.run(["docker", "rm", "-f", container["Id"]], timeout=30)

    def phase(self, state, phase):
        state["phase"] = phase
        write_json_atomic(self.state, state)

    def clean_backup(self, publication):
        self.job(
            publication,
            [
                "sh",
                "-ec",
                f'if test -e {BACKUP}; then test "$(cat {BACKUP}/publication)" = "$1"; rm -rf {BACKUP}; fi',
                "--",
                publication,
            ],
        )

    def recover(self):
        if not self.state.exists():
            return {"success": True, "recovered": False}
        state = json.loads(self.state.read_text())
        publication = state["publication_id"]
        if (
            not re.fullmatch(r"[0-9a-f]{32}", publication)
            or state["target"] != self.target
        ):
            raise ValueError("Recovery target/generation does not match settings.toml")
        self.kill_job(publication)
        self.layout()
        pointer = json.loads(self.pointer.read_text()) if self.pointer.exists() else {}
        committed = (
            pointer.get("publication_id") == publication
            and pointer.get("build_id") == state["build_id"]
        )
        self.stop()
        if not committed and state["phase"] != "rolled_back":
            script = f"""if test -e {BACKUP}; then
 test "$(cat {BACKUP}/publication)" = "$1"
 if test -e {BACKUP}/complete && ! test -e {BACKUP}/restore-started; then
  for part in databases transactions; do
   if test -e {BACKUP}/had-$part; then test -d {BACKUP}/$part; fi
  done
 fi
 touch {BACKUP}/restore-started
 for part in databases transactions; do
  if test -d {BACKUP}/$part; then
   rm -rf /data/$part/neo4j; mkdir -p /data/$part; mv {BACKUP}/$part /data/$part/neo4j
  elif test -e {BACKUP}/complete && ! test -e {BACKUP}/had-$part; then
   rm -rf /data/$part/neo4j
  elif test -e {BACKUP}/complete; then
   test -d /data/$part/neo4j
  fi
 done
elif test "$2" != prepared; then
 echo 'Backup missing' >&2; exit 1
fi"""
            self.job(
                publication, ["sh", "-ec", script, "--", publication, state["phase"]]
            )
            if state.get("previous_pointer") is None:
                self.pointer.unlink(missing_ok=True)
            else:
                write_json_atomic(self.pointer, state["previous_pointer"])
            self.phase(state, "rolled_back")
        self.up()
        if not committed and "previous_builds" in state:
            previous = query(
                "MATCH (b:Build) RETURN b.name AS build_id ORDER BY build_id",
                timeout=30,
                allow_maintenance=True,
            )
            if previous != state["previous_builds"]:
                raise RuntimeError(
                    "Restored Neo4j build cannot be confirmed; recovery journal retained"
                )
        if committed:
            roots = query(
                "MATCH (b:Build) RETURN b.name AS build_id,b.publication_id AS publication_id",
                timeout=30,
                allow_maintenance=True,
            )
            if roots != [
                {"build_id": state["build_id"], "publication_id": publication}
            ]:
                raise RuntimeError(
                    "Committed Neo4j generation cannot be confirmed; backup retained"
                )
        self.clean_backup(publication)
        self.state.unlink()
        return {
            "success": True,
            "recovered": True,
            "committed": committed,
            "publication_id": publication,
        }


def recover_graph():
    state = settings.data_dir() / "runtime/neo4j-publication.json"
    if state.exists() and json.loads(state.read_text()).get("mode") == "delta":
        from .neo4j_update import recover_update

        return recover_update()
    with graph_lock(exclusive=True):
        return ManagedNeo4j().recover()


def import_graph(directory, replace=False):
    total_started = time.perf_counter()
    directory, summary = prepared_graph(directory)
    with graph_lock(exclusive=True):
        managed = ManagedNeo4j()
        if managed.state.exists():
            raise ValueError("Interrupted publication exists; run recover-graph first")
        managed.runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
        (managed.runtime / "neo4j-import.log").write_text("", encoding="utf-8")
        managed.layout()
        container = managed.container()
        if not container or not container["State"]["Running"]:
            managed.up()
        existing = query(
            "MATCH (n) RETURN count(n) AS count", timeout=30, allow_maintenance=True
        )[0]["count"]
        if existing and not replace:
            raise ValueError(
                "Neo4j contains a graph; --replace is required to replace it"
            )
        publication = uuid.uuid4().hex
        state = {
            "publication_id": publication,
            "build_id": summary["build_id"],
            "target": managed.target,
            "previous_pointer": json.loads(managed.pointer.read_text())
            if managed.pointer.exists()
            else None,
            "previous_builds": query(
                "MATCH (b:Build) RETURN b.name AS build_id ORDER BY build_id",
                timeout=30,
                allow_maintenance=True,
            ),
        }
        managed.phase(state, "prepared")
        try:
            managed.stop()
            managed.job(
                publication,
                [
                    "sh",
                    "-ec",
                    f"""test ! -e {BACKUP}; mkdir {BACKUP}; printf '%s' "$1" > {BACKUP}/publication
for part in databases transactions; do
 if test -d /data/$part/neo4j; then touch {BACKUP}/had-$part; mv /data/$part/neo4j {BACKUP}/$part; fi
done
touch {BACKUP}/complete""",
                    "--",
                    publication,
                ],
            )
            managed.phase(state, "importing")
            native_started = time.perf_counter()
            managed.job(
                publication,
                [
                    "neo4j-admin",
                    "database",
                    "import",
                    "full",
                    "--overwrite-destination=true",
                    "--nodes=/graph-import/nodes.csv",
                    "--relationships=/graph-import/relationships.csv",
                    "--multiline-fields=/graph-import/nodes.csv",
                    "--multiline-fields-format=v2",
                    "--read-buffer-size=64m",
                    "--max-off-heap-memory=" + str(managed.memory * 3 // 8) + "m",
                    "--threads=" + str(managed.threads),
                    "--bad-tolerance=0",
                    "--strict=true",
                    "--report-file=/logs/initial-import.report",
                    "neo4j",
                ],
                csv=directory / "csv",
                timeout=managed.timeout,
            )
            native_seconds = round(time.perf_counter() - native_started, 3)
            managed.phase(state, "validating")
            managed.up()
            _, current = prepared_graph(directory)
            if (
                current["build_id"] != state["build_id"]
                or current["csv_sha256"] != summary["csv_sha256"]
            ):
                raise ValueError("Prepared graph changed during import")
            for statement in [
                "CREATE CONSTRAINT graph_id IF NOT EXISTS FOR (n:GraphNode) REQUIRE n.id IS UNIQUE",
                "CREATE INDEX graph_canonical IF NOT EXISTS FOR (n:GraphNode) ON (n.canonical_name)",
                "CREATE INDEX graph_logical IF NOT EXISTS FOR (n:GraphNode) ON (n.logical_id)",
                "CREATE INDEX graph_kind IF NOT EXISTS FOR (n:GraphNode) ON (n.kind)",
                "CREATE INDEX routine_name IF NOT EXISTS FOR (n:Routine) ON (n.name)",
            ]:
                query(statement, timeout=60, allow_maintenance=True)
            query(
                "CALL db.awaitIndexes($timeout)",
                {"timeout": managed.startup},
                timeout=managed.startup + 10,
                allow_maintenance=True,
            )
            validation = verify_graph(directory, summary)
            if not validation["success"]:
                raise RuntimeError(
                    "Imported graph verification failed; previous graph will be restored"
                )
            result = query(
                "MATCH (p:Project {name:$project}),(b:Build {name:$build}) SET p.active_build_id=$build,p.publication_id=$publication,b.status='ready',b.publication_id=$publication RETURN count(b) AS count",
                {
                    "project": summary["project"],
                    "build": summary["build_id"],
                    "publication": publication,
                },
                timeout=30,
                allow_maintenance=True,
            )
            if result != [{"count": 1}]:
                raise RuntimeError("Graph publication identity is ambiguous")
            report = {
                "success": True,
                "build_id": summary["build_id"],
                "publication_id": publication,
                "nodes": summary["nodes"],
                "relationships": summary["relationships"],
                "native_import_seconds": native_seconds,
                "elapsed_seconds": round(time.perf_counter() - total_started, 3),
                "csv_sha256": summary["csv_sha256"],
                "checks": validation["checks"],
            }
            write_json_atomic(directory / "load-summary.json", report)
            # This exact generation, never a path equality, is the durable commit point.
            write_json_atomic(
                managed.pointer,
                {
                    "publication_id": publication,
                    "build_id": summary["build_id"],
                    "target": managed.target,
                    "graph": str(directory),
                },
            )
        except BaseException as import_error:
            try:
                managed.recover()
            except Exception as recovery_error:
                try:
                    write_json_atomic(
                        directory / "load-summary.json",
                        {
                            "success": False,
                            "build_id": summary["build_id"],
                            "publication_id": publication,
                            "error_type": type(import_error).__name__,
                            "recovery_required": True,
                        },
                    )
                except OSError:
                    pass
                raise RuntimeError(
                    "Import interrupted and automatic recovery is incomplete; run recover-graph"
                ) from recovery_error
            try:
                write_json_atomic(
                    directory / "load-summary.json",
                    {
                        "success": False,
                        "build_id": summary["build_id"],
                        "publication_id": publication,
                        "error_type": type(import_error).__name__,
                        "recovery_required": False,
                    },
                )
            except OSError:
                pass
            raise
        try:
            managed.phase(state, "committed")
            managed.clean_backup(publication)
            managed.state.unlink()
            report["cleanup_pending"] = False
        except Exception:
            report["cleanup_pending"] = True
        report["elapsed_seconds"] = round(time.perf_counter() - total_started, 3)
        try:
            write_json_atomic(directory / "load-summary.json", report)
        except OSError:
            report["report_write_failed"] = True
        return report
