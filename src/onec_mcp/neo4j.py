"""Initial native bulk import into this project's empty Neo4j only."""

from . import settings
import base64
import json
import gzip
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

from .pipeline import file_hash


ROOT = settings.workspace()


def query(statement, parameters=None):
    auth = (
        settings.neo4j_credentials()
        .read_text(encoding="utf-8")
        .strip()
        .replace("/", ":", 1)
    )
    request = Request(
        settings.neo4j_url() + "/db/" + settings.neo4j_database() + "/tx/commit",
        data=json.dumps(
            {"statements": [{"statement": statement, "parameters": parameters or {}}]}
        ).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Basic " + base64.b64encode(auth.encode()).decode(),
        },
    )
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    if result.get("errors"):
        # Messages can contain input values; do not print them.
        raise RuntimeError("Neo4j query error: " + result["errors"][0]["code"])
    result = result["results"][0]
    return [dict(zip(result["columns"], row["row"])) for row in result["data"]]


def verify_graph(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    nodes = query("MATCH (n) RETURN count(n) AS count")[0]["count"]
    edges = query("MATCH ()-[r]->() RETURN count(r) AS count")[0]["count"]
    checks = {
        "node_count": nodes == summary["nodes"],
        "relationship_count": edges == summary["relationships"],
    }
    controls = {}
    report = {
        "success": all(checks.values()),
        "build_id": summary["build_id"],
        "nodes": nodes,
        "relationships": edges,
        "checks": checks,
        "control_counts": controls,
    }
    (directory / "neo4j-validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if report["success"]:
        query(
            "MATCH (p:Project),(b:Build) SET p.active_build_id=$build,b.status='ready'",
            {"build": summary["build_id"]},
        )
    else:
        query("MATCH (b:Build) SET b.status='failed'")
    return report


def apply_normalization(directory):
    path = Path(directory) / "normalization-delta.json"
    if not path.exists():
        return
    delta = json.loads(path.read_text(encoding="utf-8"))
    if delta["delete_edges"]:
        query(
            "MATCH ()-[r]->() WHERE r.id IN $ids DELETE r",
            {"ids": delta["delete_edges"]},
        )
    kinds = {}
    for edge in delta["insert_edges"]:
        kinds.setdefault(edge["kind"], []).append(edge)
    for kind, edges in kinds.items():
        if not kind.replace("_", "").isalpha():
            raise ValueError("Invalid relationship type")
        for offset in range(0, len(edges), 1000):
            query(
                "UNWIND $rows AS row MATCH (a:GraphNode {id:row.source}),(b:GraphNode {id:row.target}) "
                f"MERGE (a)-[r:{kind} {{id:row.id}}]->(b) SET r.confidence=row.confidence,r.evidence_json=row.evidence_json",
                {"rows": edges[offset : offset + 1000]},
            )
    for offset in range(0, len(delta["command_labels"]), 1000):
        query(
            "UNWIND $ids AS id MATCH (n:GraphNode {id:id}) SET n:Command REMOVE n:FormCommand",
            {"ids": delta["command_labels"][offset : offset + 1000]},
        )


def apply_analysis(directory):
    path = Path(directory) / "analysis-flags.jsonl.gz"
    if not path.exists():
        return
    batch = []

    def flush():
        query(
            "UNWIND $rows AS row MATCH (n:GraphNode {id:row.id}) "
            "SET n.analysis_status=row.analysis_status,n.unresolved_reference_count=row.unresolved_reference_count,"
            "n.unresolved_call_count=row.unresolved_call_count,n.excluded_reference_count=row.excluded_reference_count",
            {"rows": batch},
        )

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            batch.append(json.loads(line))
            if len(batch) == 2000:
                flush()
                batch.clear()
        if batch:
            flush()


def load_graph(directory):
    directory = Path(directory).resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if not summary.get("success"):
        raise ValueError("Only validated staged graphs can be loaded")
    existing = query("MATCH (n) RETURN count(n) AS count")[0]["count"]
    if existing:
        builds = query("MATCH (b:Build) RETURN b.name AS name")
        if builds == [{"name": summary["build_id"]}]:
            query(
                "MATCH (p:Project),(b:Build) REMOVE p.active_build_id SET b.status='validating'"
            )
            apply_normalization(directory)
            apply_analysis(directory)
            return verify_graph(directory)
        raise ValueError(
            "Native initial import requires an empty project database; existing graph will not be overwritten"
        )
    return native_load(directory)


def native_load(directory):
    """Load a prepared graph while the publisher holds the maintenance lock."""
    if settings.neo4j_database() != "neo4j":
        raise ValueError(
            "Managed native import requires the Neo4j Community database named neo4j"
        )
    directory = Path(directory).resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    for item in summary["inputs"]:
        source = json.loads(
            (Path(item["directory"]) / "summary.json").read_text(encoding="utf-8")
        )
        if source["manifest_sha256"] != item["manifest_sha256"]:
            raise ValueError("Parse input changed after graph assembly")
    csv_dir = directory / "csv"
    hashes = {
        name: file_hash(csv_dir / name) for name in ["nodes.csv", "relationships.csv"]
    }
    if summary.get("csv_sha256") and hashes != summary["csv_sha256"]:
        raise ValueError("Graph CSV changed after validation")
    compose = settings.compose()
    started = time.perf_counter()
    subprocess.run(compose + ["stop", "neo4j"], check=True, cwd=ROOT)
    imported = False
    try:
        args = compose + [
            "run",
            "--rm",
            "--no-deps",
            "--volume",
            str(csv_dir) + ":/graph-import:ro",
            "--env",
            "HEAP_SIZE=1g",
            "--entrypoint",
            "neo4j-admin",
            "neo4j",
            "database",
            "import",
            "full",
            "--overwrite-destination=true",
            "--nodes=/graph-import/nodes.csv",
            "--relationships=/graph-import/relationships.csv",
            "--multiline-fields=/graph-import/nodes.csv",
            "--multiline-fields-format=v2",
            "--read-buffer-size=64m",
            "--max-off-heap-memory=1536m",
            "--threads=2",
            "--bad-tolerance=0",
            "--strict=true",
            "--skip-bad-entries-logging=true",
            "--report-file=/logs/initial-import.report",
            "neo4j",
        ]
        with (directory / "native-import.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        if completed.returncode:
            raise RuntimeError(
                "Native import failed; details retained in private native-import.log"
            )
        imported = True
    finally:
        subprocess.run(
            compose + ["up", "-d", "--wait", "--wait-timeout", "180", "neo4j"],
            check=True,
            cwd=ROOT,
        )
    if not imported:
        raise RuntimeError("Graph was not imported")
    statements = [
        "CREATE CONSTRAINT graph_id IF NOT EXISTS FOR (n:GraphNode) REQUIRE n.id IS UNIQUE",
        "CREATE INDEX graph_canonical IF NOT EXISTS FOR (n:GraphNode) ON (n.canonical_name)",
        "CREATE INDEX graph_logical IF NOT EXISTS FOR (n:GraphNode) ON (n.logical_id)",
        "CREATE INDEX graph_kind IF NOT EXISTS FOR (n:GraphNode) ON (n.kind)",
        "CREATE INDEX routine_name IF NOT EXISTS FOR (n:Routine) ON (n.name)",
    ]
    for statement in statements:
        query(statement)
    query("CALL db.awaitIndexes(300)")
    apply_analysis(directory)
    report = verify_graph(directory)
    report.update(
        elapsed_seconds=round(time.perf_counter() - started, 3), csv_sha256=hashes
    )
    (directory / "load-summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def replace_graph(directory, commit):
    """Offline native import with one temporary store backup and crash recovery.

    Caller blocks MCP readers. commit publishes the matching search pointer only
    after the native import and verification pass. No other Docker project is used.
    """
    from .update import STATE, atomic_json

    state = STATE / "publication.json"
    compose = settings.compose()

    def shell(script):
        subprocess.run(
            [
                *compose,
                "run",
                "--rm",
                "--no-deps",
                "--entrypoint",
                "/bin/sh",
                "neo4j",
                "-ec",
                script,
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    if state.exists():
        raise ValueError("Interrupted publication requires update recover first")
    atomic_json(state, {"phase": "backing_up", "new_graph": str(directory)})
    subprocess.run(
        [*compose, "stop", "neo4j"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL
    )
    try:
        shell(
            "test ! -e /data/config-graph-backup; mkdir -p /data/config-graph-backup/databases /data/config-graph-backup/transactions; "
            "if test -d /data/transactions/neo4j; then touch /data/config-graph-backup/had-transactions; mv /data/transactions/neo4j /data/config-graph-backup/transactions/neo4j; fi; "
            "mv /data/databases/neo4j /data/config-graph-backup/databases/neo4j"
        )
        atomic_json(state, {"phase": "importing", "new_graph": str(directory)})
        result = native_load(directory)
        if not result["success"]:
            raise ValueError("Neo4j validation failed")
        commit()
        atomic_json(state, {"phase": "committed", "new_graph": str(directory)})
        shell("rm -rf /data/config-graph-backup")
        state.unlink()
        return result
    except BaseException:
        recover_publication()
        raise


def recover_publication():
    from .update import STATE, POINTER, read_json

    state = STATE / "publication.json"
    if not state.exists():
        return
    record = read_json(state)
    compose = settings.compose()
    # Pointer publication is the durable commit point, even if the process died
    # before recording phase=committed.
    committed = record["phase"] == "committed" or (
        POINTER.exists() and read_json(POINTER)["graph"] == record["new_graph"]
    )
    subprocess.run(
        [*compose, "stop", "neo4j"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL
    )
    script = (
        "rm -rf /data/config-graph-backup"
        if committed
        else "if test -d /data/config-graph-backup/databases/neo4j; then "
        "rm -rf /data/databases/neo4j; "
        "mv /data/config-graph-backup/databases/neo4j /data/databases/neo4j; "
        "if test ! -e /data/config-graph-backup/had-transactions; then rm -rf /data/transactions/neo4j; fi; fi; "
        "if test -d /data/config-graph-backup/transactions/neo4j; then "
        "rm -rf /data/transactions/neo4j; mv /data/config-graph-backup/transactions/neo4j /data/transactions/neo4j; fi; "
        "rm -rf /data/config-graph-backup"
    )
    subprocess.run(
        [
            *compose,
            "run",
            "--rm",
            "--no-deps",
            "--entrypoint",
            "/bin/sh",
            "neo4j",
            "-ec",
            script,
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [*compose, "up", "-d", "--wait", "--wait-timeout", "180", "neo4j"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    state.unlink()
