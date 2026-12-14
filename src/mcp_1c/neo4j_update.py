"""Publish a local graph delta atomically to Neo4j, with a durable recovery journal."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import shutil
import sqlite3
import time
import uuid

from . import settings
from .common import digest, json_text, write_json_atomic, file_lock
from .configuration_processing import file_hash
from .graph_update import initialize, apply_graph_patch
from .neo4j import Transaction, graph_lock, query, request

FIELDS = (
    "id",
    "logical_id",
    "kind",
    "labels",
    "name",
    "qualified_name",
    "canonical_name",
    "namespace",
    "properties_json",
    "text",
    "source_path",
    "source_sha256",
    "line_start",
    "line_end",
    "xml_path",
)


def node_value(row):
    value = dict(zip(FIELDS, row))
    labels = sorted(set(value.pop("labels").split(";")))
    # The native CSV importer represents empty fields as missing properties.
    value = {k: (None if v == "" else v) for k, v in value.items()}
    return {"id": row[0], "labels": labels, "props": value}


def edge_value(row):
    return dict(
        zip(("id", "source", "target", "kind", "confidence", "evidence_json"), row)
    )


def rows_checked(rows, expected):
    if Counter(r["id"] for r in rows) != Counter(r["id"] for r in expected):
        raise RuntimeError(
            "Neo4j patch did not match every expected element exactly once"
        )


def batches(rows):
    for start in range(0, len(rows), 500):
        yield rows[start : start + 500]


def valid_symbol(value):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Invalid graph label or relationship type")
    return value


def validate_before(tx, patch):
    for batch in batches([node_value(r) for r in patch["nodes_before"]]):
        rows = tx.run(
            "UNWIND $rows AS row MATCH (n:GraphNode {id:row.id}) SET n._mcp_patch_lock=true REMOVE n._mcp_patch_lock RETURN row.id AS id,properties(n) AS props,labels(n) AS labels",
            {"rows": batch},
        )
        rows_checked(rows, batch)
        expected = {r["id"]: r for r in batch}
        for row in rows:
            e = expected[row["id"]]
            if sorted(row["labels"]) != e["labels"] or any(
                row["props"].get(k) != v for k, v in e["props"].items()
            ):
                raise RuntimeError("Neo4j node differs from the local parent graph")
    for batch in batches([edge_value(r) for r in patch["edges_before"]]):
        rows = tx.run(
            "UNWIND $rows AS row MATCH (a:GraphNode {id:row.source})-[r {id:row.id}]->(b:GraphNode {id:row.target}) RETURN row.id AS id,a.id AS source,b.id AS target,type(r) AS kind,r.confidence AS confidence,r.evidence_json AS evidence_json",
            {"rows": batch},
        )
        rows_checked(rows, batch)
        if sorted(rows, key=lambda r: r["id"]) != sorted(batch, key=lambda r: r["id"]):
            raise RuntimeError("Neo4j relationship differs from the local parent graph")


def publish_rows(tx, patch):
    validate_before(tx, patch)
    for batch in batches([edge_value(r) for r in patch["edges_before"]]):
        rows = tx.run(
            "UNWIND $rows AS row MATCH (a:GraphNode {id:row.source})-[r {id:row.id}]->(:GraphNode {id:row.target}) DELETE r RETURN row.id AS id",
            {"rows": batch},
        )
        rows_checked(rows, batch)
    after_ids = {r[0] for r in patch["nodes_after"]}
    deleted = [{"id": r[0]} for r in patch["nodes_before"] if r[0] not in after_ids]
    for batch in batches(deleted):
        # Plain DELETE refuses unexpected remaining relationships rather than hiding them.
        rows = tx.run(
            "UNWIND $rows AS row MATCH (n:GraphNode {id:row.id}) DELETE n RETURN row.id AS id",
            {"rows": batch},
        )
        rows_checked(rows, batch)
    before = {r[0]: node_value(r) for r in patch["nodes_before"]}
    groups = defaultdict(list)
    for raw in patch["nodes_after"]:
        item = node_value(raw)
        if raw[2] == "Project":
            raise ValueError("Ordinary delta cannot replace the project root")
        labels = tuple(valid_symbol(v) for v in item["labels"])
        old = before.get(item["id"])
        remove = tuple(sorted(set(old["labels"]) - set(labels))) if old else ()
        groups[(labels, remove, old is not None)].append(item)
    for (labels, remove, existing), items in groups.items():
        for batch in batches(items):
            if not existing:
                collisions = tx.run(
                    "UNWIND $rows AS row MATCH (n:GraphNode {id:row.id}) RETURN row.id AS id",
                    {"rows": batch},
                )
                if collisions:
                    raise RuntimeError("New graph node already exists in Neo4j")
            prefix = (
                "MATCH (n:GraphNode {id:row.id})"
                if existing
                else "CREATE (n:GraphNode {id:row.id})"
            )
            statement = (
                "UNWIND $rows AS row "
                + prefix
                + " SET n += row.props SET n:"
                + ":".join(labels)
            )
            if remove:
                statement += " REMOVE n:" + ":".join(valid_symbol(v) for v in remove)
            statement += " REMOVE n.analysis_status,n.unresolved_reference_count,n.unresolved_call_count,n.excluded_reference_count RETURN row.id AS id"
            rows_checked(tx.run(statement, {"rows": batch}), batch)
    groups = defaultdict(list)
    for raw in patch["edges_after"]:
        groups[valid_symbol(raw[3])].append(edge_value(raw))
    for kind, items in groups.items():
        for batch in batches(items):
            rows = tx.run(
                "UNWIND $rows AS row MATCH (a:GraphNode {id:row.source}),(b:GraphNode {id:row.target}) CREATE (a)-[r:"
                + kind
                + " {id:row.id,confidence:row.confidence,evidence_json:row.evidence_json}]->(b) RETURN row.id AS id",
                {"rows": batch},
            )
            rows_checked(rows, batch)


def current_summary(graph):
    with closing(sqlite3.connect(Path(graph) / "staging.sqlite")) as db:
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inc_state'"
        ).fetchone():
            row = db.execute(
                "SELECT value FROM inc_state WHERE key='current_summary'"
            ).fetchone()
            if row:
                return json.loads(row[0])
    return json.loads((Path(graph) / "summary.json").read_text())


def ensure_registry(graph):
    summary = current_summary(graph)
    active = {
        "graph": str(graph),
        "project": summary["project"],
        "parsed": {
            r["namespace"]: str(settings.artifact_path(graph, r["directory"]))
            for r in summary["inputs"]
        },
    }
    initialize(active)
    with closing(sqlite3.connect(Path(graph) / "staging.sqlite")) as db:
        row = db.execute(
            "SELECT value FROM inc_state WHERE key='unpublished'"
        ).fetchone()
        if row == ("true",):
            raise ValueError(
                "Local graph has unpublished direct changes; do not overwrite the Neo4j parent"
            )
    return summary


def target():
    return {
        "url": settings.neo4j_url(),
        "database": settings.neo4j_database(),
        "username": settings.get("neo4j.username", "neo4j"),
    }


def paths():
    root = settings.data_dir() / "runtime"
    return (
        root / "neo4j-publication.json",
        root / "graph-update",
        root / "neo4j-current.json",
    )


def processor_hash():
    base = Path(__file__).parent
    names = [
        "graph_update.py",
        "embedding_changes.py",
        "neo4j_update.py",
        "graph.py",
        "graph_model.py",
        "resolver.py",
        "configuration_processing.py",
        "xml_parser.py",
        "bsl_parser.py",
        "common.py",
        "vendor/bsl_scanner.py",
    ]
    return digest(json_text([(n, file_hash(base / n)) for n in names]).encode())


def parent_marker(summary):
    rows = query(
        "MATCH (p:Project),(b:Build) RETURN p.name AS project,p.active_build_id AS revision,b.name AS build_id,p.publication_id AS publication_id",
        timeout=30,
        allow_maintenance=True,
    )
    if (
        len(rows) != 1
        or rows[0]["project"] != summary["project"]
        or rows[0]["revision"] != summary["build_id"]
        or rows[0]["build_id"] != summary["build_id"]
    ):
        raise RuntimeError("Neo4j and local graph are on different parent revisions")
    return rows[0]


def stage_payload(work, deltas, removed):
    work.mkdir(mode=0o700, parents=True)
    staged = {}
    hashes = []
    for namespace, directory in sorted(deltas.items()):
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError("Delta directory does not exist")
        destination = work / "payload" / digest(namespace.encode())[:16]
        for source in sorted(directory.rglob("*")):
            if source.is_symlink():
                raise ValueError("Symlinks are not allowed in delta input")
            if not source.is_file():
                continue
            rel = source.relative_to(directory)
            dest = destination / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            sha = file_hash(dest)
            if sha != file_hash(source):
                raise ValueError("Delta file changed while preparing update")
            hashes.append((namespace, rel.as_posix(), sha))
        staged[namespace] = str(destination)
    for ns, rel in removed:
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("Removed file must be relative to its namespace")
        if ns == "base" and rel == "Configuration.xml":
            raise ValueError("Cannot remove the base configuration root")
    return staged, hashes


def packet_removals(graph, staged, removed):
    removed = set(map(tuple, removed))
    with closing(sqlite3.connect(Path(graph) / "staging.sqlite")) as db:
        for ns, directory in staged.items():
            report = Path(directory) / "export.json"
            if report.exists():
                value = json.loads(report.read_text())
                if value.get("namespace") != ns or not value.get("success"):
                    raise ValueError(
                        "Delta packet namespace/status does not match update request"
                    )
                baseline = value.get("baseline_sha256")
                if baseline:
                    prior = db.execute(
                        "SELECT sha FROM inc_files WHERE ns=? AND path='ConfigDumpInfo.xml'",
                        (ns,),
                    ).fetchone()
                    current = prior[0] if prior else None
                    manifest = Path(directory) / "ConfigDumpInfo.xml"
                    repeated = manifest.exists() and current == file_hash(manifest)
                    if current != baseline and not repeated:
                        raise ValueError(
                            "Delta baseline differs from the accepted graph state"
                        )
                if value.get("removed_namespace"):
                    if ns == "base":
                        raise ValueError("Cannot remove base configuration")
                    removed.update(
                        (ns, p)
                        for (p,) in db.execute(
                            "SELECT path FROM inc_files WHERE ns=?", (ns,)
                        )
                    )
    return sorted(removed)


def finish_files(state, result):
    graph = Path(state["graph"])
    journal, work, pointer = paths()
    summary = current_summary(graph)
    if summary.get("publication_id") != state["publication_id"]:
        raise RuntimeError("Local publication was not committed")
    write_json_atomic(graph / "summary.json", summary)
    write_json_atomic(
        pointer,
        {
            "publication_id": state["publication_id"],
            "build_id": state["new_revision"],
            "graph": str(graph),
            "target": state["target"],
        },
    )
    report = {
        k: v
        for k, v in result.items()
        if k
        not in {"patch", "summary", "touched_nodes", "touched_edges", "analyzed_nodes"}
    }
    report.update(
        success=True,
        build_id=state["new_revision"],
        publication_id=state["publication_id"],
    )
    if state.get("maintenance_ticket"):
        report["maintenance_ticket"] = state["maintenance_ticket"]
    write_json_atomic(graph / "update-summary.json", report)
    # Remove the gate last. A crash at any earlier point remains recoverable.
    journal.unlink()
    shutil.rmtree(work)
    return report


def recover_update_locked():
    journal, work, _ = paths()
    if not journal.exists():
        return {"success": True, "recovered": False}
    state = json.loads(journal.read_text())
    if state.get("mode") != "delta" or state["target"] != target():
        raise ValueError("Recovery target does not match this delta publication")
    if not re.fullmatch(r"[0-9a-f]{32}", state["publication_id"]):
        raise ValueError("Invalid publication ID")
    if state.get("transaction_id"):
        try:
            request(
                "/" + str(int(state["transaction_id"])), method="DELETE", timeout=30
            )
        except Exception:
            pass  # Closed transactions also return an error; inspect the durable marker.
    rows = query(
        "MATCH (p:Project),(b:Build) RETURN p.name AS project,p.active_build_id AS revision,b.name AS build_id,p.publication_id AS publication_id",
        timeout=30,
        allow_maintenance=True,
    )
    if len(rows) != 1 or rows[0]["project"] != state["project"]:
        raise RuntimeError("Cannot identify Neo4j publication during recovery")
    row = rows[0]
    committed = (
        row["revision"] == state["new_revision"]
        and row["build_id"] == state["new_revision"]
        and row["publication_id"] == state["publication_id"]
    )
    if committed:
        summary = current_summary(state["graph"])
        if summary.get("publication_id") != state["publication_id"]:
            if processor_hash() != state["processor_hash"]:
                raise RuntimeError(
                    "Restore the update processor version before replaying the local publication"
                )
            if summary["build_id"] != state["parent_revision"]:
                raise RuntimeError("Local graph is not on the expected recovery parent")
            for ns, rel, sha in state["payload_hashes"]:
                if file_hash(Path(state["deltas"][ns]) / rel) != sha:
                    raise ValueError("Recovery payload changed")

            def confirm(patch, result):
                if digest(json_text(patch).encode()) != state["patch_sha256"]:
                    raise RuntimeError(
                        "Recovered local patch differs from the committed Neo4j patch"
                    )

            result = apply_graph_patch(
                state["graph"],
                state["deltas"],
                state["removed"],
                revision={
                    "build_id": state["new_revision"],
                    "publication_id": state["publication_id"],
                },
                before_commit=confirm,
            )
        else:
            result = state["result"]
        report = finish_files(state, result)
        report["recovered"] = True
        return report
    if (
        row["revision"] != state["parent_revision"]
        or row["build_id"] != state["parent_revision"]
        or row["publication_id"] != state["parent_publication"]
    ):
        raise RuntimeError(
            "Neo4j is on neither the old nor new publication; recovery stopped without overwriting it"
        )
    if current_summary(state["graph"])["build_id"] != state["parent_revision"]:
        raise RuntimeError("Local graph committed without its Neo4j transaction")
    journal.unlink()
    shutil.rmtree(work)
    return {
        "success": True,
        "recovered": True,
        "rolled_back": True,
        "build_id": state["parent_revision"],
    }


def recover_update():
    with graph_lock(exclusive=True):
        return recover_update_locked()


def update_graph(
    graph, deltas, removed_files=(), *, maintenance_ticket=None, prepare=None
):
    graph = Path(graph).expanduser().resolve()
    journal, work, _ = paths()
    started = time.perf_counter()
    with graph_lock(exclusive=True):
        if journal.exists():
            raise ValueError(
                "Unfinished graph publication exists; run recover-graph first"
            )
        if work.exists():
            shutil.rmtree(work)  # no journal means Neo4j was never modified
        summary = ensure_registry(graph)
        parent = parent_marker(summary)
        try:
            with file_lock(
                settings.data_dir() / "runtime/configuration-export.lock",
                exclusive=False,
                label="Delta source",
            ):
                staged, hashes = stage_payload(work, deltas, removed_files)
            removed = packet_removals(graph, staged, removed_files)
        except BaseException:
            if work.exists():
                shutil.rmtree(work)
            raise
        publication = uuid.uuid4().hex
        new_revision = digest(
            json_text([summary["build_id"], hashes, removed, processor_hash()]).encode()
        )[:20]
        state = {
            "mode": "delta",
            "graph": str(graph),
            "project": summary["project"],
            "target": target(),
            "parent_revision": summary["build_id"],
            "parent_publication": parent["publication_id"],
            "new_revision": new_revision,
            "publication_id": publication,
            "processor_hash": processor_hash(),
            "deltas": staged,
            "payload_hashes": hashes,
            "removed": removed,
        }
        if maintenance_ticket:
            state["maintenance_ticket"] = maintenance_ticket
        tx = Transaction(timeout=int(settings.get("neo4j.update_timeout_seconds", 120)))

        def publish(patch, result):
            raw = json_text(patch).encode()
            if len(raw) > int(settings.get("neo4j.update_max_patch_mb", 64)) * 1024**2:
                raise ValueError(
                    "Delta exceeds neo4j.update_max_patch_mb; no Neo4j changes were made"
                )
            state.update(
                patch_sha256=digest(raw),
                phase="prepared",
                result={
                    k: v
                    for k, v in result.items()
                    if k
                    not in {
                        "patch",
                        "summary",
                        "touched_nodes",
                        "touched_edges",
                        "analyzed_nodes",
                    }
                },
            )
            write_json_atomic(work / "patch.json", patch)
            write_json_atomic(journal, state)
            tx.open()
            state["transaction_id"] = tx.id
            write_json_atomic(journal, state)
            rows = tx.run(
                "MATCH (p:Project {name:$project}) SET p._mcp_patch_lock=true REMOVE p._mcp_patch_lock RETURN p.active_build_id AS revision,p.publication_id AS publication_id",
                {"project": state["project"]},
            )
            if rows != [
                {
                    "revision": state["parent_revision"],
                    "publication_id": state["parent_publication"],
                }
            ]:
                raise RuntimeError("Concurrent Neo4j graph publication")
            publish_rows(tx, patch)
            # Verify the mutated knowledge rows inside the same transaction before commit.
            validate_before(
                tx,
                {
                    "nodes_before": patch["nodes_after"],
                    "edges_before": patch["edges_after"],
                },
            )
            rows = tx.run(
                'MATCH (p:Project {name:$project}),(b:Build {name:$revision}) SET p.active_build_id=$revision,p.publication_id=$publication,b.publication_id=$publication,b.status="ready" RETURN count(b) AS count',
                {
                    "project": state["project"],
                    "revision": new_revision,
                    "publication": publication,
                },
            )
            if rows != [{"count": 1}]:
                raise RuntimeError("Cannot publish the exact graph generation")
            state["phase"] = "committing"
            write_json_atomic(journal, state)
            tx.commit()

        try:
            result = apply_graph_patch(
                graph,
                staged,
                removed,
                revision={"build_id": new_revision, "publication_id": publication},
                before_commit=publish,
                prepare=prepare,
            )
            if result["unchanged"]:
                shutil.rmtree(work)
                return {
                    "success": True,
                    "unchanged": True,
                    "build_id": summary["build_id"],
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            state["result"]["elapsed_seconds"] = result["elapsed_seconds"]
            write_json_atomic(journal, state)
            return finish_files(state, result)
        except BaseException:
            tx.rollback()
            if journal.exists():
                try:
                    recovered = recover_update_locked()
                except Exception as recovery_error:
                    raise RuntimeError(
                        "Graph update outcome requires recovery; run recover-graph before retrying"
                    ) from recovery_error
                if not recovered.get("rolled_back"):
                    return recovered
            elif work.exists():
                shutil.rmtree(work)
            raise
