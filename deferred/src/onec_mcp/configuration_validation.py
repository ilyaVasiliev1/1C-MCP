"""Independent checks of configuration search inputs against graph source bodies."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import time

from .common import digest


def validate(directory, examples_enabled=False):
    directory = Path(directory).resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    graph = Path(summary["graph_directory"])
    # This index also supports fetching neighbouring fragments during retrieval.
    writable = sqlite3.connect(directory / "corpus.sqlite", uri=True)
    writable.execute(
        "CREATE INDEX IF NOT EXISTS fragment_position ON fragments(document_id,start)"
    )
    writable.commit()
    writable.close()
    db = sqlite3.connect(
        (directory / "corpus.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    db.execute(
        "ATTACH DATABASE ? AS graph",
        ((graph / "staging.sqlite").resolve().as_uri() + "?mode=ro",),
    )
    checks = {
        "build_succeeded": summary["success"],
        "document_count": db.execute("SELECT count(*) FROM documents").fetchone()[0]
        == summary["documents"],
        "fragment_count": db.execute("SELECT count(*) FROM fragments").fetchone()[0]
        == summary["fragments"],
        "source_nodes_exist": db.execute(
            "SELECT count(*) FROM documents d LEFT JOIN graph.nodes n ON n.id=d.source_node_id WHERE n.id IS NULL"
        ).fetchone()[0]
        == 0,
        "fragment_parents_exist": db.execute(
            "SELECT count(*) FROM fragments f LEFT JOIN documents d ON d.id=f.document_id WHERE d.id IS NULL"
        ).fetchone()[0]
        == 0,
        "external_api_blocked": summary["external_embedding_allowed"] is False
        and summary["embedding_api_calls"] == 0,
    }
    source_counts = {}
    for kind in [
        "BSLRoutine",
        "BSLModuleText",
        "Query",
        "Aggregate",
        "CalculatedField",
        "Help",
    ]:
        field = (
            "body"
            if kind in {"BSLRoutine", "BSLModuleText", "Query", "Help"}
            else "props"
        )
        expected = db.execute(
            f"SELECT count(*) FROM graph.nodes WHERE kind=? AND length(trim({field}))>0",
            (kind,),
        ).fetchone()[0]
        actual = db.execute(
            "SELECT count(*) FROM documents WHERE kind=?", (kind,)
        ).fetchone()[0]
        checks["all_" + kind] = expected == actual
        source_counts[kind] = {"expected": expected, "actual": actual}
    kinds = ("BSLRoutine", "BSLModuleText", "Query", "Help")
    placeholders = ",".join("?" for _ in kinds)
    missing_bodies = db.execute(
        f"SELECT count(*) FROM documents d JOIN graph.nodes n ON n.id=d.source_node_id WHERE d.kind IN ({placeholders}) AND substr(d.text,-length(n.body))<>n.body",
        kinds,
    ).fetchone()[0]
    checks["source_bodies_unmodified"] = missing_bodies == 0
    coverage_errors, hash_errors, seen = 0, 0, 0
    current, covered, text = None, 0, ""
    for doc, source_text, left, right, input_sha, embedding_input in db.execute(
        "SELECT d.id,d.text,f.start,f.end,f.input_sha256,f.embedding_input FROM documents d LEFT JOIN fragments f ON f.document_id=d.id ORDER BY d.id,f.start"
    ):
        if doc != current:
            if current is not None:
                coverage_errors += covered != len(text)
                seen += 1
            current, covered, text = doc, 0, source_text
        if left is None:
            continue
        if (
            left > covered
            or right <= left
            or embedding_input.split("\n\n", 1)[1] != text[left:right]
        ):
            coverage_errors += 1
        hash_errors += digest(embedding_input.encode()) != input_sha
        covered = max(covered, right)
    if current is not None:
        coverage_errors += covered != len(text)
        seen += 1
    checks["all_documents_fully_covered"] = (
        coverage_errors == 0 and seen == summary["documents"]
    )
    checks["input_hashes"] = hash_errors == 0
    report = {
        "success": all(checks.values()),
        "checks": checks,
        "documents_checked_for_coverage": seen,
        "coverage_errors": coverage_errors,
        "input_hash_errors": hash_errors,
        "source_body_mismatches": missing_bodies,
        "source_counts": source_counts,
        "embedding_api_calls": 0,
        "external_embedding_allowed": False,
    }
    (directory / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    db.close()
    return report


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    result = validate(args.corpus)
    print(
        json.dumps(
            {
                "success": result["success"],
                "checks": result["checks"],
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
