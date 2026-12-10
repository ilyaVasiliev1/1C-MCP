"""Final graph vocabulary and formula checks, with an idempotent load delta."""

import csv
import json
import re
import sqlite3
import time
from pathlib import Path

from .common import digest, json_text
from .model import CONTAINMENT, LABELS


def formula_field_names(expression):
    clean = re.sub(r'"(?:""|[^"])*"', " ", expression)
    result = set()
    for m in re.finditer(r"\b\w+\b", clean):
        if clean[m.end() :].lstrip().startswith("(") or (
            m.start() and clean[m.start() - 1] == "&"
        ):
            continue
        result.add(m[0].casefold())
    return result


def export_database(db, output):
    destination = Path(output) / "csv"
    destination.mkdir(exist_ok=True)
    with (destination / "nodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id:ID(Graph)",
                "logical_id:string",
                "kind:string",
                ":LABEL",
                "name:string",
                "qualified_name:string",
                "canonical_name:string",
                "namespace:string",
                "properties_json:string",
                "text:string",
                "source_path:string",
                "source_sha256:string",
                "line_start:int",
                "line_end:int",
                "xml_path:string",
            ]
        )
        writer.writerows(db.execute("SELECT * FROM nodes ORDER BY rowid"))
    with (destination / "relationships.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id:string",
                ":START_ID(Graph)",
                ":END_ID(Graph)",
                ":TYPE",
                "confidence:string",
                "evidence_json:string",
            ]
        )
        writer.writerows(db.execute("SELECT * FROM edges ORDER BY rowid"))


def finalize_graph(directory):
    directory = Path(directory)
    started = time.perf_counter()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(directory / "staging.sqlite", uri=True)
    removed, inserted, relabel = [], [], []
    for eid, properties, field in db.execute(
        "SELECT e.id,a.props,b.name FROM edges e JOIN nodes a ON a.id=e.source JOIN nodes b ON b.id=e.target WHERE e.kind='DERIVES_FROM_FIELD'"
    ).fetchall():
        expression = json.loads(properties).get("expression", "")
        if field.casefold() not in formula_field_names(expression):
            db.execute("DELETE FROM edges WHERE id=?", (eid,))
            removed.append(eid)
    formula_removed = len(removed)
    for row in db.execute(
        "SELECT e.id,e.source,e.target,e.kind,e.confidence,e.evidence,b.kind FROM edges e JOIN nodes b ON b.id=e.target WHERE e.kind IN ('CONTAINS','CONTAINS_OBJECT')"
    ).fetchall():
        eid, source, target, old_kind, confidence, evidence, target_kind = row
        new_kind = CONTAINMENT.get(LABELS.get(target_kind, target_kind), old_kind)
        if new_kind == old_kind:
            continue
        new_id = digest(
            json_text([source, target, new_kind, confidence, evidence]).encode()
        )
        db.execute("DELETE FROM edges WHERE id=?", (eid,))
        db.execute(
            "INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)",
            (new_id, source, target, new_kind, confidence, evidence),
        )
        removed.append(eid)
        inserted.append(
            {
                "id": new_id,
                "source": source,
                "target": target,
                "kind": new_kind,
                "confidence": confidence,
                "evidence_json": evidence,
            }
        )
    for nid, labels in db.execute(
        "SELECT id,labels FROM nodes WHERE kind='FormCommand'"
    ).fetchall():
        new_labels = ";".join(
            sorted((set(labels.split(";")) - {"FormCommand"}) | {"Command"})
        )
        if labels != new_labels:
            db.execute("UPDATE nodes SET labels=? WHERE id=?", (new_labels, nid))
            relabel.append(nid)
    db.commit()
    delta_path = directory / "normalization-delta.json"
    if removed or inserted or relabel or not delta_path.exists():
        delta_path.write_text(
            json.dumps(
                {
                    "delete_edges": removed,
                    "insert_edges": inserted,
                    "command_labels": relabel,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    summary["relationships"] = db.execute("SELECT count(*) FROM edges").fetchone()[0]
    summary["relationship_types"] = dict(
        db.execute("SELECT kind,count(*) FROM edges GROUP BY kind")
    )
    summary["normalization"] = {
        "sha256": digest(Path(__file__).read_bytes()),
        "formula_function_matches_removed": formula_removed,
        "typed_edges": len(inserted),
        "command_labels": len(relabel),
    }
    export_database(db, directory)
    summary["csv_sha256"] = {
        name: digest((directory / "csv" / name).read_bytes())
        for name in ["nodes.csv", "relationships.csv"]
    }
    summary["timings_seconds"]["normalize_and_export"] = round(
        time.perf_counter() - started, 3
    )
    summary["elapsed_seconds"] += summary["timings_seconds"]["normalize_and_export"]
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    db.close()
    from .analysis import write_analysis

    summary["analysis"] = write_analysis(directory)
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
