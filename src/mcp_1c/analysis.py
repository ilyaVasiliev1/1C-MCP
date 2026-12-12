"""Expose unresolved references on their source nodes without inventing edges."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3

from .common import digest, json_text, qname
from .graph_model import normalize_name


def write_analysis(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    project = summary["project"]
    db = sqlite3.connect(directory / "staging.sqlite", uri=True)
    source_ids, forms, excluded = {}, {}, set()
    for nid, logical, kind, name, namespace, props, path, canonical in db.execute(
        "SELECT id,logical_id,kind,name,ns,props,path,canonical FROM nodes"
    ):
        source_ids[
            (
                namespace,
                namespace + ":" + logical.removeprefix(f"{project}/{namespace}/"),
            )
        ] = nid
        if kind == "BSLModule":
            source_ids[(namespace, namespace + ":bsl/" + path)] = nid
        elif kind == "BSLRoutine":
            context = tuple(
                tuple(v) for v in json.loads(props).get("conditional_context", [])
            )
            key = digest(repr(context).encode())[:16]
            source_ids[
                (namespace, f"{namespace}:bsl/{path}/routine/{name.casefold()}/{key}")
            ] = nid
        elif kind in {"Form", "CommonForm"}:
            forms[(namespace, canonical.casefold())] = nid
        elif (
            kind == "SourceFile"
            and json.loads(props).get("category") == "metadata_presentation"
        ):
            excluded.add((namespace, normalize_name(qname(path)).casefold()))
    counts, reasons = defaultdict(Counter), Counter()
    with gzip.open(directory / "unresolved.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            ref = json.loads(line)
            ns, source = ref["namespace"], ref["source"]
            nid = source_ids.get((ns, source))
            if nid is None and source.startswith(ns + ":form/"):
                nid = forms.get((ns, qname(source[len(ns + ":form/") :]).casefold()))
            if nid is None:
                raise ValueError("Unresolved reference lost its source node")
            if (ns, normalize_name(ref["target_name"]).casefold()) in excluded:
                counts[nid]["excluded_reference_count"] += 1
                reasons["excluded_by_scope"] += 1
                continue
            counts[nid]["unresolved_reference_count"] += 1
            if ref["kind"] == "CALL_CANDIDATE":
                counts[nid]["unresolved_call_count"] += 1
            reasons[ref["kind"] + ":" + ref["reason"]] += 1
    db.execute(
        "CREATE TABLE IF NOT EXISTS analysis(node_id TEXT PRIMARY KEY,refs INTEGER,calls INTEGER,excluded INTEGER,status TEXT)"
    )
    rows = []
    with gzip.open(
        directory / "analysis-flags.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
    ) as stream:
        for nid, kind in db.execute("SELECT id,kind FROM nodes"):
            count = counts.get(nid, {})
            refs, calls, exc = [
                count.get(k, 0)
                for k in (
                    "unresolved_reference_count",
                    "unresolved_call_count",
                    "excluded_reference_count",
                )
            ]
            status = "partial" if refs else "static_only"
            if kind in {"SourceFile", "Project", "Build"}:
                status = "not_applicable"
            row = {
                "id": nid,
                "unresolved_reference_count": refs,
                "unresolved_call_count": calls,
                "excluded_reference_count": exc,
                "analysis_status": status,
            }
            stream.write(json_text(row) + "\n")
            rows.append((nid, refs, calls, exc, status))
            if len(rows) >= 1_000:
                db.executemany(
                    "INSERT OR REPLACE INTO analysis VALUES (?,?,?,?,?)", rows
                )
                rows.clear()
    db.executemany("INSERT OR REPLACE INTO analysis VALUES (?,?,?,?,?)", rows)
    db.commit()
    result = {
        "nodes_with_unresolved_references": sum(
            c.get("unresolved_reference_count", 0) > 0 for c in counts.values()
        ),
        "callers_with_unresolved_calls": sum(
            c.get("unresolved_call_count", 0) > 0 for c in counts.values()
        ),
        "unresolved_call_sites": sum(
            c.get("unresolved_call_count", 0) for c in counts.values()
        ),
        "excluded_references": sum(
            c.get("excluded_reference_count", 0) for c in counts.values()
        ),
        "reasons": dict(reasons),
        "unmapped_sources": 0,
        "note": "partial is incomplete static resolution, not a count of program bugs; static_only is not runtime completeness",
    }
    (directory / "analysis-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    db.close()
    return result
