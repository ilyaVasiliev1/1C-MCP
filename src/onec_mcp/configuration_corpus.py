"""Prepare local search fragments from the validated configuration graph.

Configuration text is retained locally and explicitly blocked from external
embedding APIs pending a privacy/secret review. This module makes no API calls.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import sqlite3
import time

from .common import FOLDERS, NON_DATA_KINDS, digest, json_text, qname
from .pipeline import file_hash
from .platform_reference import fragments


METADATA_KINDS = (
    (set(FOLDERS.values()) | {"Form", "Template", "Command", "Configuration"})
    - NON_DATA_KINDS
    - {"Role"}
)
CONTENT_KINDS = {
    "BSLRoutine",
    "BSLModuleText",
    "Query",
    "Aggregate",
    "CalculatedField",
    "Help",
    "PredefinedContent",
}
FIELD_KINDS = {
    "Attribute",
    "StandardAttribute",
    "FormAttribute",
    "Dimension",
    "Resource",
    "TabularSection",
    "EnumValue",
    "ReportField",
    "ReportParameter",
    "Dataset",
    "PredefinedValue",
}


def leaf_values(value, prefix=""):
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, dict):
        return []
    tag = value.get("tag", "").rsplit("}", 1)[-1]
    text = value.get("text", "")
    result = [f"{tag}: {text}" if tag != "Type" else text] if text else []
    return result + [
        item for child in value.get("children", []) for item in leaf_values(child, tag)
    ]


def caption(properties):
    value = properties.get("Synonym", "")
    if isinstance(value, str):
        return value

    def content(node):
        if not isinstance(node, dict):
            return []
        result = (
            [node["text"]]
            if node.get("tag", "").endswith("}content") and node.get("text")
            else []
        )
        return result + [
            item for child in node.get("children", []) for item in content(child)
        ]

    return "; ".join(content(value))


def field_line(kind, name, props):
    parts = [f"{kind}: {name}"]
    label = caption(props)
    if label and label != name:
        parts.append(label)
    types = leaf_values(props.get("Type", ""))
    if types:
        parts.append("Тип: " + ", ".join(types))
    for key in ["Comment", "expression", "Expression", "DataPath", "MainTable"]:
        value = props.get(key)
        if isinstance(value, str) and value:
            parts.append(f"{key}: {value}")
    return "; ".join(parts)


def metadata_text(kind, name, props, nid, children):
    lines = [f"{kind}: {props.get('full_name', name)}"]
    label = caption(props)
    if label:
        lines.append("Название: " + label)
    for key in [
        "Comment",
        "Type",
        "RegisterType",
        "Periodicity",
        "WriteMode",
        "Global",
        "Server",
        "ClientManagedApplication",
        "ClientOrdinaryApplication",
    ]:
        if key in props:
            values = leaf_values(props[key])
            if values:
                lines.append(key + ": " + ", ".join(values))
    for child_id, child_kind, child_name, child_props in children.get(nid, []):
        lines.append(field_line(child_kind, child_name, child_props))
        if child_kind == "TabularSection":
            lines.extend(
                "  " + field_line(k, n, p) for _, k, n, p in children.get(child_id, [])
            )
    return "\n".join(lines)


def build(graph, output, staged=False):
    graph, output = Path(graph).resolve(), Path(output).resolve()
    summary = json.loads((graph / "summary.json").read_text(encoding="utf-8"))
    validation = (
        {
            "success": summary.get("success") and summary.get("dangling_edges") == 0,
            "build_id": summary["build_id"],
        }
        if staged
        else json.loads((graph / "neo4j-validation.json").read_text(encoding="utf-8"))
    )
    if (
        not summary.get("success")
        or not validation.get("success")
        or validation["build_id"] != summary["build_id"]
    ):
        raise ValueError("A successfully validated graph is required")
    if output == graph or output.is_relative_to(graph) or graph.is_relative_to(output):
        raise ValueError("Corpus output must be separate from graph artifacts")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    graph_fingerprint = file_hash(graph / "summary.json")
    source = sqlite3.connect(
        (graph / "staging.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    destination = sqlite3.connect(output / "corpus.sqlite", uri=True)
    destination.executescript("""
      PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
      CREATE TABLE documents(id TEXT PRIMARY KEY,source_node_id TEXT,kind TEXT,name TEXT,text TEXT,source_json TEXT,analysis_json TEXT);
      CREATE TABLE fragments(id TEXT PRIMARY KEY,document_id TEXT,start INTEGER,end INTEGER,input_sha256 TEXT,embedding_input TEXT);
      CREATE INDEX document_source ON documents(source_node_id);
      CREATE INDEX document_kind ON documents(kind);
    """)
    children = defaultdict(list)
    placeholders = ",".join("?" for _ in FIELD_KINDS)
    for parent, nid, kind, name, props in source.execute(
        f"SELECT DISTINCT e.source,n.id,n.kind,n.name,n.props FROM edges e JOIN nodes n ON n.id=e.target WHERE n.kind IN ({placeholders}) AND e.kind IN ('HAS_ATTRIBUTE','HAS_DIMENSION','HAS_RESOURCE','HAS_TABULAR_PART','CONTAINS','HAS_FIELD','HAS_PARAMETER','HAS_DATASET')",
        tuple(FIELD_KINDS),
    ):
        children[parent].append((nid, kind, name, json.loads(props)))
    excluded, documents, chunk_count, input_chars, kinds = Counter(), 0, 0, 0, Counter()
    last_progress = time.monotonic()
    with (
        gzip.open(
            output / "documents.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
        ) as docs,
        gzip.open(
            output / "fragments.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
        ) as chunks,
    ):
        rows = source.execute(
            "SELECT n.id,n.logical_id,n.kind,n.name,n.props,n.body,n.path,n.sha,n.line,n.end_line,n.xpath,a.refs,a.calls,a.status FROM nodes n LEFT JOIN analysis a ON a.node_id=n.id"
        )
        for (
            nid,
            logical,
            kind,
            name,
            raw_props,
            body,
            path,
            sha,
            line,
            end_line,
            xpath,
            refs,
            calls,
            status,
        ) in rows:
            if kind not in METADATA_KINDS | CONTENT_KINDS | {"DataCompositionSchema"}:
                excluded[kind] += 1
                continue
            p = json.loads(raw_props)
            owner = p.get("owner_name") or p.get("full_name") or qname(path)
            if kind in METADATA_KINDS:
                text = metadata_text(kind, name, p, nid, children)
            elif kind == "BSLRoutine":
                documentation = p.get("documentation", {})
                description = "\n".join(
                    f"{k}: {v}" for k, v in documentation.items() if v
                )
                text = (description + "\n\n" if description else "") + body
            elif kind in {"BSLModuleText", "Query", "Help"}:
                text = body
            elif kind in {"Aggregate", "CalculatedField"}:
                text = f"Формула: {name}\n" + str(p.get("expression", ""))
            else:
                text = metadata_text(kind, name, p, nid, children)
            if not text.strip():
                excluded[kind + ":empty"] += 1
                continue
            evidence = {
                "graph_build_id": summary["build_id"],
                "node_id": nid,
                "logical_id": logical,
                "source_path": path,
                "source_sha256": sha,
                "line_start": line,
                "line_end": end_line,
                "xml_path": xpath,
            }
            analysis = {
                "status": status or "unknown",
                "unresolved_references": refs,
                "unresolved_calls": calls,
            }
            document_id = f"configuration/{summary['build_id']}/{nid}"
            row = {
                "id": document_id,
                "source": evidence,
                "kind": kind,
                "name": name,
                "owner": owner,
                "text": text,
                "body_sha256": digest(body.encode()) if body else None,
                "analysis": analysis,
                "privacy_status": "unreviewed_configuration_source",
                "external_embedding_allowed": False,
            }
            docs.write(json_text(row) + "\n")
            destination.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                (
                    document_id,
                    nid,
                    kind,
                    name,
                    text,
                    json_text(evidence),
                    json_text(analysis),
                ),
            )
            header = f"Конфигурация 1С. Объект: {owner}. Вид: {kind}. Элемент: {name}."
            covered = 0
            for number, (left, right, value) in enumerate(fragments(text)):
                if left > covered or value != text[left:right]:
                    raise ValueError("Configuration fragment coverage failed")
                covered = max(covered, right)
                input_text = header + "\n\n" + value
                fid = document_id + f"/fragment/{number}"
                fragment = {
                    "id": fid,
                    "document_id": document_id,
                    "source": evidence,
                    "kind": kind,
                    "start": left,
                    "end": right,
                    "text": value,
                    "embedding_input": input_text,
                    "input_sha256": digest(input_text.encode()),
                    "token_count": None,
                    "analysis": analysis,
                    "privacy_status": "unreviewed_configuration_source",
                    "external_embedding_allowed": False,
                }
                chunks.write(json_text(fragment) + "\n")
                destination.execute(
                    "INSERT INTO fragments VALUES (?,?,?,?,?,?)",
                    (
                        fid,
                        document_id,
                        left,
                        right,
                        fragment["input_sha256"],
                        input_text,
                    ),
                )
                chunk_count += 1
                input_chars += len(input_text)
            if covered != len(text) or (
                body
                and kind in {"BSLRoutine", "BSLModuleText", "Query", "Help"}
                and not text.endswith(body)
            ):
                raise ValueError("Source body was truncated")
            documents += 1
            kinds[kind] += 1
            if documents % 2000 == 0:
                destination.commit()
            if time.monotonic() - last_progress >= 10:
                print(
                    json_text({"documents": documents, "fragments": chunk_count}),
                    flush=True,
                )
                last_progress = time.monotonic()
    destination.commit()
    source.close()
    destination.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    destination.close()
    result = {
        "schema_version": 1,
        "graph_build_id": summary["build_id"],
        "graph_directory": str(graph),
        "documents": documents,
        "document_kinds": dict(kinds),
        "fragments": chunk_count,
        "excluded_graph_node_kinds": dict(excluded),
        "embedding_input_characters": input_chars,
        "checks": {
            "all_selected_texts_covered": True,
            "source_bodies_not_truncated": True,
            "graph_summary_unchanged": file_hash(graph / "summary.json")
            == graph_fingerprint,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "embedding_api_calls": 0,
        "external_embedding_allowed": False,
        "privacy_note": "Configuration source contains credential-like literals detected earlier. Review/clean prepared inputs before external API use.",
        "policy": [
            "Object cards include data fields and types, not decorative UI properties",
            "All routine bodies and executable module fragments retained, including forms",
            "BSL query literals are covered by code bodies; no duplicate standalone query vectors",
            "SKD queries, formulas, schema parameters and fields retained",
            "Roles are deferred; graph provenance and individual fields are not separate embedding documents",
            "Character chunks require provider token-limit checks before embedding",
        ],
    }
    result["success"] = all(result["checks"].values())
    (output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.graph, args.output)
    print(
        json_text(
            {
                "success": result["success"],
                "documents": result["documents"],
                "fragments": result["fragments"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
    )
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
