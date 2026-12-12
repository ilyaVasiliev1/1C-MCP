from __future__ import annotations

import gzip
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .common import digest, json_text, qname, write_json_atomic
from .graph_model import (
    CONTAINMENT,
    LABELS,
    ROOT_LABELS,
    VIRTUAL_SUFFIXES,
    graph_labels,
    normalize_name,
    qualified_name,
)
from .configuration_processing import file_hash, verify_one
from .resolver import CallResolver
from .normalize import formula_field_names


def artifact(directory, row):
    with gzip.open(directory / row["artifact"], "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if (
        data["source"]["sha256"] != row["sha256"]
        or data["source"]["path"] != row["path"]
    ):
        raise ValueError("Artifact does not match its manifest")
    return data


def scalar(value):
    if isinstance(value, dict):
        return value.get("text", "")
    return value


class GraphBuilder:
    def __init__(self, parsed, output, project):
        self.output, self.project = Path(output).resolve(), project
        self.inputs = []
        for directory in parsed:
            directory = Path(directory).resolve()
            summary = json.loads(
                (directory / "summary.json").read_text(encoding="utf-8")
            )
            if not summary.get("success") or summary.get("mode") != "parse":
                raise ValueError("Graph requires a successful full parse")
            for input_directory in (directory, Path(summary["source"]).resolve()):
                if (
                    self.output == input_directory
                    or self.output.is_relative_to(input_directory)
                    or input_directory.is_relative_to(self.output)
                ):
                    raise ValueError(
                        "Graph output must be separate from parsed and source directories"
                    )
            if file_hash(directory / "manifest.jsonl") != summary["manifest_sha256"]:
                raise ValueError("Parse manifest changed")
            rows = [
                json.loads(line)
                for line in (directory / "manifest.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.inputs.append((directory, summary, rows))
        namespaces = [s["namespace"] for _, s, _ in self.inputs]
        if len(set(namespaces)) != len(namespaces):
            raise ValueError("Each input requires a distinct namespace")
        if namespaces.count("base") != 1:
            raise ValueError("Exactly one base configuration is required")
        self.inputs.sort(key=lambda item: item[1]["namespace"] != "base")
        code = Path(__file__).parent
        self.code_hash = digest(
            json_text(
                [
                    (name, file_hash(code / name))
                    for name in [
                        "graph.py",
                        "resolver.py",
                        "graph_model.py",
                        "metadata_names.py",
                        "configuration_processing.py",
                        "vendor/folder_map.py",
                        "common.py",
                        "normalize.py",
                        "analysis.py",
                    ]
                ]
            ).encode()
        )
        self.build = digest(
            json_text(
                [
                    project,
                    self.code_hash,
                    [s["manifest_sha256"] for _, s, _ in self.inputs],
                ]
            ).encode()
        )[:20]
        self.output.mkdir(parents=True, exist_ok=False)
        write_json_atomic(
            self.output / "summary.json",
            {
                "success": False,
                "status": "building",
                "build_id": self.build,
                "project": self.project,
            },
        )
        self.db = sqlite3.connect(self.output / "staging.sqlite", uri=True)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA cache_size=-65536")
        self.db.executescript("""
        CREATE TABLE nodes(id TEXT PRIMARY KEY,logical_id TEXT UNIQUE,kind TEXT,labels TEXT,name TEXT,qn TEXT,
          canonical TEXT,ns TEXT,props TEXT,body TEXT,path TEXT,sha TEXT,line INTEGER,end_line INTEGER,xpath TEXT);
        CREATE TABLE edges(id TEXT PRIMARY KEY,source TEXT,target TEXT,kind TEXT,confidence TEXT,evidence TEXT);
        """)
        self.aliases = defaultdict(set)
        self.ids, self.kinds, self.metadata, self.modules, self.logical = (
            {},
            {},
            {},
            {},
            {},
        )
        self.modules_by_owner = defaultdict(list)
        self.form_types = {}
        self.node_counts, self.edge_counts, self.resolutions = (
            Counter(),
            Counter(),
            Counter(),
        )
        self.calls = CallResolver()
        self.timings = {}
        self.pending_writes = 0
        self.unresolved = gzip.open(
            self.output / "unresolved.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
        )

    def alias(self, namespace, name, nid):
        if name:
            self.aliases[(namespace, normalize_name(name).casefold())].add(nid)

    def lookup(self, namespace, name, fallback=False):
        candidates = self.aliases.get(
            (namespace, normalize_name(name).casefold()), set()
        )
        if not candidates and fallback and namespace != "base":
            candidates = self.aliases.get(
                ("base", normalize_name(name).casefold()), set()
            )
        return (
            (next(iter(candidates)), "resolved")
            if len(candidates) == 1
            else (None, "ambiguous" if candidates else "not_found")
        )

    def node(
        self, namespace, key, kind, name, props=None, ev=None, canonical="", labels=None
    ):
        props, ev = dict(props or {}), ev or {}
        logical = f"{self.project}/{namespace}/{key}"
        nid = self.build + "/" + digest(logical.encode())[:32]
        body = props.pop("text", "")
        # Full module text remains in the source artifact; routines/fragments are separately addressable.
        if kind == "BSLModule":
            body = ""
        props.pop("entries", None)
        self.db.execute(
            "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                nid,
                logical,
                kind,
                ";".join(labels or graph_labels(kind)),
                name,
                qualified_name(self.project, namespace, canonical)
                if canonical
                else logical,
                canonical,
                namespace,
                json_text(props),
                body,
                ev.get("path", ""),
                ev.get("sha256", ""),
                ev.get("line_start"),
                ev.get("line_end"),
                ev.get("xml_path", ""),
            ),
        )
        self.kinds[nid] = LABELS.get(kind, kind)
        self.logical[nid] = logical
        self.node_counts[kind] += 1
        self.wrote()
        return nid

    def wrote(self):
        # Bound transaction size without committing after every small source file.
        self.pending_writes += 1
        if self.pending_writes >= 10_000:
            self.commit()

    def commit(self):
        self.db.commit()
        self.pending_writes = 0

    def edge(self, source, target, kind, confidence="declared", evidence=None):
        if source not in self.kinds or target not in self.kinds:
            raise ValueError("Attempt to create edge with missing endpoint")
        evidence = json_text(evidence or {})
        eid = digest(json_text([source, target, kind, confidence, evidence]).encode())
        cursor = self.db.execute(
            "INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)",
            (eid, source, target, kind, confidence, evidence),
        )
        if cursor.rowcount:
            self.edge_counts[kind] += 1
        self.wrote()

    def source_edge(self, node, ns, path):
        source = self.ids[(ns, "source:" + path)]
        self.edge(source, node, "DEFINES")

    def records(self, categories=None, exclude=None):
        for directory, summary, rows in self.inputs:
            ns = summary["namespace"]
            for row in rows:
                if (
                    row["status"] != "parsed"
                    or (categories and row["category"] not in categories)
                    or (exclude and row["category"] in exclude)
                ):
                    continue
                yield ns, row, artifact(directory, row)

    def seed(self):
        project = self.node(
            "project", "root", "Project", self.project, labels=["GraphNode", "Project"]
        )
        build = self.node(
            "project",
            "build",
            "Build",
            self.build,
            {"created_at": datetime.now(timezone.utc).isoformat()},
            labels=["GraphNode", "Build"],
        )
        self.edge(project, build, "HAS_BUILD")
        for _, summary, rows in self.inputs:
            ns = summary["namespace"]
            identity = summary["configuration"]
            config = self.node(
                ns,
                "metadata/" + identity["uuid"],
                "Configuration",
                identity["Name"],
                {**identity, "is_extension": ns != "base"},
                canonical="Configuration",
            )
            self.ids[(ns, "configuration")] = config
            self.alias(ns, "Configuration", config)
            self.alias(ns, "Configuration." + identity["Name"], config)
            self.edge(project, config, "HAS_CONFIGURATION")
            self.edge(build, config, "DESCRIBES")
            if ns != "base":
                self.edge(config, self.ids[("base", "configuration")], "EXTENDS")
            for row in rows:
                fid = self.node(
                    ns,
                    "source/" + row["path"],
                    "SourceFile",
                    row["path"],
                    {
                        k: row.get(k)
                        for k in [
                            "status",
                            "category",
                            "reason",
                            "size",
                            "sha256",
                            "artifact",
                        ]
                    },
                    {"path": row["path"], "sha256": row.get("sha256", "")},
                )
                self.ids[(ns, "source:" + row["path"])] = fid
                self.edge(build, fid, "HAS_SOURCE")

    def metadata_pass(self):
        uuids = {}
        for ns, _, data in self.records(categories={"dumpinfo"}):
            entries = data["records"][0]["properties"]["entries"]
            uuids[ns] = {e["id"] for e in entries if e.get("id")}
        for ns, row, data in self.records(categories={"metadata"}):
            for r in data["records"]:
                p, ev = r["properties"], r["evidence"]
                canonical = p["full_name"]
                if p.get("uuid") and p["uuid"] not in uuids.get(ns, set()):
                    raise ValueError("Metadata UUID missing from ConfigDumpInfo")
                if r["kind"] == "Configuration":
                    nid = self.ids[(ns, "configuration")]
                    self.db.execute(
                        "UPDATE nodes SET props=? WHERE id=?", (json_text(p), nid)
                    )
                else:
                    nid = self.node(
                        ns,
                        r["id"].removeprefix(ns + ":"),
                        r["kind"],
                        r["name"],
                        p,
                        ev,
                        canonical,
                    )
                self.ids[(ns, r["id"])] = nid
                self.metadata[nid] = {
                    "kind": r["kind"],
                    "canonical": canonical,
                    "properties": p,
                    "namespace": ns,
                }
                self.alias(ns, canonical, nid)
                if r["kind"] in {
                    "Attribute",
                    "Dimension",
                    "Resource",
                    "StandardAttribute",
                    "EnumValue",
                }:
                    self.alias(
                        ns,
                        canonical.rsplit("." + r["kind"] + ".", 1)[0] + "." + r["name"],
                        nid,
                    )
                if r["kind"] in {
                    "Attribute",
                    "Dimension",
                    "Resource",
                    "StandardAttribute",
                    "EnumValue",
                    "TabularSection",
                }:
                    self.alias(
                        ns,
                        re.sub(
                            r"\.(?:Attribute|Dimension|Resource|StandardAttribute|EnumValue|TabularSection)\.",
                            ".",
                            canonical,
                        ),
                        nid,
                    )
                if r["kind"] in ROOT_LABELS:
                    self.edge(
                        self.ids[(ns, "configuration")],
                        nid,
                        "CONTAINS_OBJECT",
                        evidence=ev,
                    )
                self.source_edge(nid, ns, row["path"])
        # Adopted variants keep separate identities and explicit provenance.
        for nid, meta in list(self.metadata.items()):
            ns = meta["namespace"]
            if (
                ns != "base"
                and scalar(meta["properties"].get("ObjectBelonging")) == "Adopted"
            ):
                base, _ = self.lookup("base", meta["canonical"])
                if base:
                    self.edge(nid, base, "ADOPTED_FROM")

    def content_pass(self):
        for ns, row, data in self.records(exclude={"metadata", "dumpinfo"}):
            for r in data["records"]:
                kind, p, ev = r["kind"], r["properties"], r["evidence"]
                owner = p.get("owner_name", qname(row["path"]))
                owner_id, _ = self.lookup(ns, owner)
                if kind == "FormContent" and owner_id:
                    nid = owner_id
                else:
                    key = r["id"].removeprefix(ns + ":")
                    if kind == "BSLModule":
                        module_type = Path(row["path"]).stem
                        if module_type == "Module":
                            module_type = (
                                "CommonModule"
                                if owner.startswith("CommonModule.")
                                else "FormModule"
                                if "/Form/" in row["path"]
                                else "ObjectModule"
                            )
                        key = (
                            f"module/{self.logical.get(owner_id, owner)}/{module_type}"
                        )
                        p = {**p, "module_type": module_type}
                    elif kind == "BSLRoutine":
                        module = self.ids[(ns, p["module_id"])]
                        context = digest(
                            json_text(p.get("conditional_context", [])).encode()
                        )[:16]
                        key = f"routine/{self.logical[module]}/{r['name'].casefold()}/{context}"
                    elif kind == "PredefinedValue":
                        key = f"predefined/{self.logical.get(owner_id, owner)}/{r['name']}"
                    nid = self.node(ns, key, kind, r["name"], p, ev)
                    if kind == "BSLModule":
                        self.modules[nid] = {
                            "owner": owner,
                            "owner_id": owner_id,
                            "type": module_type,
                            "ns": ns,
                        }
                        self.modules_by_owner[(ns, owner.casefold())].append(nid)
                    elif kind == "BSLRoutine":
                        info = self.modules[module]
                        global_ = (
                            scalar(
                                self.metadata.get(info["owner_id"], {})
                                .get("properties", {})
                                .get("Global", "false")
                            )
                            == "true"
                        )
                        self.calls.add(
                            nid,
                            module,
                            owner,
                            ns,
                            r["name"],
                            p,
                            info["type"],
                            global_,
                            inherits_base=(
                                ns != "base"
                                and scalar(
                                    self.metadata.get(info["owner_id"], {})
                                    .get("properties", {})
                                    .get("ObjectBelonging")
                                )
                                == "Adopted"
                            ),
                        )
                self.ids[(ns, r["id"])] = nid
                self.source_edge(nid, ns, row["path"])

    def unresolved_ref(self, ns, ref, reason):
        self.resolutions[(ref["kind"], reason)] += 1
        self.unresolved.write(
            json_text({"namespace": ns, "reason": reason, **ref}) + "\n"
        )

    def reference(self, ns, ref):
        source = self.ids.get((ns, ref["source"]))
        if source is None:
            # Auxiliary dump entries have no semantic graph node by design.
            return
        target_name, kind, ev = ref["target_name"], ref["kind"], ref["evidence"]
        target, reason = None, "not_found"
        relation, confidence, inverse = "REFERENCES", ref["confidence"], False
        if kind == "CALL_CANDIDATE":
            target, reason = self.calls.resolve(
                source, target_name, ev.get("args_count"), normalize_name
            )
            relation, confidence = "CALLS", "resolved_static"
        elif kind in {
            "MODULE_OF",
            "SCHEMA_OF",
            "FORM_OF",
            "PREDEFINED_OF",
            "HELP_OF",
            "AUXILIARY_OF",
        }:
            target, reason = self.lookup(ns, target_name)
            relation = {
                "MODULE_OF": "HAS_MODULE",
                "SCHEMA_OF": "HAS_SCHEMA",
                "FORM_OF": "HAS_FORM_CONTENT",
                "PREDEFINED_OF": "HAS_PREDEFINED",
                "HELP_OF": "HAS_HELP",
                "AUXILIARY_OF": "HAS_DEFINITION",
            }[kind]
            inverse = True
        elif kind == "EXTENSION_INTERCEPT":
            target, reason = self.calls.resolve_intercept(source, target_name)
            relation, confidence = "INTERCEPTS", "declared"
        elif kind == "HANDLER":
            owner = qname(ev["path"])
            module_ids = self.modules_by_owner.get((ns, owner.casefold()), [])
            candidates = [
                r
                for mid in module_ids
                for r in self.calls.local.get((ns, mid, target_name.casefold()), [])
            ]
            target, reason = self.calls.choose(candidates, None, [])
            relation, confidence = "HAS_HANDLER", "resolved_static"
        elif kind == "QUERY_FIELD_CANDIDATE":
            base, field = target_name.rsplit(".", 1)
            target, reason = self.lookup(ns, base + "." + field)
            if not target and ev.get("virtual_table"):
                for suffix in VIRTUAL_SUFFIXES:
                    if field.casefold().endswith(suffix.casefold()):
                        target, reason = self.lookup(
                            ns, base + "." + field[: -len(suffix)]
                        )
                        if target:
                            break
            relation = "USES_FIELD"
        elif kind == "FORM_DATA_BINDING":
            parts = target_name.split(".")
            types = self.form_types.get(parts[0].casefold(), [])
            if len(types) == 1:
                target, reason = self.lookup(
                    ns, types[0] + ("." + ".".join(parts[1:]) if len(parts) > 1 else "")
                )
            else:
                reason = (
                    "ambiguous_form_type" if types else "unknown_form_attribute_type"
                )
            relation, confidence = "BINDS_FIELD", "resolved_static"
        else:
            target, reason = self.lookup(ns, target_name)
            relation = {
                "TYPE_REFERENCE": "TYPE_REF",
                "DECLARED_CHILD": "CONTAINS_OBJECT",
                "DATA_SOURCE_CANDIDATE": "READS_FROM",
                "DATA_ACCESS_CANDIDATE": "REFERENCES_DATA",
                "QUERY_METADATA_REFERENCE": "REFERENCES_METADATA",
            }.get(kind, "REFERENCES_METADATA")
            if kind == "METADATA_REFERENCE" and ev.get("property") == "RegisterRecords":
                relation = "DECLARES_REGISTER"
            if target is None and kind == "METADATA_REFERENCE":
                canonical = normalize_name(target_name)
                parts = canonical.rsplit(".", 1)
                if len(parts) == 2:
                    candidates = [
                        r
                        for mid in self.modules_by_owner.get(
                            (ns, parts[0].casefold()), []
                        )
                        for r in self.calls.local.get(
                            (ns, mid, parts[1].casefold()), []
                        )
                    ]
                    if candidates:
                        target, reason = self.calls.choose(candidates, None, [])
                        relation, confidence = "HAS_HANDLER", "resolved_static"
        if target:
            if relation == "CONTAINS_OBJECT":
                relation = CONTAINMENT.get(self.kinds[target], relation)
            if source != target or relation == "CALLS":
                self.edge(
                    target, source, relation, confidence, ev
                ) if inverse else self.edge(source, target, relation, confidence, ev)
            self.resolutions[(kind, "resolved")] += 1
        else:
            self.unresolved_ref(ns, ref, reason)

    def link_pass(self):
        for ns, _, data in self.records(exclude={"dumpinfo"}):
            self.form_types = {}

            def type_names(value):
                if not isinstance(value, dict):
                    return []
                names = (
                    [value["text"]] if value.get("text", "").startswith("cfg:") else []
                )
                return names + [
                    n for child in value.get("children", []) for n in type_names(child)
                ]

            for r in data["records"]:
                if r["kind"] == "FormAttribute":
                    names = [
                        normalize_name(name)
                        for name in type_names(r["properties"].get("Type", {}))
                    ]
                    self.form_types[r["name"].casefold()] = names
                    for name in names:
                        target, _ = self.lookup(ns, name)
                        if target:
                            self.edge(
                                self.ids[(ns, r["id"])],
                                target,
                                "TYPE_REF",
                                evidence=r["evidence"],
                            )
            for link in data["links"]:
                source, target = (
                    self.ids[(ns, link["source"])],
                    self.ids[(ns, link["target"])],
                )
                relation = CONTAINMENT.get(self.kinds[target], "CONTAINS")
                self.edge(
                    source, target, relation, link["confidence"], link["evidence"]
                )
            # Dataset sources and formula dependencies stay inside their own schema.
            fields, data_sources = defaultdict(list), defaultdict(list)
            for r in data["records"]:
                rid = self.ids[(ns, r["id"])]
                if r["kind"] == "ReportField":
                    fields[r["name"].casefold()].append(rid)
                elif r["kind"] == "DataSource":
                    data_sources[r["name"].casefold()].append(rid)
            for r in data["records"]:
                rid, p = self.ids[(ns, r["id"])], r["properties"]
                if r["kind"] == "Dataset":
                    candidates = data_sources.get(
                        str(scalar(p.get("dataSource", ""))).casefold(), []
                    )
                    if len(candidates) == 1:
                        self.edge(
                            rid,
                            candidates[0],
                            "USES_DATA_SOURCE",
                            evidence=r["evidence"],
                        )
                if r["kind"] in {"Aggregate", "CalculatedField"}:
                    for name in sorted(formula_field_names(p.get("expression", ""))):
                        candidates = fields.get(name, [])
                        if len(candidates) == 1:
                            self.edge(
                                rid,
                                candidates[0],
                                "DERIVES_FROM_FIELD",
                                "lexical",
                                r["evidence"],
                            )
            for ref in data["references"]:
                self.reference(ns, ref)

    def run(self):
        try:
            return self._run()
        except Exception as exc:
            summary_path = self.output / "summary.json"
            report = json.loads(summary_path.read_text(encoding="utf-8"))
            report.update(success=False, status="failed", error_type=type(exc).__name__)
            write_json_atomic(summary_path, report)
            raise
        finally:
            self.unresolved.close()
            self.db.close()

    def _run(self):
        start = time.perf_counter()
        for name, method in [
            ("seed", self.seed),
            ("metadata", self.metadata_pass),
            ("content", self.content_pass),
            ("resolve", self.link_pass),
        ]:
            t = time.perf_counter()
            method()
            self.commit()
            self.timings[name] = round(time.perf_counter() - t, 3)
            print(
                json_text(
                    {
                        "phase": name,
                        "seconds": self.timings[name],
                        "nodes": sum(self.node_counts.values()),
                        "edges": sum(self.edge_counts.values()),
                    }
                ),
                flush=True,
            )
        self.unresolved.close()
        missing = self.db.execute(
            "SELECT count(*) FROM edges e LEFT JOIN nodes a ON a.id=e.source LEFT JOIN nodes b ON b.id=e.target WHERE a.id IS NULL OR b.id IS NULL"
        ).fetchone()[0]
        if missing:
            raise ValueError("Graph has dangling edges")
        changed = []
        for _, summary, rows in self.inputs:
            for row in rows:
                p = verify_one((summary["source"], row))
                if p:
                    changed.append(p)
        report = {
            "build_id": self.build,
            "project": self.project,
            "builder_sha256": self.code_hash,
            "inputs": [
                {
                    "directory": str(d),
                    "manifest_sha256": s["manifest_sha256"],
                    "namespace": s["namespace"],
                    "configuration": s["configuration"],
                    "coverage": s["category_statuses"],
                }
                for d, s, _ in self.inputs
            ],
            "nodes": sum(self.node_counts.values()),
            "node_kinds": dict(self.node_counts),
            "relationships": sum(self.edge_counts.values()),
            "relationship_types": dict(self.edge_counts),
            "reference_resolution": {
                f"{kind}:{status}": count
                for (kind, status), count in self.resolutions.items()
            },
            "dangling_edges": missing,
            "source_changed": changed,
            "timings_seconds": self.timings,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "success": False,
            "status": "finalizing" if not changed else "failed",
            "limits": [
                "Static analysis, not runtime execution",
                "Lexical data/formula dependencies are labelled",
                "Dynamic calls, unknown form attribute types and ambiguous references remain unresolved",
                "Extension runtime activation and effective report settings are unknown",
                "Permissions, spreadsheet templates, binaries and external schemas are deferred",
            ],
        }
        write_json_atomic(self.output / "summary.json", report)
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()
        if changed:
            raise ValueError("Source changed; graph must not be imported")
        from .normalize import finalize_graph

        return finalize_graph(self.output)
