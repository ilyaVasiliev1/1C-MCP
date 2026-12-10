"""Persistent source facts and indexed, source-owned graph patches.

Existing node IDs are adopted as opaque permanent IDs. New IDs depend on the
logical key, never on the snapshot. No whole-graph builder runs during updates.
"""

from . import settings
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
import uuid
import xml.etree.ElementTree as ET

from .common import Facts, digest, json_text, qname
from .graph import GraphBuilder, scalar
from .model import normalize_name, LABELS, CONTAINMENT
from .normalize import formula_field_names
from .pipeline import classify, configuration_identity, file_hash
from .resolver import CallResolver


FORMAT = 1
NODE_COLUMNS = "id,logical_id,kind,labels,name,qn,canonical,ns,props,body,path,sha,line,end_line,xpath"
EDGE_COLUMNS = "id,source,target,kind,confidence,evidence"


def descriptor_path(name):
    from .common import FOLDERS, NESTED

    parts = name.split(".")
    if parts[0] == "Configuration":
        return "Configuration.xml"
    reverse = {v: k for k, v in FOLDERS.items()}
    nested = {v: k for k, v in NESTED.items()}
    if len(parts) < 2 or parts[0] not in reverse:
        return None
    out = [reverse[parts[0]], parts[1]]
    for i in range(2, len(parts), 2):
        if i + 1 >= len(parts) or parts[i] not in nested:
            return None
        out.extend([nested[parts[i]], parts[i + 1]])
    return "/".join(out) + ".xml"


def clone_file(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError("Snapshot destination exists")
    from .portable import clone_file as copy

    copy(source, target)


def metadata_aliases(kind, canonical):
    values = {normalize_name(canonical).casefold()} if canonical else set()
    if kind in {"Attribute", "Dimension", "Resource", "StandardAttribute", "EnumValue"}:
        values.add(
            normalize_name(
                canonical.rsplit("." + kind + ".", 1)[0]
                + "."
                + canonical.split(".")[-1]
            ).casefold()
        )
    if kind in {
        "Attribute",
        "Dimension",
        "Resource",
        "StandardAttribute",
        "EnumValue",
        "TabularSection",
    }:
        values.add(
            normalize_name(
                re.sub(
                    r"\.(?:Attribute|Dimension|Resource|StandardAttribute|EnumValue|TabularSection)\.",
                    ".",
                    canonical,
                )
            ).casefold()
        )
    return values


def manifest_entries(path):
    return {
        e.get("id"): {
            "id": e.get("id"),
            "name": e.get("name"),
            "config_version": e.get("configVersion"),
        }
        for e in ET.parse(path).iter()
        if e.get("id")
    }


def dump_manifest(entries, path):
    ns = "http://v8.1c.ru/8.3/xcf/dumpinfo"
    ET.register_namespace("", ns)
    root = ET.Element(
        "{" + ns + "}ConfigDumpInfo", {"format": "Hierarchical", "version": "2.20"}
    )
    versions = ET.SubElement(root, "{" + ns + "}ConfigVersions")
    elements = {}
    for entry in sorted(entries, key=lambda e: (e["name"].count("."), e["name"])):
        name = entry["name"]
        parent = versions
        version = entry.get("config_version", entry.get("configVersion"))
        if version is None:
            prefix = name.rsplit(".", 1)[0]
            while prefix and prefix not in elements:
                prefix = prefix.rsplit(".", 1)[0] if "." in prefix else ""
            if prefix:
                parent = elements[prefix]
        attrs = {"name": name, "id": entry["id"]}
        if version is not None:
            attrs["configVersion"] = version
        element = ET.SubElement(parent, "{" + ns + "}Metadata", attrs)
        if version is not None:
            elements[name] = element
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _schema(db):
    db.executescript("""
      CREATE INDEX IF NOT EXISTS inc_nodes_origin ON nodes(ns,path,kind,name);
      CREATE INDEX IF NOT EXISTS inc_nodes_canonical ON nodes(ns,canonical,id);
      CREATE INDEX IF NOT EXISTS inc_nodes_kind ON nodes(kind,id);
      CREATE INDEX IF NOT EXISTS inc_edges_source ON edges(source);
      CREATE INDEX IF NOT EXISTS inc_edges_target ON edges(target);
      CREATE TABLE IF NOT EXISTS inc_files(ns TEXT,path TEXT,sha TEXT,category TEXT,status TEXT,size INTEGER,data BLOB,PRIMARY KEY(ns,path));
      CREATE INDEX IF NOT EXISTS inc_file_category ON inc_files(ns,category);
      CREATE INDEX IF NOT EXISTS inc_file_kinds ON inc_files(category,ns,path);
      CREATE TABLE IF NOT EXISTS inc_bindings(ns TEXT,local_id TEXT,node_id TEXT,path TEXT,PRIMARY KEY(ns,local_id));
      CREATE INDEX IF NOT EXISTS inc_binding_path ON inc_bindings(ns,path);
      CREATE INDEX IF NOT EXISTS inc_binding_node ON inc_bindings(node_id);
      CREATE TABLE IF NOT EXISTS inc_aliases(ns TEXT,name TEXT,node_id TEXT,PRIMARY KEY(ns,name,node_id));
      CREATE INDEX IF NOT EXISTS inc_alias_node ON inc_aliases(node_id);
      CREATE TABLE IF NOT EXISTS inc_modules(id TEXT PRIMARY KEY,owner TEXT,owner_id TEXT,type TEXT,ns TEXT);
      CREATE INDEX IF NOT EXISTS inc_module_owner ON inc_modules(owner_id,id);
      CREATE TABLE IF NOT EXISTS inc_defs(id TEXT PRIMARY KEY,module TEXT,owner TEXT,ns TEXT,name TEXT,props TEXT,type TEXT,global_ INTEGER);
      CREATE INDEX IF NOT EXISTS inc_def_module ON inc_defs(module);
      CREATE TABLE IF NOT EXISTS inc_terms(ns TEXT,path TEXT,kind TEXT,term TEXT,PRIMARY KEY(ns,path,kind,term));
      CREATE INDEX IF NOT EXISTS inc_term_lookup ON inc_terms(ns,kind,term);
      CREATE TABLE IF NOT EXISTS inc_edge_files(edge_id TEXT,ns TEXT,path TEXT,PRIMARY KEY(edge_id,ns,path));
      CREATE INDEX IF NOT EXISTS inc_edge_file ON inc_edge_files(ns,path);
      CREATE TABLE IF NOT EXISTS inc_failures(ns TEXT,path TEXT,node_id TEXT,kind TEXT,target TEXT,reason TEXT,excluded INTEGER);
      CREATE INDEX IF NOT EXISTS inc_failure_file ON inc_failures(ns,path);
      CREATE INDEX IF NOT EXISTS inc_failure_node ON inc_failures(node_id);
      CREATE TABLE IF NOT EXISTS inc_state(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS inc_file_versions(ns TEXT,path TEXT,owner_id TEXT,version_id TEXT,PRIMARY KEY(ns,path));
    """)
    if "name_norm" not in {r[1] for r in db.execute("PRAGMA table_info(inc_defs)")}:
        db.execute("ALTER TABLE inc_defs ADD COLUMN name_norm TEXT")
        missing = db.execute(
            "SELECT id,name FROM inc_defs WHERE name_norm IS NULL"
        ).fetchall()
        db.executemany(
            "UPDATE inc_defs SET name_norm=? WHERE id=?",
            ((name.casefold(), nid) for nid, name in missing),
        )
    db.execute("CREATE INDEX IF NOT EXISTS inc_def_name ON inc_defs(ns,name_norm)")
    if "owner_norm" not in {r[1] for r in db.execute("PRAGMA table_info(inc_modules)")}:
        db.execute("ALTER TABLE inc_modules ADD COLUMN owner_norm TEXT")
        missing = db.execute(
            "SELECT id,owner FROM inc_modules WHERE owner_norm IS NULL"
        ).fetchall()
        db.executemany(
            "UPDATE inc_modules SET owner_norm=? WHERE id=?",
            ((name.casefold(), nid) for nid, name in missing),
        )
    db.execute(
        "CREATE INDEX IF NOT EXISTS inc_module_name ON inc_modules(ns,owner_norm)"
    )
    db.commit()


def store_definition(db, values):
    db.execute(
        "INSERT OR REPLACE INTO inc_defs VALUES (?,?,?,?,?,?,?,?,?)",
        (*values, values[4].casefold()),
    )


def store_module(db, values):
    db.execute(
        "INSERT OR REPLACE INTO inc_modules VALUES (?,?,?,?,?,?)",
        (*values, values[1].casefold()),
    )


def _terms(data):
    from .model import VIRTUAL_SUFFIXES

    result = set()
    types = {}

    def leaves(value):
        if not isinstance(value, dict):
            return []
        return (
            [normalize_name(value["text"]).casefold()]
            if str(value.get("text", "")).startswith("cfg:")
            else []
        ) + [v for c in value.get("children", []) for v in leaves(c)]

    for record in data.get("records", []):
        if record["kind"] == "FormAttribute":
            types[record["name"].casefold()] = leaves(
                record["properties"].get("Type", {})
            )
    for ref in data.get("references", []):
        target = normalize_name(ref["target_name"]).casefold()
        if ref["kind"] == "CALL_CANDIDATE":
            result.add(("call", target.split(".")[-1]))
        else:
            variants = {target}
            if ref["kind"] == "QUERY_FIELD_CANDIDATE" and ref["evidence"].get(
                "virtual_table"
            ):
                variants.update(
                    target[: -len(s)]
                    for s in VIRTUAL_SUFFIXES
                    if target.endswith(s.casefold())
                )
            if ref["kind"] == "FORM_DATA_BINDING":
                first, *tail = target.split(".")
                variants.update(
                    t + ("." + ".".join(tail) if tail else "")
                    for t in types.get(first, [])
                )
            for variant in variants:
                parts = variant.split(".")
                for i in range(1, len(parts) + 1):
                    result.add(("name", ".".join(parts[:i])))
    return sorted(result)


def _binding(db, project, ns, path, record):
    kind = record["kind"]
    p = record["properties"]
    key = record["id"].removeprefix(ns + ":")
    row = db.execute(
        "SELECT id FROM nodes WHERE logical_id=?", (project + "/" + ns + "/" + key,)
    ).fetchone()
    if row:
        return row[0]
    if kind == "Configuration":
        row = db.execute(
            "SELECT id FROM nodes WHERE ns=? AND kind='Configuration'", (ns,)
        ).fetchone()
    elif kind == "FormContent":
        row = db.execute(
            "SELECT id FROM nodes WHERE ns=? AND canonical=?",
            (ns, p.get("owner_name", qname(path))),
        ).fetchone()
    else:
        ev = record["evidence"]
        where = "ns=? AND path=? AND kind=? AND name=?"
        args = [ns, path, kind, record["name"]]
        if ev.get("line_start") is not None:
            where += " AND line=?"
            args.append(ev["line_start"])
        if ev.get("xml_path"):
            where += " AND xpath=?"
            args.append(ev["xml_path"])
        rows = db.execute("SELECT id FROM nodes WHERE " + where, args).fetchall()
        if len(rows) > 1:
            raise ValueError("Ambiguous existing fact identity: " + path)
        row = rows[0] if rows else None
    if not row:
        raise ValueError("Cannot adopt existing fact identity: " + kind + " " + path)
    return row[0]


def initialize(active, directory):
    """One-time dependency-index creation; no graph reconstruction or API."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    clone_file(Path(active["graph"]) / "staging.sqlite", directory / "staging.sqlite")
    db = sqlite3.connect(directory / "staging.sqlite", uri=True)
    db.execute("PRAGMA cache_size=-65536")
    _schema(db)
    project = active["project"]
    print(json_text({"phase": "dependency-indices-ready"}), flush=True)
    for nid, kind, name, canonical, ns in db.execute(
        "SELECT id,kind,name,canonical,ns FROM nodes WHERE canonical<>''"
    ):
        aliases = metadata_aliases(kind, canonical)
        if kind == "Configuration":
            aliases |= {"configuration", "configuration." + name.casefold()}
        db.executemany(
            "INSERT OR IGNORE INTO inc_aliases VALUES (?,?,?)",
            ((ns, a, nid) for a in aliases),
        )
    total = 0
    for ns, parsed in active["parsed"].items():
        parsed = Path(parsed)
        for line in (
            (parsed / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            row = json.loads(line)
            blob = (
                (parsed / row["artifact"]).read_bytes() if row.get("artifact") else None
            )
            db.execute(
                "INSERT INTO inc_files VALUES (?,?,?,?,?,?,?)",
                (
                    ns,
                    row["path"],
                    row["sha256"],
                    row["category"],
                    row["status"],
                    row["size"],
                    blob,
                ),
            )
            if blob:
                data = json.loads(gzip.decompress(blob))
                if row["category"] != "dumpinfo":
                    bindings = [
                        (
                            ns,
                            r["id"],
                            _binding(db, project, ns, row["path"], r),
                            row["path"],
                        )
                        for r in data["records"]
                    ]
                    db.executemany(
                        "INSERT OR REPLACE INTO inc_bindings VALUES (?,?,?,?)", bindings
                    )
                    db.executemany(
                        "INSERT OR IGNORE INTO inc_terms VALUES (?,?,?,?)",
                        ((ns, row["path"], k, t) for k, t in _terms(data)),
                    )
            total += 1
            if total % 5000 == 0:
                db.commit()
                print(
                    json_text({"phase": "dependency-index", "files": total}), flush=True
                )
    db.commit()
    # File ownership of relationships is retained separately from endpoints.
    db.executescript("""
      INSERT OR IGNORE INTO inc_edge_files
        SELECT e.id,CASE WHEN s.ns='project' THEN t.ns ELSE s.ns END,json_extract(e.evidence,'$.path')
        FROM edges e JOIN nodes s ON s.id=e.source JOIN nodes t ON t.id=e.target
        WHERE coalesce(json_extract(e.evidence,'$.path'),'')<>'';
      INSERT OR IGNORE INTO inc_edge_files SELECT e.id,s.ns,s.path FROM edges e JOIN nodes s ON s.id=e.source WHERE e.kind='DEFINES';
      INSERT OR IGNORE INTO inc_edge_files SELECT e.id,t.ns,t.path FROM edges e JOIN nodes t ON t.id=e.target WHERE e.kind='HAS_SOURCE';
      INSERT OR IGNORE INTO inc_edge_files SELECT e.id,s.ns,s.path FROM edges e JOIN nodes s ON s.id=e.source WHERE e.kind='ADOPTED_FROM';
    """)
    modules = {}
    for nid, ns, raw in db.execute(
        "SELECT id,ns,props FROM nodes WHERE kind='BSLModule'"
    ):
        p = json.loads(raw)
        owner = p["owner_name"]
        rows = db.execute(
            "SELECT node_id FROM inc_aliases WHERE ns=? AND name=?",
            (ns, normalize_name(owner).casefold()),
        ).fetchall()
        owner_id = rows[0][0] if len(rows) == 1 else None
        modules[nid] = {
            "owner": owner,
            "owner_id": owner_id,
            "type": p["module_type"],
            "ns": ns,
        }
        store_module(db, (nid, owner, owner_id, p["module_type"], ns))
    for rid, mid, raw in db.execute(
        "SELECT n.id,e.source,n.props FROM nodes n JOIN edges e ON e.target=n.id AND e.kind='DECLARES' WHERE n.kind='BSLRoutine'"
    ):
        if mid not in modules:
            continue
        m = modules[mid]
        p = json.loads(raw)
        owner = db.execute(
            "SELECT props FROM nodes WHERE id=?", (m["owner_id"],)
        ).fetchone()
        global_ = (
            scalar(json.loads(owner[0]).get("Global", "false")) == "true"
            if owner
            else False
        )
        small = {
            k: p[k]
            for k in ("parameters", "export", "directives", "local_names")
            if k in p
        }
        name = db.execute("SELECT name FROM nodes WHERE id=?", (rid,)).fetchone()[0]
        store_definition(
            db,
            (
                rid,
                mid,
                m["owner"],
                m["ns"],
                name,
                json_text(small),
                m["type"],
                int(global_),
            ),
        )
    version_files(db)
    db.execute("INSERT OR REPLACE INTO inc_state VALUES (?,?)", ("format", str(FORMAT)))
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    summary = json.loads(
        (Path(active["graph"]) / "summary.json").read_text(encoding="utf-8")
    )
    summary["incremental_format"] = FORMAT
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "seconds": round(time.perf_counter() - started, 3),
        "files": total,
        "directory": str(directory),
    }


class Metadata(dict):
    def __init__(self, db):
        super().__init__()
        self.db = db

    def get(self, key, default=None):
        if key in self:
            return super().get(key, default)
        row = self.db.execute(
            "SELECT kind,canonical,props FROM nodes WHERE id=?", (key,)
        ).fetchone()
        return (
            {"kind": row[0], "canonical": row[1], "properties": json.loads(row[2])}
            if row
            else default
        )


class NodeMap(dict):
    def __init__(self, db, column, transform=lambda v: v):
        super().__init__()
        self.db = db
        self.column = column
        self.transform = transform

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        row = self.db.execute(
            "SELECT " + self.column + " FROM nodes WHERE id=?", (key,)
        ).fetchone()
        return self.transform(row[0]) if row else default

    def __getitem__(self, key):
        result = self.get(key)
        if result is None:
            raise KeyError(key)
        return result

    def __contains__(self, key):
        return self.get(key) is not None


class Bindings(dict):
    def __init__(self, db):
        super().__init__()
        self.db = db

    def get(self, key, default=None):
        if key in self:
            return super().get(key, default)
        ns, local_id = key
        row = self.db.execute(
            "SELECT node_id FROM inc_bindings WHERE ns=? AND local_id=?", (ns, local_id)
        ).fetchone()
        if not row and local_id == "configuration":
            row = self.db.execute(
                "SELECT id FROM nodes WHERE ns=? AND kind='Configuration'", (ns,)
            ).fetchone()
        if not row and local_id.startswith("source:"):
            row = self.db.execute(
                "SELECT id FROM nodes WHERE ns=? AND path=? AND kind='SourceFile'",
                (ns, local_id[7:]),
            ).fetchone()
        return row[0] if row else default

    def __getitem__(self, key):
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value


class Modules(dict):
    def __init__(self, db):
        super().__init__()
        self.db = db

    def __getitem__(self, key):
        if key in self:
            return super().__getitem__(key)
        r = self.db.execute(
            "SELECT owner,owner_id,type,ns FROM inc_modules WHERE id=?", (key,)
        ).fetchone()
        if not r:
            raise KeyError(key)
        return dict(zip(("owner", "owner_id", "type", "ns"), r))


class ModuleOwners:
    def __init__(self, db, modules):
        self.db = db
        self.modules = modules
        self.extra = defaultdict(list)

    def get(self, key, default=None):
        ns, owner = key
        return list(
            dict.fromkeys(
                [
                    r[0]
                    for r in self.db.execute(
                        "SELECT id FROM inc_modules WHERE ns=? AND owner_norm=?",
                        (ns, owner),
                    )
                ]
                + self.extra.get(key, [])
            )
        )

    def __getitem__(self, key):
        return self.extra[key]


class CallEntries:
    def __init__(self, db, category):
        self.db = db
        self.category = category

    def get(self, key, default=None):
        if self.category == "routine":
            rows = self.db.execute(
                "SELECT id,module,owner,ns,name,props,type,global_ FROM inc_defs WHERE id=?",
                (key,),
            ).fetchall()
        else:
            ns, owner, name = (key[0], "", key[1]) if self.category == "global" else key
            rows = self.db.execute(
                "SELECT id,module,owner,ns,name,props,type,global_ FROM inc_defs WHERE ns=? AND name_norm=?",
                (ns, name),
            ).fetchall()
        result = []
        for rid, mid, own, ns, name, raw, kind, global_ in rows:
            p = json.loads(raw)
            exported = p.get("export", False)
            if self.category == "local" and mid != owner:
                continue
            if self.category == "common" and (
                not exported
                or kind != "CommonModule"
                or own.split(".")[-1].casefold() != owner
            ):
                continue
            if self.category == "manager" and (
                not exported
                or kind not in ("ManagerModule", "ValueManagerModule")
                or own.casefold() != owner
            ):
                continue
            if self.category == "global" and (not exported or not global_):
                continue
            result.append(
                {
                    "id": rid,
                    "module": mid,
                    "owner": own.casefold(),
                    "namespace": ns,
                    "name": name.casefold(),
                    "min": sum(
                        not v.get("default_present", False) for v in p["parameters"]
                    ),
                    "max": len(p["parameters"]),
                    "directives": p.get("directives", []),
                    "locals": set(p.get("local_names", [])),
                }
            )
        return (
            result[0]
            if result and self.category == "routine"
            else (default if self.category == "routine" else result)
        )


class SQLCalls(CallResolver):
    def __init__(self, db):
        self.db = db
        self.routines = CallEntries(db, "routine")
        self.local = CallEntries(db, "local")
        self.common = CallEntries(db, "common")
        self.manager = CallEntries(db, "manager")
        self.global_ = CallEntries(db, "global")

    def add(
        self,
        rid,
        module,
        owner,
        namespace,
        name,
        props,
        module_type,
        module_global=False,
    ):
        p = {
            k: props[k]
            for k in ("parameters", "export", "directives", "local_names")
            if k in props
        }
        store_definition(
            self.db,
            (
                rid,
                module,
                owner,
                namespace,
                name,
                json_text(p),
                module_type,
                int(module_global),
            ),
        )


class DeltaBuilder(GraphBuilder):
    def __init__(self, db, project, scope):
        self.db, self.project, self.scope = db, project, set(scope)
        self.inputs = []
        self.current_file = None
        self.build = "delta"
        self.node_counts = Counter()
        self.edge_counts = Counter()
        self.resolutions = Counter()
        self.form_types = {}
        self.kinds = NodeMap(db, "kind", lambda v: LABELS.get(v, v))
        self.logical = NodeMap(db, "logical_id")
        self.ids = Bindings(db)
        self.metadata = Metadata(db)
        self.modules = Modules(db)
        self.modules_by_owner = ModuleOwners(db, self.modules)
        self.calls = SQLCalls(db)
        self.new_nodes = defaultdict(set)
        self.excluded = {
            (ns, normalize_name(qname(path)).casefold())
            for ns, path in db.execute(
                "SELECT ns,path FROM inc_files WHERE category='metadata_presentation'"
            )
        }

    def records(self, categories=None, exclude=None):
        if categories == {"dumpinfo"}:
            for ns in sorted({ns for ns, _ in self.scope}):
                row = self.db.execute(
                    "SELECT path,data FROM inc_files WHERE ns=? AND category='dumpinfo'",
                    (ns,),
                ).fetchone()
                if row:
                    yield ns, {"path": row[0]}, json.loads(gzip.decompress(row[1]))
            return
        for ns, path in sorted(
            self.scope, key=lambda v: (v[1] != "Configuration.xml", v)
        ):
            row = self.db.execute(
                "SELECT category,status,data FROM inc_files WHERE ns=? AND path=?",
                (ns, path),
            ).fetchone()
            if not row or row[1] != "parsed" or not row[2] or row[0] == "dumpinfo":
                continue
            if categories and row[0] not in categories or exclude and row[0] in exclude:
                continue
            data = json.loads(gzip.decompress(row[2]))
            self.current_file = (ns, path)
            yield ns, {"path": path, "category": row[0]}, data
            for r in data["records"]:
                nid = self.ids.get((ns, r["id"]))
                if nid:
                    self.new_nodes[(ns, path)].add(nid)
                    self.db.execute(
                        "INSERT OR REPLACE INTO inc_bindings VALUES (?,?,?,?)",
                        (ns, r["id"], nid, path),
                    )

    def node(
        self, namespace, key, kind, name, props=None, ev=None, canonical="", labels=None
    ):
        from .model import graph_labels, qualified_name

        props = dict(props or {})
        ev = ev or {}
        logical = f"{self.project}/{namespace}/{key}"
        row = self.db.execute(
            "SELECT id FROM nodes WHERE logical_id=?", (logical,)
        ).fetchone()
        nid = row[0] if row else "node/" + digest(logical.encode())[:32]
        body = props.pop("text", "") if kind != "BSLModule" else ""
        props.pop("text", None)
        props.pop("entries", None)
        values = (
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
        )
        self.db.execute(
            "INSERT OR REPLACE INTO nodes VALUES (" + ",".join("?" * 15) + ")", values
        )
        self.kinds[nid] = LABELS.get(kind, kind)
        self.logical[nid] = logical
        self.node_counts[kind] += 1
        return nid

    def alias(self, namespace, name, nid):
        if name:
            name = normalize_name(name).casefold()
            self.db.execute(
                "INSERT OR IGNORE INTO inc_aliases VALUES (?,?,?)",
                (namespace, name, nid),
            )

    def lookup(self, namespace, name, fallback=False):
        rows = self.db.execute(
            "SELECT node_id FROM inc_aliases WHERE ns=? AND name=?",
            (namespace, normalize_name(name).casefold()),
        ).fetchall()
        if not rows and fallback and namespace != "base":
            return self.lookup("base", name)
        return (
            (rows[0][0], "resolved")
            if len(rows) == 1
            else (None, "ambiguous" if rows else "not_found")
        )

    def edge(self, source, target, kind, confidence="declared", evidence=None):
        if source not in self.kinds or target not in self.kinds:
            raise ValueError("Dangling incremental edge")
        if kind in ("CONTAINS", "CONTAINS_OBJECT"):
            kind = CONTAINMENT.get(self.kinds[target], kind)
        if kind == "DERIVES_FROM_FIELD":
            p = json.loads(
                self.db.execute(
                    "SELECT props FROM nodes WHERE id=?", (source,)
                ).fetchone()[0]
            )
            name = self.db.execute(
                "SELECT name FROM nodes WHERE id=?", (target,)
            ).fetchone()[0]
            if name.casefold() not in formula_field_names(p.get("expression", "")):
                return
        evidence = json_text(evidence or {})
        eid = digest(json_text([source, target, kind, confidence, evidence]).encode())
        self.db.execute(
            "INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)",
            (eid, source, target, kind, confidence, evidence),
        )
        owner = self.current_file
        if kind == "ADOPTED_FROM":
            owner = self.db.execute(
                "SELECT ns,path FROM nodes WHERE id=?", (source,)
            ).fetchone()
        if owner:
            self.db.execute(
                "INSERT OR IGNORE INTO inc_edge_files VALUES (?,?,?)", (eid, *owner)
            )

    def unresolved_ref(self, ns, ref, reason):
        source = self.ids.get((ns, ref["source"]))
        if source:
            self.db.execute(
                "INSERT INTO inc_failures VALUES (?,?,?,?,?,?,?)",
                (
                    ns,
                    ref["evidence"]["path"],
                    source,
                    ref["kind"],
                    ref["target_name"],
                    reason,
                    int(
                        (ns, normalize_name(ref["target_name"]).casefold())
                        in self.excluded
                    ),
                ),
            )


def version_files(db, namespace=None, paths=None):
    """Map physical files to native metadata UUID/version groups."""
    args = (namespace,) if namespace else ()
    for ns, blob in db.execute(
        "SELECT ns,data FROM inc_files WHERE category='dumpinfo'"
        + (" AND ns=?" if namespace else ""),
        args,
    ).fetchall():
        entries = json.loads(gzip.decompress(blob))["records"][0]["properties"][
            "entries"
        ]
        by_name = {
            normalize_name(e["name"]).casefold(): e for e in entries if e.get("id")
        }
        files = (
            db.execute(
                "SELECT path,category FROM inc_files WHERE ns=?", (ns,)
            ).fetchall()
            if paths is None
            else [
                r
                for p in paths
                for r in db.execute(
                    "SELECT path,category FROM inc_files WHERE ns=? AND path=?", (ns, p)
                )
            ]
        )
        for path, category in files:
            owner = qname(path)
            entry = by_name.get(normalize_name(owner).casefold())
            oid = entry["id"] if entry else None
            vid = oid
            parts = Path(path).parts
            if "Ext" in parts and entry:
                tail = parts[parts.index("Ext") + 1 :]
                prop = Path(tail[0]).stem if tail else ""
                candidate = by_name.get(normalize_name(owner + "." + prop).casefold())
                if candidate:
                    vid = candidate["id"]
                else:
                    vid = None
            db.execute(
                "INSERT OR REPLACE INTO inc_file_versions VALUES (?,?,?,?)",
                (ns, path, oid, vid),
            )


def parse_source(namespace, path, raw):
    from .xml_parser import parse_xml, parse_help
    from .bsl_parser import parse_bsl

    root = None
    if Path(path).suffix.lower() == ".xml":
        if (
            b"<!DOCTYPE" in raw.replace(b"\0", b"").upper()
            or b"<!ENTITY" in raw.replace(b"\0", b"").upper()
        ):
            raise ValueError("DTD/entity declarations unsupported")
        root = ET.fromstring(raw)
    category, status, reason = classify(path, root)
    sha = digest(raw)
    data = None
    if status == "supported":
        facts = Facts(path, sha, namespace)
        data = (
            parse_bsl(raw, facts)
            if category == "bsl"
            else parse_help(raw, facts)
            if category == "help"
            else parse_xml(root, facts, category)
        )
        data["source"] = {
            "path": path,
            "namespace": namespace,
            "sha256": sha,
            "size": len(raw),
        }
        status = "parsed"
    return (
        namespace,
        path,
        sha,
        category,
        status,
        len(raw),
        gzip.compress(json_text(data).encode(), compresslevel=1) if data else None,
    )


def _delete_file_edges(db, scope):
    for ns, path in scope:
        ids = [
            r[0]
            for r in db.execute(
                "SELECT edge_id FROM inc_edge_files WHERE ns=? AND path=?", (ns, path)
            )
        ]
        db.execute("DELETE FROM inc_edge_files WHERE ns=? AND path=?", (ns, path))
        db.executemany(
            "DELETE FROM edges WHERE id=? AND NOT EXISTS(SELECT 1 FROM inc_edge_files WHERE edge_id=?)",
            ((i, i) for i in ids),
        )


def apply_graph_patch(graph, deltas, removed_files=None):
    """Patch one cloned graph. deltas = namespace -> partial XML/BSL directory."""
    graph = Path(graph)
    summary = json.loads((graph / "summary.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    stages = {}
    last = started

    def tick(name):
        nonlocal last
        now = time.perf_counter()
        stages[name] = round(now - last, 3)
        last = now

    db = sqlite3.connect(graph / "staging.sqlite", uri=True)
    db.execute("PRAGMA cache_size=-65536")
    _schema(db)
    if db.execute("SELECT value FROM inc_state WHERE key='format'").fetchone() != (
        str(FORMAT),
    ):
        raise ValueError("Initialize dependency index first")
    tick("open_schema")
    db.executescript("""CREATE TEMP TABLE touched_nodes(id TEXT PRIMARY KEY); CREATE TEMP TABLE touched_edges(id TEXT PRIMARY KEY);
      CREATE TEMP TRIGGER node_insert AFTER INSERT ON nodes BEGIN INSERT OR IGNORE INTO touched_nodes VALUES(new.id); END;
      CREATE TEMP TRIGGER node_update AFTER UPDATE ON nodes BEGIN INSERT OR IGNORE INTO touched_nodes VALUES(new.id); END;
      CREATE TEMP TRIGGER node_delete AFTER DELETE ON nodes BEGIN INSERT OR IGNORE INTO touched_nodes VALUES(old.id); END;
      CREATE TEMP TRIGGER edge_insert AFTER INSERT ON edges BEGIN INSERT OR IGNORE INTO touched_edges VALUES(new.id); END;
      CREATE TEMP TRIGGER edge_delete AFTER DELETE ON edges BEGIN INSERT OR IGNORE INTO touched_edges VALUES(old.id); END;""")
    scope = set(removed_files or [])
    parsed = 0
    deleted = set(removed_files or [])
    manifest_changed = False
    for ns, directory in deltas.items():
        directory = Path(directory)
        payload = {
            p.relative_to(directory).as_posix(): p
            for p in directory.rglob("*")
            if p.is_file()
        }
        if "Configuration.xml" in payload:
            old_config = db.execute(
                "SELECT props FROM nodes WHERE kind='Configuration' AND ns=?", (ns,)
            ).fetchone()
            if (
                old_config
                and json.loads(old_config[0]).get("uuid")
                != configuration_identity(payload["Configuration.xml"])["uuid"]
            ):
                raise ValueError(
                    "Different configuration UUID in an existing namespace; use a separate project"
                )
        if "ConfigDumpInfo.xml" in payload:
            new = manifest_entries(payload["ConfigDumpInfo.xml"])
            oldrow = db.execute(
                "SELECT data FROM inc_files WHERE ns=? AND category='dumpinfo'", (ns,)
            ).fetchone()
            old = (
                {
                    e["id"]: e
                    for e in json.loads(gzip.decompress(oldrow[0]))["records"][0][
                        "properties"
                    ]["entries"]
                }
                if oldrow
                else {}
            )
            for path, owner, version in db.execute(
                "SELECT path,owner_id,version_id FROM inc_file_versions WHERE ns=?",
                (ns,),
            ).fetchall():
                if path == "ConfigDumpInfo.xml":
                    continue
                if owner and owner not in new or version and version not in new:
                    deleted.add((ns, path))
                    scope.add((ns, path))
                elif (
                    version
                    and old.get(version, {}).get("config_version")
                    != new.get(version, {}).get("config_version")
                    and path not in payload
                ):
                    if version == owner:
                        # A descriptor may be unchanged when only an external property changed.
                        continue
                    deleted.add((ns, path))
                    scope.add((ns, path))
                if (
                    owner in old
                    and owner in new
                    and old[owner].get("name") != new[owner].get("name")
                    and path not in payload
                ):
                    before = descriptor_path(old[owner]["name"])
                    after = descriptor_path(new[owner]["name"])
                    replacement = (
                        (
                            after
                            if path == before
                            else path.replace(before[:-4] + "/", after[:-4] + "/", 1)
                        )
                        if before and after
                        else None
                    )
                    if replacement in payload:
                        deleted.add((ns, path))
                        scope.add((ns, path))
                    else:
                        raise ValueError(
                            "Renamed owner requires its complete exported context: "
                            + old[owner]["name"]
                        )
        for path, p in payload.items():
            raw = p.read_bytes()
            sha = digest(raw)
            prior = db.execute(
                "SELECT sha FROM inc_files WHERE ns=? AND path=?", (ns, path)
            ).fetchone()
            if prior and prior[0] == sha:
                continue
            values = parse_source(ns, path, raw)
            db.execute(
                "INSERT OR REPLACE INTO inc_files VALUES (?,?,?,?,?,?,?)", values
            )
            if path != "ConfigDumpInfo.xml":
                scope.add((ns, path))
                parsed += 1
            else:
                manifest_changed = True
            deleted.discard((ns, path))
    tick("payload_versions")
    if not scope and not manifest_changed:
        db.rollback()
        db.close()
        return {
            "unchanged": True,
            "parsed_files": 0,
            "seconds": round(time.perf_counter() - started, 3),
        }
    # Sharing a definition (form descriptor/content) requires its full context.
    while True:
        extra = set()
        for ns, path in scope:
            extra.update(
                db.execute(
                    "SELECT DISTINCT b.ns,b.path FROM inc_bindings a JOIN inc_bindings b ON a.node_id=b.node_id WHERE a.ns=? AND a.path=?",
                    (ns, path),
                )
            )
            # Metadata flags such as Global change the callable interface of its module.
            for (owner,) in db.execute(
                "SELECT node_id FROM inc_bindings WHERE ns=? AND path=?", (ns, path)
            ).fetchall():
                for (mid,) in db.execute(
                    "SELECT id FROM inc_modules WHERE owner_id=?", (owner,)
                ).fetchall():
                    extra.update(
                        db.execute(
                            "SELECT ns,path FROM inc_bindings WHERE node_id=?", (mid,)
                        )
                    )
        if extra <= scope:
            break
        scope |= extra
    old_nodes = set()
    for ns, path in scope:
        old_nodes.update(
            r[0]
            for r in db.execute(
                "SELECT node_id FROM inc_bindings WHERE ns=? AND path=?", (ns, path)
            )
        )
    old_defs = {}
    old_aliases = set()
    for nid in old_nodes:
        row = db.execute(
            "SELECT id,module,owner,ns,name,props,type,global_ FROM inc_defs WHERE id=?",
            (nid,),
        ).fetchone()
        if row:
            old_defs[row[0]] = row[1:]
        old_aliases.update(
            db.execute(
                "SELECT ns,name,node_id FROM inc_aliases WHERE node_id=?", (nid,)
            )
        )
    # Keep persistent IDs in nodes while replacing their definitions and relationships.
    _delete_file_edges(db, scope)
    for ns, path in scope:
        ids = [
            r[0]
            for r in db.execute(
                "SELECT node_id FROM inc_bindings WHERE ns=? AND path=?", (ns, path)
            )
        ]
        for nid in ids:
            db.execute("DELETE FROM inc_aliases WHERE node_id=?", (nid,))
            db.execute("DELETE FROM inc_defs WHERE id=?", (nid,))
            db.execute("DELETE FROM inc_modules WHERE id=?", (nid,))
        db.execute("DELETE FROM inc_bindings WHERE ns=? AND path=?", (ns, path))
        db.execute("DELETE FROM inc_terms WHERE ns=? AND path=?", (ns, path))
        if (ns, path) in deleted:
            db.execute("DELETE FROM inc_files WHERE ns=? AND path=?", (ns, path))
    builder = DeltaBuilder(db, summary["project"], scope)
    tick("context_and_indices")
    build_node = db.execute("SELECT id FROM nodes WHERE kind='Build'").fetchone()[0]
    project_node = db.execute("SELECT id FROM nodes WHERE kind='Project'").fetchone()[0]
    for ns, directory in deltas.items():
        p = Path(directory) / "Configuration.xml"
        if (
            p.exists()
            and not db.execute(
                "SELECT 1 FROM nodes WHERE kind='Configuration' AND ns=?", (ns,)
            ).fetchone()
        ):
            identity = configuration_identity(p)
            builder.current_file = (ns, "Configuration.xml")
            cid = builder.node(
                ns,
                "metadata/" + identity["uuid"],
                "Configuration",
                identity["Name"],
                identity,
                {"path": "Configuration.xml", "sha256": file_hash(p)},
                canonical="Configuration",
            )
            builder.ids[(ns, "configuration")] = cid
            builder.alias(ns, "Configuration", cid)
            builder.alias(ns, "Configuration." + identity["Name"], cid)
            builder.edge(project_node, cid, "HAS_CONFIGURATION")
            builder.edge(build_node, cid, "DESCRIBES")
            if ns != "base":
                builder.edge(cid, builder.ids[("base", "configuration")], "EXTENDS")
    for ns, path in scope:
        row = db.execute(
            "SELECT sha,category,status,size FROM inc_files WHERE ns=? AND path=?",
            (ns, path),
        ).fetchone()
        if row:
            builder.current_file = (ns, path)
            source = builder.node(
                ns,
                "source/" + path,
                "SourceFile",
                path,
                dict(zip(("sha256", "category", "status", "size"), row)),
                {"path": path, "sha256": row[0]},
            )
            builder.ids[(ns, "source:" + path)] = source
            builder.edge(build_node, source, "HAS_SOURCE")
    builder.metadata_pass()
    builder.content_pass()
    for ns, path in scope:
        if path != "Configuration.xml" or (ns, path) in deleted:
            continue
        row = db.execute(
            "SELECT sha,data FROM inc_files WHERE ns=? AND path=?", (ns, path)
        ).fetchone()
        if row and row[1]:
            record = next(
                r
                for r in json.loads(gzip.decompress(row[1]))["records"]
                if r["kind"] == "Configuration"
            )
            db.execute(
                "UPDATE nodes SET name=?,sha=? WHERE kind='Configuration' AND ns=?",
                (record["name"], row[0], ns),
            )
    tick("facts")
    defined = {n for values in builder.new_nodes.values() for n in values}
    for mid, m in builder.modules.items():
        if mid not in defined:
            continue
        store_module(db, (mid, m["owner"], m["owner_id"], m["type"], m["ns"]))
    current_defs = set()
    for ns, path, data in builder.records(exclude={"dumpinfo"}):
        for r in data["records"]:
            if r["kind"] != "BSLRoutine":
                continue
            rid = builder.ids[(ns, r["id"])]
            mid = builder.ids[(ns, r["properties"]["module_id"])]
            m = builder.modules[mid]
            p = r["properties"]
            global_ = (
                scalar(
                    builder.metadata.get(m["owner_id"], {})
                    .get("properties", {})
                    .get("Global", "false")
                )
                == "true"
            )
            small = {
                k: p[k]
                for k in ("parameters", "export", "directives", "local_names")
                if k in p
            }
            store_definition(
                db,
                (
                    rid,
                    mid,
                    m["owner"],
                    ns,
                    r["name"],
                    json_text(small),
                    m["type"],
                    int(global_),
                ),
            )
            current_defs.add(rid)
    new_defs = {}
    for nid in current_defs:
        row = db.execute(
            "SELECT id,module,owner,ns,name,props,type,global_ FROM inc_defs WHERE id=?",
            (nid,),
        ).fetchone()
        if row:
            new_defs[row[0]] = row[1:]
    names = set()
    for rid in old_defs.keys() | new_defs.keys():
        a, b = old_defs.get(rid), new_defs.get(rid)

        def signature(row):
            if row is None:
                return None
            row = list(row)
            p = json.loads(row[4])
            p.pop("local_names", None)
            row[4] = json_text(p)
            return row

        if signature(a) != signature(b):
            if a:
                names.add((a[2], "call", a[3].casefold()))
            if b:
                names.add((b[2], "call", b[3].casefold()))
            for entry in (a, b):
                if entry:
                    # Forms and event subscriptions reference routine names without
                    # a CALL_CANDIDATE; recheck them after signature changes too.
                    names.add((entry[2], "name", entry[3].casefold()))
                    names.add(
                        (
                            entry[2],
                            "name",
                            normalize_name(entry[1] + "." + entry[3]).casefold(),
                        )
                    )
    new_aliases = set()
    for nid in defined:
        new_aliases.update(
            db.execute(
                "SELECT ns,name,node_id FROM inc_aliases WHERE node_id=?", (nid,)
            )
        )
    names |= {(ns, "name", name) for ns, name, _ in old_aliases ^ new_aliases}
    affected = set(scope)
    for ns, kind, name in names:
        affected.update(
            db.execute(
                "SELECT ns,path FROM inc_terms WHERE ns=? AND kind=? AND term=?",
                (ns, kind, name),
            )
        )
    removed = {
        nid
        for nid in old_nodes
        if not db.execute(
            "SELECT 1 FROM inc_bindings WHERE node_id=? LIMIT 1", (nid,)
        ).fetchone()
    }
    for nid in removed:
        affected.update(
            db.execute(
                "SELECT ns,path FROM inc_edge_files WHERE edge_id IN (SELECT id FROM edges WHERE target=?)",
                (nid,),
            )
        )
        db.execute("DELETE FROM edges WHERE source=? OR target=?", (nid, nid))
        db.execute("DELETE FROM nodes WHERE id=?", (nid,))
        db.execute("DELETE FROM analysis WHERE node_id=?", (nid,))
        builder.kinds.pop(nid, None)
    for ns, path in deleted:
        row = db.execute(
            "SELECT id FROM nodes WHERE ns=? AND path=? AND kind='SourceFile'",
            (ns, path),
        ).fetchone()
        if row:
            db.execute("DELETE FROM edges WHERE source=? OR target=?", (row[0], row[0]))
            db.execute("DELETE FROM nodes WHERE id=?", (row[0],))
    while True:
        extra = set()
        for ns, path in affected:
            extra.update(
                db.execute(
                    "SELECT DISTINCT b.ns,b.path FROM inc_bindings a JOIN inc_bindings b ON a.node_id=b.node_id WHERE a.ns=? AND a.path=?",
                    (ns, path),
                )
            )
        if extra <= affected:
            break
        affected |= extra
    _delete_file_edges(db, affected - scope)
    tick("affected_references")
    for ns, path in affected:
        db.execute("DELETE FROM inc_failures WHERE ns=? AND path=?", (ns, path))
    builder.scope = affected
    builder.link_pass()
    tick("relink")
    analyzed = set()
    for ns, path in affected:
        row = db.execute(
            "SELECT data FROM inc_files WHERE ns=? AND path=?", (ns, path)
        ).fetchone()
        if not row or not row[0]:
            continue
        data = json.loads(gzip.decompress(row[0]))
        db.execute("DELETE FROM inc_terms WHERE ns=? AND path=?", (ns, path))
        db.executemany(
            "INSERT OR IGNORE INTO inc_terms VALUES (?,?,?,?)",
            ((ns, path, k, t) for k, t in _terms(data)),
        )
        analyzed.update(
            r[0]
            for r in db.execute(
                "SELECT node_id FROM inc_bindings WHERE ns=? AND path=?", (ns, path)
            )
        )
    for nid in analyzed:
        counts = db.execute(
            "SELECT sum(excluded=0),sum(excluded=0 AND kind='CALL_CANDIDATE'),sum(excluded=1) FROM inc_failures WHERE node_id=?",
            (nid,),
        ).fetchone()
        refs, calls, excluded = (v or 0 for v in counts)
        db.execute(
            "INSERT OR REPLACE INTO analysis VALUES (?,?,?,?,?)",
            (nid, refs, calls, excluded, "partial" if refs else "static_only"),
        )
    for ns in deltas:
        version_files(db, ns, [p for n, p in scope if n == ns])
    for ns, path in deleted:
        db.execute("DELETE FROM inc_file_versions WHERE ns=? AND path=?", (ns, path))
    tick("analysis_versions")
    dangling = db.execute(
        "SELECT count(*) FROM touched_edges t JOIN edges e ON e.id=t.id LEFT JOIN nodes s ON s.id=e.source LEFT JOIN nodes d ON d.id=e.target WHERE s.id IS NULL OR d.id IS NULL"
    ).fetchone()[0]
    if dangling:
        raise ValueError("Incremental update introduced dangling edges")
    changed_nodes = [r[0] for r in db.execute("SELECT id FROM touched_nodes")]
    changed_edges = [r[0] for r in db.execute("SELECT id FROM touched_edges")]
    result = {
        "unchanged": False,
        "parsed_files": parsed,
        "relinked_files": len(affected),
        "affected_files": sorted(affected),
        "removed_nodes": len(removed),
        "touched_nodes": changed_nodes,
        "touched_edges": changed_edges,
        "analyzed_nodes": sorted(analyzed),
        "seconds": round(time.perf_counter() - started, 3),
        "timings": stages,
    }
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    return result


def update_documents(graph, corpus, previous_graph, changed):
    """Regenerate affected documents and parent cards; preserve existing doc IDs."""
    from .configuration_corpus import (
        METADATA_KINDS,
        CONTENT_KINDS,
        FIELD_KINDS,
        metadata_text,
    )
    from .platform_reference import fragments

    graph, corpus, previous_graph = map(Path, (graph, corpus, previous_graph))
    gs = json.loads((graph / "summary.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(graph / "staging.sqlite", uri=True)
    old = sqlite3.connect(
        (previous_graph / "staging.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    ids = set(changed["touched_nodes"]) | set(changed["analyzed_nodes"])
    relations = (
        "HAS_ATTRIBUTE",
        "HAS_DIMENSION",
        "HAS_RESOURCE",
        "HAS_TABULAR_PART",
        "CONTAINS",
        "HAS_FIELD",
        "HAS_PARAMETER",
        "HAS_DATASET",
    )
    for _ in range(3):
        parents = set()
        for conn in (db, old):
            for nid in ids:
                parents.update(
                    r[0]
                    for r in conn.execute(
                        "SELECT source FROM edges WHERE target=? AND kind IN ("
                        + ",".join("?" * len(relations))
                        + ")",
                        (nid, *relations),
                    )
                )
        if parents <= ids:
            break
        ids |= parents
    out = sqlite3.connect(corpus / "corpus.sqlite", uri=True)
    touched = []
    deleted = []
    text_changed = []
    for nid in sorted(ids):
        prior = out.execute(
            "SELECT id,text,source_json,analysis_json FROM documents WHERE source_node_id=?",
            (nid,),
        ).fetchone()
        row = db.execute(
            "SELECT " + NODE_COLUMNS + " FROM nodes WHERE id=?", (nid,)
        ).fetchone()
        if not row or row[2] not in METADATA_KINDS | CONTENT_KINDS | {
            "DataCompositionSchema"
        }:
            if prior:
                out.execute("DELETE FROM fragments WHERE document_id=?", (prior[0],))
                out.execute("DELETE FROM documents WHERE id=?", (prior[0],))
                deleted.append(prior[0])
            continue
        (
            _,
            logical,
            kind,
            labels,
            name,
            qn,
            canonical,
            ns,
            raw,
            body,
            path,
            sha,
            left,
            right,
            xpath,
        ) = row
        p = json.loads(raw)
        owner = p.get("owner_name") or p.get("full_name") or qname(path)
        children = defaultdict(list)
        if kind not in {
            "BSLRoutine",
            "BSLModuleText",
            "Query",
            "Help",
            "Aggregate",
            "CalculatedField",
        }:
            frontier = [nid]
            for _ in range(2):
                following = []
                for parent in frontier:
                    rows = db.execute(
                        "SELECT DISTINCT n.id,n.kind,n.name,n.props FROM edges e JOIN nodes n ON n.id=e.target WHERE e.source=? AND e.kind IN ("
                        + ",".join("?" * len(relations))
                        + ") ORDER BY n.rowid",
                        (parent, *relations),
                    )
                    for cid, ck, cn, cp in rows:
                        if ck in FIELD_KINDS:
                            children[parent].append((cid, ck, cn, json.loads(cp)))
                            following.append(cid)
                frontier = following
        if kind == "BSLRoutine":
            text = (
                "\n".join(
                    f"{k}: {v}" for k, v in p.get("documentation", {}).items() if v
                )
                + "\n\n"
                if any(p.get("documentation", {}).values())
                else ""
            ) + body
        elif kind in {"BSLModuleText", "Query", "Help"}:
            text = body
        elif kind in {"Aggregate", "CalculatedField"}:
            text = f"Формула: {name}\n" + str(p.get("expression", ""))
        else:
            text = metadata_text(kind, name, p, nid, children)
        if not text.strip():
            continue
        analysis = db.execute(
            "SELECT refs,calls,status FROM analysis WHERE node_id=?", (nid,)
        ).fetchone() or (0, 0, "unknown")
        evidence = {
            "graph_build_id": gs["build_id"],
            "node_id": nid,
            "logical_id": logical,
            "source_path": path,
            "source_sha256": sha,
            "line_start": left,
            "line_end": right,
            "xml_path": xpath,
        }
        status = {
            "status": analysis[2],
            "unresolved_references": analysis[0],
            "unresolved_calls": analysis[1],
        }
        did = prior[0] if prior else "configuration/stable/" + nid
        out.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?)",
            (did, nid, kind, name, text, json_text(evidence), json_text(status)),
        )
        touched.append(did)
        header = f"Конфигурация 1С. Объект: {owner}. Вид: {kind}. Элемент: {name}."
        old_header = out.execute(
            "SELECT embedding_input FROM fragments WHERE document_id=? ORDER BY start LIMIT 1",
            (did,),
        ).fetchone()
        if (
            not prior
            or prior[1] != text
            or old_header
            and old_header[0].split("\n\n", 1)[0] != header
        ):
            text_changed.append(did)
            out.execute("DELETE FROM fragments WHERE document_id=?", (did,))
            for i, (start, end, value) in enumerate(fragments(text)):
                inp = header + "\n\n" + value
                out.execute(
                    "INSERT INTO fragments VALUES (?,?,?,?,?,?)",
                    (
                        did + f"/fragment/{i}",
                        did,
                        start,
                        end,
                        digest(inp.encode()),
                        inp,
                    ),
                )
    out.commit()
    out.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    summary = json.loads((corpus / "summary.json").read_text(encoding="utf-8"))
    summary.update(
        graph_build_id=gs["build_id"],
        graph_directory=str(graph),
        documents=out.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        fragments=out.execute("SELECT COUNT(*) FROM fragments").fetchone()[0],
    )
    (corpus / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    out.close()
    db.close()
    old.close()
    return {
        "documents": touched,
        "deleted_documents": deleted,
        "text_changed": text_changed,
    }


def update_index(
    index, corpus, old_corpus, graph, documents, embeddings, allow_api=True
):
    """Patch exact/FTS/chunk mappings and append vector rows to a COW NPY file."""
    import ast, struct
    import numpy as np
    from .configuration_corpus import caption
    from .search_common import identifier, expand_identifiers
    from .voyage import MODEL, DIMENSIONS
    from .query_embeddings import QueryEncoder
    from .embedding_readiness import DOCUMENT_PREFIX, pack_batches
    from tokenizers import Tokenizer

    index, corpus, old_corpus, graph = map(Path, (index, corpus, old_corpus, graph))
    embeddings = Path(embeddings) if embeddings else None
    m = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    text_only = not m.get("vector_enabled", True)
    db = sqlite3.connect(index / "index.sqlite", uri=True)
    src = sqlite3.connect(corpus / "corpus.sqlite", uri=True)
    old = sqlite3.connect(
        (old_corpus / "corpus.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    g = sqlite3.connect(graph / "staging.sqlite", uri=True)
    pool = (
        sqlite3.connect(embeddings / "vectors.sqlite", uri=True)
        if embeddings
        else sqlite3.connect(":memory:", uri=True)
    )
    if text_only:
        pool.execute(
            "CREATE TABLE vectors(job_key PRIMARY KEY,vector,origin,attempt_id)"
        )
    pending = {}
    existing_matrix = None
    for did in [] if text_only else documents["text_changed"]:
        for fid, sha, text in src.execute(
            "SELECT id,input_sha256,embedding_input FROM fragments WHERE document_id=? ORDER BY start",
            (did,),
        ):
            key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
            if not pool.execute(
                "SELECT 1 FROM vectors WHERE job_key=?", (key,)
            ).fetchone():
                previous_vector = db.execute(
                    "SELECT id FROM vectors WHERE job_key=?", (key,)
                ).fetchone()
                if previous_vector:
                    if existing_matrix is None:
                        existing_matrix = np.load(
                            index / "vectors.npy", mmap_mode="r", allow_pickle=False
                        )
                    vector = np.asarray(
                        existing_matrix[previous_vector[0]], dtype=np.float32
                    )
                    if (
                        vector.shape != (DIMENSIONS,)
                        or not np.isfinite(vector).all()
                        or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4)
                    ):
                        raise ValueError("Historical vector invalid")
                    pool.execute(
                        "INSERT INTO vectors VALUES (?,?,?,NULL)",
                        (key, vector.tobytes(), "previous_index"),
                    )
                    pool.commit()
                else:
                    pending[key] = text
    used = 0
    encoder = None
    try:
        if pending:
            if not allow_api:
                raise ValueError("New vectors required; API disabled for this run")
            ready = json.loads(Path(m["ready_manifest"]).read_text(encoding="utf-8"))
            tokenizer = Tokenizer.from_file(
                str(Path(ready["tokenizer"]["directory"]) / "tokenizer.json")
            )
            tokenizer.no_truncation()
            rows = [
                (k, t, len(tokenizer.encode(DOCUMENT_PREFIX + t).ids))
                for k, t in pending.items()
            ]
            encoder = QueryEncoder(index)
            reserve = sum(__import__("math").ceil(n * 1.1) + 32 for _, _, n in rows)
            if reserve > encoder.remaining():
                raise ValueError(
                    "Delta does not fit the remaining free-only token budget"
                )
            for keys, tokens, _ in pack_batches(
                (k, n, len(t.encode())) for k, t, n in rows
            ):
                vectors, usage = encoder.documents([pending[k] for k in keys], tokens)
                used += usage["api_tokens"]
                pool.executemany(
                    "INSERT OR IGNORE INTO vectors VALUES (?,?,?,NULL)",
                    (
                        (k, v.astype(np.float32).tobytes(), "incremental")
                        for k, v in zip(keys, vectors)
                    ),
                )
                pool.commit()
        appended = []
        count = db.execute("SELECT COALESCE(MAX(id),-1)+1 FROM vectors").fetchone()[0]
        for did in set(documents["documents"]) | set(documents["deleted_documents"]):
            previous = db.execute(
                "SELECT id,title,owner,kind FROM documents WHERE original_id=?", (did,)
            ).fetchone()
            if previous:
                for cid, fid in db.execute(
                    "SELECT id,original_id FROM chunks WHERE document_id=?",
                    (previous[0],),
                ).fetchall():
                    value = old.execute(
                        "SELECT embedding_input FROM fragments WHERE id=?", (fid,)
                    ).fetchone()
                    if not value:
                        raise ValueError("Old FTS fragment is missing")
                    body = value[0].split("\n\n", 1)[-1]
                    db.execute(
                        "INSERT INTO lexical(lexical,rowid,title,context,body) VALUES ('delete',?,?,?,?)",
                        (
                            cid,
                            expand_identifiers(previous[1]),
                            expand_identifiers(previous[2] + " " + previous[3]),
                            expand_identifiers(body),
                        ),
                    )
                db.execute("DELETE FROM aliases WHERE document_id=?", (previous[0],))
                db.execute("DELETE FROM chunks WHERE document_id=?", (previous[0],))
                db.execute("DELETE FROM documents WHERE id=?", (previous[0],))
            row = src.execute(
                "SELECT source_node_id,kind,name,source_json,analysis_json FROM documents WHERE id=?",
                (did,),
            ).fetchone()
            if not row:
                continue
            nid, kind, name, evidence, analysis = row
            raw, canonical, path = g.execute(
                "SELECT props,canonical,path FROM nodes WHERE id=?", (nid,)
            ).fetchone()
            p = json.loads(raw)
            owner = p.get("owner_name") or p.get("full_name") or qname(path)
            full = canonical or owner + "." + name
            title = name + (
                " — " + caption(p) if caption(p) and caption(p) != name else ""
            )
            numeric = (
                previous[0]
                if previous
                else db.execute(
                    "SELECT COALESCE(MAX(id),0)+1 FROM documents"
                ).fetchone()[0]
            )
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    numeric,
                    did,
                    "configuration",
                    nid,
                    kind,
                    name,
                    title,
                    owner,
                    identifier(owner),
                    full,
                    evidence,
                    analysis,
                ),
            )
            aliases = {
                identifier(v)
                for v in (name, caption(p), full, owner + "." + name, path)
                if v
            }
            db.executemany(
                "INSERT OR IGNORE INTO aliases VALUES (?,?)",
                ((a, numeric) for a in aliases),
            )
            for fid, left, right, sha, text in src.execute(
                "SELECT id,start,end,input_sha256,embedding_input FROM fragments WHERE document_id=? ORDER BY start",
                (did,),
            ):
                key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
                vrow = db.execute(
                    "SELECT id FROM vectors WHERE job_key=?", (key,)
                ).fetchone()
                if text_only:
                    vid = -1
                elif vrow:
                    vid = vrow[0]
                else:
                    value = pool.execute(
                        "SELECT vector FROM vectors WHERE job_key=?", (key,)
                    ).fetchone()
                    if not value:
                        raise ValueError("Required vector missing")
                    vid = count
                    count += 1
                    appended.append(value[0])
                    db.execute("INSERT INTO vectors VALUES (?,?)", (vid, key))
                cid = db.execute(
                    "INSERT INTO chunks(original_id,document_id,vector_id,start,end,input_sha) VALUES (?,?,?,?,?,?)",
                    (fid, numeric, vid, left, right, sha),
                ).lastrowid
                db.execute(
                    "INSERT INTO lexical(rowid,title,context,body) VALUES (?,?,?,?)",
                    (
                        cid,
                        expand_identifiers(title),
                        expand_identifiers(owner + " " + kind),
                        expand_identifiers(text.split("\n\n", 1)[-1]),
                    ),
                )
        if appended:
            file = index / "vectors.npy"
            with file.open("r+b") as stream:
                if stream.read(6) != b"\x93NUMPY":
                    raise ValueError("Invalid NPY matrix")
                version = stream.read(2)
                width = 2 if version == b"\x01\x00" else 4
                length = struct.unpack(
                    "<H" if width == 2 else "<I", stream.read(width)
                )[0]
                header_at = stream.tell()
                header = ast.literal_eval(stream.read(length).decode("latin1").strip())
                header["shape"] = (count, DIMENSIONS)
                encoded = repr(header).encode("latin1")
                if len(encoded) + 1 > length:
                    raise ValueError("NPY header requires explicit compaction")
                stream.seek(header_at)
                stream.write(encoded + b" " * (length - len(encoded) - 1) + b"\n")
                stream.seek(0, 2)
                for blob in appended:
                    stream.write(blob)
                stream.flush()
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        m.update(
            unique_vectors=count,
            documents=db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            graph=str(graph),
            identity="persistent",
            corpora={**m["corpora"], "configuration": str(corpus)},
        )
        if appended:
            m["vectors_sha256"] = file_hash(index / "vectors.npy")
        m["fragments"] = {
            r[0]: r[1]
            for r in db.execute(
                "SELECT d.corpus,COUNT(*) FROM chunks c JOIN documents d ON d.id=c.document_id GROUP BY d.corpus"
            )
        }
        (index / "manifest.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "new_vectors": len(pending),
            "api_tokens": used,
            "appended_rows": len(appended),
            "updated_documents": len(documents["documents"]),
            "removed_documents": len(documents["deleted_documents"]),
        }
    finally:
        if existing_matrix is not None:
            existing_matrix._mmap.close()
        if encoder:
            encoder.close()
        for connection in (db, src, old, g, pool):
            connection.close()


def graph_changes(previous, graph, changed):
    old = sqlite3.connect(
        (Path(previous) / "staging.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    new = sqlite3.connect(Path(graph) / "staging.sqlite", uri=True)
    result = {
        "nodes_before": [],
        "nodes_after": [],
        "edges_before": [],
        "edges_after": [],
    }
    for nid in set(changed["touched_nodes"]) | set(changed["analyzed_nodes"]):
        a = old.execute(
            "SELECT " + NODE_COLUMNS + " FROM nodes WHERE id=?", (nid,)
        ).fetchone()
        b = new.execute(
            "SELECT " + NODE_COLUMNS + " FROM nodes WHERE id=?", (nid,)
        ).fetchone()
        aa = old.execute(
            "SELECT refs,calls,excluded,status FROM analysis WHERE node_id=?", (nid,)
        ).fetchone()
        ba = new.execute(
            "SELECT refs,calls,excluded,status FROM analysis WHERE node_id=?", (nid,)
        ).fetchone()
        if a != b or aa != ba:
            if a:
                result["nodes_before"].append({"row": a, "analysis": aa})
            if b:
                result["nodes_after"].append({"row": b, "analysis": ba})
    for eid in changed["touched_edges"]:
        a = old.execute(
            "SELECT " + EDGE_COLUMNS + " FROM edges WHERE id=?", (eid,)
        ).fetchone()
        b = new.execute(
            "SELECT " + EDGE_COLUMNS + " FROM edges WHERE id=?", (eid,)
        ).fetchone()
        if a != b:
            if a:
                result["edges_before"].append(a)
            if b:
                result["edges_after"].append(b)
    old.close()
    new.close()
    return result


def _node_properties(item):
    row = item["row"]
    keys = (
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
    props = dict(zip(keys, row))
    props.pop("labels")
    a = item["analysis"] or (0, 0, 0, "unknown")
    props.update(
        unresolved_reference_count=a[0],
        unresolved_call_count=a[1],
        excluded_reference_count=a[2],
        analysis_status=a[3],
    )
    return props


def neo_patch(patch, expected, target, inverse=False, tx_opened=None):
    """Validate every batch inside an explicit Neo4j transaction before commit."""
    import base64
    from urllib.request import Request, urlopen

    auth = (
        settings.neo4j_credentials()
        .read_text(encoding="utf-8")
        .strip()
        .replace("/", ":", 1)
    )
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Basic " + base64.b64encode(auth.encode()).decode(),
    }

    def request(route, statements=(), method="POST"):
        req = Request(
            settings.neo4j_url() + "/db/" + settings.neo4j_database() + "/tx" + route,
            data=json.dumps({"statements": list(statements)}).encode()
            if method == "POST"
            else None,
            headers=headers,
            method=method,
        )
        with urlopen(req, timeout=120) as response:
            value = json.load(response)
        if value.get("errors"):
            raise ValueError("Neo4j patch rejected: " + value["errors"][0]["code"])
        return value

    def stmt(q, p=None):
        return {"statement": q, "parameters": p or {}}

    opened = request(
        "",
        [
            stmt(
                "MATCH (p:Project) WHERE p.active_build_id=$old RETURN count(p)",
                {"old": expected},
            )
        ],
    )
    tid = re.search(r"/tx/(\d+)/commit$", opened["commit"])[1]
    route = "/" + tid
    try:
        if opened["results"][0]["data"][0]["row"][0] != 1:
            raise ValueError("Neo4j revision differs from the prepared parent")
        if tx_opened:
            tx_opened(tid)
        before = patch["nodes_after" if inverse else "nodes_before"]
        after = patch["nodes_before" if inverse else "nodes_after"]
        edges_old = patch["edges_after" if inverse else "edges_before"]
        edges_new = patch["edges_before" if inverse else "edges_after"]

        def run(q, rows):
            if not rows:
                return
            result = request(route, [stmt(q, {"rows": rows})])["results"][0]
            if result["data"][0]["row"][0] != len(rows):
                raise ValueError(
                    "Neo4j patch batch did not match all expected elements"
                )

        groups = defaultdict(list)
        for eid, source, dest, kind, confidence, evidence in edges_old:
            groups[kind].append({"id": eid, "source": source})
        for kind, rows in groups.items():
            if not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", kind):
                raise ValueError("Invalid relationship kind")
            run(
                f"UNWIND $rows AS row MATCH (s:GraphNode {{id:row.source}})-[r:{kind} {{id:row.id}}]->() DELETE r RETURN count(*)",
                rows,
            )
        final_ids = {v["row"][0] for v in after}
        run(
            "UNWIND $rows AS row MATCH (n:GraphNode {id:row.id}) DELETE n RETURN count(*)",
            [{"id": v["row"][0]} for v in before if v["row"][0] not in final_ids],
        )
        old_labels = {v["row"][0]: set(v["row"][3].split(";")) for v in before}
        groups = defaultdict(list)
        for item in after:
            props = _node_properties(item)
            if props["kind"] == "Project":
                continue
            labels = set(item["row"][3].split(";"))
            remove = old_labels.get(props["id"], set()) - labels
            if any(
                not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", v) for v in labels | remove
            ):
                raise ValueError("Invalid node label")
            groups[(tuple(sorted(labels)), tuple(sorted(remove)))].append(props)
        for (labels, remove), rows in groups.items():
            delete = " REMOVE n:" + ":".join(remove) if remove else ""
            run(
                "UNWIND $rows AS row MERGE (n:GraphNode {id:row.id}) SET n = row SET n:"
                + ":".join(labels)
                + delete
                + " RETURN count(*)",
                rows,
            )
        groups = defaultdict(list)
        for eid, source, dest, kind, confidence, evidence in edges_new:
            groups[kind].append(
                {
                    "id": eid,
                    "source": source,
                    "target": dest,
                    "confidence": confidence,
                    "evidence_json": evidence,
                }
            )
        for kind, rows in groups.items():
            if not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", kind):
                raise ValueError("Invalid relationship kind")
            run(
                f"UNWIND $rows AS row MATCH (s:GraphNode {{id:row.source}}),(t:GraphNode {{id:row.target}}) CREATE (s)-[r:{kind} {{id:row.id,confidence:row.confidence,evidence_json:row.evidence_json}}]->(t) RETURN count(*)",
                rows,
            )
        result = request(
            route,
            [
                stmt(
                    'MATCH (p:Project),(b:Build) WHERE p.active_build_id=$old SET p.active_build_id=$new,b.name=$new,b.status="ready" RETURN count(p)',
                    {"old": expected, "new": target},
                )
            ],
        )
        if result["results"][0]["data"][0]["row"][0] != 1:
            raise ValueError("Concurrent graph publication")
        request(route + "/commit")
    except BaseException:
        try:
            request(route, method="DELETE")
        except Exception:
            pass
        raise


def publish_patch(bundle, patch, inverse=False):
    from .update import STATE, POINTER, atomic_json, current, lock
    from .search import Search

    previous = current()
    journal = STATE / "publication.json"
    candidate = Search(bundle["index"], follow_current=False)
    candidate.close()
    record = {"mode": "incremental", "old": previous, "new": bundle, "tx": None}
    with lock("readers"):
        atomic_json(journal, record)

        def opened(tid):
            record["tx"] = tid
            atomic_json(journal, record)

        try:
            neo_patch(patch, previous["build_id"], bundle["build_id"], inverse, opened)
            atomic_json(POINTER, bundle)
            journal.unlink()
        except BaseException:
            recover_patch()
            raise


def recover_patch():
    from .update import STATE, POINTER, read_json, atomic_json
    from .neo4j import query

    path = STATE / "publication.json"
    if not path.exists():
        return
    r = read_json(path)
    if r.get("mode") != "incremental":
        raise ValueError("Not an incremental publication journal")
    if r.get("tx"):
        import base64
        from urllib.request import Request, urlopen

        auth = (
            settings.neo4j_credentials()
            .read_text(encoding="utf-8")
            .strip()
            .replace("/", ":", 1)
        )
        try:
            req = Request(
                "http://127.0.0.1:17474/db/neo4j/tx/" + str(int(r["tx"])),
                headers={
                    "Authorization": "Basic " + base64.b64encode(auth.encode()).decode()
                },
                method="DELETE",
            )
            with urlopen(req, timeout=30) as response:
                response.read()
        except Exception:
            pass
    active = query("MATCH (p:Project) RETURN p.active_build_id AS id")[0]["id"]
    if active == r["new"]["build_id"]:
        atomic_json(POINTER, r["new"])
    elif active == r["old"]["build_id"]:
        atomic_json(POINTER, r["old"])
    else:
        raise ValueError("Graph revision is outside the recovery journal")
    path.unlink()


def copy_artifacts(active, slot, graph_prepared=False):
    """COW copies of mutable SQLite/NPY, hard links only for immutable reference."""
    slot = Path(slot)
    slot.mkdir(parents=True, exist_ok=True)
    for key, filename in [
        ("graph", "staging.sqlite"),
        ("configuration", "corpus.sqlite"),
        ("index", "index.sqlite"),
        ("index", "vectors.npy"),
        ("ready", "inputs.sqlite"),
    ]:
        if key == "graph" and graph_prepared:
            continue
        clone_file(Path(active[key]) / filename, slot / key / filename)
    for key in ("graph", "configuration", "index", "ready"):
        folder = slot / key
        folder.mkdir(exist_ok=True)
        for name in ("summary.json", "manifest.json", "validation.json"):
            p = Path(active[key]) / name
            if p.exists() and not (folder / name).exists():
                shutil.copy2(p, folder / name)
    if not (slot / "reference").exists():
        shutil.copytree(active["reference"], slot / "reference", copy_function=os.link)
    index = json.loads((slot / "index/manifest.json").read_text(encoding="utf-8"))
    index.update(
        graph=str(slot / "graph"),
        corpora={
            "configuration": str(slot / "configuration"),
            "reference": str(slot / "reference"),
        },
        ready_manifest=str(slot / "ready/manifest.json"),
        identity="persistent",
    )
    (slot / "index/manifest.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def update_ready(slot, documents):
    from .voyage import MODEL, DIMENSIONS
    from .embedding_readiness import DOCUMENT_PREFIX, CONTEXT_LIMIT
    from tokenizers import Tokenizer

    slot = Path(slot)
    manifest = json.loads((slot / "ready/manifest.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(slot / "ready/inputs.sqlite", uri=True)
    corpus = sqlite3.connect(slot / "configuration/corpus.sqlite", uri=True)
    tokenizer = None
    old_keys = set()
    for did in set(documents["documents"]) | set(documents["deleted_documents"]):
        old_keys.update(
            r[0]
            for r in db.execute(
                "SELECT job_key FROM inputs WHERE corpus='configuration' AND document_id=?",
                (did,),
            )
        )
        db.execute(
            "DELETE FROM inputs WHERE corpus='configuration' AND document_id=?", (did,)
        )
        info = corpus.execute(
            "SELECT source_node_id,kind FROM documents WHERE id=?", (did,)
        ).fetchone()
        if not info:
            continue
        for fid, sha, text in corpus.execute(
            "SELECT id,input_sha256,embedding_input FROM fragments WHERE document_id=?",
            (did,),
        ):
            key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
            if not db.execute("SELECT 1 FROM jobs WHERE job_key=?", (key,)).fetchone():
                if manifest.get("text_only"):
                    raw = n = None
                else:
                    if tokenizer is None:
                        tokenizer = Tokenizer.from_file(
                            str(
                                Path(manifest["tokenizer"]["directory"])
                                / "tokenizer.json"
                            )
                        )
                        tokenizer.no_truncation()
                    raw = len(tokenizer.encode(text).ids)
                    n = len(tokenizer.encode(DOCUMENT_PREFIX + text).ids)
                    if n > CONTEXT_LIMIT:
                        raise ValueError(
                            "Incremental fragment exceeds embedding context"
                        )
                db.execute(
                    "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,NULL)",
                    (key, sha, "configuration", fid, raw, n, len(text.encode()), 1),
                )
            db.execute(
                "INSERT INTO inputs VALUES (?,?,?,?,?,?)",
                ("configuration", fid, did, info[0], info[1], key),
            )
    for key in old_keys:
        db.execute(
            "DELETE FROM jobs WHERE job_key=? AND NOT EXISTS(SELECT 1 FROM inputs WHERE job_key=?)",
            (key, key),
        )
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    counts = db.execute(
        "SELECT count(*),sum(raw_tokens),sum(document_tokens) FROM jobs"
    ).fetchone()
    db.close()
    corpus.close()
    gs = json.loads((slot / "graph/summary.json").read_text(encoding="utf-8"))
    manifest["graph"].update(
        directory=str(slot / "graph"),
        build_id=gs["build_id"],
        nodes=gs["nodes"],
        relationships=gs["relationships"],
    )
    for key in ("configuration", "reference"):
        manifest["corpora"][key]["directory"] = str(slot / key)
    manifest["jobs"].update(
        unique_inputs=counts[0],
        raw_tokens=counts[1],
        tokens_with_document_prefix=counts[2],
        new_raw_tokens=0,
        reusable_cached_vectors=counts[0],
        batches=0,
    )
    manifest["input_registry_sha256"] = file_hash(slot / "ready/inputs.sqlite")
    manifest["incremental_format"] = FORMAT
    (slot / "ready/manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def enable(active, slot):
    from .update import atomic_json, POINTER, lock

    slot = Path(slot)
    copy_artifacts(active, slot, graph_prepared=True)
    bundle = {
        **active,
        "slot": slot.name,
        "generation": uuid.uuid4().hex,
        "incremental_format": FORMAT,
        **{
            k: str(slot / k)
            for k in ("graph", "configuration", "index", "reference", "ready")
        },
        "parsed": {},
        "previous": {k: v for k, v in active.items() if k != "previous"},
    }
    gs = json.loads((slot / "graph/summary.json").read_text(encoding="utf-8"))
    gs["incremental_format"] = FORMAT
    (slot / "graph/summary.json").write_text(
        json.dumps(gs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    update_ready(slot, {"documents": [], "deleted_documents": []})
    with lock("readers"):
        atomic_json(POINTER, bundle)
    return bundle


def run_delta(
    active,
    deltas,
    allow_api=True,
    slot=None,
    removed_files=None,
    publish=True,
    source_marker=None,
):
    from .update import STATE, atomic_json, prune_vectors, prune_legacy, mark

    started = time.perf_counter()
    occupied = {active.get("slot"), active.get("previous", {}).get("slot")}
    slot = (
        Path(slot)
        if slot
        else STATE / next(s for s in ("a", "b", "c") if s not in occupied)
    )
    if slot.exists():
        shutil.rmtree(slot)
    request = delta_request(active, deltas, removed_files, source_marker)
    atomic_json(STATE / "pending.json", request)
    mark("graph-delta")
    copy_artifacts(active, slot)
    timings = {}
    t = time.perf_counter()
    changes = apply_graph_patch(slot / "graph", deltas, removed_files)
    timings["graph"] = round(time.perf_counter() - t, 3)
    if changes["unchanged"]:
        shutil.rmtree(slot)
        (STATE / "pending.json").unlink(missing_ok=True)
        return {
            "success": True,
            "unchanged": True,
            "seconds": round(time.perf_counter() - started, 3),
        }
    gs = json.loads((slot / "graph/summary.json").read_text(encoding="utf-8"))
    build = digest(
        json_text(
            [
                active["build_id"],
                [
                    (
                        ns,
                        sorted(
                            (p.relative_to(Path(d)).as_posix(), file_hash(p))
                            for p in Path(d).rglob("*")
                            if p.is_file()
                        ),
                    )
                    for ns, d in sorted(deltas.items())
                ],
                sorted(removed_files or []),
            ]
        ).encode()
    )[:20]
    db = sqlite3.connect(slot / "graph/staging.sqlite", uri=True)
    bid = db.execute("SELECT id FROM nodes WHERE kind='Build'").fetchone()[0]
    db.execute("UPDATE nodes SET name=? WHERE id=?", (build, bid))
    db.commit()
    gs.update(
        build_id=build,
        nodes=db.execute("SELECT count(*) FROM nodes").fetchone()[0],
        relationships=db.execute("SELECT count(*) FROM edges").fetchone()[0],
        incremental_format=FORMAT,
    )
    previous_inputs = {i["namespace"]: i for i in gs["inputs"]}
    gs["inputs"] = []
    for ns, raw, sha in db.execute(
        "SELECT ns,props,sha FROM nodes WHERE kind='Configuration' ORDER BY ns"
    ):
        props = json.loads(raw)
        identity = {
            k: scalar(props.get(k, ""))
            for k in ("uuid", "Name", "Version", "Vendor", "CompatibilityMode")
        }
        identity["sha256"] = sha
        coverage = {
            f"{c}:{s}": n
            for c, s, n in db.execute(
                "SELECT category,status,count(*) FROM inc_files WHERE ns=? GROUP BY category,status",
                (ns,),
            )
        }
        gs["inputs"].append(
            {
                **previous_inputs.get(ns, {}),
                "namespace": ns,
                "directory": str(slot / "graph"),
                "source_store": "staging.sqlite#inc_files",
                "configuration": identity,
                "coverage": coverage,
            }
        )
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    changes["touched_nodes"].append(bid)
    (slot / "graph/summary.json").write_text(
        json.dumps(gs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    mark("documents-delta")
    t = time.perf_counter()
    docs = update_documents(
        slot / "graph", slot / "configuration", active["graph"], changes
    )
    timings["documents"] = round(time.perf_counter() - t, 3)
    mark("search-embeddings-delta")
    t = time.perf_counter()
    vectors = update_index(
        slot / "index",
        slot / "configuration",
        active["configuration"],
        slot / "graph",
        docs,
        active["embeddings"],
        allow_api,
    )
    update_ready(slot, docs)
    timings["index_vectors"] = round(time.perf_counter() - t, 3)
    patch = graph_changes(active["graph"], slot / "graph", changes)
    patch.update(parent_build=active["build_id"], build_id=build)
    patch_path = slot / "graph/patch.json.gz"
    with gzip.open(patch_path, "wt", encoding="utf-8") as f:
        json.dump(patch, f, ensure_ascii=False)
    bundle = {
        **active,
        "slot": slot.name,
        "generation": uuid.uuid4().hex,
        "build_id": build,
        "parsed": {},
        "incremental_format": FORMAT,
        "patch": str(patch_path),
        **{
            k: str(slot / k)
            for k in ("graph", "configuration", "index", "reference", "ready")
        },
        "previous": {k: v for k, v in active.items() if k != "previous"},
    }
    bundle["source_marker"] = source_marker
    if delta_request(active, deltas, removed_files, source_marker) != request:
        raise ValueError(
            "Delta sources or processing code changed during update; publication blocked"
        )
    if publish:
        mark("publishing-delta")
        t = time.perf_counter()
        publish_patch(bundle, patch)
        timings["publication"] = round(time.perf_counter() - t, 3)
        retained = {bundle["slot"], bundle["previous"].get("slot")}
        for name in ("a", "b", "c"):
            p = STATE / name
            if p.exists() and name not in retained:
                shutil.rmtree(p)
        prune_vectors(bundle)
        prune_legacy(bundle)
    result = {
        "success": True,
        "build_id": build,
        "seconds": round(time.perf_counter() - started, 3),
        "timings_seconds": timings,
        "graph": {
            k: v
            for k, v in changes.items()
            if k not in ("touched_nodes", "touched_edges", "analyzed_nodes")
        },
        "documents": docs,
        "vectors": vectors,
        "neo4j_patch": {
            k: len(patch[k])
            for k in ("nodes_before", "nodes_after", "edges_before", "edges_after")
        },
        "bundle": bundle,
    }
    atomic_json(slot / "result.json", result)
    (STATE / "pending.json").unlink(missing_ok=True)
    return result


def delta_request(active, deltas, removed_files=None, source_marker=None):
    """Freeze small payloads and processing code, rather than trusting mutable paths."""
    from .update import fingerprint

    if any(not Path(p).is_dir() for p in deltas.values()):
        raise ValueError("Delta directory is missing")
    return {
        "mode": "incremental",
        "deltas": {ns: str(Path(p).resolve()) for ns, p in deltas.items()},
        "removed_files": [list(r) for r in removed_files or []],
        "parent_build": active["build_id"],
        "source_marker": source_marker,
        "producer": digest((fingerprint() + file_hash(Path(__file__))).encode()),
        "source_fingerprints": {
            ns: digest(
                json_text(
                    sorted(
                        (p.relative_to(Path(directory)).as_posix(), file_hash(p))
                        for p in Path(directory).rglob("*")
                        if p.is_file()
                    )
                ).encode()
            )
            for ns, directory in deltas.items()
        },
    }


def finish_committed_delta(active):
    """Finish cleanup if a process stopped after publishing but before returning."""
    from .update import STATE, read_json, prune_vectors, prune_legacy, cleanup_export

    pending = STATE / "pending.json"
    if not pending.exists():
        return False
    request = read_json(pending)
    if request.get("mode") != "incremental" or request["parent_build"] != active.get(
        "previous", {}
    ).get("build_id"):
        return False
    for name in ("a", "b", "c"):
        path = STATE / name
        if path.exists() and name not in {
            active["slot"],
            active.get("previous", {}).get("slot"),
        }:
            shutil.rmtree(path)
    prune_vectors(active)
    prune_legacy(active)
    pending.unlink()
    cleanup_export()
    return True


def auto_update(active, database=None):
    """Export native deltas against retained native version manifests."""
    from .update import (
        STATE,
        export_source,
        atomic_json,
        POINTER,
        cleanup_export,
        mark,
        run_ibcmd,
    )
    from .live_server import owned_pid

    baseline = STATE / "baselines"
    if baseline.exists():
        shutil.rmtree(baseline)
    baseline.mkdir()
    db = sqlite3.connect(
        (Path(active["graph"]) / "staging.sqlite").resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    paths = {}
    for ns, blob in db.execute(
        "SELECT ns,data FROM inc_files WHERE category='dumpinfo'"
    ):
        path = baseline / (ns + ".xml")
        dump_manifest(
            json.loads(gzip.decompress(blob))["records"][0]["properties"]["entries"],
            path,
        )
        paths[ns] = path
    output = STATE / "export"
    if output.exists():
        raise ValueError(
            "Previous export is pending; recover or remove it before a fresh update"
        )
    started = time.perf_counter()
    success = False
    try:
        mark("exporting-delta")
        exported = export_source(
            output,
            pid=None if database else owned_pid(),
            database=database,
            baselines=paths,
            known_extensions=active.get("export_extensions"),
            retain_snapshot=True,
        )
        atomic_json(STATE / "export.json", exported)
        # Metadata renames can change native references in objects whose own UUID
        # versions did not change. Fetch only that context from the frozen source.
        for ns, directory in exported["sources"].items():
            manifest = Path(directory) / "ConfigDumpInfo.xml"
            if not manifest.exists():
                continue
            oldblob = db.execute(
                "SELECT data FROM inc_files WHERE ns=? AND category='dumpinfo'", (ns,)
            ).fetchone()
            old = (
                {
                    v["id"]: v
                    for v in json.loads(gzip.decompress(oldblob[0]))["records"][0][
                        "properties"
                    ]["entries"]
                }
                if oldblob
                else {}
            )
            new = manifest_entries(manifest)
            context = set()
            root_context = False
            for oid, entry in old.items():
                if oid not in new and entry.get("config_version") and "." not in oid:
                    root_context = True
                if (
                    oid not in new
                    or entry.get("name") == new[oid].get("name")
                    or not entry.get("config_version")
                    or "." in oid
                ):
                    continue
                context.add(new[oid]["name"])
                root_context = True
                row = db.execute(
                    "SELECT id FROM nodes WHERE logical_id=?",
                    (active["project"] + "/" + ns + "/metadata/" + oid,),
                ).fetchone()
                if row:
                    for (source_path,) in db.execute(
                        "SELECT DISTINCT s.path FROM edges e JOIN nodes s ON s.id=e.source WHERE e.target=? AND e.kind='TYPE_REF'",
                        (row[0],),
                    ):
                        owner = db.execute(
                            "SELECT owner_id FROM inc_file_versions WHERE ns=? AND path=?",
                            (ns, source_path),
                        ).fetchone()
                        if owner and owner[0] in new:
                            context.add(new[owner[0]]["name"])
            for recursive, names in (
                (True, sorted(context)),
                (False, ["Configuration"] if root_context else []),
            ):
                if not names:
                    continue
                target = output / ("context-" + ns + ("-root" if not recursive else ""))
                options = []
                if ns != "base":
                    config = next(
                        i["configuration"]["Name"]
                        for i in json.loads(
                            (Path(active["graph"]) / "summary.json").read_text(
                                encoding="utf-8"
                            )
                        )["inputs"]
                        if i["namespace"] == ns
                    )
                    options = ["--extension=" + config]
                run_ibcmd(
                    [
                        "config",
                        "export",
                        "objects",
                        "--out=" + str(target),
                        *(["--recursive"] if recursive else []),
                        *options,
                        *names,
                    ],
                    settings.export_credentials(),
                    database=output / ".snapshot/db",
                )
                for p in target.rglob("*"):
                    if p.is_file() and p.name != "ConfigDumpInfo.xml":
                        dest = Path(directory) / p.relative_to(target)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, dest)
        removed = []
        for ns in set(paths) - set(exported["active_namespaces"]):
            removed.extend(
                (ns, p[0])
                for p in db.execute("SELECT path FROM inc_files WHERE ns=?", (ns,))
            )
        if not exported["sources"] and not removed:
            active = {
                **active,
                "export_extensions": exported["extensions"],
                "source_marker": exported.get("source_marker"),
            }
            atomic_json(POINTER, active)
            success = True
            return {
                "success": True,
                "unchanged": True,
                "seconds": round(time.perf_counter() - started, 3),
                "export_seconds": exported["seconds"],
                "api_tokens": 0,
            }
        result = run_delta(
            active,
            exported["sources"],
            removed_files=removed,
            source_marker=exported.get("source_marker"),
        )
        result["export_seconds"] = exported["seconds"]
        result["total_seconds_including_export"] = round(
            time.perf_counter() - started, 3
        )
        bundle = result.get("bundle", active)
        bundle.update(
            export_extensions=exported["extensions"],
            source_marker=exported.get("source_marker"),
        )
        atomic_json(POINTER, bundle)
        success = True
        return result
    finally:
        db.close()
        shutil.rmtree(baseline, ignore_errors=True)
        if success:
            cleanup_export()


def rollback_incremental(active, target):
    if active.get("patch"):
        with gzip.open(active["patch"], "rt", encoding="utf-8") as f:
            patch = json.load(f)
        if patch["parent_build"] == target["build_id"]:
            publish_patch(target, patch, inverse=True)
            return True
    if target.get("patch"):
        with gzip.open(target["patch"], "rt", encoding="utf-8") as f:
            patch = json.load(f)
        if patch["parent_build"] == active["build_id"]:
            publish_patch(target, patch)
            return True
    return False
