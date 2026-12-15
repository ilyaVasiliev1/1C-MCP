"""Persistent source facts and indexed, source-owned graph patches.

Existing node IDs are adopted as opaque permanent IDs. New IDs depend on the
logical key, never on the snapshot. No whole-graph builder runs during updates.
"""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import shutil
import sqlite3
from contextlib import closing
import time
import xml.etree.ElementTree as ET

from .common import Facts, digest, json_text, qname
from .graph import GraphBuilder, scalar
from .graph_model import normalize_name, LABELS, CONTAINMENT
from .normalize import formula_field_names
from .configuration_processing import (
    classify,
    configuration_identity,
    file_hash,
    read_xml,
    parse_facts,
)
from .resolver import CallResolver
from .embedding_changes import ensure_schema as embedding_schema, record_patch


FORMAT = 2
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
    shutil.copy2(source, target)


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

      CREATE TABLE IF NOT EXISTS inc_failures(ns TEXT,path TEXT,node_id TEXT,kind TEXT,target TEXT,reason TEXT,excluded INTEGER);
      CREATE INDEX IF NOT EXISTS inc_failure_file ON inc_failures(ns,path);
      CREATE INDEX IF NOT EXISTS inc_failure_node ON inc_failures(node_id);
      CREATE TABLE IF NOT EXISTS inc_state(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS inc_file_versions(ns TEXT,path TEXT,owner_id TEXT,version_id TEXT,PRIMARY KEY(ns,path));
    """)
    if db.execute(
        "SELECT type FROM sqlite_master WHERE name='inc_edge_files'"
    ).fetchone() == ("table",):
        db.execute(
            "CREATE INDEX IF NOT EXISTS inc_edge_file ON inc_edge_files(ns,path)"
        )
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
    from .graph_model import VIRTUAL_SUFFIXES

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


def _source_records(parsed, ns, retained):
    if retained is not None:
        for path, sha, category, status, size, blob in retained.execute(
            "SELECT path,sha,category,status,size,data FROM inc_files WHERE ns=? ORDER BY path",
            (ns,),
        ):
            yield (
                {
                    "path": path,
                    "sha256": sha,
                    "category": category,
                    "status": status,
                    "size": size,
                },
                blob,
            )
        return
    parsed = Path(parsed)
    for line in (parsed / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        yield (
            row,
            (parsed / row["artifact"]).read_bytes() if row.get("artifact") else None,
        )


def rebuild_registry(source, destination):
    """Rebuild dependency indices from retained parse records in a separate snapshot."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new directory outside the graph")
    summary = json.loads((source / "summary.json").read_text())
    with closing(
        sqlite3.connect((source / "staging.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as prior:
        prior.execute("BEGIN")
        if prior.execute("SELECT key,value FROM inc_state ORDER BY key").fetchall() != [
            ("format", "1")
        ]:
            raise ValueError("Only a clean version-one registry can be converted")
        spaces = {item["namespace"]: None for item in summary["inputs"]}
        if {r[0] for r in prior.execute("SELECT DISTINCT ns FROM inc_files")} != set(
            spaces
        ):
            raise ValueError("Missing inputs")
        destination.mkdir(mode=0o700)
        with closing(sqlite3.connect(destination / "staging.sqlite")) as db:
            prior.backup(db)
            db.execute("DELETE FROM inc_state")
            db.commit()
        shutil.copyfile(source / "summary.json", destination / "summary.json")
        result = initialize(
            {
                "graph": str(destination),
                "project": summary["project"],
                "parsed": spaces,
            },
            retained=prior,
        )
        with closing(sqlite3.connect(destination / "staging.sqlite")) as db:
            if result["files"] != prior.execute(
                "SELECT count(*) FROM inc_files"
            ).fetchone()[0] or db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("Rebuilt registry is incomplete")
        return result


def initialize(active, directory=None, *, retained=None):
    """One-time dependency-index creation; no graph reconstruction or API."""
    source = Path(active["graph"]).resolve()
    directory = Path(directory).resolve() if directory is not None else source
    started = time.perf_counter()
    if directory != source:
        directory.mkdir(parents=True, exist_ok=False)
        clone_file(source / "staging.sqlite", directory / "staging.sqlite")
    db = sqlite3.connect(directory / "staging.sqlite", uri=True)
    db.execute("PRAGMA cache_size=-65536")
    _schema(db)
    embedding_schema(db)
    prior = db.execute("SELECT value FROM inc_state WHERE key='format'").fetchone()
    if prior:
        db.close()
        if prior == (str(FORMAT),):
            return {"unchanged": True, "directory": str(directory)}
        raise ValueError(
            "Legacy update registry is incompatible; prepare a fresh graph"
        )
    # A stopped first preparation may have committed batches without the final
    # format marker. Only these auxiliary tables are disposable; knowledge is kept.
    for table in (
        "inc_files",
        "inc_bindings",
        "inc_aliases",
        "inc_modules",
        "inc_defs",
        "inc_terms",
        "inc_edge_files",
        "inc_failures",
        "inc_file_versions",
        "inc_state",
    ):
        db.execute("DELETE FROM " + table)
    db.commit()
    project = active["project"]
    print(json_text({"phase": "dependency-index-start"}), flush=True)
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
        for row, blob in _source_records(parsed, ns, retained):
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
    print(json_text({"phase": "dependency-indices-ready"}), flush=True)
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
        self.inheritance = {}

    def get(self, key, default=None):
        if self.category == "routine":
            rows = self.db.execute(
                "SELECT id,module,owner,ns,name,props,type,global_ FROM inc_defs WHERE id=?",
                (key,),
            ).fetchall()
        else:
            module_type = None
            if self.category == "owner":
                ns, owner, module_type, name = key
            else:
                ns, owner, name = (
                    (key[0], "", key[1]) if self.category == "global" else key
                )
            rows = self.db.execute(
                "SELECT id,module,owner,ns,name,props,type,global_ FROM inc_defs WHERE ns=? AND name_norm=?",
                (ns, name),
            ).fetchall()
        result = []
        for rid, mid, own, ns, name, raw, kind, global_ in rows:
            p = json.loads(raw)
            if self.category == "owner" and (
                own.casefold() != owner or kind != module_type
            ):
                continue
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
            inherited = False
            if ns != "base" and self.category == "routine":
                if mid not in self.inheritance:
                    definition = self.db.execute(
                        "SELECT n.props FROM inc_modules m JOIN nodes n ON n.id=m.owner_id WHERE m.id=?",
                        (mid,),
                    ).fetchone()
                    self.inheritance[mid] = bool(
                        definition
                        and scalar(json.loads(definition[0]).get("ObjectBelonging"))
                        == "Adopted"
                    )
                inherited = self.inheritance[mid]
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
                    "module_type": kind,
                    "inherits_base": inherited,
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
        self.owner_methods = CallEntries(db, "owner")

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
        inherits_base=False,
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
        from .graph_model import graph_labels, qualified_name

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
    root = None
    if Path(path).suffix.lower() == ".xml":
        root = read_xml(raw)
    category, status, reason = classify(path, root)
    sha = digest(raw)
    data = None
    if status == "supported":
        facts = Facts(path, sha, namespace)
        data = parse_facts(raw, facts, category, root)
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


def apply_graph_patch(
    graph,
    deltas,
    removed_files=None,
    *,
    commit=True,
    before_commit=None,
    revision=None,
    prepare=None,
):
    """Update only changed graph facts atomically; failure rolls back local changes."""
    with closing(sqlite3.connect(Path(graph) / "staging.sqlite")) as db:
        try:
            return _apply_graph_patch(
                db,
                graph,
                deltas,
                removed_files,
                commit,
                before_commit,
                revision,
                prepare,
            )
        except BaseException:
            db.rollback()
            raise


def _apply_graph_patch(
    db,
    graph,
    deltas,
    removed_files=None,
    commit=True,
    before_commit=None,
    revision=None,
    prepare=None,
):
    """Apply XML/BSL changes to the indexed local graph; never run a full builder."""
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

    db.execute("PRAGMA cache_size=-65536")
    _schema(db)
    embedding_schema(db)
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
    db.executescript(
        "CREATE TEMP TABLE before_nodes AS SELECT * FROM nodes WHERE 0; CREATE UNIQUE INDEX before_node_id ON before_nodes(id); CREATE TEMP TABLE before_edges AS SELECT * FROM edges WHERE 0; CREATE UNIQUE INDEX before_edge_id ON before_edges(id);"
    )
    # INSERT OR REPLACE does not invoke DELETE triggers with SQLite's default
    # recursive_triggers setting. Capture the existing row before replacement.
    db.execute(
        "CREATE TEMP TRIGGER save_node_replace BEFORE INSERT ON nodes WHEN NOT EXISTS(SELECT 1 FROM touched_nodes WHERE id=new.id) BEGIN INSERT OR IGNORE INTO before_nodes SELECT * FROM nodes WHERE id=new.id; END"
    )
    for table, columns in [("nodes", NODE_COLUMNS), ("edges", EDGE_COLUMNS)]:
        for event in ["UPDATE", "DELETE"]:
            values = ",".join("old." + name for name in columns.split(","))
            db.execute(
                f"CREATE TEMP TRIGGER save_{table}_{event} BEFORE {event} ON {table} WHEN NOT EXISTS(SELECT 1 FROM touched_{table} WHERE id=old.id) BEGIN INSERT OR IGNORE INTO before_{table} VALUES ({values}); END"
            )
    db.execute("BEGIN IMMEDIATE")
    scope = set(removed_files or [])
    parsed = 0
    deleted = set(removed_files or [])
    manifest_changed = False
    for ns, directory in deltas.items():
        directory = Path(directory)
        payload = {
            p.relative_to(directory).as_posix(): p
            for p in directory.rglob("*")
            if p.is_file() and p.name != "export.json"
        }
        if any(p.is_symlink() for p in directory.rglob("*")):
            raise ValueError("Symlinks are not accepted in delta input")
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
                    expected = path
                    if (
                        owner in old
                        and owner in new
                        and old[owner].get("name") != new[owner].get("name")
                    ):
                        before = descriptor_path(old[owner]["name"])
                        after = descriptor_path(new[owner]["name"])
                        if before and after:
                            expected = (
                                after
                                if path == before
                                else path.replace(
                                    before[:-4] + "/", after[:-4] + "/", 1
                                )
                            )
                    if expected not in payload:
                        raise ValueError(
                            "Changed external property is missing from delta: " + path
                        )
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
                scope.add((ns, path))
            deleted.discard((ns, path))
    tick("payload_versions")
    if not scope and not manifest_changed:
        db.rollback()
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
            source_props = {
                "status": row[2],
                "category": row[1],
                "reason": None,
                "size": row[3],
                "sha256": row[0],
                "artifact": (
                    f"files/{row[1]}/{digest((ns + '/' + path).encode())}.json.gz"
                    if row[2] == "parsed"
                    else None
                ),
            }
            if row[2] != "parsed":
                previous = db.execute(
                    "SELECT props FROM before_nodes WHERE kind='SourceFile' AND ns=? AND path=?",
                    (ns, path),
                ).fetchone()
                previous = json.loads(previous[0]) if previous else {}
                if (
                    previous.get("category") == row[1]
                    and previous.get("status") == row[2]
                ):
                    source_props["reason"] = previous.get("reason")
                elif ns in deltas and (Path(deltas[ns]) / path).is_file():
                    raw = (Path(deltas[ns]) / path).read_bytes()
                    root = (
                        read_xml(raw) if Path(path).suffix.lower() == ".xml" else None
                    )
                    source_props["reason"] = classify(path, root)[2]
            source = builder.node(
                ns,
                "source/" + path,
                "SourceFile",
                path,
                source_props,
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
                "SELECT ns,path FROM inc_terms WHERE (ns=? OR ?='base') AND kind=? AND term=?",
                (ns, ns, kind, name),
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
    if (
        db.execute(
            "SELECT count(*) FROM nodes WHERE kind='Configuration' AND ns='base'"
        ).fetchone()[0]
        != 1
    ):
        raise ValueError("Delta cannot remove the base configuration root")
    if revision:
        db.execute(
            "UPDATE nodes SET name=? WHERE kind='Build'", (revision["build_id"],)
        )
    changed_nodes = [r[0] for r in db.execute("SELECT id FROM touched_nodes")]
    changed_edges = [r[0] for r in db.execute("SELECT id FROM touched_edges")]
    result = {
        "unchanged": False,
        "parsed_files": parsed,
        "relinked_files": sum(path != "ConfigDumpInfo.xml" for _, path in affected),
        "affected_files": sorted(affected),
        "removed_nodes": len(removed),
        "touched_nodes": changed_nodes,
        "touched_edges": changed_edges,
        "analyzed_nodes": sorted(analyzed),
        "seconds": round(time.perf_counter() - started, 3),
        "timings": stages,
    }
    patch = {
        "nodes_before": [],
        "nodes_after": [],
        "edges_before": [],
        "edges_after": [],
    }
    for table in ("nodes", "edges"):
        for (key,) in db.execute("SELECT id FROM touched_" + table):
            before = db.execute(
                "SELECT * FROM before_" + table + " WHERE id=?", (key,)
            ).fetchone()
            after = db.execute(
                "SELECT * FROM " + table + " WHERE id=?", (key,)
            ).fetchone()
            if before != after:
                if before:
                    patch[table + "_before"].append(before)
                if after:
                    patch[table + "_after"].append(after)
    for rows in patch.values():
        rows.sort(key=lambda row: row[0])
    result["patch"] = patch
    if revision:
        record_patch(db, revision["build_id"], summary["build_id"], patch)
        updated = json.loads(json_text(summary))
        for item in updated.get("inputs", []):
            namespace = item["namespace"]
            if namespace in deltas:
                descriptor = Path(deltas[namespace]) / "Configuration.xml"
                if descriptor.is_file():
                    item["configuration"] = configuration_identity(descriptor)
        for table, counter_key, total_key, index in [
            ("nodes", "node_kinds", "nodes", 2),
            ("edges", "relationship_types", "relationships", 3),
        ]:
            counts = Counter(updated[counter_key])
            counts.subtract(row[index] for row in patch[table + "_before"])
            counts.update(row[index] for row in patch[table + "_after"])
            if any(v < 0 for v in counts.values()):
                raise ValueError("Graph counters are inconsistent")
            updated[counter_key] = {k: v for k, v in counts.items() if v}
            updated[total_key] = sum(counts.values())
        updated.update(
            build_id=revision["build_id"],
            parent_build_id=summary["build_id"],
            publication_id=revision["publication_id"],
            status="complete",
            success=True,
            csv_stale=True,
            analysis_reports_stale=True,
        )
        updated.pop("csv_sha256", None)
        updated.pop("csv_format_version", None)
        updated.pop("verification", None)
        db.execute(
            "INSERT OR REPLACE INTO inc_state VALUES ('current_summary',?)",
            (json_text(updated),),
        )
        db.execute(
            "INSERT OR REPLACE INTO inc_state VALUES ('publication_id',?)",
            (revision["publication_id"],),
        )
        db.execute("INSERT OR REPLACE INTO inc_state VALUES ('unpublished','false')")
        result["summary"] = updated
    if commit:
        if prepare:
            prepare(db, updated)
        if before_commit:
            before_commit(patch, result)
        elif not revision:
            db.execute("INSERT OR REPLACE INTO inc_state VALUES ('unpublished','true')")
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    else:
        db.rollback()
    return result
