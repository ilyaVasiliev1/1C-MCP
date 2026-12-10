"""Build the full exact/text/vector search index from frozen active artifacts."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np

from .common import json_text, qname
from .configuration_corpus import caption
from .pipeline import file_hash
from .search_common import identifier, expand_identifiers
from .voyage import MODEL, DIMENSIONS


def build(ready, embeddings, output):
    started = time.perf_counter()
    ready, output = (Path(p).resolve() for p in (ready, output))
    embeddings = Path(embeddings).resolve() if embeddings is not None else None
    manifest = json.loads((ready / "manifest.json").read_text(encoding="utf-8"))
    summary = (
        json.loads((embeddings / "summary.json").read_text(encoding="utf-8"))
        if embeddings
        else {}
    )
    if embeddings and (
        not summary.get("vectors_ready")
        or manifest["profile"]["model"] != MODEL
        or manifest["profile"]["dimensions"] != DIMENSIONS
    ):
        raise ValueError("Validated full vectors with matching model are required")
    if file_hash(ready / "inputs.sqlite") != manifest["input_registry_sha256"]:
        raise ValueError("Input registry changed")
    sources = {k: Path(v["directory"]) for k, v in manifest["corpora"].items()}
    graph = Path(manifest["graph"]["directory"])
    for source in (
        ready,
        graph,
        *sources.values(),
        *([embeddings] if embeddings else []),
    ):
        if (
            source == output
            or output.is_relative_to(source)
            or source.is_relative_to(output)
        ):
            raise ValueError("Use a separate index directory")
    output.mkdir(parents=True, exist_ok=False)
    src = (
        sqlite3.connect(
            (embeddings / "vectors.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
        if embeddings
        else None
    )
    if src:
        src.execute(
            "ATTACH DATABASE ? AS required",
            ((ready / "inputs.sqlite").resolve().as_uri() + "?mode=ro",),
        )
    db = sqlite3.connect(output / "index.sqlite", uri=True)
    db.executescript("""
      PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
      CREATE TABLE vectors(id INTEGER PRIMARY KEY,job_key TEXT UNIQUE);
      CREATE TABLE documents(id INTEGER PRIMARY KEY,original_id TEXT UNIQUE,corpus TEXT,node_id TEXT,kind TEXT,name TEXT,title TEXT,owner TEXT,owner_norm TEXT,canonical TEXT,source_json TEXT,analysis_json TEXT);
      CREATE INDEX documents_filter ON documents(corpus,kind,owner_norm);
      CREATE INDEX documents_node ON documents(node_id);
      CREATE TABLE aliases(value TEXT,document_id INTEGER,PRIMARY KEY(value,document_id));
      CREATE TABLE chunks(id INTEGER PRIMARY KEY,original_id TEXT UNIQUE,document_id INTEGER,vector_id INTEGER,start INTEGER,end INTEGER,input_sha TEXT);
      CREATE INDEX chunks_document ON chunks(document_id,start);
      CREATE INDEX chunks_vector ON chunks(vector_id);
      CREATE VIRTUAL TABLE lexical USING fts5(title,context,body,content='',tokenize='unicode61');
    """)
    n = (
        src.execute(
            "SELECT COUNT(*) FROM vectors v JOIN required.jobs j USING(job_key)"
        ).fetchone()[0]
        if src
        else 0
    )
    matrix = np.lib.format.open_memmap(
        output / "vectors.npy", mode="w+", dtype=np.float32, shape=(n, DIMENSIONS)
    )
    for i, (key, blob) in enumerate(
        src.execute(
            "SELECT v.job_key,v.vector FROM vectors v JOIN required.jobs j USING(job_key) ORDER BY v.rowid"
        )
        if src
        else []
    ):
        v = np.frombuffer(blob, dtype=np.float32)
        if (
            v.shape != (DIMENSIONS,)
            or not np.isfinite(v).all()
            or not np.isclose(np.linalg.norm(v), 1, atol=1e-4)
        ):
            raise ValueError("Invalid stored vector")
        matrix[i] = v
        db.execute("INSERT INTO vectors VALUES (?,?)", (i, key))
    matrix.flush()
    del matrix
    db.commit()
    print(
        json_text(
            {
                "stage": "vectors",
                "count": n,
                "seconds": round(time.perf_counter() - started, 2),
            }
        ),
        flush=True,
    )

    def document(
        original,
        corpus,
        node,
        kind,
        name,
        title,
        owner,
        canonical,
        evidence,
        analysis,
        aliases,
    ):
        did = db.execute(
            "INSERT INTO documents(original_id,corpus,node_id,kind,name,title,owner,owner_norm,canonical,source_json,analysis_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                original,
                corpus,
                node,
                kind,
                name,
                title,
                owner,
                identifier(owner),
                canonical,
                json_text(evidence),
                json_text(analysis),
            ),
        ).lastrowid
        values = {
            identifier(value) for value in aliases if value and str(value).strip()
        }
        db.executemany(
            "INSERT OR IGNORE INTO aliases VALUES (?,?)",
            ((value, did) for value in values),
        )
        return did

    def chunk(fid, did, left, right, text, sha):
        from .common import digest

        if digest(text.encode()) != sha:
            raise ValueError("Corpus fragment changed")
        key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
        row = db.execute("SELECT id FROM vectors WHERE job_key=?", (key,)).fetchone()
        if row is None and embeddings:
            raise ValueError("A source fragment has no vector")
        cid = db.execute(
            "INSERT INTO chunks(original_id,document_id,vector_id,start,end,input_sha) VALUES (?,?,?,?,?,?)",
            (fid, did, row[0] if row else -1, left, right, sha),
        ).lastrowid
        meta = db.execute(
            "SELECT title,owner,kind FROM documents WHERE id=?", (did,)
        ).fetchone()
        body = text.split("\n\n", 1)[-1]
        db.execute(
            "INSERT INTO lexical(rowid,title,context,body) VALUES (?,?,?,?)",
            (
                cid,
                expand_identifiers(meta[0]),
                expand_identifiers(meta[1] + " " + meta[2]),
                expand_identifiers(body),
            ),
        )

    conf = sqlite3.connect(
        (sources["configuration"] / "corpus.sqlite").resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    conf.execute(
        "ATTACH DATABASE ? AS graph",
        ((graph / "staging.sqlite").resolve().as_uri() + "?mode=ro",),
    )
    count = 0
    for (
        oid,
        nid,
        kind,
        name,
        source_json,
        analysis_json,
        props,
        canonical,
    ) in conf.execute(
        "SELECT d.id,d.source_node_id,d.kind,d.name,d.source_json,d.analysis_json,n.props,n.canonical FROM documents d JOIN graph.nodes n ON n.id=d.source_node_id"
    ):
        p = json.loads(props)
        evidence = json.loads(source_json)
        owner = (
            p.get("owner_name") or p.get("full_name") or qname(evidence["source_path"])
        )
        full_name = canonical or owner + "." + name
        title = name + (" — " + caption(p) if caption(p) and caption(p) != name else "")
        did = document(
            oid,
            "configuration",
            nid,
            kind,
            name,
            title,
            owner,
            full_name,
            evidence,
            json.loads(analysis_json),
            [name, caption(p), full_name, owner + "." + name, evidence["source_path"]],
        )
        for fid, left, right, sha, text in conf.execute(
            "SELECT id,start,end,input_sha256,embedding_input FROM fragments WHERE document_id=? ORDER BY start",
            (oid,),
        ):
            chunk(fid, did, left, right, text, sha)
        count += 1
        if count % 10000 == 0:
            db.commit()
            print(
                json_text(
                    {
                        "stage": "configuration",
                        "documents": count,
                        "seconds": round(time.perf_counter() - started, 1),
                    }
                ),
                flush=True,
            )
    conf.close()
    ref = sqlite3.connect(
        (sources["reference"] / "corpus.sqlite").resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    english = {}
    for (record,) in ref.execute("SELECT record_json FROM topics WHERE kind='object'"):
        topic = json.loads(record)
        if topic.get("name_en"):
            english[topic["name_ru"]] = topic["name_en"]
    for (record,) in ref.execute("SELECT record_json FROM topics"):
        t = json.loads(record)
        owner = t["owner"]
        en_owner = english.get(owner, owner)
        aliases = [
            t["name_ru"],
            t.get("name_en"),
            t["full_path"],
            owner + "." + t["name_ru"],
        ]
        if t.get("name_en"):
            aliases.append(en_owner + "." + t["name_en"])
        did = document(
            t["page_id"],
            "reference",
            None,
            t["kind"],
            t["name_ru"],
            t["title"],
            owner,
            t["full_path"],
            t["source"],
            {},
            aliases,
        )
        for fid, left, right, text, raw in ref.execute(
            "SELECT id,start,end,embedding_input,record_json FROM fragments WHERE page_id=? ORDER BY start",
            (t["page_id"],),
        ):
            chunk(fid, did, left, right, text, json.loads(raw)["input_sha256"])
    ref.close()
    db.commit()
    db.execute("INSERT INTO lexical(lexical) VALUES ('optimize')")
    db.commit()
    counts = dict(
        db.execute(
            "SELECT d.corpus,COUNT(*) FROM chunks c JOIN documents d ON d.id=c.document_id GROUP BY d.corpus"
        )
    )
    counts = {label: counts.get(label, 0) for label in manifest["corpora"]}
    checks = {
        "all_fragments": counts
        == {k: v["fragments"] for k, v in manifest["corpora"].items()},
        "all_vectors": not embeddings or n == manifest["jobs"]["unique_inputs"],
        "no_missing_documents": db.execute(
            "SELECT COUNT(*) FROM chunks c LEFT JOIN documents d ON d.id=c.document_id WHERE d.id IS NULL"
        ).fetchone()[0]
        == 0,
        "sqlite_integrity": db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
    }
    db.execute("INSERT INTO lexical(lexical) VALUES ('integrity-check')")
    docs = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    if src:
        src.close()
    result = {
        "ready": all(checks.values()),
        "schema_version": 1,
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "dtype": "float32",
        "documents": docs,
        "fragments": counts,
        "unique_vectors": n,
        "checks": checks,
        "ready_manifest": str(ready / "manifest.json"),
        "ready_manifest_sha256": file_hash(ready / "manifest.json"),
        "embeddings": str(embeddings) if embeddings else None,
        "vector_enabled": bool(embeddings),
        "graph": str(graph),
        "corpora": {k: str(v) for k, v in sources.items()},
        "vector_search": "exact cosine over normalized memory-mapped float32 vectors",
        "vectors_sha256": file_hash(output / "vectors.npy"),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "embedding_api_calls": 0,
    }
    (output / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("ready", "embeddings", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    result = build(a.ready, a.embeddings, a.output)
    print(json_text(result))
    raise SystemExit(0 if result["ready"] else 1)


if __name__ == "__main__":
    main()
