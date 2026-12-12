"""Self-contained SQLite search index; full build and transactional delta patch."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from . import settings
from .common import json_text, qname, file_lock, write_json_atomic
from .embedding_texts import caption
from .embeddings import meta as embedding_meta, vector_bytes
from .lexical import profile as lexical_profile, projection
from .neo4j import graph_lock
from .neo4j_update import current_summary
from .search_common import identifier
from .voyage import MODEL, DIMENSIONS, COMPATIBLE_MODELS
from .search_vectors import VectorWriter

FORMAT = 3


def schema(db):
    db.executescript("""
      PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON;
      CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
      INSERT INTO meta VALUES ('format','3');
      CREATE TABLE documents(id INTEGER PRIMARY KEY,original_id TEXT UNIQUE,corpus TEXT,node_id TEXT,kind TEXT,name TEXT,title TEXT,owner TEXT,owner_norm TEXT,canonical TEXT,source_json TEXT,analysis_json TEXT,text TEXT,header TEXT);
      CREATE INDEX documents_filter ON documents(corpus,kind,owner_norm);
      CREATE INDEX documents_node ON documents(node_id);
      CREATE INDEX documents_canonical ON documents(canonical,corpus);
      CREATE TABLE vectors(id INTEGER PRIMARY KEY,job_key TEXT UNIQUE,active INTEGER,producer_model TEXT);
      CREATE TABLE chunks(id INTEGER PRIMARY KEY,original_id TEXT UNIQUE,document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,vector_id INTEGER REFERENCES vectors(id),start INTEGER,end INTEGER,input_sha TEXT,embedding_input TEXT);
      CREATE INDEX chunks_document ON chunks(document_id,start);
      CREATE INDEX chunks_vector ON chunks(vector_id);
      CREATE INDEX chunks_runtime ON chunks(document_id,id,vector_id);
      CREATE TABLE aliases(value TEXT,document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,PRIMARY KEY(value,document_id));
      CREATE VIRTUAL TABLE lexical USING fts5(title,context,body,stems,content='',tokenize='unicode61');
      CREATE TABLE vector_changes(seq INTEGER,vector_id INTEGER,PRIMARY KEY(seq,vector_id));
      CREATE TABLE document_changes(seq INTEGER,document_id INTEGER,original_id TEXT,PRIMARY KEY(seq,document_id));
    """)


def state(db):
    row = db.execute("SELECT value FROM meta WHERE key='current'").fetchone()
    return json.loads(row[0]) if row else None


def reference_topics(info):
    if not info.get("reference"):
        return {}
    path = Path(info["reference"]["directory"]) / "corpus.sqlite"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as ref:
        english = {}
        records = [
            json.loads(r[0])
            for r in ref.execute("SELECT record_json FROM topics ORDER BY page_id,id")
        ]
        for t in records:
            if t["kind"] == "object" and t.get("name_en"):
                english[t["name_ru"]] = t["name_en"]
        pages = {}
        for t in records:
            aliases = {
                t["name_ru"],
                t.get("name_en"),
                t["full_path"],
                t["owner"] + "." + t["name_ru"],
            }
            if t.get("name_en"):
                aliases.add(english.get(t["owner"], t["owner"]) + "." + t["name_en"])
            if t["page_id"] not in pages:
                pages[t["page_id"]] = {**t, "aliases": set()}
            pages[t["page_id"]]["aliases"].update(a for a in aliases if a)
        return pages


def descriptor(doc, graph, topics):
    oid, nid, corpus, kind, name, text, header, raw = doc
    evidence = json.loads(raw)
    if corpus == "configuration":
        row = graph.execute(
            "SELECT props,canonical,ns FROM nodes WHERE id=?", (nid,)
        ).fetchone()
        if not row:
            raise ValueError("Embedding document does not belong to this graph")
        props = json.loads(row[0])
        owner = (
            props.get("owner_name")
            or props.get("full_name")
            or qname(evidence["source_path"])
        )
        canonical = row[1] or owner + "." + name
        label = caption(props)
        title = name + (" — " + label if label and label != name else "")
        aliases = {name, label, canonical, owner + "." + name, evidence["source_path"]}
        if row[2] != "base":
            aliases.add(row[2] + "::" + canonical)
        analysis = graph.execute(
            "SELECT status,refs,calls FROM analysis WHERE node_id=?", (nid,)
        ).fetchone()
        diagnostics = (
            dict(
                status=analysis[0],
                unresolved_references=analysis[1],
                unresolved_calls=analysis[2],
            )
            if analysis
            else {}
        )
    else:
        topic = topics.get(evidence["page_id"])
        if not topic:
            raise ValueError("Reference page has no topic metadata")
        owner, canonical, title, kind, name = (
            topic["owner"],
            topic["full_path"],
            topic["title"],
            topic["kind"],
            topic["name_ru"],
        )
        aliases = topic["aliases"]
        evidence = {**topic["source"], "page_id": evidence["page_id"]}
        diagnostics = {}
    return (
        oid,
        corpus,
        nid,
        kind,
        name,
        title,
        owner,
        identifier(owner),
        canonical,
        json_text(evidence),
        json_text(diagnostics),
        text,
        header,
    ), {identifier(a) for a in aliases if a}


def context(row):
    # row: documents columns without integer id.
    return row[6] + " " + row[8] + " " + row[3] + " " + row[12]


def delete_chunks(db, did, doc):
    db.execute(
        "INSERT OR IGNORE INTO touched_vectors SELECT vector_id FROM chunks WHERE document_id=?",
        (did,),
    )
    for cid, inp in db.execute(
        "SELECT id,embedding_input FROM chunks WHERE document_id=?", (did,)
    ).fetchall():
        db.execute(
            "INSERT INTO lexical(lexical,rowid,title,context,body,stems) VALUES ('delete',?,?,?,?,?)",
            (cid, *projection(doc[5], context(doc), inp)),
        )
    db.execute("DELETE FROM chunks WHERE document_id=?", (did,))


def upsert_document(db, source, graph, topics, doc, seq, changes, writer):
    oid = doc[0]
    old = db.execute("SELECT * FROM documents WHERE original_id=?", (oid,)).fetchone()
    row, aliases = descriptor(doc, graph, topics)
    fragments = source.execute(
        "SELECT id,start,end,input_sha256,embedding_input,job_key FROM fragments WHERE document_id=? ORDER BY start",
        (oid,),
    ).fetchall()
    if not fragments:
        raise ValueError("Document has no embedding fragments")
    old_fragments = (
        db.execute(
            "SELECT original_id,start,end,input_sha,embedding_input,v.job_key FROM chunks c JOIN vectors v ON v.id=c.vector_id WHERE document_id=? ORDER BY start",
            (old[0],),
        ).fetchall()
        if old
        else []
    )
    lexical_changed = (
        not old
        or old[6] != row[5]
        or context(old[1:]) != context(row)
        or old_fragments != fragments
    )
    if old:
        did = old[0]
        if lexical_changed:
            delete_chunks(db, did, old[1:])
        db.execute(
            "UPDATE documents SET corpus=?,node_id=?,kind=?,name=?,title=?,owner=?,owner_norm=?,canonical=?,source_json=?,analysis_json=?,text=?,header=? WHERE id=?",
            (*row[1:], did),
        )
        db.execute("DELETE FROM aliases WHERE document_id=?", (did,))
    else:
        did = db.execute(
            "INSERT INTO documents(original_id,corpus,node_id,kind,name,title,owner,owner_norm,canonical,source_json,analysis_json,text,header) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            row,
        ).lastrowid
    db.executemany(
        "INSERT INTO aliases VALUES (?,?)", ((a, did) for a in sorted(aliases))
    )
    db.execute(
        "INSERT OR REPLACE INTO document_changes VALUES (?,?,?)", (seq, did, oid)
    )
    if lexical_changed:
        for fid, left, right, sha, inp, key in fragments:
            slot = db.execute(
                "SELECT id,active FROM vectors WHERE job_key=?", (key,)
            ).fetchone()
            if not slot or not slot[1]:
                vector = source.execute(
                    "SELECT vector,producer_model FROM vectors WHERE job_key=?", (key,)
                ).fetchone()
                if not vector or vector[1] not in COMPATIBLE_MODELS:
                    raise ValueError("Missing or incompatible vector")
                vector_bytes(vector[0], cached=True)
                if slot:
                    # Do not overwrite any committed matrix prefix, even after reactivation.
                    db.execute(
                        "UPDATE vectors SET job_key='retired/'||id||'/'||job_key WHERE id=?",
                        (slot[0],),
                    )
                vid = writer.append(vector[0])
                db.execute(
                    "INSERT INTO vectors(id,job_key,active,producer_model) VALUES (?,?,1,?)",
                    (vid, key, vector[1]),
                )
                db.execute(
                    "INSERT OR IGNORE INTO vector_changes VALUES (?,?)", (seq, vid)
                )
            else:
                vid = slot[0]
            cid = db.execute(
                "INSERT INTO chunks(original_id,document_id,vector_id,start,end,input_sha,embedding_input) VALUES (?,?,?,?,?,?,?)",
                (fid, did, vid, left, right, sha, inp),
            ).lastrowid
            db.execute(
                "INSERT INTO lexical(rowid,title,context,body,stems) VALUES (?,?,?,?,?)",
                (cid, *projection(row[5], context(row), inp)),
            )
    changes["documents"] += 1


def manifest(db, output):
    info = state(db)
    value = {
        **info,
        "ready": True,
        "schema_version": FORMAT,
        "format": "self-contained",
        "identity": "persistent",
        "corpora": {},
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "dtype": "float32",
        "vector_enabled": True,
        "unique_vectors": db.execute(
            "SELECT count(*) FROM vectors WHERE active=1"
        ).fetchone()[0],
    }
    write_json_atomic(output / "manifest.json", value)
    return value


def publish_index(output):
    with closing(
        sqlite3.connect((output / "index.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        info = state(db)
    if not info or not info.get("ready"):
        raise ValueError("Only a validated search index can be published")
    graph = settings.artifact_path(output, info["graph"])
    if current_summary(graph)["build_id"] != info["graph_build_id"]:
        raise ValueError("Search index is behind the graph")
    root = settings.data_dir()
    target = root / "runtime/search-current.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        target, dict(index=os.path.relpath(output, root), generation=info["generation"])
    )


def build_index(embeddings, *, output=None, graph=None, mode="full", publish=False):
    if mode not in {"full", "delta"}:
        raise ValueError("Index mode must be full or delta")
    embeddings = Path(embeddings).expanduser().resolve()
    output = (
        Path(output or settings.data_dir() / "processing/search").expanduser().resolve()
    )
    database = output / "index.sqlite"
    if (
        output == embeddings
        or output.is_relative_to(embeddings)
        or embeddings.is_relative_to(output)
    ):
        raise ValueError("Use a separate search index directory")
    if mode == "delta" and not database.exists():
        raise ValueError("Build full search index first")
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (
        file_lock(output / ".lock", label="Search index"),
        graph_lock(),
        closing(
            sqlite3.connect(
                (embeddings / "embeddings.sqlite").as_uri() + "?mode=ro", uri=True
            )
        ) as source,
    ):
        source.execute("BEGIN")
        info = embedding_meta(source, "current")
        if not info:
            raise ValueError("Finish document embeddings before building search")
        graph = Path(graph or info["graph"]).expanduser().resolve()
        if (
            graph == output
            or output.is_relative_to(graph)
            or graph.is_relative_to(output)
        ):
            raise ValueError("Use a separate graph/index directory")
        gs = current_summary(graph)
        if gs["build_id"] != info["graph_build_id"]:
            raise ValueError("Embeddings and graph generations differ")
        if mode == "full" and database.exists():
            with closing(
                sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
            ) as prior_db:
                try:
                    recognized = prior_db.execute(
                        "SELECT value FROM meta WHERE key='format'"
                    ).fetchone() == (str(FORMAT),)
                    ready = state(prior_db)
                except sqlite3.Error:
                    recognized = False
                    ready = None
            if ready or not recognized:
                raise ValueError(
                    "Full index already exists or is unrecognized; use delta or another --output"
                )
            for name in (
                "index.sqlite",
                "index.sqlite-wal",
                "index.sqlite-shm",
                "vectors.f32",
            ):
                (output / name).unlink(missing_ok=True)
        with (
            closing(
                sqlite3.connect(
                    (graph / "staging.sqlite").as_uri() + "?mode=ro", uri=True
                )
            ) as graphdb,
            closing(sqlite3.connect(database)) as db,
        ):
            graphdb.execute("BEGIN")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if mode == "full":
                schema(db)
            prior = state(db)
            if mode == "delta":
                if prior["lexical_profile"] != lexical_profile():
                    raise ValueError(
                        "Lexical projection changed; build a full index in another directory"
                    )
                if prior["graph_identity"] != info["graph_identity"]:
                    raise ValueError("Index belongs to another configuration")
                if prior["embedding_generation"] == info["embedding_generation"]:
                    manifest(db, output)
                    if publish:
                        publish_index(output)
                    return dict(
                        success=True,
                        unchanged=True,
                        elapsed_seconds=round(time.perf_counter() - started, 3),
                    )
                log = source.execute(
                    "SELECT seq,generation FROM embedding_publications WHERE seq>? ORDER BY seq",
                    (prior["embedding_seq"],),
                ).fetchall()
                if (
                    not log
                    or log[-1][1] != info["embedding_generation"]
                    or log[0][0] != prior["embedding_seq"] + 1
                ):
                    raise ValueError(
                        "Embedding change log is incomplete; build full index"
                    )
                ids = [
                    r[0]
                    for r in source.execute(
                        "SELECT DISTINCT document_id FROM document_changes WHERE seq>? ORDER BY document_id",
                        (prior["embedding_seq"],),
                    )
                ]
            else:
                ids = None
            seq = (prior["seq"] + 1) if prior else 1
            topics = reference_topics(info)
            changes = dict(documents=0, deleted_documents=0)
            writer = VectorWriter(
                output / "vectors.f32", prior["vector_rows"] if prior else 1
            )
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS touched_vectors(id INTEGER PRIMARY KEY)"
                )
                db.execute("DELETE FROM touched_vectors")
                if ids is None:
                    rows = source.execute("SELECT * FROM documents ORDER BY id")
                else:

                    def changed_rows():
                        for oid in ids:
                            row = source.execute(
                                "SELECT * FROM documents WHERE id=?", (oid,)
                            ).fetchone()
                            if row:
                                yield row
                            else:
                                old = db.execute(
                                    "SELECT * FROM documents WHERE original_id=?",
                                    (oid,),
                                ).fetchone()
                                if old:
                                    delete_chunks(db, old[0], old[1:])
                                    db.execute(
                                        "DELETE FROM documents WHERE id=?", (old[0],)
                                    )
                                    changes["deleted_documents"] += 1
                                    db.execute(
                                        "INSERT OR REPLACE INTO document_changes VALUES (?,?,NULL)",
                                        (seq, old[0]),
                                    )

                    rows = changed_rows()
                for doc in rows:
                    upsert_document(
                        db, source, graphdb, topics, doc, seq, changes, writer
                    )
                    if changes["documents"] % 10000 == 0:
                        print(
                            json_text(
                                dict(
                                    phase="search-index", documents=changes["documents"]
                                )
                            ),
                            flush=True,
                        )
                # Retired slots stay addressable for readers; only their payload is removed.
                retired = [
                    r[0]
                    for r in db.execute(
                        "SELECT v.id FROM vectors v JOIN touched_vectors t ON t.id=v.id WHERE v.active=1 AND NOT EXISTS(SELECT 1 FROM chunks c WHERE c.vector_id=v.id)"
                    )
                ]
                db.executemany(
                    "UPDATE vectors SET active=0 WHERE id=?", ((v,) for v in retired)
                )
                db.executemany(
                    "INSERT OR IGNORE INTO vector_changes VALUES (?,?)",
                    ((seq, v) for v in retired),
                )
                if db.execute("PRAGMA foreign_key_check").fetchone():
                    raise ValueError("Search index has dangling references")
                expected_docs = source.execute(
                    "SELECT count(*) FROM documents"
                ).fetchone()[0]
                expected_chunks = source.execute(
                    "SELECT count(*) FROM fragments"
                ).fetchone()[0]
                if (
                    db.execute("SELECT count(*) FROM documents").fetchone()[0],
                    db.execute("SELECT count(*) FROM chunks").fetchone()[0],
                ) != (expected_docs, expected_chunks):
                    raise ValueError("Search index coverage mismatch")
                db.execute("INSERT INTO lexical(lexical) VALUES ('integrity-check')")
                value = dict(
                    ready=True,
                    vector_file="vectors.f32",
                    vector_rows=writer.rows,
                    generation=uuid.uuid4().hex,
                    seq=seq,
                    graph=os.path.relpath(graph, output),
                    embeddings=os.path.relpath(embeddings, output),
                    graph_build_id=gs["build_id"],
                    project=gs["project"],
                    graph_identity=info["graph_identity"],
                    namespaces={
                        ns: name
                        for ns, name in graphdb.execute(
                            "SELECT ns,name FROM nodes WHERE kind='Configuration'"
                        )
                    },
                    embedding_generation=info["embedding_generation"],
                    embedding_seq=info["publication_seq"],
                    embedding_space="voyage-4",
                    document_models=info["document_models"],
                    lexical_profile=lexical_profile(),
                    documents=expected_docs,
                    fragments=expected_chunks,
                )
                db.execute(
                    "INSERT OR REPLACE INTO meta VALUES ('current',?)",
                    (json_text(value),),
                )
                writer.sync()
                db.commit()
            except BaseException:
                db.rollback()
                writer.rollback((state(db) or {}).get("vector_rows", 1))
                raise
            finally:
                writer.close()
            manifest(db, output)
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if publish:
        publish_index(output)
    result = dict(
        success=True,
        mode=mode,
        **changes,
        graph_build_id=gs["build_id"],
        embedding_generation=info["embedding_generation"],
        elapsed_seconds=round(time.perf_counter() - started, 3),
        published=publish,
    )
    write_json_atomic(output / "build-summary.json", result)
    return result
