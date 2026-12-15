"""Lossless sharing between the builder and its published, versioned search index."""

import json
import mmap
import sqlite3
from contextlib import closing
from pathlib import Path

from .search_vectors import ROW_BYTES


def normalize_edges(db):
    """For an offline candidate copy only. Do not edit the live file during conversion."""
    if db.execute(
        "SELECT type FROM sqlite_master WHERE name='inc_edge_files'"
    ).fetchone() == ("view",):
        return
    db.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE owner_paths(id INTEGER PRIMARY KEY, ns TEXT NOT NULL, path TEXT NOT NULL, UNIQUE(ns,path));
        CREATE TABLE edge_owners(edge_id TEXT NOT NULL, path_id INTEGER NOT NULL,
            PRIMARY KEY(path_id,edge_id)) WITHOUT ROWID;
        INSERT INTO owner_paths(ns,path) SELECT DISTINCT ns,path FROM inc_edge_files;
        INSERT INTO edge_owners SELECT e.edge_id,p.id FROM inc_edge_files e
          JOIN owner_paths p ON p.ns=e.ns AND p.path=e.path;
        CREATE INDEX owners_by_edge ON edge_owners(edge_id);
    """)
    if (
        db.execute("SELECT count(*) FROM inc_edge_files").fetchone()
        != db.execute("SELECT count(*) FROM edge_owners").fetchone()
        or db.execute(
            "SELECT 1 FROM edge_owners o JOIN owner_paths p ON o.path_id=p.id WHERE NOT EXISTS (SELECT 1 FROM inc_edge_files e WHERE e.edge_id=o.edge_id AND e.ns=p.ns AND e.path=p.path) LIMIT 1"
        ).fetchone()
    ):
        db.rollback()
        raise ValueError("Edge ownership conversion failed")
    db.execute("DROP TABLE inc_edge_files")
    db.execute(
        """CREATE VIEW inc_edge_files AS SELECT e.edge_id,p.ns,p.path FROM owner_paths p JOIN edge_owners e ON p.id=e.path_id"""
    )
    db.execute("""CREATE TRIGGER add_edge_owner INSTEAD OF INSERT ON inc_edge_files BEGIN
        INSERT OR IGNORE INTO owner_paths(ns,path) VALUES(new.ns,new.path);
        INSERT OR IGNORE INTO edge_owners SELECT new.edge_id,id FROM owner_paths WHERE ns=new.ns AND path=new.path;
    END""")
    db.execute("""CREATE TRIGGER delete_edge_owner INSTEAD OF DELETE ON inc_edge_files BEGIN
        DELETE FROM edge_owners WHERE edge_id=old.edge_id AND path_id=(SELECT id FROM owner_paths WHERE ns=old.ns AND path=old.path);
        DELETE FROM owner_paths WHERE ns=old.ns AND path=old.path AND NOT EXISTS(SELECT 1 FROM edge_owners WHERE path_id=owner_paths.id);
    END""")
    db.commit()


def metadata(db, key, schema="main"):
    row = db.execute(f"SELECT value FROM {schema}.meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def attach_reader(db, index):
    index = Path(index).resolve()
    db.execute(
        "ATTACH DATABASE ? AS published",
        ((index / "index.sqlite").as_uri() + "?mode=ro",),
    )
    info = metadata(db, "current", "published")
    if (
        not info
        or not info["ready"]
        or info["vector_file"] not in ("vectors.f32", "vectors.next.f32")
    ):
        raise ValueError("Invalid backing index")
    with (index / info["vector_file"]).open("rb") as f:
        matrix = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if len(matrix) < info["vector_rows"] * ROW_BYTES:
        matrix.close()
        raise ValueError("Incomplete backing matrix")

    def get_row(i):
        if not i or i >= info["vector_rows"]:
            raise ValueError("Missing vector")
        return matrix[i * ROW_BYTES : (i + 1) * ROW_BYTES]

    db.create_function("matrix_row", 1, get_row)
    return info


def shared_views(db, directory):
    """Resolve missing payloads by stable keys, including during independent full rebuilds."""
    marker = metadata(db, "shared")
    if not marker:
        return
    info = attach_reader(db, Path(directory).parent / "search")
    current = metadata(db, "current")
    if info["embedding_generation"] not in {marker, current["embedding_generation"]}:
        raise ValueError("Wrong backing search generation")
    db.execute("""CREATE TEMP VIEW documents AS
        SELECT d.id,d.source_node_id,d.corpus,d.kind,d.name,coalesce(d.text,s.text) text,
          CASE WHEN d.text IS NULL THEN s.header ELSE d.header END header,d.source_json
        FROM main.documents d LEFT JOIN published.documents s ON s.original_id=d.id""")
    db.execute("""CREATE TEMP VIEW fragments AS
        SELECT f.id,f.document_id,f.start,f.end,f.input_sha256,coalesce(f.embedding_input,c.embedding_input) embedding_input,f.job_key
        FROM main.fragments f LEFT JOIN published.chunks c ON c.original_id=f.id""")
    db.execute("""CREATE TEMP VIEW vectors AS
        SELECT v.job_key,CASE WHEN length(v.vector)=0 THEN matrix_row(s.id) ELSE v.vector END vector,v.producer_model
        FROM main.vectors v LEFT JOIN published.vectors s ON s.job_key=v.job_key AND s.active=1""")


def share(db, index, *, initial=False):
    """Drop only byte-identical committed payloads. Staging and accounting remain independent."""
    marker = metadata(db, "shared")
    if not marker and not initial:
        return
    current = metadata(db, "current")
    info = attach_reader(db, index)
    if (
        current["embedding_generation"] != info["embedding_generation"]
        or current["graph_build_id"] != info["graph_build_id"]
    ):
        raise ValueError("Index and store disagree")
    if marker == info["embedding_generation"]:
        return
    db.execute("BEGIN IMMEDIATE")
    if marker:
        start = db.execute(
            "SELECT seq FROM embedding_publications WHERE generation=?", (marker,)
        ).fetchone()
        if not start:
            raise ValueError("Cannot identify previous publication")
        db.execute("CREATE TEMP TABLE dirty(id TEXT PRIMARY KEY) WITHOUT ROWID")
        db.execute(
            "INSERT OR IGNORE INTO dirty SELECT document_id FROM document_changes WHERE seq>?",
            start,
        )
    docs = "d.id IN (SELECT id FROM dirty) AND " if marker else ""
    frags = "f.document_id IN (SELECT id FROM dirty) AND " if marker else ""
    vecs = (
        "v.job_key IN (SELECT job_key FROM main.fragments WHERE document_id IN (SELECT id FROM dirty)) AND "
        if marker
        else ""
    )
    db.execute(f"""UPDATE main.documents AS d SET text=NULL,header=NULL WHERE {docs}d.text IS NOT NULL AND EXISTS(
         SELECT 1 FROM published.documents s WHERE s.original_id=d.id AND s.text IS d.text AND s.header IS d.header)""")
    db.execute(f"""UPDATE main.fragments AS f SET embedding_input=NULL WHERE {frags}f.embedding_input IS NOT NULL AND EXISTS(
         SELECT 1 FROM published.chunks c WHERE c.original_id=f.id AND c.embedding_input IS f.embedding_input)""")
    db.execute(f"""UPDATE main.vectors AS v SET vector=X'' WHERE {vecs}length(v.vector)>0 AND EXISTS(
         SELECT 1 FROM published.vectors s WHERE s.job_key=v.job_key AND s.active=1 AND matrix_row(s.id)=v.vector)""")
    db.execute(
        "INSERT OR REPLACE INTO meta(key,value) VALUES ('shared',?)",
        (json.dumps(info["embedding_generation"]),),
    )
    db.commit()


def finish_shared(root):
    from .common import file_lock
    from .neo4j import graph_lock

    folder = root / "processing/embeddings"
    index = root / "processing/search"
    if not (folder / "embeddings.sqlite").exists():
        return
    with (
        file_lock(folder / ".lock"),
        file_lock(index / ".lock"),
        graph_lock(),
        closing(sqlite3.connect(folder / "embeddings.sqlite", uri=True)) as db,
    ):
        share(db, index)


def optimize_snapshot(copy, index, *, restage=False):
    """Convert a *detached*, unpublished builder SQLite snapshot. Caller owns the file."""
    copy = Path(copy).resolve()
    index = Path(index).resolve()
    if (
        copy.parent == index
        or copy.parent == index.parent / "embeddings"
        or copy.parent
        in {index.parent / "graph", index.parent.parent / "knowledge/graph"}
    ):
        raise ValueError("Conversion requires a separate snapshot")
    with closing(sqlite3.connect(copy, uri=True)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA cache_size=-98304")
        db.execute("PRAGMA temp_store=FILE")
        if copy.name == "staging.sqlite":
            normalize_edges(db)
        elif copy.name == "embeddings.sqlite":
            if restage:
                # The processor fingerprint changes with the edge schema. Keep every paid vector
                # and the full attempts ledger, and regenerate only unpublished descriptors.
                if db.execute(
                    "SELECT 1 FROM attempts WHERE state IN ('inflight','unknown')"
                ).fetchone():
                    raise ValueError("Reconcile pending external calls first")
                pending = metadata(db, "pending")
                if pending and pending.get("mode") != "delta":
                    raise ValueError("Unexpected unfinished full build")
                for table in (
                    "staged_dependencies",
                    "staged_removed",
                    "staged_documents",
                    "staged_fragments",
                ):
                    db.execute("DELETE FROM " + table)
                db.execute("DELETE FROM meta WHERE key='pending'")
                db.commit()
            share(db, index, initial=True)
        else:
            raise ValueError("Unrecognized database")
        db.execute("VACUUM main")
        if (
            db.execute("PRAGMA main.quick_check").fetchall() != [("ok",)]
            or db.execute("PRAGMA main.foreign_key_check").fetchone()
        ):
            raise ValueError("Snapshot validation failed")
