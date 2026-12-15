"""Full/delta document embeddings with content reuse and atomic publication.

Search indexing is a separate stage. No network calls unless explicitly enabled.
"""

from contextlib import closing, nullcontext
import json
from pathlib import Path
import re
import sqlite3
import time
import uuid

import numpy as np

from . import settings, voyage
from .common import digest, json_text, file_lock, write_json_atomic
from .configuration_processing import file_hash
from .embedding_texts import TextBuilder, split_document, token_bound, RENDERER_VERSION
from .neo4j import graph_lock
from .neo4j_update import current_summary

SCHEMA = 2


def profile():
    return dict(
        model=voyage.MODEL,
        embedding_space="voyage-4",
        dimensions=voyage.DIMENSIONS,
        input_type="document",
        dtype="float32",
        renderer=RENDERER_VERSION,
        renderer_sha256=file_hash(Path(__file__).with_name("embedding_texts.py")),
        chunk_chars=4000,
        overlap_chars=300,
    )


def job_key(text):
    # Keep the original Lite key as the canonical key for the compatible 4 family.
    # Actual producer models are retained per vector, never relabelled as Lite.
    return digest(
        json_text(
            [voyage.MODEL, voyage.DIMENSIONS, "document", digest(text.encode())]
        ).encode()
    )


def vector_bytes(vector, cached=False):
    array = (
        np.frombuffer(vector, dtype="<f4")
        if isinstance(vector, bytes)
        else np.asarray(vector, dtype="<f4")
    )
    if array.shape != (voyage.DIMENSIONS,) or not np.isfinite(array).all():
        raise ValueError("Invalid embedding dimensions or non-finite values")
    norm = float(np.linalg.norm(array.astype(np.float64)))
    if norm <= 0 or cached and not np.isclose(norm, 1, atol=1e-4):
        raise ValueError("Invalid embedding norm")
    return (array / norm).astype("<f4").tobytes()


def open_store(output):
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = output / "embeddings.sqlite"
    db = sqlite3.connect(path, timeout=30)
    path.chmod(0o600)
    db.executescript("""
      PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON;
      CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,source_node_id TEXT,corpus TEXT,kind TEXT,name TEXT,text TEXT,header TEXT,source_json TEXT);
      CREATE INDEX IF NOT EXISTS document_node ON documents(source_node_id);
      CREATE TABLE IF NOT EXISTS vectors(job_key TEXT PRIMARY KEY,vector BLOB NOT NULL);
      CREATE TABLE IF NOT EXISTS fragments(id TEXT PRIMARY KEY,document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,start INTEGER,end INTEGER,input_sha256 TEXT,embedding_input TEXT,job_key TEXT NOT NULL REFERENCES vectors(job_key));
      CREATE INDEX IF NOT EXISTS fragment_document ON fragments(document_id);
      CREATE INDEX IF NOT EXISTS fragment_job ON fragments(job_key);
      CREATE TABLE IF NOT EXISTS dependencies(document_id TEXT REFERENCES documents(id) ON DELETE CASCADE,node_id TEXT,PRIMARY KEY(document_id,node_id));
      CREATE INDEX IF NOT EXISTS dependency_node ON dependencies(node_id,document_id);
      CREATE TABLE IF NOT EXISTS staged_documents(id TEXT PRIMARY KEY,source_node_id TEXT,corpus TEXT,kind TEXT,name TEXT,text TEXT,header TEXT,source_json TEXT);
      CREATE TABLE IF NOT EXISTS staged_fragments(id TEXT PRIMARY KEY,document_id TEXT,start INTEGER,end INTEGER,input_sha256 TEXT,embedding_input TEXT,job_key TEXT);
      CREATE INDEX IF NOT EXISTS staged_job ON staged_fragments(job_key);
      CREATE TABLE IF NOT EXISTS staged_dependencies(document_id TEXT,node_id TEXT,PRIMARY KEY(document_id,node_id));
      CREATE TABLE IF NOT EXISTS staged_removed(id TEXT PRIMARY KEY);
      CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,batch_key TEXT,state TEXT,reserved_tokens INTEGER,tokens INTEGER,error TEXT);
      CREATE TABLE IF NOT EXISTS embedding_publications(seq INTEGER PRIMARY KEY,generation TEXT UNIQUE,graph_build_id TEXT);
      CREATE TABLE IF NOT EXISTS document_changes(seq INTEGER,document_id TEXT,PRIMARY KEY(seq,document_id));
    """)
    version = db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
    if version and version[0] not in {"1", str(SCHEMA)}:
        db.close()
        raise ValueError("Unsupported embedding store schema")
    for table in ("vectors", "attempts"):
        if "producer_model" not in {
            r[1] for r in db.execute("PRAGMA table_info(" + table + ")")
        }:
            db.execute(
                "ALTER TABLE "
                + table
                + " ADD COLUMN producer_model TEXT NOT NULL DEFAULT 'voyage-4-lite'"
            )
    db.execute("INSERT OR REPLACE INTO meta VALUES ('schema',?)", (str(SCHEMA),))
    db.commit()
    return db


def meta(db, key):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def put_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json_text(value)))


def profile_matches(stored):
    stored = dict(stored)
    stored.setdefault("embedding_space", "voyage-4")
    return stored == profile()


def graph_snapshot(graph):
    if (
        not (graph / "staging.sqlite").is_file()
        or not (graph / "summary.json").is_file()
    ):
        raise ValueError(
            "Run build-graph first or pass an existing graph directory with --graph"
        )
    summary = current_summary(graph)
    if not summary.get("success"):
        raise ValueError("A successfully built graph is required")
    db = sqlite3.connect((graph / "staging.sqlite").as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA cache_size=-65536")
    db.execute("BEGIN")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='inc_state'").fetchone():
        dirty = db.execute(
            "SELECT value FROM inc_state WHERE key='unpublished'"
        ).fetchone()
        if dirty == ("true",):
            db.close()
            raise ValueError("Graph has unpublished local changes")
    return db, summary


def graph_identity(summary):
    base = [
        x["configuration"]["uuid"]
        for x in summary["inputs"]
        if x["namespace"] == "base"
    ]
    return dict(project=summary["project"], configuration_uuid=base)


def revisions(db, after=0):
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='embedding_revisions'"
    ).fetchone():
        return []
    return db.execute(
        "SELECT seq,build_id,parent_build_id FROM embedding_revisions WHERE seq>? ORDER BY seq",
        (after,),
    ).fetchall()


def stage_document(db, doc, corpus):
    did = doc["id"]
    db.execute("INSERT INTO staged_removed VALUES (?) ON CONFLICT DO NOTHING", (did,))
    db.execute(
        "INSERT OR REPLACE INTO staged_documents VALUES (?,?,?,?,?,?,?,?)",
        (
            did,
            doc["source_node_id"],
            corpus,
            doc["kind"],
            doc["name"],
            doc["text"],
            doc["header"],
            doc["source_json"],
        ),
    )
    db.executemany(
        "INSERT OR IGNORE INTO staged_dependencies VALUES (?,?)",
        ((did, n) for n in doc["dependencies"]),
    )
    for number, (left, right, text) in enumerate(
        split_document(doc["text"], doc["header"])
    ):
        sha = digest(text.encode())
        db.execute(
            "INSERT INTO staged_fragments VALUES (?,?,?,?,?,?,?)",
            (did + f"/fragment/{number}", did, left, right, sha, text, job_key(text)),
        )


def add_reference(db, directory):
    database = directory / "corpus.sqlite"
    before = file_hash(database)
    summary_hash = file_hash(directory / "summary.json")
    summary = json.loads((directory / "summary.json").read_text())
    if not summary.get("success"):
        raise ValueError("Reference corpus must be validated")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as ref:
        ref.execute("BEGIN")
        first_fragments = {}
        for pid, text, left, right in ref.execute(
            "SELECT page_id,embedding_input,start,end FROM fragments ORDER BY page_id,start"
        ):
            if pid not in first_fragments:
                first_fragments[pid] = (text, left, right)
        for pid, title, text in ref.execute(
            "SELECT id,title,full_text FROM pages ORDER BY id"
        ):
            existing = first_fragments.get(pid)
            if not existing:
                continue
            # Preserve the platform parser's established reference context.
            suffix = text[existing[1] : existing[2]]
            if not existing[0].endswith(suffix):
                raise ValueError("Reference fragment does not match page")
            header = existing[0][: -len(suffix)].removesuffix("\n\n")
            doc = dict(
                id="reference/" + pid,
                source_node_id=None,
                kind="ReferencePage",
                name=title,
                text=text,
                header=header,
                source_json=json_text(dict(page_id=pid)),
                dependencies=set(),
            )
            stage_document(db, doc, "reference")
    if before != file_hash(database) or summary_hash != file_hash(
        directory / "summary.json"
    ):
        raise ValueError("Reference changed during preparation")
    return dict(
        directory=str(directory),
        summary_sha256=summary_hash,
        database_sha256=before,
        database_size=database.stat().st_size,
        database_mtime_ns=database.stat().st_mtime_ns,
    )


def stage(db, graph, mode, reference=None, *, preview=None):
    started = time.perf_counter()
    with graph_lock() if preview is None else nullcontext():
        if (settings.data_dir() / "runtime/neo4j-publication.json").exists():
            raise ValueError("Recover unfinished graph publication before embedding")
        source, summary = graph_snapshot(graph) if preview is None else preview
        try:
            prior = meta(db, "current")
            identity = graph_identity(summary)
            if prior and prior["graph_identity"] != identity:
                raise ValueError("Embedding store belongs to another configuration")
            if mode == "delta" and not prior:
                raise ValueError("Run full embedding first")
            if mode == "delta" and not profile_matches(prior["profile"]):
                raise ValueError(
                    "Text preparation/profile changed; run full mode to recheck content"
                )
            log = revisions(source, prior["seq"] if mode == "delta" and prior else 0)
            seq = log[-1][0] if log else (prior["seq"] if prior else 0)
            info = dict(
                mode=mode,
                graph=str(graph),
                graph_build_id=summary["build_id"],
                graph_identity=identity,
                seq=seq,
                profile=profile(),
                reference=prior.get("reference") if prior else None,
            )
            if mode == "delta":
                if reference and (
                    not info["reference"]
                    or str(reference) != info["reference"]["directory"]
                ):
                    raise ValueError("Reference changes require full mode")
                if info["reference"]:
                    saved = info["reference"]
                    reference_db = Path(saved["directory"]) / "corpus.sqlite"
                    local = settings.data_dir() / "knowledge/reference/corpus.sqlite"
                    if not reference_db.exists() and local.is_file():
                        if file_hash(local) != saved.get("database_sha256"):
                            raise ValueError("Reference snapshot differs")
                        reference_db = local
                        saved["directory"] = str(local.parent)
                        saved["database_mtime_ns"] = local.stat().st_mtime_ns
                    if (
                        file_hash(reference_db.parent / "summary.json")
                        != saved["summary_sha256"]
                        or reference_db.stat().st_size != saved["database_size"]
                        or reference_db.stat().st_mtime_ns != saved["database_mtime_ns"]
                    ):
                        raise ValueError("Reference changed; run full mode")
                if prior["graph_build_id"] == summary["build_id"]:
                    return dict(unchanged=True, **info)
                pending = [r for r in log if r[0] > prior["seq"]]
                parent = prior["graph_build_id"]
                for _, build, expected_parent in pending:
                    if expected_parent != parent:
                        raise ValueError(
                            "Graph revision chain is incomplete; run full mode"
                        )
                    parent = build
                if parent != summary["build_id"]:
                    raise ValueError(
                        "Graph changes are missing from outbox; run full mode"
                    )
                dirty = {
                    n
                    for (n,) in source.execute(
                        "SELECT DISTINCT node_id FROM embedding_changes WHERE seq>?",
                        (prior["seq"],),
                    )
                }
                candidates = set(dirty)
                removed = set()
                for nid in dirty:
                    for did, source_id in db.execute(
                        "SELECT d.id,d.source_node_id FROM documents d WHERE d.source_node_id=? UNION SELECT d.id,d.source_node_id FROM documents d JOIN dependencies p ON p.document_id=d.id WHERE p.node_id=?",
                        (nid, nid),
                    ):
                        removed.add(did)
                        if source_id:
                            candidates.add(source_id)
                builder = TextBuilder(source)

                def rows():
                    for nid in sorted(candidates):
                        row = source.execute(
                            "SELECT * FROM nodes WHERE id=?", (nid,)
                        ).fetchone()
                        if row:
                            yield row
            else:
                removed = set()
                builder = TextBuilder(source, full=True)
                if reference is None and prior and prior.get("reference"):
                    reference = Path(prior["reference"]["directory"])

                def rows():
                    return source.execute("SELECT * FROM nodes ORDER BY logical_id")

                info["reference"] = None
            db.execute("BEGIN IMMEDIATE")
            for table in (
                "staged_documents",
                "staged_fragments",
                "staged_dependencies",
                "staged_removed",
            ):
                db.execute("DELETE FROM " + table)
            if mode == "full":
                db.execute("INSERT INTO staged_removed SELECT id FROM documents")
            else:
                db.executemany(
                    "INSERT OR IGNORE INTO staged_removed VALUES (?)",
                    ((d,) for d in removed),
                )
            count = 0
            for row in rows():
                doc = builder.render(row)
                if doc:
                    stage_document(db, doc, "configuration")
                    count += 1
                    if count % 10000 == 0:
                        print(
                            json_text(dict(phase="embedding-texts", documents=count)),
                            flush=True,
                        )
            if mode == "full" and reference:
                info["reference"] = add_reference(db, reference)
            info.update(
                prepared_documents=count,
                preparation_seconds=round(time.perf_counter() - started, 3),
            )
            put_meta(db, "pending", info)
            db.commit()
            return info
        except BaseException:
            db.rollback()
            raise
        finally:
            if preview is None:
                source.close()


def cache_connection(path):
    path = Path(path).expanduser().resolve()
    legacy_profile = False
    if path.is_dir() and (path / "embeddings.sqlite").exists():
        path = path / "embeddings.sqlite"
    if path.is_dir():
        summary = json.loads((path / "summary.json").read_text())
        if (
            not summary.get("vectors_ready")
            or summary.get("model") != voyage.MODEL
            or summary.get("dimensions") != voyage.DIMENSIONS
        ):
            raise ValueError("Legacy cache profile mismatch")
        path = path / "vectors.sqlite"
        legacy_profile = True
    cache = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    tables = {
        r[0] for r in cache.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "meta" in tables:
        current = meta(cache, "current") or meta(cache, "pending")
        if (
            not current
            or current["profile"]["model"] != voyage.MODEL
            or current["profile"]["dimensions"] != voyage.DIMENSIONS
        ):
            cache.close()
            raise ValueError("Embedding cache profile mismatch")
    elif not legacy_profile:
        cache.close()
        raise ValueError("Legacy cache requires its directory with summary.json")
    if "meta" in tables:
        from .shared_storage import shared_views

        shared_views(cache, path.parent)
    return cache


def reuse_cache(db, caches):
    reused = 0
    for path in caches:
        with closing(cache_connection(path)) as cache:
            producer = (
                "producer_model"
                if "producer_model"
                in {r[1] for r in cache.execute("PRAGMA table_info(vectors)")}
                else "'voyage-4-lite'"
            )
            # Fetch only needed keys, not the entire historical matrix.
            last = ""
            while batch := db.execute(
                "SELECT DISTINCT s.job_key FROM staged_fragments s LEFT JOIN vectors v USING(job_key) WHERE s.job_key>? AND v.job_key IS NULL ORDER BY s.job_key LIMIT 500",
                (last,),
            ).fetchall():
                keys = [r[0] for r in batch]
                last = keys[-1]
                found = cache.execute(
                    "SELECT job_key,vector,"
                    + producer
                    + " FROM vectors WHERE job_key IN ("
                    + ",".join("?" for _ in keys)
                    + ")",
                    keys,
                ).fetchall()
                for key, vector, model in found:
                    if model not in voyage.COMPATIBLE_MODELS:
                        raise ValueError("Incompatible cached vector model")
                    vector_bytes(vector, cached=True)
                    db.execute(
                        "INSERT OR IGNORE INTO vectors(job_key,vector,producer_model) VALUES (?,?,?)",
                        (key, vector, model),
                    )
                    reused += 1
                db.commit()
    return reused


def missing(db):
    return db.execute(
        "SELECT count(DISTINCT s.job_key) FROM staged_fragments s LEFT JOIN vectors v USING(job_key) WHERE v.job_key IS NULL"
    ).fetchone()[0]


def dispatch(db, texts, keys, budget, baseline):
    reserved = sum(token_bound(t) for t in texts)
    used = db.execute(
        "SELECT coalesce(sum(CASE WHEN state IN ('done','abandoned') THEN tokens WHEN state IN ('inflight','unknown') THEN reserved_tokens ELSE 0 END),0) FROM attempts WHERE id>?",
        (baseline,),
    ).fetchone()[0]
    if budget <= 0 or used + reserved > budget:
        raise ValueError("Document token budget exhausted; pending work retained")
    batch_key = digest(json_text(keys).encode())
    if db.execute(
        "SELECT 1 FROM attempts WHERE batch_key=? AND state IN ('inflight','unknown')",
        (batch_key,),
    ).fetchone():
        raise ValueError(
            "Embedding response is unknown; reconcile attempt before retrying"
        )
    attempt = db.execute(
        "INSERT INTO attempts(batch_key,state,reserved_tokens,producer_model) VALUES (?,'inflight',?,?)",
        (batch_key, reserved, voyage.document_model()),
    ).lastrowid
    db.commit()
    try:
        vectors, usage = voyage.embed(texts, "document", max_attempts=1)
        if len(vectors) != len(keys):
            raise ValueError("Embedding response size mismatch")
        producer = usage.get("model", voyage.document_model())
        if producer != voyage.document_model():
            raise ValueError("Unexpected document model")
        rows = [(k, vector_bytes(v), producer) for k, v in zip(keys, vectors)]
        tokens = usage["tokens"]
        if not isinstance(tokens, int) or tokens < 0 or tokens > reserved:
            raise ValueError("Embedding usage exceeded conservative reservation")
        db.execute("BEGIN IMMEDIATE")
        db.executemany(
            "INSERT OR IGNORE INTO vectors(job_key,vector,producer_model) VALUES (?,?,?)",
            rows,
        )
        db.execute(
            "UPDATE attempts SET state='done',tokens=? WHERE id=?", (tokens, attempt)
        )
        db.commit()
        return tokens
    except Exception as exc:
        db.rollback()
        code = re.search(r"Voyage HTTP (\d{3})", str(exc))
        rejected = voyage.local_enabled() or bool(
            code and int(code[1]) in {400, 401, 403, 404, 413, 422, 429}
        )
        db.execute(
            "UPDATE attempts SET state=?,error=? WHERE id=?",
            (
                "rejected" if rejected else "unknown",
                "HTTP " + code[1] if code else type(exc).__name__,
                attempt,
            ),
        )
        db.commit()
        raise RuntimeError(
            "Document embedding failed; pending work and token accounting retained"
        ) from None


def obtain_vectors(db, caches, allow_api):
    reused = reuse_cache(db, caches)
    required = missing(db)
    if not required:
        return dict(
            ready=True,
            missing_vectors=0,
            reused_vectors=reused,
            api_calls=0,
            api_tokens=0,
        )
    if not allow_api or not settings.embedding_allowed("document"):
        return dict(
            ready=False,
            missing_vectors=required,
            reused_vectors=reused,
            api_calls=0,
            api_tokens=0,
        )
    if db.execute(
        "SELECT 1 FROM attempts WHERE state IN ('inflight','unknown')"
    ).fetchone():
        raise ValueError(
            "Uncertain document request exists; reconcile it before new API requests"
        )
    tokens = calls = 0
    # Budget belongs to this staged operation. Previously completed operations do not consume it.
    pending = meta(db, "pending")
    baseline = pending.get("attempt_baseline")
    if baseline is None:
        baseline = db.execute("SELECT coalesce(max(id),0) FROM attempts").fetchone()[0]
        pending["attempt_baseline"] = baseline
        put_meta(db, "pending", pending)
        db.commit()
    budget = int(settings.get("voyage.document_token_budget", 0))
    last = ""
    while True:
        batch = []
        size = 0
        for key, text in db.execute(
            "SELECT s.job_key,s.embedding_input FROM staged_fragments s LEFT JOIN vectors v USING(job_key) WHERE s.job_key>? AND v.job_key IS NULL GROUP BY s.job_key ORDER BY s.job_key LIMIT 128",
            (last,),
        ):
            bound = token_bound(text)
            if batch and (voyage.local_enabled() or size + bound > 900000):
                break
            batch.append((key, text))
            size += bound
        if not batch:
            break
        tokens += dispatch(
            db, [t for _, t in batch], [k for k, _ in batch], budget, baseline
        )
        last = batch[-1][0]
        calls += 1
    if missing(db):
        raise RuntimeError("Missing embedding inputs")
    return dict(
        ready=True,
        missing_vectors=0,
        reused_vectors=reused,
        api_calls=calls,
        api_tokens=tokens,
    )


def publish(db):
    info = meta(db, "pending")
    db.execute("BEGIN IMMEDIATE")
    try:
        if missing(db):
            raise ValueError("Cannot publish incomplete embeddings")
        db.execute(
            "CREATE TEMP TABLE IF NOT EXISTS obsolete_vectors(job_key TEXT PRIMARY KEY)"
        )
        db.execute("DELETE FROM obsolete_vectors")
        db.execute(
            "INSERT OR IGNORE INTO obsolete_vectors SELECT f.job_key FROM fragments f JOIN staged_removed r ON r.id=f.document_id"
        )
        # Keep unrelated documents and vectors; replace only affected mappings.
        db.execute("DELETE FROM documents WHERE id IN (SELECT id FROM staged_removed)")
        db.execute("INSERT INTO documents SELECT * FROM staged_documents")
        db.execute("INSERT INTO fragments SELECT * FROM staged_fragments")
        db.execute("INSERT INTO dependencies SELECT * FROM staged_dependencies")
        info["embedding_generation"] = uuid.uuid4().hex
        info["publication_seq"] = db.execute(
            "INSERT INTO embedding_publications(generation,graph_build_id) VALUES (?,?)",
            (info["embedding_generation"], info["graph_build_id"]),
        ).lastrowid
        db.execute(
            "INSERT INTO document_changes SELECT ?,id FROM staged_removed",
            (info["publication_seq"],),
        )
        db.execute("DELETE FROM meta WHERE key='pending'")
        for table in (
            "staged_documents",
            "staged_fragments",
            "staged_dependencies",
            "staged_removed",
        ):
            db.execute("DELETE FROM " + table)
        db.execute(
            "DELETE FROM vectors WHERE job_key IN (SELECT job_key FROM obsolete_vectors) AND NOT EXISTS(SELECT 1 FROM fragments f WHERE f.job_key=vectors.job_key)"
        )
        info["document_models"] = [
            r[0]
            for r in db.execute(
                "SELECT DISTINCT producer_model FROM vectors ORDER BY producer_model"
            )
        ]
        put_meta(db, "current", info)
        db.commit()
        return info
    except BaseException:
        db.rollback()
        raise


def embed_graph(
    graph,
    *,
    mode="full",
    output=None,
    reference=None,
    caches=(),
    allow_api=False,
    retry_unknown=False,
    discard_pending=False,
):
    if mode not in {"full", "delta"}:
        raise ValueError("Embedding mode must be full or delta")
    graph = Path(graph).expanduser().resolve()
    output = (
        Path(output or settings.data_dir() / "processing/embeddings")
        .expanduser()
        .resolve()
    )
    reference = Path(reference).expanduser().resolve() if reference else None
    caches = list(caches)
    standard_cache = settings.data_dir() / "knowledge/embeddings"
    if (
        not caches
        and standard_cache != output
        and any(
            (standard_cache / name).exists()
            for name in ("vectors.sqlite", "embeddings.sqlite")
        )
    ):
        caches = [standard_cache]
    for source in [graph, *([reference] if reference else [])]:
        if (
            output == source
            or output.is_relative_to(source)
            or source.is_relative_to(output)
        ):
            raise ValueError(
                "Embedding output must be separate from graph/reference sources"
            )
    for cache in caches:
        cache = Path(cache).expanduser().resolve()
        if cache == output or cache == output / "embeddings.sqlite":
            raise ValueError("Output cannot be its own external cache")
    started = time.perf_counter()
    with (
        file_lock(output / ".lock", label="Embedding"),
        closing(open_store(output)) as db,
    ):
        if retry_unknown:
            # Retain the entire possible cost. A repeated provider call is explicit.
            db.execute(
                "UPDATE attempts SET state='abandoned',tokens=reserved_tokens WHERE state IN ('inflight','unknown')"
            )
            db.commit()
        if discard_pending:
            for table in (
                "staged_documents",
                "staged_fragments",
                "staged_dependencies",
                "staged_removed",
            ):
                db.execute("DELETE FROM " + table)
            db.execute("DELETE FROM meta WHERE key='pending'")
            db.execute(
                "DELETE FROM vectors WHERE NOT EXISTS(SELECT 1 FROM fragments f WHERE f.job_key=vectors.job_key)"
            )
            db.commit()
        pending = meta(db, "pending")
        if pending:
            if (
                pending["graph_build_id"] != current_summary(graph)["build_id"]
                or pending["graph"] != str(graph)
                or not profile_matches(pending["profile"])
                or pending["mode"] != mode
                or reference
                and (
                    not pending.get("reference")
                    or pending["reference"]["directory"] != str(reference)
                )
            ):
                raise ValueError(
                    "Resume the existing pending embedding operation before changing inputs"
                )
            info = pending
            info["profile"] = profile()
            put_meta(db, "pending", info)
            db.commit()
        else:
            info = stage(db, graph, mode, reference)
        if info.get("unchanged"):
            result = dict(
                success=True,
                unchanged=True,
                graph_build_id=info["graph_build_id"],
                api_calls=0,
                api_tokens=0,
            )
        else:
            counts = obtain_vectors(db, caches, allow_api)
            if counts["ready"]:
                info = publish(db)
            result = dict(
                success=counts["ready"],
                pending=not counts["ready"],
                mode=info["mode"],
                graph_build_id=info["graph_build_id"],
                prepared_documents=info["prepared_documents"],
                **counts,
            )
        result.update(
            published_graph_build_id=(meta(db, "current") or {}).get("graph_build_id"),
            graph_updates_pending=current_summary(graph)["build_id"]
            != (meta(db, "current") or {}).get("graph_build_id"),
            documents=db.execute("SELECT count(*) FROM documents").fetchone()[0],
            fragments=db.execute("SELECT count(*) FROM fragments").fetchone()[0],
            vectors=db.execute("SELECT count(*) FROM vectors").fetchone()[0],
            elapsed_seconds=round(time.perf_counter() - started, 3),
            profile=info["profile"],
            database=str(output / "embeddings.sqlite"),
        )
        write_json_atomic(output / "summary.json", result)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return result
