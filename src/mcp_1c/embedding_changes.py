"""Durable graph-to-embedding outbox, committed with the local graph patch."""


def ensure_schema(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS embedding_revisions(seq INTEGER PRIMARY KEY,build_id TEXT UNIQUE,parent_build_id TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS embedding_changes(seq INTEGER,node_id TEXT,PRIMARY KEY(seq,node_id))"
    )


def record_patch(db, build_id, parent_build_id, patch):
    seq = db.execute(
        "INSERT INTO embedding_revisions(build_id,parent_build_id) VALUES (?,?)",
        (build_id, parent_build_id),
    ).lastrowid
    ids = {r[0] for key in ("nodes_before", "nodes_after") for r in patch[key]}
    ids.update(
        n for key in ("edges_before", "edges_after") for r in patch[key] for n in r[1:3]
    )
    db.executemany(
        "INSERT INTO embedding_changes VALUES (?,?)", ((seq, n) for n in sorted(ids))
    )
