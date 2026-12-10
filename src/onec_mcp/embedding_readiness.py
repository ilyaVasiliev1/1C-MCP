"""Freeze and validate full configuration/reference inputs, without embedding.

Reads existing corpora, counts tokens locally with Voyage's published tokenizer,
and records content-addressed jobs and bounded batches. Never sends source text
to a service. Historical corpus privacy flags are not rewritten.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import time

from .common import digest, json_text
from .pipeline import file_hash
from .voyage import MODEL, DIMENSIONS


DOCUMENT_PREFIX = "Represent the document for retrieval: "
CONTEXT_LIMIT = 32000
BATCH_TOKEN_BUDGET = 950000  # Provider maximum is 1M for voyage-4-lite.
BATCH_BYTE_BUDGET = 800000
BATCH_ITEMS = 256


def verify_sources(graph, output, staged=False):
    """Rehash every inventoried source file and recheck the active local graph."""
    started = time.perf_counter()
    summary = json.loads((graph / "summary.json").read_text(encoding="utf-8"))
    issues, added, checked, byte_count = [], [], 0, 0
    for source_input in summary["inputs"]:
        parsed = Path(source_input["directory"])
        parsed_summary = json.loads(
            (parsed / "summary.json").read_text(encoding="utf-8")
        )
        source = Path(parsed_summary["source"])
        with (parsed / "manifest.jsonl").open(encoding="utf-8") as manifest:
            rows = [json.loads(line) for line in manifest]
        if file_hash(parsed / "manifest.jsonl") != source_input["manifest_sha256"]:
            raise ValueError("Parse manifest changed after graph assembly")

        def verify(row):
            p = source / row["path"]
            if not p.is_file():
                return {
                    "path": row["path"],
                    "namespace": source_input["namespace"],
                    "issue": "missing",
                }
            if file_hash(p) != row["sha256"]:
                return {
                    "path": row["path"],
                    "namespace": source_input["namespace"],
                    "issue": "changed",
                }
            return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            issues.extend(result for result in pool.map(verify, rows) if result)
        actual = {
            p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()
        }
        added.extend(sorted(actual - {r["path"] for r in rows}))
        checked += len(rows)
        byte_count += sum(r["size"] for r in rows)
    freshness = {
        "success": not issues and not added,
        "files_checked": checked,
        "bytes_checked": byte_count,
        "issues": issues,
        "added_paths": added,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (output / "source-freshness.json").write_text(
        json.dumps(freshness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if staged:
        db = sqlite3.connect(
            (graph / "staging.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
        nodes = db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edges = db.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        dangling = db.execute(
            "SELECT COUNT(*) FROM edges e LEFT JOIN nodes a ON a.id=e.source LEFT JOIN nodes b ON b.id=e.target WHERE a.id IS NULL OR b.id IS NULL"
        ).fetchone()[0]
        db.close()
        live = {
            "success": summary["success"]
            and nodes == summary["nodes"]
            and edges == summary["relationships"]
            and dangling == 0,
            "build_id": summary["build_id"],
            "nodes": nodes,
            "relationships": edges,
            "validation_target": "staged_graph",
            "read_only": True,
        }
        (output / "neo4j-readiness.json").write_text(
            json.dumps(live, indent=2) + "\n", encoding="utf-8"
        )
        return freshness, live
    from .neo4j import query

    nodes = query("MATCH (n) RETURN count(n) AS count")[0]["count"]
    edges = query("MATCH ()-[r]->() RETURN count(r) AS count")[0]["count"]
    active = [
        r["build_id"]
        for r in query("MATCH (p:Project) RETURN p.active_build_id AS build_id")
    ]
    controls = {}
    live = {
        "success": nodes == summary["nodes"]
        and edges == summary["relationships"]
        and active == [summary["build_id"]]
        and all(controls.values()),
        "build_id": summary["build_id"],
        "active_build_ids": active,
        "nodes": nodes,
        "relationships": edges,
        "controls": controls,
        "read_only": True,
    }
    (output / "neo4j-readiness.json").write_text(
        json.dumps(live, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return freshness, live


def pack_batches(rows):
    batch, tokens, size = [], 0, 0
    for key, n_tokens, n_bytes in rows:
        if n_tokens > CONTEXT_LIMIT or n_bytes > BATCH_BYTE_BUDGET:
            raise ValueError("An input exceeds the configured budget")
        if batch and (
            len(batch) == BATCH_ITEMS
            or tokens + n_tokens > BATCH_TOKEN_BUDGET
            or size + n_bytes > BATCH_BYTE_BUDGET
        ):
            yield batch, tokens, size
            batch, tokens, size = [], 0, 0
        batch.append(key)
        tokens += n_tokens
        size += n_bytes
    if batch:
        yield batch, tokens, size


def input_rows(directory, label):
    c = sqlite3.connect(
        (directory / "corpus.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    if label == "configuration":
        query = "SELECT f.id,f.document_id,d.source_node_id,d.kind,f.embedding_input,f.input_sha256 FROM fragments f JOIN documents d ON d.id=f.document_id ORDER BY f.rowid"
        for row in c.execute(query):
            yield row
    else:
        for fid, pid, text, record in c.execute(
            "SELECT id,page_id,embedding_input,record_json FROM fragments ORDER BY rowid"
        ):
            r = json.loads(record)
            yield fid, pid, None, "PlatformReference", text, r["input_sha256"]
    c.close()


def prepare(
    configuration,
    reference,
    graph,
    tokenizer_dir,
    output,
    cache=None,
    staged=False,
    previous=None,
):
    # Rayon is the tokenizer's worker pool, not additional Python processes.
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    from tokenizers import Tokenizer

    started = time.perf_counter()
    configuration, reference, graph, tokenizer_dir, output = (
        Path(p).resolve()
        for p in (configuration, reference, graph, tokenizer_dir, output)
    )
    for source in (configuration, reference, graph, tokenizer_dir):
        if (
            source == output
            or output.is_relative_to(source)
            or source.is_relative_to(output)
        ):
            raise ValueError(
                "Readiness artifacts must be separate from input artifacts"
            )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "inputs.sqlite").exists():
        raise FileExistsError(
            "Choose a fresh output directory; prepared inputs are immutable"
        )
    provenance = json.loads(
        (tokenizer_dir / "provenance.json").read_text(encoding="utf-8")
    )
    if (
        file_hash(tokenizer_dir / "tokenizer.json")
        != provenance["files"]["tokenizer.json"]["sha256"]
    ):
        raise ValueError("Tokenizer fingerprint mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    token_profile = digest(
        json_text(
            [
                DOCUMENT_PREFIX,
                provenance["files"]["tokenizer.json"]["sha256"],
                version("tokenizers"),
            ]
        ).encode()
    )
    token_cache = {}
    if previous:
        previous = Path(previous)
        prior = json.loads((previous / "manifest.json").read_text(encoding="utf-8"))
        legacy = (
            prior.get("tokenizer_profile_sha256") is None
            and DOCUMENT_PREFIX == "Represent the document for retrieval: "
            and prior["tokenizer"]["files"]["tokenizer.json"]["sha256"]
            == provenance["files"]["tokenizer.json"]["sha256"]
            and prior["tokenizer"]["library_version"] == version("tokenizers")
        )
        if prior.get("tokenizer_profile_sha256") == token_profile or legacy:
            old = sqlite3.connect(
                (previous / "inputs.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
            token_cache = {
                r[0]: (r[1], r[2])
                for r in old.execute(
                    "SELECT input_sha256,raw_tokens,document_tokens FROM jobs"
                )
            }
            old.close()
    summaries = {
        "configuration": json.loads(
            (configuration / "summary.json").read_text(encoding="utf-8")
        ),
        "reference": json.loads(
            (reference / "summary.json").read_text(encoding="utf-8")
        ),
    }
    graph_summary = json.loads((graph / "summary.json").read_text(encoding="utf-8"))
    verify_sources(graph, output, staged=staged)
    checks = {}
    for label, directory in (
        ("configuration", configuration),
        ("reference", reference),
    ):
        checks[label + "_validated"] = (
            summaries[label]["success"]
            and json.loads((directory / "validation.json").read_text(encoding="utf-8"))[
                "success"
            ]
        )
    checks["corpus_matches_graph_build"] = (
        summaries["configuration"]["graph_build_id"] == graph_summary["build_id"]
    )
    for name in ("source-freshness", "neo4j-readiness"):
        checks[name] = json.loads(
            (output / (name + ".json")).read_text(encoding="utf-8")
        )["success"]
    if not all(checks.values()):
        raise ValueError("Source/graph/corpus validation must pass before preparation")
    fingerprints = {
        label: file_hash(path / "summary.json")
        for label, path in (
            ("configuration", configuration),
            ("reference", reference),
            ("graph", graph),
        )
    }
    db = sqlite3.connect(output / "inputs.sqlite", uri=True)
    db.executescript("""
      PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
      CREATE TABLE inputs(corpus TEXT,fragment_id TEXT,document_id TEXT,node_id TEXT,kind TEXT,job_key TEXT,
                          PRIMARY KEY(corpus,fragment_id));
      CREATE INDEX inputs_job ON inputs(job_key);
      CREATE TABLE jobs(job_key TEXT PRIMARY KEY,input_sha256 TEXT,corpus TEXT,fragment_id TEXT,
                        raw_tokens INTEGER,document_tokens INTEGER,input_bytes INTEGER,cached INTEGER,batch_id INTEGER);
      CREATE TABLE batches(id INTEGER PRIMARY KEY,inputs INTEGER,document_tokens INTEGER,input_bytes INTEGER);
    """)
    cache_keys = set()
    if cache:
        from .vector_cache import rows

        cache_keys.update(key for key, _ in rows(cache))
    counts = {}
    for label, directory in (
        ("configuration", configuration),
        ("reference", reference),
    ):
        totals = defaultdict(int)
        pending = []
        last_progress = time.monotonic()

        def flush():
            texts = [row[4] for row in pending]
            missing = [i for i, row in enumerate(pending) if row[5] not in token_cache]
            raw = (
                tokenizer.encode_batch(
                    [texts[i] for i in missing], add_special_tokens=True
                )
                if missing
                else []
            )
            raw_counts = [len(e.ids) for e in raw]
            del raw
            prefixed = (
                tokenizer.encode_batch(
                    [DOCUMENT_PREFIX + texts[i] for i in missing],
                    add_special_tokens=True,
                )
                if missing
                else []
            )
            computed = {
                pending[i][5]: (raw_count, len(enc.ids))
                for i, raw_count, enc in zip(missing, raw_counts, prefixed)
            }
            for row in pending:
                fid, did, nid, kind, text, sha = row
                if digest(text.encode()) != sha or not text.strip():
                    raise ValueError(
                        "Input is empty or changed after corpus validation"
                    )
                raw_count, n = token_cache.get(sha, computed.get(sha))
                if n > CONTEXT_LIMIT:
                    raise ValueError(
                        "Input exceeds model context; must be split without truncation"
                    )
                key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
                db.execute(
                    "INSERT INTO inputs VALUES (?,?,?,?,?,?)",
                    (label, fid, did, nid, kind, key),
                )
                db.execute(
                    "INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,NULL)",
                    (
                        key,
                        sha,
                        label,
                        fid,
                        raw_count,
                        n,
                        len(text.encode()),
                        int(key in cache_keys),
                    ),
                )
                totals["fragments"] += 1
                totals["input_characters"] += len(text)
                totals["raw_tokens"] += raw_count
                totals["tokens_with_document_prefix"] += n
                totals["max_tokens_with_document_prefix"] = max(
                    totals["max_tokens_with_document_prefix"], n
                )
            pending.clear()
            db.commit()

        for row in input_rows(directory, label):
            pending.append(row)
            if len(pending) == 128:
                flush()
                if time.monotonic() - last_progress >= 10:
                    print(
                        json_text(
                            {
                                "corpus": label,
                                "fragments_checked": totals["fragments"],
                                "elapsed_seconds": round(
                                    time.perf_counter() - started, 1
                                ),
                            }
                        ),
                        flush=True,
                    )
                    last_progress = time.monotonic()
        if pending:
            flush()
        checks[label + "_all_fragments"] = (
            totals["fragments"] == summaries[label]["fragments"]
        )
        counts[label] = dict(totals)
    batch_rows = db.execute(
        "SELECT job_key,document_tokens,input_bytes FROM jobs WHERE cached=0 ORDER BY rowid"
    )
    for number, (keys, tokens, size) in enumerate(pack_batches(batch_rows), 1):
        db.execute(
            "INSERT INTO batches VALUES (?,?,?,?)", (number, len(keys), tokens, size)
        )
        db.executemany(
            "UPDATE jobs SET batch_id=? WHERE job_key=?", ((number, k) for k in keys)
        )
    db.commit()
    checks["every_uncached_job_batched"] = (
        db.execute(
            "SELECT COUNT(*) FROM jobs WHERE cached=0 AND batch_id IS NULL"
        ).fetchone()[0]
        == 0
    )
    checks["no_input_lost"] = (
        db.execute(
            "SELECT COUNT(*) FROM inputs i LEFT JOIN jobs j ON j.job_key=i.job_key WHERE j.job_key IS NULL"
        ).fetchone()[0]
        == 0
    )
    checks["input_summaries_unchanged"] = fingerprints == {
        label: file_hash(path / "summary.json")
        for label, path in (
            ("configuration", configuration),
            ("reference", reference),
            ("graph", graph),
        )
    }
    checks["sqlite_integrity"] = db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    jobs = db.execute(
        "SELECT COUNT(*),SUM(raw_tokens),SUM(document_tokens),SUM(cached),SUM(CASE WHEN cached=0 THEN raw_tokens ELSE 0 END) FROM jobs"
    ).fetchone()
    result = {
        "schema_version": 1,
        "ready": all(checks.values()),
        "embedding_started": False,
        "embedding_api_calls": 0,
        "policy": "full_bsl_including_empty_routines_no_outline_substitution",
        "corpora": {
            label: {
                "directory": str(path),
                "summary_sha256": fingerprints[label],
                **counts[label],
            }
            for label, path in (
                ("configuration", configuration),
                ("reference", reference),
            )
        },
        "graph": {
            "directory": str(graph),
            "build_id": graph_summary["build_id"],
            "summary_sha256": fingerprints["graph"],
            "nodes": graph_summary["nodes"],
            "relationships": graph_summary["relationships"],
        },
        "profile": {
            "model": MODEL,
            "dimensions": DIMENSIONS,
            "dtype": "float32",
            "input_type": "document",
            "query_input_type": "query",
            "encoding": "base64",
            "truncation": False,
        },
        "tokenizer": {
            **provenance,
            "directory": str(tokenizer_dir),
            "library_version": version("tokenizers"),
            "padding": False,
            "truncation": False,
            "rayon_threads": int(os.environ["RAYON_NUM_THREADS"]),
        },
        "tokenizer_profile_sha256": token_profile,
        "jobs": {
            "unique_inputs": jobs[0],
            "raw_tokens": jobs[1],
            "tokens_with_document_prefix": jobs[2],
            "reusable_cached_vectors": jobs[3],
            "new_raw_tokens": jobs[4],
            "batches": db.execute("SELECT COUNT(*) FROM batches").fetchone()[0],
        },
        "batch_limits": {
            "inputs": BATCH_ITEMS,
            "tokens_with_document_prefix": BATCH_TOKEN_BUDGET,
            "input_bytes": BATCH_BYTE_BUDGET,
            "context_tokens": CONTEXT_LIMIT,
        },
        "checks": checks,
        "limitations": graph_summary["limits"] + summaries["reference"]["limitations"],
        "token_count_note": "Local counts with the published tokenizer, not a guarantee of billed API usage. Document-prefixed counts are used for conservative context/batch checks.",
        "historical_flags": "Original corpus external_embedding_allowed=false flags are historical. This readiness manifest does not start API work or rewrite source artifacts.",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    result["input_registry_sha256"] = file_hash(output / "inputs.sqlite")
    result["producer_sha256"] = file_hash(Path(__file__))
    (output / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("configuration", "reference", "graph", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--cache", type=Path, help="Validated previous full embedding directory"
    )
    a = p.parse_args()
    result = prepare(
        a.configuration, a.reference, a.graph, a.tokenizer, a.output, a.cache
    )
    print(
        json_text(
            {
                "ready": result["ready"],
                "corpora": result["corpora"],
                "jobs": result["jobs"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
    )
    raise SystemExit(0 if result["ready"] else 1)


if __name__ == "__main__":
    main()


def prepare_text(configuration, reference, graph, output):
    """Freeze text inputs without downloading a tokenizer or calling an API."""
    configuration, reference, graph, output = map(
        lambda p: Path(p).resolve(), (configuration, reference, graph, output)
    )
    output.mkdir(parents=True, exist_ok=True)
    registry = output / "inputs.sqlite"
    if registry.exists():
        raise ValueError("Choose an empty readiness directory")
    gs = json.loads((graph / "summary.json").read_text(encoding="utf-8"))
    counts = {}
    verify_sources(graph, output, staged=True)
    if not all(
        json.loads((output / (name + ".json")).read_text(encoding="utf-8"))["success"]
        for name in ("source-freshness", "neo4j-readiness")
    ):
        raise ValueError("Source/graph validation failed")
    db = sqlite3.connect(registry, uri=True)
    try:
        db.executescript(
            "CREATE TABLE inputs(corpus TEXT,fragment_id TEXT,document_id TEXT,node_id TEXT,kind TEXT,job_key TEXT,PRIMARY KEY(corpus,fragment_id)); CREATE INDEX inputs_job ON inputs(job_key); CREATE TABLE jobs(job_key TEXT PRIMARY KEY,input_sha256 TEXT,corpus TEXT,fragment_id TEXT,raw_tokens INTEGER,document_tokens INTEGER,input_bytes INTEGER,cached INTEGER,batch_id INTEGER); CREATE TABLE batches(id INTEGER PRIMARY KEY,inputs INTEGER,document_tokens INTEGER,input_bytes INTEGER);"
        )
        for label, directory in (
            ("configuration", configuration),
            ("reference", reference),
        ):
            if not json.loads(
                (directory / "validation.json").read_text(encoding="utf-8")
            )["success"]:
                raise ValueError("Corpus validation failed: " + label)
            count = 0
            for fid, did, nid, kind, text, sha in input_rows(directory, label):
                if digest(text.encode()) != sha:
                    raise ValueError("Fragment changed")
                key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
                db.execute(
                    "INSERT INTO inputs VALUES (?,?,?,?,?,?)",
                    (label, fid, did, nid, kind, key),
                )
                db.execute(
                    "INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,NULL,NULL,?,0,NULL)",
                    (key, sha, label, fid, len(text.encode())),
                )
                count += 1
            counts[label] = {"directory": str(directory), "fragments": count}
        db.commit()
        unique = db.execute("SELECT count(*) FROM jobs").fetchone()[0]
    finally:
        db.close()
    result = {
        "ready": True,
        "schema_version": 1,
        "text_only": True,
        "embedding_api_calls": 0,
        "profile": {"model": MODEL, "dimensions": DIMENSIONS},
        "producer_sha256": file_hash(Path(__file__)),
        "corpora": counts,
        "graph": {
            "directory": str(graph),
            "build_id": gs["build_id"],
            "nodes": gs["nodes"],
            "relationships": gs["relationships"],
        },
        "jobs": {"unique_inputs": unique},
        "input_registry_sha256": file_hash(registry),
    }
    (output / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def ensure_tokenizer(directory):
    """Fetch only pinned tokenizer JSON files; never import remote Python code."""
    from urllib.request import urlopen

    directory = Path(directory).resolve()
    hashes = {
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "58c4abbc36eeccd8b3c8453f262225e8f2803855c88790760b618f4cd9e43be9",
    }
    revision = "0335ddf7698395712e3220733b4079006951cfef"
    if (directory / "provenance.json").exists():
        provenance = json.loads(
            (directory / "provenance.json").read_text(encoding="utf-8")
        )
        if (
            provenance.get("files", {}).get("tokenizer.json", {}).get("sha256")
            != hashes["tokenizer.json"]
        ):
            raise ValueError("Tokenizer does not match the embedding profile")
        for name, info in provenance["files"].items():
            if Path(name).name != name or file_hash(directory / name) != info["sha256"]:
                raise ValueError("Tokenizer fingerprint mismatch")
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, expected in hashes.items():
        target = directory / name
        if target.exists():
            raw = target.read_bytes()
        else:
            url = f"https://huggingface.co/MongoDB/voyage-4-lite/resolve/{revision}/{name}"
            with urlopen(url, timeout=60) as response:
                raw = response.read(10 * 1024 * 1024 + 1)
        if len(raw) > 10 * 1024 * 1024 or digest(raw) != expected:
            raise ValueError("Published tokenizer checksum mismatch: " + name)
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(target)
        files[name] = {"sha256": expected, "bytes": len(raw)}
    provenance = {
        "resolved_repository": "MongoDB/voyage-4-lite",
        "revision": revision,
        "files": files,
        "remote_code_executed": False,
    }
    (directory / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return directory
