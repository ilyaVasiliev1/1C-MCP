"""One bounded update workspace: export, delta, rebuild, reuse, validate, publish."""

from . import settings
import argparse
from contextlib import contextmanager
from .portable import lock_file, clone_file, file_users
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid

from .common import digest, json_text
from .pipeline import file_hash

ROOT = settings.workspace()
STATE = ROOT / "data/update"
POINTER = STATE / "current.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if os.name == "nt":
        return
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def lock(name="writer", shared=False, blocking=True):
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / (name + ".lock")).open("a+", encoding="utf-8") as stream:
        lock_file(stream, shared, blocking)
        yield


def fingerprint():
    from .pipeline import classify

    names = [
        "xml_parser.py",
        "bsl_parser.py",
        "common.py",
        "graph.py",
        "resolver.py",
        "model.py",
        "normalize.py",
        "configuration_corpus.py",
        "platform_reference.py",
        "search_common.py",
        "search_index.py",
    ]
    return digest(
        json_text(
            [
                [(n, file_hash(Path(__file__).parent / n)) for n in names],
                inspect.getsource(classify),
            ]
        ).encode()
    )


def current():
    if POINTER.exists():
        return read_json(POINTER)
    index = settings.index_path()
    m = read_json(index / "manifest.json")
    g = read_json(Path(m["graph"]) / "summary.json")
    return {
        "index": str(index),
        "graph": m["graph"],
        "configuration": m["corpora"]["configuration"],
        "reference": m["corpora"]["reference"],
        "ready": str(Path(m["ready_manifest"]).parent),
        "embeddings": m["embeddings"],
        "build_id": g["build_id"],
        "parsed": {i["namespace"]: i["directory"] for i in g["inputs"]},
        "project": g["project"],
        "producer": None,
        "slot": None,
    }


def code_changed(active):
    from .pipeline import implementation_hash
    from .voyage import MODEL, DIMENSIONS

    if active.get("build_id") is None:
        return True
    profile = read_json(Path(active["index"]) / "manifest.json")
    if profile["model"] != MODEL or profile["dimensions"] != DIMENSIONS:
        raise ValueError(
            "Embedding model/dimension change requires a separate vector pool; existing vectors cannot be reused"
        )
    if active.get("producer") not in (None, fingerprint()):
        return True
    if any(
        read_json(Path(p) / "summary.json")["parser_sha256"] != implementation_hash()
        for p in active["parsed"].values()
    ):
        return True
    return read_json(Path(active["ready"]) / "manifest.json").get(
        "producer_sha256"
    ) != file_hash(Path(__file__).parent / "embedding_readiness.py")


def run_ibcmd(arguments, credentials, pid=None, database=None, timeout=600):
    """Passwords go to stdin. Bound output also handles CLI EOF prompt loops."""
    command = [str(settings.platform_binary("ibcmd"))]
    if pid:
        command.append(f"--pid={int(pid)}")
    elif database:
        database = Path(database).resolve()
        if file_users(database / "1Cv8.1CD"):
            raise ValueError("File database is open; use its standalone server PID")
        arguments = [
            *arguments,
            f"--database-path={database}",
            f"--data={STATE}/export-state",
        ]
    else:
        raise ValueError("Select a running standalone server or a closed file database")
    if credentials:
        path = Path(credentials)
        if os.name != "nt" and path.stat().st_mode & 0o077:
            raise ValueError("Export credentials require mode 0600")
        secret = read_json(path)
        username = secret.get("username")
        password = secret.get("password", "")
        if (
            not isinstance(username, str)
            or not username
            or not isinstance(password, str)
        ):
            raise ValueError("Fill export credentials")
        arguments = [*arguments, "--user=" + username]
    else:
        password = ""
    # Files work on Windows too; selectors cannot poll anonymous Windows pipes.
    with tempfile.TemporaryFile() as password_input, tempfile.TemporaryFile() as output:
        password_input.write((password + "\n").encode())
        password_input.seek(0)
        process = subprocess.Popen(
            [*command, *map(str, arguments)],
            stdin=password_input,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            started = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - started > timeout:
                    raise ValueError("1C command timed out")
                if os.fstat(output.fileno()).st_size > 1024 * 1024:
                    raise ValueError("1C output limit exceeded; check authentication")
                time.sleep(0.05)
            output.seek(0)
            text = output.read(1024 * 1024 + 1).decode("utf-8", errors="replace")
            if password:
                text = text.replace(password, "[REDACTED]")
            if len(text.encode()) > 1024 * 1024:
                raise ValueError("1C output limit exceeded")
            if process.returncode:
                raise ValueError(
                    f"1C command failed (exit {process.returncode}): " + text[-1000:]
                )
            return text
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def extensions_from_text(text):
    result = []
    for block in re.split(r"\n\s*\n", text.strip()):
        fields = {}
        for line in block.splitlines():
            match = re.fullmatch(r"([a-z-]+)\s*:\s*(.*)", line.strip())
            if match:
                value = match[2]
                fields[match[1]] = json.loads(value) if value.startswith('"') else value
        if fields.get("name"):
            if fields.get("active") not in ("yes", "no"):
                raise ValueError("Unknown extension activation state")
            result.append(fields)
    if text.strip() and not result:
        remaining = [
            line
            for line in text.splitlines()
            if line.strip()
            and not re.match(
                r"^(Для выполнения операции требуется аутентификация|Пароль для |Authentication |Password for )",
                line,
            )
        ]
        if remaining:
            raise ValueError(
                "Unrecognized extension list format; refusing to omit extensions"
            )
    return result


def export_source(
    destination,
    pid=None,
    database=None,
    credentials=settings.export_credentials(),
    known_signature=None,
    baselines=None,
    known_extensions=None,
    retain_snapshot=False,
):
    """Clone a closed DB, immediately resume HTTP, export only the applied snapshot.

    Reset is allowed exclusively on our disposable clone, never on the source.
    This avoids the macOS large-CF converter/online-save problems measured here.
    """
    import sys
    from .live_server import owned_pid, database_path

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / ".snapshot"
    snapshot.mkdir()
    db = snapshot / "db"
    db.mkdir()
    started = time.perf_counter()
    pause = 0
    source = Path(database).resolve() if database else database_path()
    running = pid or (owned_pid() if not database else None)
    if running and running != owned_pid():
        raise ValueError(
            "Only the managed local standalone instance can be paused automatically"
        )

    def server(action):
        subprocess.run(
            [sys.executable, "-m", "onec_mcp.live_server", action],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=45,
        )

    try:
        with lock("readers"):
            paused = time.perf_counter()
            try:
                if running:
                    atomic_json(
                        STATE / "export-pause.json",
                        {"restart_required": True, "source": str(source)},
                    )
                    server("stop")
                for attempt in range(30):
                    opened = file_users(source / "1Cv8.1CD")
                    if not opened:
                        break
                    if not running or attempt == 29:
                        raise ValueError("Source database is open; snapshot refused")
                    time.sleep(0.1)
                clone_file(source / "1Cv8.1CD", db / "1Cv8.1CD")
            finally:
                if running:
                    server("start")
                    (STATE / "export-pause.json").unlink(missing_ok=True)
                pause = round(time.perf_counter() - paused, 3) if running else 0

        def call(args):
            return run_ibcmd(args, credentials, database=db)

        extensions = extensions_from_text(call(["config", "extension", "list"]))
        from .watcher import make_marker, parse_generation

        frozen_marker = make_marker(
            parse_generation(call(["config", "generation-id"])), extensions, source
        )

        def finish_marker():
            # Only our own reset commands can change the closed snapshot. A
            # changed generation means a draft was discarded: don't certify it.
            after = parse_generation(call(["config", "generation-id"]))
            after_extensions = extensions_from_text(
                call(["config", "extension", "list"])
            )
            marker = make_marker(after, after_extensions, source)
            return (
                frozen_marker
                if marker["fingerprint"] == frozen_marker["fingerprint"]
                else None
            )

        items = [("base", None)] + [
            (f"extension-{digest(e['name'].encode())[:12]}", e["name"])
            for e in extensions
            if e.get("active") == "yes"
        ]
        signatures = {}
        sources = {}
        if baselines is not None:
            old_extensions = {e["name"]: e for e in known_extensions or []}
            for namespace, name in items:
                now = next((e for e in extensions if e["name"] == name), None)
                prior = old_extensions.get(name)
                if (
                    name
                    and prior
                    and now
                    and prior.get("hash-sum") == now.get("hash-sum")
                    and namespace in baselines
                ):
                    continue
                options = [] if name is None else ["--extension=" + name]
                call(["config", "reset", *options])
                out = destination / namespace
                if namespace in baselines:
                    options.append("--base=" + str(baselines[namespace]))
                call(["config", "export", *options, "--threads=4", out])
                if out.is_dir() and any(out.iterdir()):
                    sources[namespace] = str(out)
            marker = finish_marker()
            if not retain_snapshot:
                shutil.rmtree(snapshot)
            return {
                "sources": sources,
                "extensions": extensions,
                "seconds": round(time.perf_counter() - started, 3),
                "http_pause_seconds": pause,
                "unchanged": not sources,
                "active_namespaces": [n for n, _ in items],
                "configuration": "applied_database_delta",
                "database": str(source),
                "source_marker": marker,
            }
        for namespace, name in items:
            options = [] if name is None else ["--extension=" + name]
            # Mutates only the disposable APFS clone to discard unapplied drafts.
            if db != destination / ".snapshot/db":
                raise ValueError("Unsafe reset target")
            call(["config", "reset", *options])
            info = snapshot / namespace
            info.mkdir()
            call(["config", "export", "info", *options, "--out=" + str(info)])
            signatures[namespace] = file_hash(info / "ConfigDumpInfo.xml")
        signature = digest(json_text([signatures, extensions]).encode())
        if signature != known_signature:
            for namespace, name in items:
                out = destination / namespace
                options = [] if name is None else ["--extension=" + name]
                call(["config", "export", *options, "--threads=4", out])
                if not (out / "Configuration.xml").is_file():
                    raise ValueError("Incomplete XML export")
                sources[namespace] = str(out)
                print(
                    json_text({"phase": "exported", "namespace": namespace}), flush=True
                )
        marker = finish_marker()
        shutil.rmtree(snapshot)
        return {
            "sources": sources,
            "extensions": extensions,
            "signature": signature,
            "unchanged": signature == known_signature,
            "seconds": round(time.perf_counter() - started, 3),
            "http_pause_seconds": pause,
            "configuration": "applied_database_snapshot",
            "database": str(source),
            "source_marker": marker,
        }
    except BaseException:
        shutil.rmtree(destination)
        raise


def source_inventory(source):
    source = Path(source).resolve()
    if not (source / "Configuration.xml").is_file():
        raise ValueError("Source must contain Configuration.xml")
    rows = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are not accepted in managed exports")
        if path.is_file():
            rows[path.relative_to(source).as_posix()] = {
                "sha256": file_hash(path),
                "size": path.stat().st_size,
            }
    return rows


def delta(previous, now):
    old = set(previous)
    new = set(now)
    return {
        "added": sorted(new - old),
        "deleted": sorted(old - new),
        "changed": sorted(
            p for p in old & new if previous[p]["sha256"] != now[p]["sha256"]
        ),
        "unchanged": sum(previous[p]["sha256"] == now[p]["sha256"] for p in old & new),
    }


def plan_sources(sources, active):
    result = {}
    inventories = {}
    for namespace, source in sources.items():
        now = source_inventory(source)
        inventories[namespace] = now
        directory = active["parsed"].get(namespace)
        old = (
            {
                r["path"]: r
                for r in map(
                    json.loads,
                    (Path(directory) / "manifest.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines(),
                )
            }
            if directory
            else {}
        )
        result[namespace] = delta(old, now)
    for namespace in active["parsed"].keys() - sources.keys():
        result[namespace] = {"removed_namespace": True}
    changed = any(
        r.get("added")
        or r.get("deleted")
        or r.get("changed")
        or r.get("removed_namespace")
        for r in result.values()
    )
    return {
        "changed": changed,
        "namespaces": result,
        "producer_changed": code_changed(active),
    }, inventories


def reference_changed(active, platform=None):
    if not active.get("reference"):
        return True
    if settings.get("reference.enabled", True) is False:
        return bool(read_json(Path(active["reference"]) / "summary.json")["books"])
    summary = read_json(Path(active["reference"]) / "summary.json")
    return any(
        file_hash(
            (Path(platform) / Path(b["source"]).name) if platform else Path(b["source"])
        )
        != b["sha256"]
        for b in summary["books"]
    )


def mark(phase, **values):
    report = {
        "phase": phase,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **values,
    }
    atomic_json(STATE / "status.json", report)
    display = dict(report)
    if "result" in display:
        result = display["result"]
        display["result"] = {
            k: result[k]
            for k in (
                "success",
                "unchanged",
                "build_id",
                "seconds",
                "export_seconds",
                "http_pause_seconds",
                "api_tokens",
                "timings_seconds",
                "embedding",
            )
            if k in result
        }
    print(json_text(display), flush=True)


def cleanup_export():
    for name in ("export", "export-state", "bootstrap"):
        path = STATE / name
        if path.exists():
            shutil.rmtree(path)
    for name in ("export.json", "initial.json"):
        (STATE / name).unlink(missing_ok=True)


def embed_missing(ready, active):
    """Append only missing content vectors; never reset the account ledger."""
    from .embedding_readiness import pack_batches
    from .query_embeddings import QueryEncoder, QueryEmbeddingUnavailable
    import numpy as np

    manifest = read_json(Path(ready) / "manifest.json")
    cache = Path(active["embeddings"])
    db = sqlite3.connect(cache / "vectors.sqlite", uri=True)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "ATTACH DATABASE ? AS plan",
        ((Path(ready) / "inputs.sqlite").resolve().as_uri() + "?mode=ro",),
    )
    rows = db.execute(
        "SELECT j.job_key,j.document_tokens,j.input_bytes,j.corpus,j.fragment_id,j.input_sha256 FROM plan.jobs j LEFT JOIN vectors v USING(job_key) WHERE v.job_key IS NULL ORDER BY j.rowid"
    ).fetchall()
    missing = {r[0]: r for r in rows}
    encoder = QueryEncoder(active["index"])
    sources = {}
    try:
        reserve = sum(math.ceil(r[1] * 1.1) + 32 for r in rows)
        budget = encoder.remaining()
        if reserve > budget:
            raise QueryEmbeddingUnavailable(
                f"Update needs a reservation of {reserve} tokens; free-only budget is {budget}. No new API requests sent"
            )
        for label, info in manifest["corpora"].items():
            sources[label] = sqlite3.connect(
                (Path(info["directory"]) / "corpus.sqlite").resolve().as_uri()
                + "?mode=ro",
                uri=True,
            )
        total = 0
        tokens = 0
        for keys, count, _ in pack_batches((r[0], r[1], r[2]) for r in rows):
            texts = []
            for key in keys:
                row = missing[key]
                text = (
                    sources[row[3]]
                    .execute(
                        "SELECT embedding_input FROM fragments WHERE id=?", (row[4],)
                    )
                    .fetchone()[0]
                )
                if digest(text.encode()) != row[5]:
                    raise ValueError("Embedding source changed")
                texts.append(text)
            vectors, usage = encoder.documents(texts, count)
            db.executemany(
                "INSERT OR IGNORE INTO vectors VALUES (?,?,?,NULL)",
                (
                    (k, v.astype(np.float32).tobytes(), "update")
                    for k, v in zip(keys, vectors)
                ),
            )
            db.commit()
            total += len(keys)
            tokens += usage["api_tokens"]
            mark("embedding", completed=total, total=len(rows), api_tokens=tokens)
        return {
            "new_vectors": total,
            "api_tokens": tokens,
            "budget_before": budget,
            "budget_after": encoder.remaining(),
        }
    finally:
        encoder.close()
        db.close()
        for db in sources.values():
            db.close()


def compact(slot):
    """Remove rebuildable transport duplicates, not authoritative SQLite/artifacts."""
    slot = Path(slot)
    csv = slot / "graph/csv"
    if csv.exists():
        shutil.rmtree(csv)
    for name in ("documents.jsonl.gz", "fragments.jsonl.gz"):
        p = slot / "configuration" / name
        if p.exists():
            p.unlink()


def prune_legacy(bundle):
    """Retire bootstrap artifacts only after neither retained version needs them."""
    versions = [bundle] + ([bundle["previous"]] if bundle.get("previous") else [])
    used = {
        Path(v[k]).resolve()
        for v in versions
        for k in ("graph", "configuration", "reference", "ready", "index")
    }
    used.update(Path(p).resolve() for v in versions for p in v["parsed"].values())
    for name in (
        "parsed-graph-v2",
        "graph-first",
        "configuration-corpus",
        "embedding-ready",
    ):
        path = (ROOT / "data" / name).resolve()
        if path.exists() and not any(p == path or p.is_relative_to(path) for p in used):
            shutil.rmtree(path)
    index = (ROOT / "data/search").resolve()
    if index.exists() and index not in used:
        for p in index.iterdir():
            if p.name not in (
                "search-log.sqlite",
                "search-log.sqlite-wal",
                "search-log.sqlite-shm",
            ):
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()


def prune_vectors(bundle):
    """Use covering key indices; do not rebuild a 700k-row temporary keep table."""
    if not bundle.get("embeddings"):
        return 0
    paths = [bundle["ready"]]
    if bundle.get("previous"):
        paths.append(bundle["previous"]["ready"])
    db = sqlite3.connect(Path(bundle["embeddings"]) / "vectors.sqlite", uri=True)
    try:
        clauses = []
        for i, p in enumerate(paths):
            name = "retained" + str(i)
            db.execute(
                "ATTACH DATABASE ? AS " + name,
                ((Path(p) / "inputs.sqlite").resolve().as_uri() + "?mode=ro",),
            )
            clauses.append(
                "NOT EXISTS(SELECT 1 FROM "
                + name
                + ".jobs j WHERE j.job_key=v.job_key)"
            )
        obsolete = [
            r[0]
            for r in db.execute(
                "SELECT v.job_key FROM vectors v WHERE " + " AND ".join(clauses)
            )
        ]
        db.executemany(
            "DELETE FROM vectors WHERE job_key=?", ((key,) for key in obsolete)
        )
        db.commit()
        return len(obsolete)
    finally:
        db.close()


def publish(bundle):
    from .neo4j import replace_graph
    from .search import Search
    from .normalize import export_database

    try:
        active = current()
    except FileNotFoundError:
        active = {"build_id": None}
    graph = Path(bundle["graph"])
    # Check the new index before taking the brief graph-maintenance lock.
    candidate = Search(bundle["index"], follow_current=False)
    candidate.close()

    def commit():
        candidate = Search(bundle["index"], follow_current=False)
        try:
            row = candidate.db.execute(
                "SELECT original_id FROM documents LIMIT 1"
            ).fetchone()
            if row is None:
                raise ValueError("Empty search index")
            candidate.read(row[0], limit=100)
        finally:
            candidate.close()
        atomic_json(POINTER, bundle)

    with lock("readers"):
        if active["build_id"] is None:
            from .neo4j import load_graph

            result = load_graph(graph)
            if not result["success"]:
                raise ValueError("Initial graph validation failed")
            commit()
        elif active["build_id"] != bundle["build_id"]:
            if not (graph / "csv/nodes.csv").exists():
                db = sqlite3.connect(graph / "staging.sqlite", uri=True)
                export_database(db, graph)
                db.close()
            replace_graph(graph, commit)
        else:
            commit()


def execute(
    sources, workers=4, platform=None, resume=False, base_only=False, initial=None
):
    from .pipeline import run
    from .graph import GraphBuilder
    from .configuration_corpus import build as corpus_build
    from .configuration_validation import validate as corpus_validate
    from .platform_reference import build as reference_build
    from .reference_validation import validate as reference_validate
    from .embedding_readiness import prepare
    from .search_index import build as index_build

    started = time.perf_counter()
    active = initial or current()
    from .pipeline import configuration_identity

    old_identity = (
        read_json(Path(active["parsed"]["base"]) / "summary.json")["configuration"][
            "uuid"
        ]
        if "base" in active["parsed"]
        else None
    )
    if (
        old_identity
        and configuration_identity(Path(sources["base"]) / "Configuration.xml")["uuid"]
        != old_identity
    ):
        raise ValueError(
            "Different configuration UUID; use a separate project instead of replacing this database knowledge"
        )
    if active["parsed"].keys() - sources.keys() and not base_only:
        raise ValueError(
            "Source omits previously indexed extensions; provide them or explicitly use --base-only"
        )
    plan, inventories = plan_sources(sources, active)
    plan["reference_changed"] = reference_changed(active, platform)
    atomic_json(STATE / "plan.json", plan)
    if (
        not plan["changed"]
        and not plan["producer_changed"]
        and not plan["reference_changed"]
    ):
        active["source_marker"] = (
            read_json(STATE / "export.json").get("source_marker")
            if (STATE / "export.json").exists()
            else None
        )
        active["producer"] = fingerprint()
        atomic_json(POINTER, active)
        return {
            "success": True,
            "unchanged": True,
            "seconds": round(time.perf_counter() - started, 3),
            "api_tokens": 0,
            "plan": plan,
        }
    # Two completed versions plus at most one working slot, including on failure.
    occupied = {active.get("slot"), active.get("previous", {}).get("slot")}
    slot = STATE / (
        read_json(STATE / "pending.json")["slot"]
        if resume
        else next(s for s in ("a", "b", "c") if s not in occupied)
    )
    if not resume:
        with lock("readers"):
            if slot.exists():
                shutil.rmtree(slot)
        slot.mkdir(parents=True)
    elif not slot.exists():
        raise ValueError("No pending update to resume")
    request = {
        "sources": sources,
        "workers": workers,
        "platform": str(platform) if platform else None,
        "base_only": base_only,
        "producer": fingerprint(),
        "source_fingerprints": {
            n: digest(json_text(rows).encode()) for n, rows in inventories.items()
        },
    }
    if resume and read_json(slot / "request.json") != request:
        raise ValueError("Resume request changed; start a new run")
    atomic_json(slot / "request.json", request)
    progress = (
        read_json(slot / "result.json") if (slot / "result.json").exists() else {}
    )
    timings = progress.get("timings_seconds", {})

    def save_progress():
        atomic_json(
            slot / "result.json", {"success": False, "timings_seconds": timings}
        )

    atomic_json(
        STATE / "pending.json", {"slot": slot.name, "parent_build": active["build_id"]}
    )

    def step(name, directory, filename, fn, valid=lambda r: r.get("success")):
        mark(name, slot=slot.name)
        t = time.perf_counter()
        directory = Path(directory)
        if (directory / filename).exists():
            result = read_json(directory / filename)
            if valid(result):
                timings.setdefault(name, 0)
                return result
        if directory.exists():
            shutil.rmtree(directory)
        result = fn()
        if not valid(result):
            raise ValueError(name + " validation failed")
        timings[name] = round(time.perf_counter() - t, 3)
        save_progress()
        return result

    parsed = {}
    for namespace, source in sources.items():
        out = slot / "parsed" / namespace
        step(
            "parse:" + namespace,
            out,
            "summary.json",
            lambda s=source, o=out, n=namespace: run(
                Path(s), o, "parse", workers, n, previous=active["parsed"].get(n)
            ),
        )
        parsed[namespace] = str(out)
    graph = slot / "graph"
    gs = step(
        "graph",
        graph,
        "summary.json",
        lambda: GraphBuilder(list(parsed.values()), graph, active["project"]).run(),
        valid=lambda r: r.get("success") and "analysis" in r,
    )
    corpus = slot / "configuration"

    def make_corpus():
        corpus_build(graph, corpus, staged=True)
        return corpus_validate(corpus, examples_enabled=False)

    step("corpus", corpus, "validation.json", make_corpus)
    ref = slot / "reference"

    def make_reference():
        if not plan["reference_changed"]:
            shutil.copytree(active["reference"], ref, copy_function=os.link)
            return read_json(ref / "validation.json")
        old = (
            read_json(Path(active["reference"]) / "summary.json")
            if active.get("reference")
            else None
        )
        if settings.get("reference.enabled", True) is False:
            from .platform_reference import empty_reference

            return empty_reference(ref)
        src = (
            Path(platform)
            if platform
            else (
                Path(old["books"][0]["source"]).parent
                if old and old["books"]
                else settings.platform_directory()
            )
        )
        reference_build(src, ref, src.name, workers)
        return reference_validate(ref)

    step("reference", ref, "validation.json", make_reference)
    ready = slot / "ready"
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    if active["embeddings"]:
        tokenizer = (
            Path(
                read_json(Path(active["ready"]) / "manifest.json")["tokenizer"][
                    "directory"
                ]
            )
            if active.get("ready")
            else settings.path("voyage.tokenizer", ROOT / "data/tokenizer")
        )
        if not (tokenizer / "provenance.json").is_file():
            raise ValueError(
                "Set voyage.tokenizer to the published tokenizer directory"
            )
        step(
            "ready",
            ready,
            "manifest.json",
            lambda: prepare(
                corpus,
                ref,
                graph,
                tokenizer,
                ready,
                cache=active["embeddings"],
                staged=True,
                previous=active["ready"],
            ),
            valid=lambda r: r.get("ready"),
        )
        mark("embedding_preflight", jobs=read_json(ready / "manifest.json")["jobs"])
        t = time.perf_counter()
        embedding = embed_missing(ready, active)
        timings["embedding"] = round(time.perf_counter() - t, 3)
        save_progress()
    else:
        from .embedding_readiness import prepare_text

        step(
            "ready",
            ready,
            "manifest.json",
            lambda: prepare_text(corpus, ref, graph, ready),
            valid=lambda r: r.get("ready"),
        )
        embedding = {"new_vectors": 0, "api_tokens": 0, "mode": "text_only"}
    index = slot / "index"
    step(
        "index",
        index,
        "manifest.json",
        lambda: index_build(ready, active["embeddings"], index),
        valid=lambda r: r.get("ready"),
    )
    # Recheck every source immediately before committing the new version.
    for namespace, source in sources.items():
        if source_inventory(source) != inventories[namespace]:
            raise ValueError("Source changed during update; publication blocked")
    bundle = {
        "slot": slot.name,
        "generation": uuid.uuid4().hex,
        "project": active["project"],
        "build_id": gs["build_id"],
        "producer": fingerprint(),
        "parsed": parsed,
        "graph": str(graph),
        "configuration": str(corpus),
        "reference": str(ref),
        "ready": str(ready),
        "index": str(index),
        "embeddings": active["embeddings"],
    }
    if active["build_id"]:
        bundle["previous"] = {k: v for k, v in active.items() if k != "previous"}
    if (STATE / "export.json").exists():
        bundle["export_signature"] = read_json(STATE / "export.json")["signature"]
    if (STATE / "export.json").exists():
        bundle["source_marker"] = read_json(STATE / "export.json").get("source_marker")
    mark("publishing")
    t = time.perf_counter()
    publish(bundle)
    timings["publish"] = round(time.perf_counter() - t, 3)
    compact(slot)
    removed = prune_vectors(bundle)
    prune_legacy(bundle)
    retained = {bundle["slot"], bundle.get("previous", {}).get("slot")}
    for name in ("a", "b", "c"):
        old = STATE / name
        if name not in retained and old.exists():
            shutil.rmtree(old)
    result = {
        "success": True,
        "unchanged": False,
        "build_id": bundle["build_id"],
        "seconds": round(time.perf_counter() - started, 3),
        "timings_seconds": timings,
        "embedding": embedding,
        "pruned_vectors": removed,
        "plan": plan,
    }
    atomic_json(slot / "result.json", result)
    (STATE / "pending.json").unlink()
    return result


def initial_state(sources, free_tokens=None, project=None):
    """One-time empty cache creation. An existing budget can never be reset here."""
    from .voyage import MODEL, DIMENSIONS
    from .pipeline import configuration_identity

    if not settings.embedding_allowed("document"):
        result = {
            "index": None,
            "graph": None,
            "configuration": None,
            "reference": None,
            "ready": None,
            "embeddings": None,
            "build_id": None,
            "parsed": {},
            "project": project
            or configuration_identity(Path(sources["base"]) / "Configuration.xml")[
                "Name"
            ],
            "producer": None,
            "slot": None,
        }
        atomic_json(STATE / "initial.json", result)
        return result
    cache = ROOT / "data/voyage-full"
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / "progress.json").exists():
        if free_tokens is None or free_tokens <= 1000000:
            raise ValueError(
                "Fresh setup requires --free-tokens with a verified free balance above the 1M safety reserve"
            )
        db = sqlite3.connect(cache / "vectors.sqlite", uri=True)
        db.executescript(
            "CREATE TABLE IF NOT EXISTS vectors(job_key TEXT PRIMARY KEY,vector BLOB,origin TEXT,attempt_id INTEGER); CREATE TABLE IF NOT EXISTS attempts(state TEXT,tokens INTEGER,reservation INTEGER);"
        )
        db.close()
        atomic_json(
            cache / "progress.json",
            {
                "free_budget_limit": free_tokens - 1000000,
                "initial_verified_free_tokens": free_tokens,
            },
        )
        atomic_json(
            cache / "summary.json",
            {
                "vectors_ready": True,
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "unique_vectors": 0,
                "status": "content_vector_pool",
            },
        )
    bootstrap = STATE / "bootstrap"
    bootstrap.mkdir(exist_ok=True)
    atomic_json(bootstrap / "manifest.json", {"embeddings": str(cache)})
    result = {
        "index": str(bootstrap),
        "graph": None,
        "configuration": None,
        "reference": None,
        "ready": None,
        "embeddings": str(cache),
        "build_id": None,
        "parsed": {},
        "project": project
        or configuration_identity(Path(sources["base"]) / "Configuration.xml")["Name"],
        "producer": None,
        "slot": None,
    }
    atomic_json(STATE / "initial.json", result)
    return result


def ensure_incremental(active):
    """Create reverse dependency indices once, directly from existing parsed facts."""
    if active.get("incremental_format"):
        return active
    from .incremental import initialize, enable

    occupied = {active.get("slot"), active.get("previous", {}).get("slot")}
    slot = STATE / next(s for s in ("a", "b", "c") if s not in occupied)
    if slot.exists():
        shutil.rmtree(slot)
    mark("initializing-dependency-index")
    initialize(active, slot / "graph")
    return enable(active, slot)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "setup",
            "update",
            "plan",
            "run",
            "resume",
            "status",
            "recover",
            "rollback",
            "watch",
            "check",
        ],
    )
    p.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Source check interval in seconds (1..86400)",
    )
    p.add_argument("--source", type=Path)
    p.add_argument(
        "--extension", action="append", default=[], help="NAME=XML_DIRECTORY"
    )
    p.add_argument(
        "--delta",
        action="append",
        default=[],
        help="NAMESPACE=PARTIAL_EXPORT_DIRECTORY",
    )
    p.add_argument(
        "--auto",
        action="store_true",
        help="Export applied configuration and all active extensions",
    )
    p.add_argument(
        "--database",
        type=Path,
        help="Closed file database instead of the running local standalone instance",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--platform-dir", type=Path)
    p.add_argument(
        "--base-only",
        action="store_true",
        help="Explicitly omit previously indexed extensions",
    )
    p.add_argument(
        "--free-tokens",
        type=int,
        help="Verified initial free balance; accepted only when creating an empty ledger",
    )
    p.add_argument("--project", help="Project name for a fresh setup")
    a = p.parse_args()
    if not 1 <= a.workers <= 8:
        p.error("workers must be 1..8")
    if not 1 <= a.interval <= 86400:
        p.error("interval must be 1..86400 seconds")
    if a.action == "watch":
        import signal

        def terminate(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
    if a.action in ("watch", "check"):
        import threading
        from .watcher import Watcher

        watcher = Watcher(a.interval)
        if a.action == "check":
            result = watcher.check(persist=False)
            print(json_text(result))
            if result["phase"] in ("error", "setup_required"):
                raise SystemExit(2)
            return
        try:
            watcher.run(threading.Event())
        except KeyboardInterrupt:
            return
        except BlockingIOError:
            raise SystemExit("Source watcher is already running")
        return
    if a.action == "status":
        print(
            json_text(
                {
                    "current": current(),
                    "status": read_json(STATE / "status.json")
                    if (STATE / "status.json").exists()
                    else None,
                    "watcher": read_json(STATE / "watch.json")
                    if (STATE / "watch.json").exists()
                    else None,
                }
            )
        )
        return
    try:
        with lock():
            if a.action == "setup" and not a.auto and not a.source:
                from .search import Search
                from .neo4j import verify_graph

                active = current()
                if POINTER.exists() and code_changed(active):
                    raise ValueError(
                        "Processing code changed; run update instead of adopting old artifacts"
                    )
                search = Search(active["index"])
                search.close()
                if not verify_graph(active["graph"])["success"]:
                    raise ValueError("Existing graph did not pass validation")
                active["producer"] = fingerprint()
                atomic_json(POINTER, active)
                active = ensure_incremental(active)
                mark(
                    "initialized",
                    build_id=active["build_id"],
                    reused_existing_materials=True,
                    api_tokens=0,
                )
                return
            if a.action == "recover":
                from .neo4j import recover_publication

                with lock("readers"):
                    if (STATE / "publication.json").exists() and read_json(
                        STATE / "publication.json"
                    ).get("mode") == "incremental":
                        from .incremental import recover_patch

                        recover_patch()
                    else:
                        recover_publication()
                if (STATE / "export-pause.json").exists():
                    import sys

                    subprocess.run(
                        [sys.executable, "-m", "onec_mcp.live_server", "start"],
                        cwd=ROOT,
                        check=True,
                    )
                    (STATE / "export-pause.json").unlink()
                from .incremental import finish_committed_delta

                finish_committed_delta(current())
                mark("recovered")
                return
            if (STATE / "publication.json").exists():
                raise ValueError("Run update recover before another operation")
            if a.action == "rollback":
                active = current()
                target = active.get("previous")
                if not target:
                    raise ValueError("No previous version retained")
                target = {
                    **target,
                    "previous": {k: v for k, v in active.items() if k != "previous"},
                }
                from .incremental import rollback_incremental

                if not rollback_incremental(active, target):
                    publish(target)
                mark("rolled_back", build_id=target["build_id"])
                return
            try:
                active = current()
            except FileNotFoundError:
                if a.action not in ("setup", "resume"):
                    raise ValueError("Run setup first")
                active = (
                    read_json(STATE / "initial.json") if a.action == "resume" else None
                )
            if (
                active
                and not active.get("incremental_format")
                and a.action in ("update", "run")
                and not code_changed(active)
            ):
                active = ensure_incremental(active)
            if (
                active
                and active.get("incremental_format")
                and a.action in ("update", "run")
            ):
                from .incremental import auto_update, run_delta

                if (STATE / "pending.json").exists():
                    raise ValueError(
                        "A delta is pending; use resume or recover before starting another update"
                    )
                if code_changed(active):
                    raise ValueError(
                        "Parser, corpus or embedding profile changed; rebuild the affected source profile before delta updates"
                    )
                if reference_changed(active, a.platform_dir):
                    raise ValueError(
                        "Platform reference books changed; update the reference corpus before configuration deltas"
                    )
                if a.auto:
                    from .watcher import read_live_marker

                    observed = (
                        read_live_marker()
                        if active.get("source_marker") and not a.database
                        else None
                    )
                    if (
                        observed
                        and observed["database"] != active["source_marker"]["database"]
                    ):
                        raise ValueError(
                            "Index belongs to another database; automatic replacement refused"
                        )
                    if (
                        observed
                        and observed["fingerprint"]
                        == active["source_marker"]["fingerprint"]
                    ):
                        result = {
                            "success": True,
                            "unchanged": True,
                            "checked_without_export": True,
                            "api_tokens": 0,
                        }
                    else:
                        result = auto_update(active, a.database)
                elif a.delta:
                    patches = {}
                    for item in a.delta:
                        namespace, separator, path = item.partition("=")
                        if not separator:
                            p.error("delta must be NAMESPACE=DIRECTORY")
                        patches[namespace] = str(Path(path).resolve())
                    result = run_delta(active, patches)
                else:
                    raise ValueError(
                        "Incremental mode accepts --auto or --delta; full sources require a new setup"
                    )
                mark(
                    "complete",
                    result={k: v for k, v in result.items() if k != "bundle"},
                )
                return
            if active and active.get("incremental_format") and a.action == "resume":
                from .incremental import (
                    run_delta,
                    delta_request,
                    finish_committed_delta,
                )

                if finish_committed_delta(active):
                    mark(
                        "complete",
                        result={"success": True, "recovered_after_publish": True},
                    )
                    return
                request = read_json(STATE / "pending.json")
                if (
                    request.get("mode") != "incremental"
                    or request["parent_build"] != active["build_id"]
                ):
                    raise ValueError("Pending delta has a different parent revision")
                if request != delta_request(
                    active,
                    request["deltas"],
                    [tuple(r) for r in request["removed_files"]],
                    request.get("source_marker"),
                ):
                    raise ValueError(
                        "Pending delta sources or processing code changed; resume blocked"
                    )
                result = run_delta(
                    active,
                    request["deltas"],
                    removed_files=[tuple(r) for r in request["removed_files"]],
                    source_marker=request.get("source_marker"),
                )
                if (STATE / "export.json").exists():
                    bundle = result.get("bundle", active)
                    bundle["export_extensions"] = read_json(STATE / "export.json")[
                        "extensions"
                    ]
                    atomic_json(POINTER, bundle)
                cleanup_export()
                mark(
                    "complete",
                    result={k: v for k, v in result.items() if k != "bundle"},
                )
                return
            if a.action == "resume":
                slot = STATE / read_json(STATE / "pending.json")["slot"]
                request = read_json(slot / "request.json")
                if active.get("slot") == slot.name:
                    compact(slot)
                    prune_vectors(active)
                    (STATE / "pending.json").unlink()
                    result = {"success": True, "recovered_after_publish": True}
                else:
                    result = execute(
                        request["sources"],
                        request["workers"],
                        request["platform"],
                        resume=True,
                        base_only=request["base_only"],
                        initial=active if active.get("build_id") is None else None,
                    )
            else:
                if a.auto:
                    if a.source or a.extension:
                        p.error("--auto cannot be combined with XML paths")
                    from .live_server import owned_pid

                    out = STATE / "export"
                    if out.exists():
                        snapshot = out / ".snapshot/db/1Cv8.1CD"
                        if snapshot.exists() and file_users(snapshot):
                            raise ValueError(
                                "An earlier snapshot is still open; wait for its export process to finish"
                            )
                        shutil.rmtree(out)
                    (STATE / "export.json").unlink(missing_ok=True)
                    mark("exporting")
                    known = (
                        active.get("export_signature")
                        if active
                        and not code_changed(active)
                        and not reference_changed(active, a.platform_dir)
                        else None
                    )
                    exported = export_source(
                        out,
                        pid=None if a.database else owned_pid(),
                        database=a.database,
                        known_signature=known,
                    )
                    atomic_json(STATE / "export.json", exported)
                    exported = read_json(STATE / "export.json")
                    if exported.get("unchanged"):
                        if active:
                            active["source_marker"] = exported.get("source_marker")
                            atomic_json(POINTER, active)
                        cleanup_export()
                        mark(
                            "complete",
                            result={
                                "success": True,
                                "unchanged": True,
                                "export_seconds": exported["seconds"],
                                "http_pause_seconds": exported["http_pause_seconds"],
                                "api_tokens": 0,
                            },
                        )
                        return
                    sources = exported["sources"]
                else:
                    if not a.source:
                        p.error("Use --source XML_DIRECTORY or --auto")
                    sources = {"base": str(a.source.resolve())}
                    for item in a.extension:
                        name, separator, path = item.partition("=")
                        if not separator or not name:
                            p.error("extension must be NAME=XML_DIRECTORY")
                        sources["extension-" + digest(name.encode())[:12]] = str(
                            Path(path).resolve()
                        )
                if a.action == "plan":
                    result, _ = plan_sources(sources, active)
                    result["reference_changed"] = reference_changed(
                        active, a.platform_dir
                    )
                    atomic_json(STATE / "plan.json", result)
                    if a.auto:
                        cleanup_export()
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return
                if active is None:
                    active = initial_state(sources, a.free_tokens, a.project)
                result = execute(
                    sources,
                    a.workers,
                    a.platform_dir,
                    base_only=a.base_only or a.auto,
                    initial=active if active.get("build_id") is None else None,
                )
            if result["success"]:
                ensure_incremental(current())
                cleanup_export()
            mark("complete", result=result)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        mark("blocked", error=str(exc))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
