"""One operator-prepared delta per installation. No agent tools or arbitrary remote paths."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from . import settings
from .common import file_lock, write_json_atomic
from .embeddings import embed_graph
from .neo4j_update import current_summary, parent_marker, update_graph
from .runtime_pack import inspect_index, size
from .search_index import build_index, compact_vectors


def directory():
    return settings.data_dir() / "runtime" / "maintenance"


def fingerprint(folder):
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Invalid delta file")
        if path.is_file():
            h.update(path.relative_to(folder).as_posix().encode() + b"\0")
            with path.open("rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def job():
    file = directory() / "job.json"
    return json.loads(file.read_text()) if file.exists() else {"state": "idle"}


def save(data):
    write_json_atomic(directory() / "job.json", data)


def space(required):
    if shutil.disk_usage(settings.data_dir()).free < required:
        raise BufferError("Insufficient free space")


def stage(deltas, removed=(), *, expected=None):
    root = settings.data_dir().resolve()
    work = directory()
    with file_lock(work / "lock"):
        active = inspect_index(root)
        if (root / "reader-only.json").exists():
            raise ValueError("Use the builder")
        if job()["state"] not in {"idle", "complete"}:
            raise ValueError("Finish or discard the current packet")
        if not deltas:
            raise ValueError("Missing delta")
        sources = {}
        for spec in deltas:
            ns, sep, path = spec.partition("=")
            if not sep:
                ns, path = "base", spec
            if not re.fullmatch(r"[\w-]{1,100}", ns) or ns in sources or not path:
                raise ValueError("Invalid namespace")
            src = Path(path).resolve()
            if not src.is_dir() or work.is_relative_to(src) or src.is_relative_to(work):
                raise ValueError("Invalid source")
            fingerprint(src)
            sources[ns] = src
        drops = []
        for item in removed:
            ns, sep, rel = item.partition("=")
            if not sep:
                ns, rel = "base", item
            if (
                ns not in sources
                or not rel
                or Path(rel).is_absolute()
                or ".." in Path(rel).parts
                or "\\" in rel
            ):
                raise ValueError("Invalid removal")
            drops.append([ns, rel])
        meta = {
            "parent": active["graph_build_id"],
            "graph": active["graph"],
            "names": sorted(sources),
            "removed": sorted(drops),
        }
        if expected:
            if active["graph_build_id"] != expected["parent"]:
                raise ValueError("Changed during check")
            meta["expected"] = expected
        reserve = 2 * sum(size(p) for p in sources.values()) + 512 * 1024**2
        if shutil.disk_usage(root).free < reserve:
            raise ValueError("Insufficient disk space")
        packet = work / "packet"
        if packet.exists():
            raise ValueError("Unclaimed packet. Inspect before re-staging")
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            place = Path(tmp) / "packet"
            for ns, path in sources.items():
                before = fingerprint(path)
                shutil.copytree(path, place / ns, symlinks=True)
                if before != fingerprint(place / ns):
                    raise ValueError("Delta changed during preparation")
            write_json_atomic(place / "meta.json", meta)
            ticket = fingerprint(place)
            place.rename(packet)
            data = {
                "ticket": ticket,
                "state": "staged",
                "phase": "check",
                "parent": meta["parent"],
            }
            try:
                save(data)
            except Exception:
                shutil.rmtree(packet)
                raise
            return data


def report(measure=False):
    root = settings.data_dir().resolve()
    work = directory()
    data = job()
    result = {k: data[k] for k in ("ticket", "state", "phase", "reason") if k in data}
    if (root / "runtime/neo4j-publication.json").exists():
        result.update(state="recovery", reason="maintenance")
    elif data["state"] == "running":
        try:
            with file_lock(work / "lock"):
                if job() == data:
                    result.update(state="failed", reason="interrupted")
        except RuntimeError:
            pass
    if (work / "paused").exists() and data["state"] == "staged":
        try:
            with file_lock(work / "operator.lock"):
                result.update(state="failed", reason="interrupted")
        except RuntimeError:
            result.update(state="running", phase="check")
    if data["state"] != "running":
        try:
            result["build"] = inspect_index(root)["graph_build_id"]
        except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error):
            if result["state"] in {"idle", "complete"}:
                result["state"] = "inconsistent"
    check = work / "checked.json"
    if check.exists():
        last = json.loads(check.read_text())
        if result.get("build") == last.pop("parent") and (
            last["comparison"] != "available"
            or result.get("ticket")
            and result["state"] != "complete"
        ):
            result.update(last)
    if "elapsedMs" in data:
        result["elapsedMs"] = data["elapsedMs"]
    result["free"] = shutil.disk_usage(root).free
    if measure:
        result["bytes"] = size(root)
    return result


def discard(ticket):
    with file_lock(directory() / "lock"):
        d = job()
        if (
            d.get("ticket") != ticket
            or d.get("phase") != "check"
            or d["state"] not in {"staged", "failed"}
        ):
            raise ValueError("Only an unstarted packet can be discarded")
        if (directory() / "paused").exists():
            raise ValueError("Update in progress")
        shutil.rmtree(directory() / "packet")
        save({"state": "idle"})


def apply(ticket, allow_api=False):
    """Stop admitting new calls, drain running operations, retain status access."""
    work = directory()
    with file_lock(work / "operator.lock", label="Update owner"), ExitStack() as stack:
        current = job()
        if not ticket or current.get("ticket") != ticket:
            raise ValueError("Stale packet")
        if current["state"] == "complete":
            (work / "paused").unlink(missing_ok=True)
            return current
        flag = work / "paused"
        already_paused = flag.exists()
        flag.touch(mode=0o600)
        deadline = time.monotonic() + 300
        while True:
            try:
                stack.enter_context(
                    file_lock(work / "calls.lock", label="Active calls")
                )
                break
            except RuntimeError:
                if time.monotonic() > deadline:
                    if not already_paused:
                        flag.unlink(missing_ok=True)
                    raise
                time.sleep(0.2)
        try:
            result = _apply(ticket, allow_api)
        except Exception:
            if current.get("phase") == "check" and not already_paused:
                flag.unlink(missing_ok=True)
            raise
        if result["state"] == "complete" or result["phase"] == "check":
            flag.unlink(missing_ok=True)
        elif result["phase"] in {"check", "graph"}:
            try:
                active = inspect_index(settings.data_dir())
                if active["graph_build_id"] == result["parent"]:
                    flag.unlink(missing_ok=True)
            except (OSError, ValueError, sqlite3.Error, KeyError):
                pass
        return result


def _apply(ticket, allow_api=False):
    with file_lock(directory() / "lock", label="Knowledge update"):
        data = job()
        if not ticket or ticket != data.get("ticket"):
            raise ValueError("Stale packet")
        if data["state"] == "complete":
            return data
        root = settings.data_dir().resolve()
        if (root / "reader-only.json").exists() or (
            root / "runtime/neo4j-publication.json"
        ).exists():
            raise ValueError("Check publication or run recover-graph")
        started = time.monotonic()
        packet = directory() / "packet"

        def phase(name):
            data.update(state="running", phase=name)
            data.pop("reason", None)
            save(data)

        def fail(reason):
            data.update(state="failed", reason=reason)
            save(data)
            return data

        try:
            if data["phase"] != "cleanup":
                phase(data["phase"])
                if fingerprint(packet) != ticket:
                    return fail("invalid")
                meta = json.loads((packet / "meta.json").read_text())
                if meta["graph"] not in {
                    "../../knowledge/graph",
                    "../../processing/graph",
                    "../graph",
                }:
                    return fail("invalid")
                graph = (root / "processing/search" / meta["graph"]).resolve()
                if not graph.is_relative_to(root):
                    return fail("invalid")
                space(
                    size(packet)
                    + (
                        0
                        if data["phase"] == "verify"
                        else max(
                            (
                                p.stat().st_size
                                for p in (root / "processing/search").glob(
                                    "vectors*.f32"
                                )
                            ),
                            default=0,
                        )
                    )
                    + max(
                        512 * 1024**2, int(settings.get("maintenance.reserve_bytes", 0))
                    )
                )
                summary = current_summary(graph)
                parent_marker(summary)
                if data["phase"] == "check":
                    active = inspect_index(root)
                    if (
                        active["graph"] != meta["graph"]
                        or active["graph_build_id"] != meta["parent"]
                    ):
                        return fail("mismatch")
                    phase("graph")
                if data["phase"] == "graph" and summary["build_id"] != meta["parent"]:
                    marker = graph / "update-summary.json"
                    receipt = json.loads(marker.read_text()) if marker.is_file() else {}
                    if (
                        receipt.get("maintenance_ticket") != ticket
                        or receipt.get("build_id") != summary["build_id"]
                    ):
                        return fail("mismatch")
                    data["target"] = summary["build_id"]
                    phase("embeddings")
                if data["phase"] == "graph":
                    if meta.get("expected"):
                        from .live_1c import Live1C

                        live = Live1C(timeout=10).info()
                        if (
                            live.get("configuration_version"),
                            live.get("extension_version"),
                            live.get("configuration"),
                        ) != (
                            meta["expected"]["liveBase"],
                            meta["expected"]["liveExtension"],
                            next(
                                i["configuration"]["Name"]
                                for i in summary["inputs"]
                                if i["namespace"] == "base"
                            ),
                        ):
                            return fail("mismatch")
                    result = update_graph(
                        graph,
                        {ns: packet / ns for ns in meta["names"]},
                        meta["removed"],
                        maintenance_ticket=ticket,
                        prepare=lambda db, proposed: prepare_vectors(
                            graph, db, proposed, allow_api
                        ),
                    )
                    if result.get("rolled_back") or not result.get("success"):
                        return fail("maintenance")
                    data["target"] = current_summary(graph)["build_id"]
                    phase("verify" if result.get("unchanged") else "embeddings")
                if current_summary(graph)["build_id"] != data["target"]:
                    return fail("mismatch")
                if data["phase"] == "embeddings":
                    result = embed_graph(graph, mode="delta", allow_api=allow_api)
                    if not result.get("success"):
                        return fail(
                            "pending" if result.get("pending") else "maintenance"
                        )
                    phase("index")
                if data["phase"] == "index":
                    if not build_index(
                        root / "processing/embeddings",
                        graph=graph,
                        mode="delta",
                        publish=True,
                    )["success"]:
                        return fail("maintenance")
                    phase("compact")
                if data["phase"] == "compact":
                    data["retiredVectors"] = compact_vectors(root / "processing/search")
                    phase("verify")
                if data["phase"] != "verify":
                    return fail("invalid")
                if inspect_index(root)["graph_build_id"] != data["target"]:
                    return fail("mismatch")
                parent_marker(current_summary(graph))
                from .shared_storage import finish_shared

                finish_shared(root)
                if keys := os.getenv("ONEC_READER_KEYS"):
                    refresh_keys(graph, data["target"], keys)
                phase("cleanup")
            if packet.exists():
                shutil.rmtree(packet)
            data.update(
                state="complete", elapsedMs=round((time.monotonic() - started) * 1000)
            )
            save(data)
            return data
        except NeedsVectors:
            return fail("pending")
        except RuntimeError as err:
            if "Document embedding failed" in str(err):
                from .runtime_pack import reader

                with reader(root / "processing/embeddings/embeddings.sqlite") as db:
                    row = db.execute(
                        "SELECT error FROM attempts ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                return fail("voyage403" if row and row[0] == "HTTP 403" else "voyage")
            return fail("maintenance")
        except BufferError:
            return fail("space")
        except Exception:  # noqa: BLE001 - never expose connection strings to status clients
            return fail("maintenance")


class NeedsVectors(RuntimeError):
    """No changes published. A document budget or API approval is missing."""


def prepare_vectors(graph, source, summary, allow_api):
    from contextlib import closing

    from . import embeddings as e

    folder = settings.data_dir() / "processing/embeddings"
    if not (folder / "embeddings.sqlite").is_file():
        raise ValueError("Missing embeddings")
    with (
        file_lock(folder / ".lock", label="Embedding"),
        closing(e.open_store(folder)) as db,
    ):
        pending = e.meta(db, "pending")
        if pending:
            if (
                pending["graph_build_id"] != summary["build_id"]
                or pending["graph"] != str(graph)
                or not e.profile_matches(pending["profile"])
            ):
                raise ValueError("Pending vectors belong to another revision")
        else:
            e.stage(db, graph, "delta", preview=(source, summary))
        if not e.obtain_vectors(db, [], allow_api)["ready"]:
            raise NeedsVectors()


def refresh_keys(graph, build, dest):
    from .runtime_pack import compact

    dest = Path(dest).resolve()
    if dest == graph.resolve():
        raise ValueError("Cannot overwrite the full graph")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = dest / "staging.sqlite"
    if target.exists():
        from .runtime_pack import reader

        with reader(target) as db:
            if [r[1] for r in db.execute("PRAGMA table_info(nodes)")] != [
                "id",
                "kind",
                "name",
            ]:
                raise ValueError("Not a compact catalog")
            if db.execute("SELECT name FROM nodes WHERE kind='Build'").fetchall() == [
                (build,)
            ]:
                return
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / "keys.sqlite"
        compact(graph / "staging.sqlite", path, build)
        path.replace(target)


def check_updates():
    """Compare HTTP-reported versions with accepted metadata. Never install a 1C release."""
    from .configuration_processing import configuration_identity
    from .live_1c import Live1C

    root = settings.data_dir()
    if job()["state"] not in {"idle", "complete"}:
        return report()
    active = inspect_index(root)
    graph = (root / "processing/search" / active["graph"]).resolve()
    summary = current_summary(graph)
    inputs = {i["namespace"]: i["configuration"] for i in summary["inputs"]}
    base = inputs["base"]
    live = Live1C(timeout=10).info()
    src = settings.assets() / "extension/source"
    bundled = configuration_identity(src / "Configuration.xml")
    choices = [ns for ns, item in inputs.items() if item.get("uuid") == bundled["uuid"]]
    local = inputs[choices[0]]["Version"] if len(choices) == 1 else ""
    target = live.get("extension_version", "")
    versions = {
        "indexedBase": base.get("Version", ""),
        "liveBase": live.get("configuration_version", ""),
        "indexedExtension": local,
        "liveExtension": target,
    }
    match = (
        base.get("Name") == live.get("configuration")
        and versions["indexedBase"]
        and versions["indexedBase"] == versions["liveBase"]
    )
    if match and local and local == target:
        outcome = "same"
    elif (
        match
        and local
        and target == bundled["Version"]
        and (src / "ConfigDumpInfo.xml").is_file()
        and all(re.fullmatch(r"[0-9]+(?:[.][0-9]+)*", v) for v in (local, target))
        and tuple(map(int, target.split("."))) > tuple(map(int, local.split(".")))
    ):
        outcome = "available"
    else:
        outcome = "export"
    directory().mkdir(exist_ok=True, parents=True)
    checked = {**versions, "comparison": outcome, "parent": active["graph_build_id"]}
    if outcome == "available":
        parent_marker(summary)
        stage([choices[0] + "=" + str(src)], expected=checked)
    write_json_atomic(directory() / "checked.json", checked)
    return report()
