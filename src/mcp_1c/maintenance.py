"""One operator-prepared delta per installation. No agent tools or arbitrary remote paths."""

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path

from . import settings
from .common import file_lock, write_json_atomic
from .embeddings import embed_graph
from .neo4j_update import current_summary, parent_marker, update_graph
from .runtime_pack import inspect_index, size
from .search_index import build_index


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


def stage(deltas, removed=()):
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
    if data["state"] != "running":
        try:
            result["build"] = inspect_index(root)["graph_build_id"]
        except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error):
            if result["state"] in {"idle", "complete"}:
                result["state"] = "inconsistent"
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
        shutil.rmtree(directory() / "packet")
        save({"state": "idle"})


def apply(ticket, allow_api=False):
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
                    result = update_graph(
                        graph,
                        {ns: packet / ns for ns in meta["names"]},
                        meta["removed"],
                        maintenance_ticket=ticket,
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
                    phase("verify")
                if data["phase"] != "verify":
                    return fail("invalid")
                if inspect_index(root)["graph_build_id"] != data["target"]:
                    return fail("mismatch")
                parent_marker(current_summary(graph))
                phase("cleanup")
            if packet.exists():
                shutil.rmtree(packet)
            data.update(state="complete")
            save(data)
            return data
        except BufferError:
            return fail("space")
        except Exception:  # noqa: BLE001 - never expose connection strings to status clients
            return fail("maintenance")
