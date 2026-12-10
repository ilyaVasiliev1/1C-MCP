"""Read configuration markers and expose a 0/1 flag; never run updates."""

import os
from pathlib import Path
import re
import time

from .common import digest, json_text


def parse_generation(text):
    values = {
        v.lower()
        for v in re.findall(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", text, re.I)
    }
    if len(values) != 1:
        raise ValueError("1C did not return one configuration generation ID")
    return values.pop().lower()


def make_marker(generation, extensions, database):
    if not re.fullmatch("[0-9a-f]{40}", generation):
        raise ValueError("Invalid generation ID")
    names = set()
    rows = []
    for extension in extensions:
        name = extension.get("name")
        if (
            not name
            or name.casefold() in names
            or extension.get("active") not in ("yes", "no")
        ):
            raise ValueError("Incomplete or ambiguous extension state")
        names.add(name.casefold())
        if extension["active"] == "no":
            continue
        if not extension.get("hash-sum"):
            raise ValueError("Active extension hash is missing")
        rows.append(dict(sorted(extension.items())))
    value = {
        "version": 1,
        "database": str(Path(database).resolve()),
        "base_generation": generation,
        "extensions": sorted(rows, key=lambda r: r["name"]),
    }
    return {**value, "fingerprint": digest(json_text(value).encode())}


def read_live_marker():
    from .update import run_ibcmd, ROOT, extensions_from_text
    from .live_server import owned_pid, database_path, served_database_path

    pid = owned_pid()
    if not pid:
        raise ValueError("Managed 1C server is not running")
    if served_database_path() != database_path():
        raise ValueError(
            "Restart the managed server to apply the configured database_path"
        )

    def call(args):
        return run_ibcmd(args, ROOT / ".secrets/export-1c.json", pid=pid, timeout=10)

    generation = parse_generation(call(["config", "generation-id"]))
    extensions = extensions_from_text(call(["config", "extension", "list"]))
    # Avoid accepting a mixed observation if configuration application overlaps.
    if (
        generation != parse_generation(call(["config", "generation-id"]))
        or owned_pid() != pid
    ):
        raise ValueError("1C changed during the check; retry on the next interval")
    return make_marker(generation, extensions, database_path())


class Watcher:
    def __init__(self, interval=60):
        if type(interval) is not int or not 1 <= interval <= 86400:
            raise ValueError("interval must be 1..86400 seconds")
        from .update import STATE, read_json

        self.interval = interval
        self.path = STATE / "watch.json"
        self.previous = read_json(self.path) if self.path.exists() else {}
        for key in (
            "failed_marker",
            "failed_revision",
            "updates",
            "last_update_seconds",
        ):
            self.previous.pop(key, None)

    def check(self, persist=True):
        from . import update

        started = time.perf_counter()
        state = {
            **self.previous,
            "interval_seconds": self.interval,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "checks": self.previous.get("checks", 0) + 1,
            "changed": None,
            "error": None,
            "update_available": self.previous.get("update_available"),
        }
        try:
            with update.lock(blocking=False):
                if any(
                    (update.STATE / name).exists()
                    for name in (
                        "pending.json",
                        "publication.json",
                        "export-pause.json",
                    )
                ):
                    raise ValueError(
                        "Unfinished update: use resume/recover before checking configuration"
                    )
                active = update.current()
                observed = read_live_marker()
                indexed = active.get("source_marker")
                if indexed and indexed["database"] != observed["database"]:
                    raise ValueError("Index belongs to another database")
                changed = (
                    not indexed or indexed["fingerprint"] != observed["fingerprint"]
                )
                state.update(
                    changed=changed,
                    update_available=int(changed),
                    build_id=active["build_id"],
                    observed_marker=observed["fingerprint"],
                    indexed_marker=indexed.get("fingerprint") if indexed else None,
                    phase=("baseline_required" if not indexed else "changed")
                    if changed
                    else "unchanged",
                )
        except BlockingIOError:
            state["phase"] = "busy"
        except FileNotFoundError:
            state.update(
                phase="setup_required",
                error="Initial setup or a required local file is missing",
            )
        except Exception as exc:
            state.update(phase="error", error=str(exc)[:700])
        state["seconds"] = round(time.perf_counter() - started, 3)
        self.previous = state
        if persist:
            update.atomic_json(self.path, state)
        return state

    def run(self, stop):
        from .update import lock, atomic_json

        with lock("watcher", blocking=False):
            self.previous.update(running=True, pid=os.getpid())
            try:
                while not stop.is_set():
                    started = time.perf_counter()
                    state = self.check()
                    delay = max(0, self.interval - (time.perf_counter() - started))
                    state["next_check_at"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() + delay)
                    )
                    atomic_json(self.path, state)
                    if stop.wait(delay):
                        break
            finally:
                atomic_json(
                    self.path,
                    {
                        **self.previous,
                        "phase": "stopped",
                        "running": False,
                        "next_check_at": None,
                    },
                )
