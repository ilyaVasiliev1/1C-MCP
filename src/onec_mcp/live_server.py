"""Serve the configured local 1C database to MCP and the thin client."""

from . import settings
import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import sys
import uuid
import psutil
from .portable import file_users

ROOT = settings.workspace()
RUNTIME = settings.path("local.runtime", ROOT / "data/live-read/server")


def binary():
    return settings.platform_binary("ibsrv")


CONNECTION = settings.connection_file()
PORT = int(settings.get("local.port", 18314))
BASE = str(settings.get("local.base", "/base"))


def database_path():
    value = json.loads(CONNECTION.read_text(encoding="utf-8")).get("database_path")
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("Set an absolute database_path in .secrets/live-1c.json")
    return Path(value).resolve()


def served_database_path():
    text = (RUNTIME / "server.yml").read_text(encoding="utf-8")
    match = re.search(r"^database:\n  path: (.+)$", text, re.M)
    if not match:
        raise ValueError("Cannot identify the managed server database")
    value = match[1]
    return Path(json.loads(value) if value.startswith('"') else value).resolve()


def owned_pid():
    try:
        pid = int((RUNTIME / "server.pid").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        process = psutil.Process(pid)
        if Path(process.exe()).resolve() != binary().resolve():
            return None
        return (
            pid
            if any(
                arg == "--data=" + str(RUNTIME / "state") for arg in process.cmdline()
            )
            else None
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return None


def listening():
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", PORT)) == 0


def reap_stopped_process(pid):
    """On this macOS build a stopped server can leave its IPC process alive.

    Never force a server with an open database or without a confirmed stop message.
    """
    if listening():
        return False
    try:
        log = (RUNTIME / "server.log").read_text(errors="replace", encoding="utf-8")[
            -12000:
        ]
    except OSError:
        return False
    if log.rfind("Stand-alone Server stopped.") < log.rfind(
        "Stand-alone Server started."
    ):
        return False
    if "Stand-alone Server stopped." not in log:
        return False
    if sys.platform != "darwin":
        return False
    try:
        if any(
            Path(f.path).name == "1Cv8.1CD" for f in psutil.Process(pid).open_files()
        ):
            return False
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    if owned_pid() != pid:
        return False
    os.kill(pid, signal.SIGKILL)
    return True


def configure():
    database = database_path()
    if not (database / "1Cv8.1CD").is_file():
        raise ValueError("Configured database does not exist")
    if file_users(database / "1Cv8.1CD"):
        raise ValueError(
            "Close file-mode clients before starting the server; connect clients via HTTP afterwards"
        )
    (RUNTIME / "state").mkdir(parents=True, exist_ok=True)
    text = f"""server:
  address: 127.0.0.1
  port: {PORT}
database:
  path: {json.dumps(str(database), ensure_ascii=False)}
infobase:
  id: {uuid.uuid5(uuid.NAMESPACE_URL, str(database))}
  name: AgentDatabase
  schedule-jobs: deny
http:
  base: {BASE}
  application:
    publish: true
  odata:
    publish: false
  web-services:
    publish-by-default: false
    publish-extensions-by-default: false
  http-services:
    publish-by-default: false
    publish-extensions-by-default: false
    service:
      - name: AgRead_HTTP
        root: agent
        publish: true
        reuse-sessions:
          mode: autouse
          max-age: 60
          pool-size: 4
          pool-timeout: 5
features:
  ssh-gate: false
  direct-gate: false
"""
    (RUNTIME / "server.yml").write_text(text, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["start", "stop", "status"])
    a = p.parse_args()
    pid = owned_pid()
    if a.action == "status":
        configured = database_path()
        served = served_database_path() if pid else configured
        print(
            json.dumps(
                {
                    "running": bool(pid) and listening(),
                    "process_alive": bool(pid),
                    "pid": pid,
                    "url": f"http://127.0.0.1:{PORT}{BASE}/hs/agent",
                    "client_url": f"http://127.0.0.1:{PORT}{BASE}",
                    "database": str(served),
                    "configured_database": str(configured),
                    "configuration_matches": served == configured,
                }
            )
        )
        return
    if a.action == "stop":
        if os.name == "nt":
            raise SystemExit(
                "Stop the standalone server with the platform administration tools on Windows; automatic SIGTERM shutdown is supported on POSIX"
            )
        if not pid:
            print("Project server is not running")
            return
        if reap_stopped_process(pid):
            print("Database already stopped; cleaned up leftover IPC process")
            return
        os.kill(pid, signal.SIGTERM)
        for _ in range(100):
            if not owned_pid():
                print("Project server stopped")
                return
            if reap_stopped_process(pid):
                print("Database stopped; cleaned up leftover IPC process")
                return
            time.sleep(0.2)
        raise SystemExit(
            "Server is still shutting down; do not copy/open its database yet"
        )
    if pid:
        if not reap_stopped_process(pid):
            if listening():
                if served_database_path() != database_path():
                    raise SystemExit(
                        "Stop the current server before applying a different database_path"
                    )
                print("Project server already running")
                return
            raise SystemExit("Project process still shutting down; do not restart yet")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            raise SystemExit("Port 18314 is already occupied")
    configure()
    with (RUNTIME / "server.log").open("ab") as log:
        child = subprocess.Popen(
            [
                str(binary()),
                f"--config={RUNTIME}/server.yml",
                f"--data={RUNTIME}/state",
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    (RUNTIME / "server.pid").write_text(str(child.pid), encoding="utf-8")
    for _ in range(100):
        if child.poll() is not None:
            raise SystemExit("1C server failed; inspect the workspace server.log")
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", PORT)) == 0:
                print(
                    f"Project server listening on 127.0.0.1:{PORT}; run onec-mcp check"
                )
                return
        time.sleep(0.2)
    raise SystemExit("Startup still in progress; inspect server.log and status")


if __name__ == "__main__":
    main()
