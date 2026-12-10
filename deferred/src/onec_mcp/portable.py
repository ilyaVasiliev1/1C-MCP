"""OS-specific primitives kept outside parsing, retrieval and MCP logic."""

from pathlib import Path
import shutil
import subprocess
import sys
import portalocker
import psutil


def lock_file(stream, shared=False, blocking=True):
    flags = portalocker.LOCK_SH if shared else portalocker.LOCK_EX
    if not blocking:
        flags |= portalocker.LOCK_NB
    try:
        portalocker.lock(stream, flags)
    except portalocker.exceptions.LockException as exc:
        if not blocking:
            raise BlockingIOError("Project is busy") from exc
        raise


def clone_file(source, target):
    if sys.platform == "darwin":
        result = subprocess.run(
            ["cp", "-c", str(source), str(target)], capture_output=True
        )
        if result.returncode == 0:
            return
    shutil.copy2(source, target)


def file_users(path):
    target = Path(path).resolve()
    result = []
    for process in psutil.process_iter(["pid"]):
        try:
            if any(Path(f.path).resolve() == target for f in process.open_files()):
                result.append(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return result


def rss_bytes():
    return psutil.Process().memory_info().rss
