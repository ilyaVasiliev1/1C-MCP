"""Corporate systems use the same CLI in isolated profile processes."""

import json
from pathlib import Path
import subprocess
import sys


class Project:
    def __init__(self, config):
        self.config = Path(config).expanduser().resolve()

    def command(self, command, *arguments):
        from .cli import COMMANDS

        if command not in COMMANDS:
            raise ValueError("Unknown project command")
        return [
            sys.executable,
            "-m",
            "onec_mcp",
            "--config",
            str(self.config),
            command,
            *map(str, arguments),
        ]

    def run(self, command, *arguments, timeout=None):
        """Return JSON progress events. No passwords are passed in arguments."""
        completed = subprocess.run(
            self.command(command, *arguments),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
        events = []
        for line in completed.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        if completed.returncode:
            raise RuntimeError(
                completed.stderr[-1000:]
                or f"Project command failed ({completed.returncode})"
            )
        return {"events": events, "result": events[-1] if events else None}

    def check_connection(self):
        return self.run("check", timeout=70)["result"]

    def status(self):
        return self.run("status", timeout=15)["result"]

    def check_changes(self):
        return self.run("check-changes", timeout=40)["result"]

    def setup(self, *options):
        return self.run("setup", *options)

    def update(self, *options):
        return self.run("update", *options)

    def watch(self, interval=60, log=None):
        """Caller owns termination and the optional log file handle."""
        return subprocess.Popen(
            self.command("watch", "--interval", int(interval)),
            stdin=subprocess.DEVNULL,
            stdout=log or subprocess.DEVNULL,
            stderr=log or subprocess.DEVNULL,
        )
