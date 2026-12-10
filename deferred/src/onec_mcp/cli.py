"""Public entry point: one profile, MCP runtime and lifecycle commands."""

import argparse
import getpass
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

COMMANDS = (
    "init",
    "connect",
    "check",
    "serve",
    "setup",
    "update",
    "plan",
    "resume",
    "recover",
    "rollback",
    "status",
    "watch",
    "check-changes",
    "export",
    "neo4j",
    "local-server",
    "extension",
    "install-skill",
    "embed",
    "validate-embeddings",
)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, default=str))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="Project TOML; one profile per MCP process"
    )
    parser.add_argument("command", choices=COMMANDS)
    args, extra = parser.parse_known_args(argv)
    try:
        if args.config:
            path = args.config.expanduser().resolve()
            if args.command == "init" and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    '[paths]\nworkspace="./workspace"\n\n[voyage]\nqueries_enabled=false\ndocuments_enabled=false\n',
                    encoding="utf-8",
                )
            os.environ["ONEC_MCP_CONFIG"] = str(path)
        from . import settings

        settings.load(args.config)
        if args.command == "init":
            if extra:
                parser.error("init takes no additional arguments")
            root = settings.workspace()
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            (root / ".secrets").mkdir(exist_ok=True, mode=0o700)
            auth = settings.neo4j_credentials()
            if not auth.exists():
                auth.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with auth.open("x", encoding="utf-8") as stream:
                    os.chmod(auth, 0o600)
                    stream.write("neo4j/" + secrets.token_urlsafe(32) + "\n")
            emit(
                {
                    "workspace": root,
                    "config": settings.CONFIG_PATH,
                    "voyage_documents_enabled": settings.embedding_allowed("document"),
                    "voyage_queries_enabled": settings.embedding_allowed("query"),
                }
            )
        elif args.command == "connect":
            p = argparse.ArgumentParser(prog="onec-mcp connect")
            p.add_argument("--url", required=True)
            p.add_argument("--username", required=True)
            p.add_argument("--database-path", type=Path)
            p.add_argument("--ca-file", type=Path)
            a = p.parse_args(extra)
            from .live_1c import save_settings

            value = {
                "base_url": a.url,
                "username": a.username,
                "password": getpass.getpass("1C password: "),
            }
            if a.database_path:
                value["database_path"] = str(a.database_path.resolve())
            if a.ca_file:
                value["ca_file"] = str(a.ca_file.resolve())
            save_settings(settings.connection_file(), value)
            emit({"saved": settings.connection_file()})
        elif args.command == "check":
            if extra:
                parser.error("check takes no additional arguments")
            from .live_1c import Live1C

            live = Live1C(settings.connection_file())
            emit(
                {
                    "ok": True,
                    "connection": live.info(),
                    "read": live.query("ВЫБРАТЬ 1 КАК Проверка", {}, max_rows=1),
                }
            )
        elif args.command == "serve":
            from .mcp_server import main as serve

            sys.argv = ["onec-mcp serve", *extra]
            serve()
        elif args.command == "neo4j":
            p = argparse.ArgumentParser(prog="onec-mcp neo4j")
            p.add_argument("action", choices=["start", "stop", "status"])
            a = p.parse_args(extra)
            root = settings.workspace()
            root.mkdir(parents=True, exist_ok=True)
            command = {
                "start": ["up", "-d", "--wait", "--wait-timeout", "180", "neo4j"],
                "stop": ["stop", "neo4j"],
                "status": ["ps", "neo4j"],
            }[a.action]
            subprocess.run([*settings.compose(), *command], cwd=root, check=True)
        elif args.command == "local-server":
            from .live_server import main as server

            sys.argv = ["onec-mcp local-server", *extra]
            server()
        elif args.command in ("embed", "validate-embeddings"):
            if args.command == "embed":
                from .full_embedding import main as embedding
            else:
                from .full_embedding_validation import main as embedding
            sys.argv = ["onec-mcp " + args.command, *extra]
            embedding()
        elif args.command == "export":
            p = argparse.ArgumentParser(prog="onec-mcp export")
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--database", type=Path)
            a = p.parse_args(extra)
            from .update import export_source, lock

            with lock():
                emit(export_source(a.output, database=a.database))
        elif args.command in (
            "extension",
            "install-skill",
            "embed",
            "validate-embeddings",
        ):
            p = argparse.ArgumentParser(prog="onec-mcp " + args.command)
            p.add_argument("destination", type=Path)
            a = p.parse_args(extra)
            if args.command == "extension":
                a.destination.mkdir(parents=True, exist_ok=True)
                target = a.destination / "AgentReadHTTP.cfe"
                if target.exists():
                    raise ValueError("Destination already contains AgentReadHTTP.cfe")
                shutil.copy2(settings.assets() / "extension/AgentReadHTTP.cfe", target)
            else:
                target = a.destination / "1c-skill-creator"
                if target.exists():
                    raise ValueError("Skill already exists; review it before replacing")
                shutil.copytree(settings.assets() / "skills/1c-skill-creator", target)
            emit({"created": target})
        else:
            from .update import main as maintenance

            command = "check" if args.command == "check-changes" else args.command
            if command == "watch" and "--interval" not in extra:
                extra = ["--interval", str(settings.get("watch.interval", 60)), *extra]
            sys.argv = ["onec-mcp " + args.command, command, *extra]
            maintenance()
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
