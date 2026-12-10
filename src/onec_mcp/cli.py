"""Connect to 1C, check access, extract the extension or start stdio MCP."""

import argparse
import getpass
import json
import os
from pathlib import Path
import shutil
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Project TOML profile")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="Start the MCP server over stdio")
    commands.add_parser("check", help="Check the configured user and a read query")
    connect = commands.add_parser("connect", help="Save the 1C HTTP connection")
    connect.add_argument("--url", required=True)
    connect.add_argument("--username", required=True)
    connect.add_argument("--ca-file", type=Path)
    extension = commands.add_parser("extension", help="Copy the supplied 1C extension")
    extension.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.config:
            os.environ["ONEC_MCP_CONFIG"] = str(args.config.expanduser().resolve())
        from . import settings

        settings.load(args.config)
        if args.command == "serve":
            from .mcp_server import create_server

            create_server(settings.index_path(), settings.connection_file()).run(
                transport="stdio"
            )
            return 0
        if args.command == "connect":
            from .live_1c import save_settings

            value = {
                "base_url": args.url,
                "username": args.username,
                "password": getpass.getpass("1C password: "),
            }
            if args.ca_file:
                value["ca_file"] = str(args.ca_file.resolve())
            save_settings(settings.connection_file(), value)
            result = {"saved": str(settings.connection_file())}
        elif args.command == "check":
            from .live_1c import Live1C

            live = Live1C(settings.connection_file())
            result = {
                "ok": True,
                "connection": live.info(),
                "read": live.query("ВЫБРАТЬ 1 КАК Проверка", {}, max_rows=1),
            }
        else:
            args.destination.mkdir(parents=True, exist_ok=True)
            target = args.destination / "AgentReadHTTP.cfe"
            if target.exists():
                raise ValueError("Destination already contains AgentReadHTTP.cfe")
            shutil.copy2(settings.assets() / "extension/AgentReadHTTP.cfe", target)
            result = {"created": str(target)}
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
