"""Run MCP, configure 1C, parse sources or build a local configuration graph."""

import argparse
import getpass
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Project TOML profile")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="Start the MCP server over stdio")
    commands.add_parser("check", help="Check the configured user and a read query")
    storage = commands.add_parser(
        "storage-status", help="Inspect published search and logical file sizes"
    )
    storage.add_argument(
        "--neo4j-dir", type=Path, help="Separate Neo4j root (data and logs)"
    )
    snapshot = commands.add_parser(
        "pack-reader",
        help="Export compact search snapshot without Neo4j or credentials",
    )
    snapshot.add_argument("destination", type=Path)
    commands.add_parser(
        "check-updates",
        help="Compare the live versions and prepare a matching bundled extension",
    )
    stage = commands.add_parser(
        "stage-update", help="Prepare a local delta for approval"
    )
    stage.add_argument("--delta", action="append", required=True)
    stage.add_argument("--remove", action="append", default=[])
    commands.add_parser("update-status", help="Inspect the pending packet and disk")
    apply = commands.add_parser("apply-update", help="Run or resume an approved packet")
    apply.add_argument("ticket")
    apply.add_argument("--allow-api", action="store_true")
    commands.add_parser("discard-update", help="Drop an unstarted packet").add_argument(
        "ticket"
    )
    connect = commands.add_parser("connect", help="Save the 1C HTTP connection")
    connect.add_argument("--url", required=True)
    connect.add_argument("--username", required=True)
    connect.add_argument("--ca-file", type=Path)
    extension = commands.add_parser("extension", help="Copy the supplied 1C extension")
    extension.add_argument("destination", type=Path)
    configuration = commands.add_parser(
        "parse-configuration", help="Parse an XML/BSL export into local facts"
    )
    configuration.add_argument("--source", type=Path, required=True)
    configuration.add_argument(
        "--namespace", default="base", help="base or a unique extension name"
    )
    configuration.add_argument("--workers", type=int, default=4)
    reference = commands.add_parser(
        "parse-reference", help="Parse the three Russian platform HBK books"
    )
    reference.add_argument("--source", type=Path, required=True)
    reference.add_argument(
        "--version", required=True, help="Platform version, e.g. 8.3.27.2342"
    )
    reference.add_argument("--workers", type=int, default=4)
    graph = commands.add_parser(
        "build-graph", help="Build SQLite and Neo4j CSV from parsed configuration facts"
    )
    graph.add_argument(
        "--parsed",
        type=Path,
        action="append",
        help="Parsed directory; repeat for extensions. Default: processing/configuration/base",
    )
    graph.add_argument("--project", help="Project label; default: configuration name")
    indexer = commands.add_parser(
        "index-knowledge",
        help="Build or patch the search index from complete embeddings",
    )
    indexer.add_argument("--mode", choices=["full", "delta"], required=True)
    indexer.add_argument(
        "--embeddings", type=Path, help="Default: processing/embeddings"
    )
    indexer.add_argument("--output", type=Path, help="Default: processing/search")
    indexer.add_argument("--graph", type=Path, help="Graph used to prepare embeddings")
    indexer.add_argument(
        "--publish", action="store_true", help="Activate validated index for MCP"
    )
    embedding = commands.add_parser(
        "embed-graph",
        help="Prepare full/delta document embeddings; cache-only by default",
    )
    embedding.add_argument("--mode", choices=["full", "delta"], required=True)
    embedding.add_argument("--graph", type=Path, help="Default: processing/graph")
    embedding.add_argument("--output", type=Path, help="Default: processing/embeddings")
    embedding.add_argument(
        "--reference", type=Path, help="Parsed platform reference directory; full mode"
    )
    embedding.add_argument(
        "--cache",
        type=Path,
        action="append",
        default=[],
        help="Reusable embedding cache; repeat as needed",
    )
    embedding.add_argument(
        "--allow-api",
        action="store_true",
        help="Use Voyage if documents_enabled and document_token_budget permit",
    )
    embedding.add_argument(
        "--retry-unknown",
        action="store_true",
        help="Count uncertain requests as spent and explicitly permit retry",
    )
    embedding.add_argument(
        "--discard-pending",
        action="store_true",
        help="Discard unfinished staging; keep published documents and token ledger",
    )
    updater = commands.add_parser(
        "update-graph",
        help="Apply a delta to the local graph and Neo4j in one recoverable publication",
    )
    updater.add_argument("--graph", type=Path, help="Default: processing/graph")
    updater.add_argument(
        "--index",
        action="store_true",
        help="After --embed, patch and activate the standard search index",
    )
    updater.add_argument(
        "--embed",
        action="store_true",
        help="Run delta embedding after a successful graph publication",
    )
    updater.add_argument(
        "--allow-api",
        action="store_true",
        help="Permit document embedding API with --embed and configured limits",
    )
    updater.add_argument(
        "--delta",
        action="append",
        required=True,
        help="Directory or NAMESPACE=directory; repeat for extensions",
    )
    updater.add_argument(
        "--namespace", default="base", help="Namespace for a bare --delta path"
    )
    updater.add_argument(
        "--remove",
        action="append",
        default=[],
        help="Relative removed file or NAMESPACE=relative/file",
    )
    importer = commands.add_parser(
        "import-graph", help="Import the prepared graph into managed local Neo4j"
    )
    importer.add_argument("--graph", type=Path, help="Default: processing/graph")
    importer.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing graph with automatic rollback on failure",
    )
    commands.add_parser(
        "recover-graph", help="Recover an interrupted Neo4j publication"
    )
    discovery = commands.add_parser(
        "list-bases",
        help="List registered/local running 1C bases and installed platforms",
    )
    discovery.add_argument(
        "--scan",
        type=Path,
        action="append",
        default=[],
        help="Additionally scan this directory for 1Cv8.1CD; no whole-disk scan",
    )
    selection = commands.add_parser(
        "select-base",
        help="Save the export base, platform and credentials in settings.toml",
    )
    selection.add_argument("--path", type=Path, required=True)
    selection.add_argument("--platform", type=Path, help="Installed ibcmd executable")
    selection.add_argument("--username", required=True)
    commands.add_parser(
        "check-export", help="Check the selected native 1C export connection"
    )
    exporter = commands.add_parser(
        "export-config", help="Export native XML/BSL delta against a manual baseline"
    )
    exporter.add_argument("--mode", choices=["delta"], required=True)
    exporter.add_argument(
        "--baseline",
        type=Path,
        help="Accepted prior export directory or ConfigDumpInfo.xml; required for delta",
    )
    exporter.add_argument(
        "--replace",
        action="store_true",
        help="Replace the previous export result; never the baseline",
    )
    exporter.add_argument(
        "--extension", help="Extension name; default: main configuration"
    )
    exporter.add_argument("--namespace", help="Same namespace as the initial graph")
    args = parser.parse_args(argv)
    try:
        if args.config:
            os.environ["MCP_1C_CONFIG"] = str(args.config.expanduser().resolve())
        from . import settings

        settings.load(args.config)
        if args.command == "check-updates":
            from .maintenance import check_updates

            os.umask(0o077)
            from .availability import documents

            print(json.dumps({**check_updates(), "voyage": documents(force=True)}))
            return 0
        if args.command in {
            "stage-update",
            "apply-update",
            "update-status",
            "discard-update",
        }:
            from . import maintenance

            os.umask(0o077)
            if args.command == "stage-update":
                maintenance.stage(args.delta, args.remove)
            elif args.command == "apply-update":
                from .availability import documents

                current = maintenance.job()
                if (
                    current.get("ticket") == args.ticket
                    and current.get("state") != "complete"
                    and current.get("phase") in {"check", "graph", "embeddings"}
                ):
                    health = documents(force=True) if args.allow_api else "disabled"
                    if health != "available":
                        print(
                            json.dumps(
                                {
                                    **maintenance.report(),
                                    "voyage": health,
                                    "blocked": True,
                                }
                            )
                        )
                        return 2
                maintenance.apply(args.ticket, args.allow_api)
            elif args.command == "discard-update":
                maintenance.discard(args.ticket)
            report = maintenance.report(measure=True)
            print(json.dumps(report))
            return 2 if report["state"] in {"failed", "inconsistent", "recovery"} else 0
        if (settings.data_dir() / "reader-only.json").exists() and args.command in {
            "build-graph",
            "update-graph",
            "import-graph",
            "recover-graph",
            "parse-reference",
            "parse-configuration",
            "embed-graph",
            "index-knowledge",
            "export-config",
        }:
            raise ValueError("Reader snapshot: run maintenance on the builder")
        if args.command in {"storage-status", "pack-reader"}:
            from .runtime_pack import pack, status

            os.umask(0o077)
            root = settings.data_dir()
            result = (
                status(root, args.neo4j_dir)
                if args.command == "storage-status"
                else pack(root, args.destination)
            )
            print(json.dumps(result, ensure_ascii=False))
            return 0
        if args.command == "index-knowledge":
            from .search_index import build_index

            os.umask(0o077)
            result = build_index(
                args.embeddings or settings.data_dir() / "processing/embeddings",
                output=args.output,
                graph=args.graph,
                mode=args.mode,
                publish=args.publish,
            )
            print(json.dumps(result, ensure_ascii=False))
            return 0
        if args.command == "embed-graph":
            from .embeddings import embed_graph

            os.umask(0o077)
            result = embed_graph(
                args.graph or settings.data_dir() / "processing/graph",
                mode=args.mode,
                output=args.output,
                reference=args.reference,
                caches=args.cache,
                allow_api=args.allow_api,
                retry_unknown=args.retry_unknown,
                discard_pending=args.discard_pending,
            )
            print(json.dumps(result, ensure_ascii=False))
            return 0 if result["success"] else 2
        if args.command == "update-graph":
            from .neo4j_update import update_graph

            if args.index and not args.embed:
                raise ValueError("--index requires --embed")

            os.umask(0o077)

            def pair(value):
                return value.split("=", 1) if "=" in value else (args.namespace, value)

            deltas = {}
            for value in args.delta:
                ns, path = pair(value)
                if ns in deltas:
                    raise ValueError("Duplicate delta namespace")
                deltas[ns] = Path(path)
            result = update_graph(
                args.graph or settings.data_dir() / "processing/graph",
                deltas,
                [pair(v) for v in args.remove],
            )
            if args.embed:
                from .embeddings import embed_graph

                try:
                    result["embeddings"] = embed_graph(
                        args.graph or settings.data_dir() / "processing/graph",
                        mode="delta",
                        allow_api=args.allow_api,
                    )
                except (ValueError, OSError, RuntimeError) as exc:
                    result["embeddings"] = {"success": False, "error": str(exc)}
            if args.index and result["embeddings"]["success"]:
                from .search_index import build_index

                try:
                    result["index"] = build_index(
                        settings.data_dir() / "processing/embeddings",
                        mode="delta",
                        publish=True,
                    )
                except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                    result["index"] = {"success": False, "error": str(exc)}
            print(json.dumps(result, ensure_ascii=False))
            return (
                0
                if (not args.embed or result["embeddings"]["success"])
                and (not args.index or result.get("index", {}).get("success"))
                else 2
            )
        if args.command in {
            "list-bases",
            "select-base",
            "check-export",
            "export-config",
        }:
            from .configuration_export import Exporter, discover_bases, select_base

            os.umask(0o077)
            if args.command == "list-bases":
                result = discover_bases(args.scan)
            elif args.command == "select-base":
                result = select_base(
                    args.path,
                    args.username,
                    getpass.getpass("1C export password: "),
                    args.platform,
                )
            elif args.command == "check-export":
                result = Exporter().check()
            else:
                native = Exporter()
                result = native.export(
                    args.mode,
                    args.baseline,
                    args.replace,
                    args.extension,
                    args.namespace,
                )
            print(json.dumps(result, ensure_ascii=False))
            return 0
        if args.command in {"import-graph", "recover-graph"}:
            from .neo4j_import import import_graph, recover_graph

            os.umask(0o077)
            result = (
                recover_graph()
                if args.command == "recover-graph"
                else import_graph(
                    args.graph or settings.data_dir() / "processing/graph", args.replace
                )
            )
            print(json.dumps(result, ensure_ascii=False))
            return 0 if result["success"] else 2
        if args.command == "build-graph":
            from .graph import GraphBuilder

            os.umask(0o077)
            parsed = args.parsed or [
                settings.data_dir() / "processing/configuration/base"
            ]
            project = args.project
            if project is None:
                for directory in parsed:
                    summary = json.loads(
                        (directory / "summary.json").read_text(encoding="utf-8")
                    )
                    if summary.get("namespace") == "base":
                        project = summary.get("configuration", {}).get("Name")
                        break
            if not isinstance(project, str) or not project.strip():
                raise ValueError(
                    "Provide a parsed base configuration with a name, or --project"
                )
            output = settings.data_dir() / "processing/graph"
            report = GraphBuilder(parsed, output, project).run()
            print(
                json.dumps(
                    {
                        "output": str(output),
                        **{
                            k: report[k]
                            for k in (
                                "success",
                                "status",
                                "build_id",
                                "nodes",
                                "relationships",
                                "elapsed_seconds",
                            )
                        },
                    },
                    ensure_ascii=False,
                )
            )
            return 0 if report["success"] else 2
        if args.command in {"parse-configuration", "parse-reference"}:
            if args.workers < 1:
                raise ValueError("workers must be positive")
            os.umask(0o077)
            if args.command == "parse-configuration":
                from .configuration_processing import run

                if not re.fullmatch(r"[\w-]+", args.namespace):
                    raise ValueError(
                        "namespace must contain letters, digits, underscores or hyphens"
                    )
                output = (
                    settings.data_dir() / "processing/configuration" / args.namespace
                )
                report = run(args.source, output, "parse", args.workers, args.namespace)
                result = {
                    "output": str(output),
                    **{
                        k: report[k]
                        for k in ("success", "files", "statuses", "elapsed_seconds")
                    },
                }
            else:
                from .platform_reference import build
                from .reference_validation import validate

                output = settings.data_dir() / "processing/reference" / args.version
                report = build(args.source, output, args.version, args.workers)
                validation = validate(output)
                result = {
                    "output": str(output),
                    **{
                        k: report[k]
                        for k in ("pages", "topics", "fragments", "elapsed_seconds")
                    },
                    "success": report["success"] and validation["success"],
                }
            print(json.dumps(result, ensure_ascii=False))
            return 0 if result["success"] else 2
        settings.sync_runtime_credentials()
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
    except (ValueError, OSError, RuntimeError, sqlite3.Error, KeyError) as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
