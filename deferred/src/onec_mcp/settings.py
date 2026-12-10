"""One process, one explicit project profile. No secrets in package configuration."""

from __future__ import annotations
import os
from pathlib import Path
import shutil
import tomllib

CONFIG_PATH: Path | None = None
_VALUES: dict = {}


def load(path=None):
    global CONFIG_PATH, _VALUES
    chosen = path or os.environ.get("ONEC_MCP_CONFIG")
    CONFIG_PATH = Path(chosen).expanduser().resolve() if chosen else None
    _VALUES = (
        tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH else {}
    )
    profile = _VALUES.get("voyage", {})
    if (
        profile.get("model", "voyage-4-lite") != "voyage-4-lite"
        or profile.get("dimensions", 1024) != 1024
    ):
        raise ValueError(
            "This index profile uses voyage-4-lite / 1024; another model requires a separate compatible index"
        )
    return _VALUES


def get(key, default=None):
    value = _VALUES
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def workspace():
    value = get("paths.workspace", os.environ.get("ONEC_MCP_HOME", "~/.1c-mcp"))
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (CONFIG_PATH.parent if CONFIG_PATH else Path.cwd()) / path
    return path.resolve()


def path(key, default):
    value = Path(get(key, str(default))).expanduser()
    return (
        value
        if value.is_absolute()
        else (CONFIG_PATH.parent if CONFIG_PATH else workspace()) / value
    ).resolve()


def assets():
    return Path(__file__).parent / "assets"


def connection_file():
    return path("paths.connection", workspace() / ".secrets/live-1c.json")


def export_credentials():
    return path("paths.export_credentials", workspace() / ".secrets/export-1c.json")


def neo4j_credentials():
    return path("neo4j.credentials", workspace() / ".secrets/neo4j_auth")


def index_path():
    return path("paths.index", workspace() / "data/search")


def neo4j_url():
    return str(get("neo4j.url", "http://127.0.0.1:17474")).rstrip("/")


def neo4j_database():
    return str(get("neo4j.database", "neo4j"))


def platform_binary(name):
    suffix = ".exe" if os.name == "nt" else ""
    configured = get("platform." + name)
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not candidate.is_file():
            raise ValueError("Configured 1C executable does not exist: " + name)
        return candidate
    directory = get("platform.directory")
    if directory:
        candidate = Path(directory).expanduser() / (name + suffix)
        if candidate.is_file():
            return candidate.resolve()
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    roots = [
        Path("/opt/1cv8"),
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "1cv8",
    ]
    candidates = []
    for root in roots:
        if root.is_dir():
            for pattern in ("*/" + name + suffix, "*/*/" + name + suffix):
                candidates.extend(root.glob(pattern))
    if candidates:
        return sorted(candidates, key=lambda p: p.parts)[-1].resolve()
    raise ValueError("Set platform." + name + " in the project config")


def platform_directory():
    directory = get("platform.directory")
    return (
        Path(directory).expanduser().resolve()
        if directory
        else platform_binary("ibcmd").parent
    )


def embedding_allowed(input_type):
    key = (
        "voyage.documents_enabled"
        if input_type == "document"
        else "voyage.queries_enabled"
    )
    return bool(get(key, False))


def compose():
    # Only paths, never passwords, are passed through the environment.
    os.environ["ONEC_MCP_NEO4J_AUTH_FILE"] = str(neo4j_credentials())
    os.environ["ONEC_MCP_NEO4J_HTTP_PORT"] = str(get("neo4j.http_port", 17474))
    os.environ["ONEC_MCP_NEO4J_BOLT_PORT"] = str(get("neo4j.bolt_port", 17687))
    return [
        "docker",
        "compose",
        "--project-name",
        str(get("neo4j.project", "onec-mcp")),
        "-f",
        str(assets() / "compose.yaml"),
    ]


load()
