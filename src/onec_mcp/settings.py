"""One profile for prepared knowledge, a live 1C connection and query embeddings."""

from __future__ import annotations
import os
from pathlib import Path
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
        raise ValueError("Prepared vectors require voyage-4-lite / 1024")
    return _VALUES


def get(key, default=None):
    value = _VALUES
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def workspace():
    value = Path(
        get("paths.workspace", os.environ.get("ONEC_MCP_HOME", "~/.1c-mcp"))
    ).expanduser()
    return (
        value
        if value.is_absolute()
        else (CONFIG_PATH.parent if CONFIG_PATH else Path.cwd()) / value
    ).resolve()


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


def index_path():
    return path("paths.index", workspace() / "data/search")


def neo4j_credentials():
    return path("neo4j.credentials", workspace() / ".secrets/neo4j_auth")


def neo4j_url():
    return str(get("neo4j.url", "http://127.0.0.1:17474")).rstrip("/")


def neo4j_database():
    return str(get("neo4j.database", "neo4j"))


def embedding_allowed(input_type):
    return input_type == "query" and bool(get("voyage.queries_enabled", False))


load()
