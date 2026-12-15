"""One profile for prepared knowledge, a live 1C connection and query embeddings."""

from __future__ import annotations
import os
import math
from pathlib import Path
import tomllib

CONFIG_PATH: Path | None = None
_VALUES: dict = {}

ONEC_LIMIT_DEFAULTS = {
    "query_max_rows": 200,
    "query_max_chars": 20000,
    "bsl_max_chars": 20000,
    "query_request_max_bytes": 65536,
    "bsl_request_max_bytes": 131072,
    "response_max_bytes": 2097152,
    "bsl_result_max_chars": 500000,
}
ONEC_TIMEOUT_DEFAULTS = {"request_timeout_seconds": 60, "status_timeout_seconds": 10}
ONEC_SERVER_LIMIT_KEYS = tuple(
    key for key in ONEC_LIMIT_DEFAULTS if key != "response_max_bytes"
)


def load(path=None):
    global CONFIG_PATH, _VALUES
    chosen = path or os.environ.get("MCP_1C_CONFIG")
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
    if profile.get("document_model", "voyage-4-lite") not in {
        "voyage-4-lite",
        "voyage-4",
        "voyage-4-large",
        "voyage-4-nano",
    }:
        raise ValueError("Document model must use the compatible Voyage 4 space")
    from urllib.parse import urlsplit

    local = profile.get("local_url")
    if local:
        parsed = urlsplit(local)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path != "/v1/embeddings"
        ):
            raise ValueError("Invalid private embedding endpoint")
        if not profile.get("local_token_file"):
            raise ValueError("Private embedding token file required")
    if profile.get("query_model", "voyage-4-lite") not in {
        "voyage-4-lite",
        "voyage-4-nano",
    }:
        raise ValueError("Unsupported compatible query model")
    if not local and (
        profile.get("query_model") == "voyage-4-nano"
        or profile.get("document_model") == "voyage-4-nano"
    ):
        raise ValueError("Nano requires a private local endpoint")
    onec_options()
    return _VALUES


def get(key, default=None):
    value = _VALUES
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def data_dir():
    value = Path(get("paths.data_dir", "./1c")).expanduser()
    return (
        value
        if value.is_absolute()
        else (CONFIG_PATH.parent if CONFIG_PATH else Path.cwd()) / value
    ).resolve()


def assets():
    return Path(__file__).parent / "assets"


def connection_file():
    return CONFIG_PATH or Path.cwd() / "settings.toml"


def index_path():
    pointer = data_dir() / "runtime/search-current.json"
    if pointer.exists():
        import json

        return artifact_path(data_dir(), json.loads(pointer.read_text())["index"])
    return data_dir() / "knowledge/index"


def neo4j_url():
    return str(get("neo4j.url", "http://127.0.0.1:17474")).rstrip("/")


def neo4j_database():
    return str(get("neo4j.database", "neo4j"))


def embedding_allowed(input_type):
    flags = {"query": "voyage.queries_enabled", "document": "voyage.documents_enabled"}
    return input_type in flags and bool(get(flags[input_type], False))


def artifact_path(directory, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(directory) / path).resolve()


def _private_config(path=None):
    chosen = Path(path or CONFIG_PATH or Path.cwd() / "settings.toml")
    if os.name != "nt" and chosen.stat().st_mode & 0o077:
        raise ValueError("settings.toml contains credentials; set permissions to 0600")
    return chosen


def _profile_values(path=None):
    chosen = _private_config(path)
    return (
        _VALUES
        if CONFIG_PATH is not None and chosen.resolve() == CONFIG_PATH.resolve()
        else tomllib.loads(chosen.read_text(encoding="utf-8"))
    )


def onec_options(path=None):
    values = _profile_values(path) if path is not None else _VALUES
    section = values.get("onec", {})
    if not isinstance(section, dict):
        raise ValueError("[onec] must be a table")
    result = {}
    for key, default in ONEC_LIMIT_DEFAULTS.items():
        value = section.get(key, default)
        if type(value) is not int or value <= 0:
            raise ValueError("onec." + key + " must be a positive integer")
        result[key] = value
    for key, default in ONEC_TIMEOUT_DEFAULTS.items():
        value = section.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("onec." + key + " must be a positive finite number")
        result[key] = value
    return result


def onec_connection(path=None):
    config = _profile_values(path).get("onec", {})
    if not {"url", "username", "password"} <= config.keys():
        raise ValueError("Fill [onec]: url, username, password in settings.toml")
    result = {
        "base_url": config["url"],
        "username": config["username"],
        "password": config["password"],
    }
    if config.get("ca_file"):
        chosen = _private_config(path)
        result["ca_file"] = str(artifact_path(chosen.parent, config["ca_file"]))
    return result


def neo4j_auth():
    _private_config()
    user = get("neo4j.username", "neo4j")
    password = get("neo4j.password")
    if (
        not isinstance(user, str)
        or not user
        or any(c in user for c in "/:\r\n")
        or not isinstance(password, str)
        or not password
        or any(c in password for c in "\r\n")
    ):
        raise ValueError("Fill [neo4j]: username and password in settings.toml")
    return user, password


def voyage_api_key():
    _private_config()
    value = get("voyage.api_key")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Fill voyage.api_key in settings.toml")
    return value.strip()


def save_values(path, values):
    """Write supported TOML values atomically, without exposing credentials."""
    import json, tempfile

    def key(value):
        import re

        value = str(value)
        return (
            value
            if re.fullmatch(r"[A-Za-z0-9_-]+", value)
            else json.dumps(value, ensure_ascii=False)
        )

    def scalar(value):
        if isinstance(value, (str, bool, int, float, list)):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        raise ValueError("Unsupported configuration value type")

    lines = []

    def table(prefix, items):
        if prefix:
            lines.append("[" + ".".join(key(p) for p in prefix) + "]")
        for name, value in items.items():
            if not isinstance(value, dict):
                lines.append(key(name) + " = " + scalar(value))
        lines.append("")
        for name, value in items.items():
            if isinstance(value, dict):
                table([*prefix, name], value)

    table([], values)
    text = "\n".join(lines)
    if tomllib.loads(text) != values:
        raise ValueError("Configuration cannot be serialized as TOML")
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            temporary.chmod(0o600)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_onec(path, connection):
    path = Path(path)
    values = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    values.setdefault("onec", {}).update(
        {
            "url": connection["base_url"],
            "username": connection["username"],
            "password": connection["password"],
        }
    )
    if connection.get("ca_file"):
        values["onec"]["ca_file"] = connection["ca_file"]
    else:
        values["onec"].pop("ca_file", None)
    save_values(path, values)


def sync_runtime_credentials():
    """Docker reads a derived secret. settings.toml remains its source."""
    if not get("neo4j.password"):
        return
    user, password = neo4j_auth()
    target = data_dir() / "runtime/neo4j_auth"
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    value = user + "/" + password + "\n"
    if not target.exists() or target.read_text(encoding="utf-8") != value:
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            temporary.chmod(0o600)
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    target.chmod(0o600)


load()
