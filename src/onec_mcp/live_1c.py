"""Configured HTTP(S) connection to the agent service in a 1C infobase."""

from . import settings
import base64
import http.client
import hashlib
import json
import os
from pathlib import Path
import ssl
import tempfile
import time
from urllib.parse import urlsplit


DEFAULT_CREDENTIALS = settings.connection_file()
MAX_RESPONSE = 2 * 1024 * 1024


class Live1CError(ValueError):
    """Safe diagnostic suitable for an MCP client."""

    def __init__(self, message, uncertain=False, code=None, http_status=None):
        super().__init__(message)
        self.uncertain = uncertain
        self.code = code
        self.http_status = http_status


def validate_settings(settings):
    url = urlsplit(settings["base_url"].rstrip("/"))
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or not url.path.endswith("/hs/agent")
    ):
        raise Live1CError(
            "base_url must be an HTTP(S) service URL ending in /hs/agent, without credentials or query parameters"
        )
    _ = url.port  # Access validates a malformed or out-of-range port.
    username, password = settings["username"], settings["password"]
    if (
        not isinstance(username, str)
        or not username
        or ":" in username
        or not isinstance(password, str)
    ):
        raise Live1CError("Set username and password in the connection profile")
    if settings.get("ca_file") and not Path(settings["ca_file"]).is_file():
        raise Live1CError("ca_file does not exist")
    return url, username, password


def read_settings(path):
    path = Path(path)
    try:
        if os.name != "nt" and path.stat().st_mode & 0o077:
            raise Live1CError("Set connection profile permissions to 0600")
        settings = json.loads(path.read_text(encoding="utf-8"))
        validate_settings(settings)
        return settings
    except Live1CError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise Live1CError("1C connection profile is missing or invalid") from None


def save_settings(path, settings):
    validate_settings(settings)
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            os.chmod(temporary, 0o600)
            json.dump(settings, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Live1C:
    def __init__(self, credentials=DEFAULT_CREDENTIALS, timeout=60):
        self.credentials = Path(credentials)
        self.timeout = timeout

    def identity(self):
        value = read_settings(self.credentials)
        # A profile identifies delivery scope; passwords never enter the journal.
        key = [
            value["base_url"].rstrip("/"),
            value["username"],
            value.get("database_path"),
        ]
        return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()

    def _request(self, method, route, payload=None):
        settings = read_settings(self.credentials)
        url, username, password = validate_settings(settings)
        body = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
        )
        maximum = 131072 if route.startswith("bsl/") else 65536
        if body is not None and len(body) > maximum:
            raise Live1CError(
                "Request exceeds " + str(maximum) + " bytes", code="REQUEST_TOO_LARGE"
            )
        token = base64.b64encode((username + ":" + password).encode("utf-8")).decode(
            "ascii"
        )
        if url.scheme == "https":
            try:
                context = ssl.create_default_context(cafile=settings.get("ca_file"))
            except (ssl.SSLError, OSError):
                raise Live1CError("Cannot load the configured CA certificate") from None
            connection = http.client.HTTPSConnection(
                url.hostname, url.port, timeout=self.timeout, context=context
            )
        else:
            connection = http.client.HTTPConnection(
                url.hostname, url.port, timeout=self.timeout
            )
        started = time.perf_counter()
        try:
            connection.request(
                method,
                url.path.rstrip("/") + "/" + route,
                body=body,
                headers={
                    "Authorization": "Basic " + token,
                    "Content-Type": "application/json; charset=utf-8",
                    "Accept": "application/json",
                },
            )
            response = connection.getresponse()
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise Live1CError(
                    "Response exceeds 2 MiB; narrow the query",
                    uncertain=route == "bsl/execute",
                )
            if response.status in (401, 403):
                detail = ""
                try:
                    error = json.loads(raw).get("error", {})
                    if isinstance(error, dict) and error.get("code"):
                        detail = (
                            ": "
                            + str(error["code"])
                            + " — "
                            + str(error.get("message", ""))[:700]
                        )
                except (ValueError, AttributeError, TypeError):
                    pass
                raise Live1CError(
                    "1C denied authentication or access (HTTP "
                    + str(response.status)
                    + ")"
                    + detail,
                    code="AUTHENTICATION_FAILED"
                    if response.status == 401
                    else "ACCESS_DENIED",
                    http_status=response.status,
                )
            try:
                result = json.loads(raw)
            except (ValueError, UnicodeError):
                raise Live1CError(
                    "1C returned a non-JSON response (HTTP "
                    + str(response.status)
                    + ")",
                    uncertain=route == "bsl/execute",
                    code="INVALID_RESPONSE",
                    http_status=response.status,
                ) from None
            if not isinstance(result, dict):
                raise Live1CError(
                    "Invalid 1C response",
                    uncertain=route == "bsl/execute",
                    code="INVALID_RESPONSE",
                    http_status=response.status,
                )
            if response.status != 200 or result.get("ok") is not True:
                error = result.get("error", {})
                if not isinstance(error, dict):
                    error = {}
                code = str(error.get("code", "HTTP_" + str(response.status)))
                raise Live1CError(
                    code + ": " + str(error.get("message", "1C request failed"))[:700],
                    uncertain=route == "bsl/execute"
                    and (response.status >= 500 or response.status == 200),
                    code=code,
                    http_status=response.status,
                )
            result["http_ms"] = round((time.perf_counter() - started) * 1000, 2)
            result["source"] = "live_1c"
            return result
        except (TimeoutError, OSError, http.client.HTTPException):
            raise Live1CError(
                "1C HTTP service unavailable, TLS validation failed or request timed out; a client timeout does not cancel execution",
                uncertain=True,
                code="CONNECTION_ERROR",
            ) from None
        finally:
            connection.close()

    def info(self):
        return self._request("GET", "info")

    def query(self, query, parameters=None, max_rows=100):
        if not isinstance(query, str) or not query.strip() or len(query) > 20000:
            raise Live1CError("query must contain 1..20000 characters")
        upper = query.strip().upper()
        if not (upper.startswith("ВЫБРАТЬ") or upper.startswith("SELECT")) or any(
            word in upper
            for word in (
                ";",
                "ПОМЕСТИТЬ",
                "УНИЧТОЖИТЬ",
                "ДЛЯ ИЗМЕНЕНИЯ",
                "INTO ",
                "DROP ",
                "FOR UPDATE",
            )
        ):
            raise Live1CError(
                "Only one SELECT is supported; no batches, temporary tables or update locks"
            )
        if type(max_rows) is not int or not 1 <= max_rows <= 200:
            raise Live1CError("max_rows must be 1..200")
        if parameters is not None and (
            not isinstance(parameters, dict) or len(parameters) > 100
        ):
            raise Live1CError("parameters must be an object with at most 100 entries")
        if parameters and any(not isinstance(key, str) for key in parameters):
            raise Live1CError(
                "Parameter names must be strings", code="INVALID_PARAMETERS"
            )
        return self._request(
            "POST",
            "query",
            {"query": query, "parameters": parameters or {}, "max_rows": max_rows},
        )


def check_connection(path=DEFAULT_CREDENTIALS):
    """Check the contract and SELECT under this user without business writes."""
    from .bsl_operations import BSLOperations
    import uuid

    client = Live1C(path)
    info = client.info()
    if not all(
        isinstance(info.get(k), str) and info[k]
        for k in ("configuration", "configuration_version", "user")
    ):
        raise Live1CError("The endpoint did not return configuration, version and user")
    query = client.query("ВЫБРАТЬ &probe КАК Значение", {"probe": 42}, 1)
    if query.get("rows") != [{"Значение": 42}] or query.get("user") != info["user"]:
        raise Live1CError("1C SELECT check failed or user changed")
    operation = BSLOperations(client).status(str(uuid.uuid4()))
    if operation.get("status") != "not_found":
        raise Live1CError("Unexpected operation-status response")
    return {
        "ok": True,
        "base_url": read_settings(path)["base_url"],
        "configuration": info["configuration"],
        "configuration_version": info["configuration_version"],
        "user": info["user"],
        "extension_version": info.get("extension_version"),
        "select": True,
        "operation_status": True,
        "http_ms": {
            "info": info["http_ms"],
            "select": query["http_ms"],
            "status": operation["http_ms"],
        },
    }


def main():
    import argparse, getpass

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["configure", "check"])
    p.add_argument("--connection", type=Path, default=DEFAULT_CREDENTIALS)
    p.add_argument("--url")
    p.add_argument("--user")
    p.add_argument("--database-path", type=Path)
    p.add_argument("--ca-file", type=Path)
    a = p.parse_args()
    try:
        if a.action == "configure":
            if not a.url or not a.user:
                p.error(
                    "configure requires --url and --user; password is prompted securely"
                )
            settings = {
                "base_url": a.url.rstrip("/"),
                "username": a.user,
                "password": getpass.getpass("Пароль 1С: "),
            }
            if a.database_path:
                settings["database_path"] = str(a.database_path.resolve())
            elif a.connection.exists():
                old = read_settings(a.connection)
                if old["base_url"].rstrip("/") == settings["base_url"] and old.get(
                    "database_path"
                ):
                    settings["database_path"] = old["database_path"]
            if a.ca_file:
                settings["ca_file"] = str(a.ca_file.resolve())
            save_settings(a.connection, settings)
            print(
                json.dumps({"saved": str(a.connection.absolute())}, ensure_ascii=False)
            )
        else:
            print(json.dumps(check_connection(a.connection), ensure_ascii=False))
    except (Live1CError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
