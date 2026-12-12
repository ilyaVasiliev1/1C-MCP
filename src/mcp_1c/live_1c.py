"""Configured HTTP(S) connection to the agent service in a 1C infobase."""

from . import settings as config
import base64
import http.client
import hashlib
import json
from pathlib import Path
import ssl
import time
import threading
from urllib.parse import urlsplit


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
    try:
        value = config.onec_connection(path)
        validate_settings(value)
        return value
    except Live1CError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise Live1CError("1C settings.toml is missing or invalid") from None


def save_settings(path, settings):
    validate_settings(settings)
    config.save_onec(path, settings)


class Live1C:
    def __init__(self, credentials=None, timeout=None):
        self.credentials = Path(
            credentials if credentials is not None else config.connection_file()
        )
        self.timeout = timeout
        self._limits_supported = set()
        self._limits_lock = threading.Lock()

    def options(self):
        try:
            return config.onec_options(self.credentials)
        except (OSError, ValueError, TypeError) as exc:
            raise Live1CError(
                "Invalid 1C execution settings: " + str(exc), code="INVALID_SETTINGS"
            ) from None

    def _ensure_limits_supported(self, url, username):
        key = (url.geturl(), username)
        with self._limits_lock:
            if key not in self._limits_supported:
                try:
                    info = self.info()
                except Live1CError as exc:
                    raise Live1CError(
                        "Limits capability check failed before execution: " + str(exc),
                        code=exc.code,
                        http_status=exc.http_status,
                    ) from None
                if info.get("limits_protocol") != 1:
                    raise Live1CError(
                        "Custom 1C limits require AgentReadHTTP 0.4.3 or newer; update the supplied extension",
                        code="LIMITS_UNSUPPORTED",
                    )
                self._limits_supported.add(key)

    def identity(self):
        value = read_settings(self.credentials)
        # A profile identifies delivery scope; passwords never enter the journal.
        key = [
            value["base_url"].rstrip("/"),
            value["username"],
            None,  # Preserve the existing operation-scope format.
        ]
        return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()

    def _request(self, method, route, payload=None):
        settings = read_settings(self.credentials)
        url, username, password = validate_settings(settings)
        options = self.options()
        body = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
        )
        maximum = options[
            "bsl_request_max_bytes"
            if route.startswith("bsl/")
            else "query_request_max_bytes"
        ]
        if body is not None and len(body) > maximum:
            raise Live1CError(
                "Request exceeds " + str(maximum) + " bytes", code="REQUEST_TOO_LARGE"
            )
        limits = {key: options[key] for key in config.ONEC_SERVER_LIMIT_KEYS}
        custom_limits = any(
            options[key] != config.ONEC_LIMIT_DEFAULTS[key] for key in limits
        )
        if custom_limits and method == "POST":
            self._ensure_limits_supported(url, username)
        headers = {
            "Authorization": "Basic "
            + base64.b64encode((username + ":" + password).encode("utf-8")).decode(
                "ascii"
            ),
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
        }
        if custom_limits and method == "POST":
            headers["X-Agent-Limits"] = json.dumps(limits, separators=(",", ":"))
        timeout = self.timeout
        if timeout is None:
            timeout = options[
                "status_timeout_seconds"
                if route.startswith("bsl/operations/")
                else "request_timeout_seconds"
            ]
        if url.scheme == "https":
            try:
                context = ssl.create_default_context(cafile=settings.get("ca_file"))
            except (ssl.SSLError, OSError):
                raise Live1CError("Cannot load the configured CA certificate") from None
            connection = http.client.HTTPSConnection(
                url.hostname, url.port, timeout=timeout, context=context
            )
        else:
            connection = http.client.HTTPConnection(
                url.hostname, url.port, timeout=timeout
            )
        started = time.perf_counter()
        try:
            connection.request(
                method,
                url.path.rstrip("/") + "/" + route,
                body=body,
                headers=headers,
            )
            response = connection.getresponse()
            raw = response.read(options["response_max_bytes"] + 1)
            if len(raw) > options["response_max_bytes"]:
                raise Live1CError(
                    "Response exceeds "
                    + str(options["response_max_bytes"])
                    + " bytes; narrow the query",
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

    def query(self, query, parameters=None, max_rows=None):
        options = self.options()
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > options["query_max_chars"]
        ):
            raise Live1CError(
                "query must contain 1.."
                + str(options["query_max_chars"])
                + " characters"
            )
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
        if max_rows is None:
            max_rows = min(100, options["query_max_rows"])
        if type(max_rows) is not int or not 1 <= max_rows <= options["query_max_rows"]:
            raise Live1CError("max_rows must be 1.." + str(options["query_max_rows"]))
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
