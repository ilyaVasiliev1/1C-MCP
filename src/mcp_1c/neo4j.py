"""Read connections from the prepared configuration graph."""

import base64
import json
import hashlib
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.request import Request, urlopen
from . import settings
from .common import file_lock


@contextmanager
def graph_lock(exclusive=False):
    """Coordinate graph reads and maintenance across local processes/profiles."""
    key = hashlib.sha256(
        str(settings.get("neo4j.project", "mcp_1c")).encode()
    ).hexdigest()[:20]
    path = Path(tempfile.gettempdir()) / ("mcp_1c-neo4j-" + key + ".lock")
    with file_lock(path, exclusive=exclusive, label="Neo4j"):
        yield


def query(statement, parameters=None, *, timeout=300, allow_maintenance=False):
    with nullcontext() if allow_maintenance else graph_lock():
        if (
            not allow_maintenance
            and (settings.data_dir() / "runtime/neo4j-publication.json").exists()
        ):
            raise RuntimeError("Neo4j maintenance is unfinished; run recover-graph")
        return _query(statement, parameters, timeout)


def request(route, statements=(), *, method="POST", timeout=120):
    user, password = settings.neo4j_auth()
    auth = base64.b64encode((user + ":" + password).encode()).decode()
    body = (
        json.dumps({"statements": list(statements)}).encode()
        if method == "POST"
        else None
    )
    req = Request(
        settings.neo4j_url() + "/db/" + settings.neo4j_database() + "/tx" + route,
        data=body,
        method=method,
        headers={"Content-Type": "application/json", "Authorization": "Basic " + auth},
    )
    with urlopen(req, timeout=timeout) as response:
        value = json.load(response)
    if value.get("errors"):
        raise RuntimeError("Neo4j transaction error: " + value["errors"][0]["code"])
    return value


def result_rows(value):
    return [dict(zip(value["columns"], row["row"])) for row in value["data"]]


def _query(statement, parameters, timeout):
    return result_rows(
        request(
            "/commit",
            [{"statement": statement, "parameters": parameters or {}}],
            timeout=timeout,
        )["results"][0]
    )


class Transaction:
    """Explicit transaction on the configured Neo4j; caller owns graph_lock."""

    def __init__(self, timeout=120):
        self.timeout = timeout
        self.id = None
        self.committed = False

    def open(self):
        import re

        value = request("", timeout=self.timeout)
        match = re.search(r"/tx/(\d+)/commit$", value["commit"])
        if not match:
            raise RuntimeError("Invalid Neo4j transaction response")
        self.id = int(match[1])
        return self

    def run(self, statement, parameters=None):
        return result_rows(
            request(
                "/" + str(self.id),
                [{"statement": statement, "parameters": parameters or {}}],
                timeout=self.timeout,
            )["results"][0]
        )

    def commit(self):
        request("/" + str(self.id) + "/commit", timeout=self.timeout)
        self.committed = True

    def rollback(self):
        if self.id is not None and not self.committed:
            try:
                request(
                    "/" + str(self.id), method="DELETE", timeout=min(self.timeout, 30)
                )
            except Exception:
                pass
