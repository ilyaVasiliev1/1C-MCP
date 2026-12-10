"""Read connections from the prepared configuration graph."""

import base64
import json
from urllib.request import Request, urlopen
from . import settings


def query(statement, parameters=None):
    auth = (
        settings.neo4j_credentials()
        .read_text(encoding="utf-8")
        .strip()
        .replace("/", ":", 1)
    )
    request = Request(
        settings.neo4j_url() + "/db/" + settings.neo4j_database() + "/tx/commit",
        data=json.dumps(
            {"statements": [{"statement": statement, "parameters": parameters or {}}]}
        ).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Basic " + base64.b64encode(auth.encode()).decode(),
        },
    )
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    if result.get("errors"):
        # Messages can contain input values; do not print them.
        raise RuntimeError("Neo4j query error: " + result["errors"][0]["code"])
    result = result["results"][0]
    return [dict(zip(result["columns"], row["row"])) for row in result["data"]]
