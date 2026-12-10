"""Small observable REST client; reads a local key, never logs credentials."""

from . import settings
import json
import base64
import math
import time
import struct
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODEL = "voyage-4-lite"
DIMENSIONS = 1024
KEY_PATH = settings.path(
    "voyage.key_file", settings.workspace() / ".secrets/voyage_api_key"
)
PRICE_PER_MILLION = 0.02


def embed(texts, input_type, encoding="base64", max_attempts=3):
    if not settings.embedding_allowed(input_type):
        raise RuntimeError("Voyage API disabled in project config")
    if input_type not in {"query", "document"} or not texts or len(texts) > 1000:
        raise ValueError("Invalid input type or batch size")
    if encoding not in {"base64", "json"}:
        raise ValueError("Unsupported transport encoding")
    if not 1 <= max_attempts <= 3:
        raise ValueError("Invalid attempt count")
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    payload = {
        "input": texts,
        "model": MODEL,
        "input_type": input_type,
        "output_dimension": DIMENSIONS,
        "output_dtype": "float",
        "truncation": False,
    }
    if encoding == "base64":
        payload["encoding_format"] = "base64"
    request = Request(
        "https://api.voyageai.com/v1/embeddings",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    started = time.perf_counter()
    for attempt in range(max_attempts):
        try:
            with urlopen(request, timeout=60) as response:
                raw_response = response.read()
                result = json.loads(raw_response)
            break
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == max_attempts - 1:
                raise RuntimeError(
                    f"Voyage HTTP {exc.code}; response omitted to protect credentials"
                ) from None
            time.sleep(min(5, 2**attempt))
    rows = sorted(result["data"], key=lambda r: r["index"])
    if result.get("model", MODEL) != MODEL:
        raise ValueError("Voyage returned a different embedding model")
    if [r["index"] for r in rows] != list(range(len(texts))):
        raise ValueError("Voyage returned missing or duplicate result indexes")
    vectors = (
        [
            list(
                struct.unpack(
                    "<" + "f" * DIMENSIONS,
                    base64.b64decode(r["embedding"], validate=True),
                )
            )
            for r in rows
        ]
        if encoding == "base64"
        else [r["embedding"] for r in rows]
    )
    if any(
        len(v) != DIMENSIONS
        or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)
        for v in vectors
    ):
        raise ValueError("Invalid Voyage vector dimensions or values")
    tokens = result["usage"]["total_tokens"]
    return vectors, {
        "model": result.get("model", MODEL),
        "input_type": input_type,
        "dimensions": DIMENSIONS,
        "inputs": len(texts),
        "tokens": tokens,
        "encoding": encoding,
        "response_bytes": len(raw_response),
        "seconds": round(time.perf_counter() - started, 6),
        "attempts": attempt + 1,
        "list_price_usd": tokens * PRICE_PER_MILLION / 1_000_000,
        "actual_billed_usd": None,
    }
