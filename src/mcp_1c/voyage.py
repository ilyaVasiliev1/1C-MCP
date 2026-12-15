"""Small observable REST client; reads a local key, never logs credentials."""

from . import settings
from pathlib import Path
import json
import base64
import math
import time
import struct
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODEL = "voyage-4-lite"
COMPATIBLE_MODELS = {"voyage-4-lite", "voyage-4", "voyage-4-large", "voyage-4-nano"}
DIMENSIONS = 1024
PRICE_PER_MILLION = 0.02
PRICES = {
    "voyage-4-lite": 0.02,
    "voyage-4": 0.06,
    "voyage-4-large": 0.12,
    "voyage-4-nano": 0,
}


def local_enabled():
    return bool(settings.get("voyage.local_url"))


def query_model():
    return settings.get("voyage.query_model", MODEL)


def document_model():
    model = settings.get("voyage.document_model", MODEL)
    if model not in COMPATIBLE_MODELS:
        raise ValueError("Document model must use the compatible Voyage 4 space")
    return model


def embed(
    texts, input_type, encoding="base64", max_attempts=3, *, timeout_seconds=None
):
    if not settings.embedding_allowed(input_type):
        raise RuntimeError("Voyage API disabled in project config")
    if input_type not in {"query", "document"} or not texts or len(texts) > 1000:
        raise ValueError("Invalid input type or batch size")
    if encoding not in {"base64", "json"}:
        raise ValueError("Unsupported transport encoding")
    if not 1 <= max_attempts <= 3:
        raise ValueError("Invalid attempt count")
    local = local_enabled()
    if local and len(texts) > 1:
        vectors, usages = [], []
        for text in texts:
            part, usage = embed(
                [text],
                input_type,
                encoding,
                max_attempts,
                timeout_seconds=timeout_seconds,
            )
            vectors.extend(part)
            usages.append(usage)
        summary = dict(usages[0], inputs=len(texts))
        for key in ("tokens", "response_bytes", "seconds", "attempts"):
            summary[key] = sum(item[key] for item in usages)
        return vectors, summary
    key = (
        Path(settings.get("voyage.local_token_file")).read_text().strip()
        if local
        else settings.voyage_api_key()
    )
    model = document_model() if input_type == "document" else query_model()
    if model == "voyage-4-nano" and not local:
        raise ValueError("Nano requires a private endpoint")
    if local and len(key) < 32:
        raise ValueError("Invalid private embedding credential")
    payload = {
        "input": texts,
        "model": model,
        "input_type": input_type,
        "output_dimension": DIMENSIONS,
        "output_dtype": "float",
        "truncation": False,
    }
    if encoding == "base64":
        payload["encoding_format"] = "base64"
    request = Request(
        settings.get("voyage.local_url")
        if local
        else "https://api.voyageai.com/v1/embeddings",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    started = time.perf_counter()
    timeout = (
        (300 if local else 60)
        if input_type == "document"
        else float(settings.get("voyage.query_timeout_seconds", 8))
    )
    if timeout_seconds is not None:
        timeout = min(timeout, timeout_seconds)
    if not 0 < timeout <= (300 if local and input_type == "document" else 60):
        raise ValueError("Invalid Voyage timeout")
    for attempt in range(max_attempts):
        try:
            with urlopen(request, timeout=timeout) as response:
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
    if result.get("model", model) != model:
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
        "model": result.get("model", model),
        "input_type": input_type,
        "dimensions": DIMENSIONS,
        "inputs": len(texts),
        "tokens": tokens,
        "encoding": encoding,
        "response_bytes": len(raw_response),
        "seconds": round(time.perf_counter() - started, 6),
        "attempts": attempt + 1,
        "provider": "local" if local else "voyage",
        "list_price_usd": 0 if local else tokens * PRICES[model] / 1_000_000,
        "actual_billed_usd": 0 if local else None,
    }
