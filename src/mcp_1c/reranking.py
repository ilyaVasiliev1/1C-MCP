"""Optional bounded Voyage reranking; unknown usage remains reserved."""

import json
import math
import sqlite3
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from . import settings
from .common import digest, json_text
from .query_embeddings import QueryEmbeddingUnavailable


def rerank(query, documents):
    if not settings.get("search.rerank_enabled", False):
        raise QueryEmbeddingUnavailable("Reranking is disabled")
    model = settings.get("voyage.rerank_model", "rerank-3-lite")
    if model not in {"rerank-3-lite", "rerank-3"}:
        raise ValueError("Unsupported reranker")
    if not documents or len(documents) > 60:
        raise ValueError("Invalid reranking candidate count")
    query_bound = 2 * len(query.encode()) + 128
    reservation = sum(2 * len(d.encode()) + query_bound + 128 for d in documents)
    if (
        query_bound > 8000
        or any(2 * len(d.encode()) + query_bound + 128 > 32000 for d in documents)
        or reservation > 580000
    ):
        raise QueryEmbeddingUnavailable("Reranking input exceeds its bounded context")
    path = settings.data_dir() / "runtime/rerank-usage.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    try:
        db.executescript("""PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,model TEXT,key TEXT,state TEXT,reservation INTEGER,tokens INTEGER,error TEXT);""")
        db.execute("BEGIN IMMEDIATE")
        used = db.execute(
            "SELECT coalesce(sum(CASE WHEN state='done' THEN tokens WHEN state IN ('inflight','unknown') THEN reservation ELSE 0 END),0) FROM attempts WHERE model=?",
            (model,),
        ).fetchone()[0]
        if used + reservation > int(settings.get("voyage.rerank_token_budget", 0)):
            db.rollback()
            raise QueryEmbeddingUnavailable("Reranking token budget exhausted")
        attempt = db.execute(
            "INSERT INTO attempts(model,key,state,reservation) VALUES (?,?,'inflight',?)",
            (model, digest(json_text([query, documents]).encode()), reservation),
        ).lastrowid
        db.commit()
        started = time.perf_counter()
        try:
            request = Request(
                "https://api.voyageai.com/v1/rerank",
                data=json_text(
                    dict(
                        query=query,
                        documents=documents,
                        model=model,
                        top_k=len(documents),
                        return_documents=False,
                        truncation=False,
                    )
                ).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + settings.voyage_api_key(),
                },
            )
            timeout = float(settings.get("search.rerank_timeout_seconds", 5))
            if not 0 < timeout <= 30:
                raise ValueError("Invalid rerank timeout")
            with urlopen(request, timeout=timeout) as response:
                value = json.load(response)
            if value.get("model", model) != model:
                raise ValueError("Unexpected reranker model")
            rows = value["data"] if "data" in value else value["results"]
            if sorted(r["index"] for r in rows) != list(range(len(documents))):
                raise ValueError("Invalid rerank indexes")
            if any(
                not isinstance(r["relevance_score"], (float, int))
                or not math.isfinite(r["relevance_score"])
                for r in rows
            ):
                raise ValueError("Invalid rerank scores")
            tokens = value["usage"]["total_tokens"]
            if type(tokens) is not int or not 0 <= tokens <= reservation:
                raise ValueError("Invalid rerank usage")
            db.execute(
                "UPDATE attempts SET state='done',tokens=? WHERE id=?",
                (tokens, attempt),
            )
            db.commit()
            return sorted(
                rows, key=lambda r: (-r["relevance_score"], r["index"])
            ), dict(
                api_request=True,
                api_tokens=tokens,
                model=model,
                seconds=round(time.perf_counter() - started, 4),
                attempt_id=attempt,
            )
        except Exception as exc:
            db.rollback()
            rejected = isinstance(exc, HTTPError) and exc.code in {
                400,
                401,
                403,
                404,
                413,
                422,
                429,
            }
            error = (
                "HTTP " + str(exc.code)
                if isinstance(exc, HTTPError)
                else type(exc).__name__
            )
            db.execute(
                "UPDATE attempts SET state=?,error=? WHERE id=?",
                ("rejected" if rejected else "unknown", error, attempt),
            )
            db.commit()
            raise QueryEmbeddingUnavailable(
                "Reranking unavailable: " + error + "; uncertain usage retained"
            ) from None
    finally:
        db.close()
