"""Fresh query embeddings; a durable ledger protects the free-only budget."""

import json
from pathlib import Path
import re
import sqlite3

from . import settings, voyage
from .common import digest, json_text
from .search_common import normalized
from .voyage import MODEL, DIMENSIONS, embed


class QueryEmbeddingUnavailable(RuntimeError):
    pass


class QueryEncoder:
    def __init__(self, index):
        self.index = Path(index)
        manifest = json.loads(
            (self.index / "manifest.json").read_text(encoding="utf-8")
        )
        self.local = voyage.local_enabled()
        self.full = self.db = None
        if self.local:
            self.budget = 0
            return
        manifest["embeddings"] = str(
            settings.artifact_path(self.index, manifest["embeddings"])
        )
        if manifest.get("format") == "self-contained":
            self.full = None
            self.budget = int(settings.get("voyage.query_token_budget", 0))
            ledger = settings.data_dir() / "runtime/query-usage.sqlite"
            ledger.parent.mkdir(parents=True, exist_ok=True)
        else:
            self.full = sqlite3.connect(
                (Path(manifest["embeddings"]) / "vectors.sqlite").resolve().as_uri()
                + "?mode=ro",
                uri=True,
            )
            self.budget = json.loads(
                (Path(manifest["embeddings"]) / "progress.json").read_text(
                    encoding="utf-8"
                )
            )["free_budget_limit"]
            ledger = Path(manifest["embeddings"]) / "query-usage.sqlite"
        if (self.index / "query-cache.sqlite").exists():
            raise QueryEmbeddingUnavailable(
                "Legacy query cache must be migrated before use"
            )
        self.db = sqlite3.connect(ledger, timeout=30, uri=True)
        self.db.executescript("""
          PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,key TEXT,state TEXT,reservation INTEGER,tokens INTEGER,usage_json TEXT,error TEXT);
        """)
        self.db.execute("BEGIN IMMEDIATE")
        if "purpose" not in {
            r[1] for r in self.db.execute("PRAGMA table_info(attempts)")
        }:
            self.db.execute(
                "ALTER TABLE attempts ADD COLUMN purpose TEXT NOT NULL DEFAULT 'query'"
            )
        self.db.commit()

    def remaining(self):
        if self.local:
            return 2**63 - 1
        used = (
            self.full.execute(
                "SELECT COALESCE(SUM(CASE WHEN state='done' THEN tokens WHEN state IN ('unknown','inflight') THEN reservation ELSE 0 END),0) FROM attempts"
            ).fetchone()[0]
            if self.full is not None
            else 0
        )
        own = self.db.execute(
            "SELECT COALESCE(SUM(CASE WHEN state='done' THEN tokens WHEN state IN ('unknown','inflight') THEN reservation ELSE 0 END),0) FROM attempts"
        ).fetchone()[0]
        return self.budget - used - own

    def encode(self, query, allow_api=True):
        if not query.strip() or len(query) > 2000:
            raise ValueError("Invalid query length")
        if not allow_api or not settings.embedding_allowed("query"):
            raise QueryEmbeddingUnavailable(
                "Query embedding requires API; no query-vector cache is used"
            )
        # Byte-level tokenization bound plus room for the provider query prompt.
        reservation = 2 * len(query.encode()) + 128
        vectors, usage = self._dispatch([query], "query", reservation)
        return vectors[0], usage

    def encode_many(self, queries, allow_api=True):
        if (
            not queries
            or len(queries) > 128
            or any(not q.strip() or len(q) > 2000 for q in queries)
        ):
            raise ValueError("Invalid evaluation query batch")
        if not allow_api or not settings.embedding_allowed("query"):
            raise QueryEmbeddingUnavailable("Query embedding requires API")
        reservation = sum(2 * len(q.encode()) + 128 for q in queries)
        return self._dispatch(queries, "query", reservation)

    def _dispatch(self, texts, input_type, reservation):
        if not settings.embedding_allowed(input_type):
            raise QueryEmbeddingUnavailable(
                "Voyage API is disabled; no tokens reserved"
            )
        if self.local:
            try:
                vectors, usage = embed(texts, input_type, max_attempts=1)
            except Exception:
                raise QueryEmbeddingUnavailable(
                    "Private embedding unavailable"
                ) from None
            if len(vectors) != len(texts):
                raise QueryEmbeddingUnavailable(
                    "Private embedding response size mismatch"
                )
            return [normalized(v) for v in vectors], {
                "api_request": False,
                "api_tokens": 0,
                "local_tokens": usage["tokens"],
                "model": usage["model"],
                "seconds": usage["seconds"],
                "expected_paid_spend_usd": 0,
                "list_price_usd": 0,
            }
        key = digest(json_text([MODEL, DIMENSIONS, input_type, texts]).encode())
        self.db.execute("BEGIN IMMEDIATE")
        if self.remaining() < reservation:
            self.db.rollback()
            raise QueryEmbeddingUnavailable(
                (
                    "Configured query token budget exhausted; request blocked"
                    if self.full is None
                    else "Free-only token budget exhausted; request blocked"
                )
            )
        attempt = self.db.execute(
            "INSERT INTO attempts(key,state,reservation,purpose) VALUES (?,'inflight',?,?)",
            (key, reservation, input_type),
        ).lastrowid
        self.db.commit()
        try:
            vectors, usage = embed(texts, input_type, max_attempts=1)
            if len(vectors) != len(texts):
                raise ValueError("Embedding response size mismatch")
            vectors = [normalized(v) for v in vectors]
            self.db.execute(
                "UPDATE attempts SET state='done',tokens=?,usage_json=? WHERE id=?",
                (usage["tokens"], json_text(usage), attempt),
            )
            self.db.commit()
            return vectors, {
                "api_request": True,
                "api_tokens": usage["tokens"],
                "seconds": usage["seconds"],
                "attempt_id": attempt,
                "expected_paid_spend_usd": 0 if self.full is not None else None,
                "list_price_usd": usage.get("list_price_usd"),
            }
        except Exception as exc:
            self.db.rollback()
            code = re.search(r"Voyage HTTP (\d{3})", str(exc))
            rejected = code and int(code[1]) in {400, 401, 403, 404, 413, 422, 429}
            self.db.execute(
                "UPDATE attempts SET state=?,error=? WHERE id=?",
                ("rejected" if rejected else "unknown", type(exc).__name__, attempt),
            )
            self.db.commit()
            raise QueryEmbeddingUnavailable(
                "Query embedding failed; uncertain token reservation retained"
            ) from None

    def close(self):
        if self.db is not None:
            self.db.close()
        if self.full is not None:
            self.full.close()
