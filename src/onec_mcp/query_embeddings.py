"""Fresh query embeddings; a durable ledger protects the free-only budget."""

import json
from pathlib import Path
import re
import sqlite3
import math

from . import settings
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
        self.full = sqlite3.connect(
            (Path(manifest["embeddings"]) / "vectors.sqlite").resolve().as_uri()
            + "?mode=ro",
            uri=True,
        )
        self.budget = json.loads(
            (Path(manifest["embeddings"]) / "progress.json").read_text(encoding="utf-8")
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
        used = self.full.execute(
            "SELECT COALESCE(SUM(CASE WHEN state='done' THEN tokens WHEN state IN ('unknown','inflight') THEN reservation ELSE 0 END),0) FROM attempts"
        ).fetchone()[0]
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

    def documents(self, texts, document_tokens):
        """Document deltas share the query ledger and its transaction lock."""
        if not texts or len(texts) > 256:
            raise ValueError("Invalid document batch")
        return self._dispatch(
            texts, "document", math.ceil(document_tokens * 1.1) + 32 * len(texts)
        )

    def _dispatch(self, texts, input_type, reservation):
        if not settings.embedding_allowed(input_type):
            raise QueryEmbeddingUnavailable(
                "Voyage API is disabled; no tokens reserved"
            )
        key = digest(json_text([MODEL, DIMENSIONS, input_type, texts]).encode())
        self.db.execute("BEGIN IMMEDIATE")
        if self.remaining() < reservation:
            self.db.rollback()
            raise QueryEmbeddingUnavailable(
                "Free-only token budget exhausted; request blocked"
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
                "expected_paid_spend_usd": 0,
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
        self.db.close()
        self.full.close()
