"""One retrieval interface for full configuration and platform reference."""

from . import settings
import argparse
import json
import re
from pathlib import Path
import sqlite3
import time

import numpy as np

from .common import json_text
from .graph_context import expand
from .query_embeddings import QueryEncoder, QueryEmbeddingUnavailable
from .search_common import (
    identifier,
    expression,
    fusion,
    normalized,
    WORD,
    RRF_K,
    RRF_WEIGHTS,
)
from .voyage import DIMENSIONS, MODEL


def resolve_index(index):
    path = Path(index).resolve()
    root = settings.workspace()
    pointer = root / "data/update/current.json"
    if path == root / "data/search" and pointer.exists():
        return Path(json.loads(pointer.read_text(encoding="utf-8"))["index"]).resolve()
    return path


class Search:
    def __init__(self, index, follow_current=True):
        self.directory = (
            resolve_index(index) if follow_current else Path(index).resolve()
        )
        self.manifest = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        graph_summary = (
            json.loads(
                (Path(self.manifest["graph"]) / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            if self.manifest.get("graph")
            else {}
        )
        self.project = graph_summary.get("project", "")
        self.namespace_names = {
            i["namespace"]: i.get("configuration", {}).get("Name", i["namespace"])
            for i in graph_summary.get("inputs", [])
        }
        if not self.manifest["ready"]:
            raise ValueError("Search index has not passed validation")
        if (
            self.manifest["model"] != MODEL
            or self.manifest["dimensions"] != DIMENSIONS
            or self.manifest["dtype"] != "float32"
        ):
            raise ValueError("Search model/dimensions/dtype mismatch")
        self.db = sqlite3.connect(
            (self.directory / "index.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
        self.graph_db = (
            sqlite3.connect(
                (Path(self.manifest["graph"]) / "staging.sqlite").resolve().as_uri()
                + "?mode=ro",
                uri=True,
            )
            if self.manifest.get("identity") == "persistent"
            else None
        )
        if self.manifest.get("vector_enabled", True):
            self.matrix = np.load(
                self.directory / "vectors.npy", mmap_mode="r", allow_pickle=False
            )
            if (
                self.matrix.shape != (self.manifest["unique_vectors"], DIMENSIONS)
                or self.matrix.dtype != np.float32
            ):
                raise ValueError("Vector/index profile mismatch")
            self.links = np.asarray(
                self.db.execute(
                    "SELECT vector_id,document_id,id FROM chunks ORDER BY vector_id,id"
                ).fetchall(),
                dtype=np.int64,
            ).reshape(-1, 3)
            self.offsets = np.searchsorted(
                self.links[:, 0], np.arange(len(self.matrix) + 1)
            )
        else:
            self.matrix = np.empty((0, DIMENSIONS), dtype=np.float32)
            self.links = np.empty((0, 3), dtype=np.int64)
            self.offsets = np.array([0])
        self.doc_count = self.db.execute("SELECT MAX(id) FROM documents").fetchone()[0]
        self.sources = {
            name: sqlite3.connect(
                (Path(path) / "corpus.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
            for name, path in self.manifest["corpora"].items()
        }
        self.encoder = None
        root = settings.workspace()
        log_path = (
            root / "data/search/search-log.sqlite"
            if self.directory.is_relative_to(root / "data")
            else self.directory / "search-log.sqlite"
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = sqlite3.connect(log_path, uri=True)
        self.log.executescript("""
          CREATE TABLE IF NOT EXISTS searches(id INTEGER PRIMARY KEY,created TEXT DEFAULT CURRENT_TIMESTAMP,query TEXT,mode TEXT,corpus TEXT,seconds REAL,api_tokens INTEGER);
          CREATE TABLE IF NOT EXISTS hits(search_id INTEGER,document_id TEXT,fragment_id TEXT,rank INTEGER,channels TEXT,source_path TEXT);
        """)
        if "origin" not in {
            r[1] for r in self.log.execute("PRAGMA table_info(searches)")
        }:
            self.log.execute(
                "ALTER TABLE searches ADD COLUMN origin TEXT DEFAULT 'development'"
            )
            self.log.commit()

    def _where(self, corpus, kind, owner):
        if corpus not in {"all", "configuration", "reference"}:
            raise ValueError("Unknown corpus")
        terms, args = [], []
        if corpus != "all":
            terms.append("d.corpus=?")
            args.append(corpus)
        if kind:
            terms.append("d.kind=?")
            args.append(kind)
        if owner:
            value = identifier(owner)
            alternatives = {value}
            alternatives.update(
                r[0]
                for r in self.db.execute(
                    "SELECT d.owner_norm FROM aliases a JOIN documents d ON d.id=a.document_id WHERE a.value=? AND d.corpus='reference' AND d.kind='object'",
                    (value,),
                )
            )
            owner_terms = []
            for value in sorted(alternatives):
                escaped = (
                    value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                )
                owner_terms.append(
                    "(d.owner_norm=? OR d.owner_norm LIKE ? ESCAPE '\\')"
                )
                args.extend([value, escaped + ".%"])
            terms.append("(" + " OR ".join(owner_terms) + ")")
        return (" AND " + " AND ".join(terms) if terms else ""), args

    def _exact(self, q, where, args, limit):
        rows = self.db.execute(
            "SELECT d.id,MIN(c.id) FROM aliases a JOIN documents d ON d.id=a.document_id JOIN chunks c ON c.document_id=d.id WHERE a.value=?"
            + where
            + " GROUP BY d.id ORDER BY d.original_id",
            (identifier(q), *args),
        ).fetchall()
        return [
            {"document_id": d, "chunk_id": c, "score": 1.0} for d, c in rows[:limit]
        ], len(rows)

    def _text(self, q, where, args, limit):
        value = expression(q)
        if not value:
            return [], False
        cap = min(8192, max(512, limit * 32))
        rows = self.db.execute(
            "SELECT c.document_id,c.id,bm25(lexical,5.0,3.0,1.0) FROM lexical JOIN chunks c ON c.id=lexical.rowid JOIN documents d ON d.id=c.document_id WHERE lexical MATCH ?"
            + where
            + " ORDER BY bm25(lexical,5.0,3.0,1.0),c.id LIMIT ?",
            (value, *args, cap),
        ).fetchall()
        hits = []
        seen = set()
        for did, cid, score in rows:
            if did not in seen:
                seen.add(did)
                hits.append({"document_id": did, "chunk_id": cid, "score": -score})
                if len(hits) >= limit:
                    break
        return hits, len(rows) == cap and len(hits) < limit

    def _vector(self, qvector, where, args, limit):
        v = normalized(qvector)
        if len(v) != DIMENSIONS:
            raise ValueError("Query vector dimensions mismatch")
        scores = self.matrix @ v
        scores[np.diff(self.offsets) == 0] = -np.inf
        allowed = np.ones(self.doc_count + 1, dtype=bool)
        if where:
            allowed[:] = False
            ids = [
                r[0]
                for r in self.db.execute(
                    "SELECT d.id FROM documents d WHERE 1=1" + where, args
                )
            ]
            allowed[ids] = True
            vector_mask = np.zeros(len(scores), dtype=bool)
            vector_mask[self.links[allowed[self.links[:, 1]], 0]] = True
            scores[~vector_mask] = -np.inf
        order = np.argsort(-scores, kind="stable")
        hits = []
        seen = set()
        for vid in order:
            if not np.isfinite(scores[vid]):
                break
            for _, did, cid in self.links[self.offsets[vid] : self.offsets[vid + 1]]:
                if allowed[did] and did not in seen:
                    seen.add(did)
                    hits.append(
                        {
                            "document_id": int(did),
                            "chunk_id": int(cid),
                            "score": float(scores[vid]),
                        }
                    )
                    if len(hits) >= limit:
                        return hits
        return hits

    def _hit(self, row, rank):
        d = self.db.execute(
            "SELECT original_id,corpus,node_id,kind,name,title,owner,canonical,source_json,analysis_json FROM documents WHERE id=?",
            (row["document_id"],),
        ).fetchone()
        fid, left, right = self.db.execute(
            "SELECT original_id,start,end FROM chunks WHERE id=?", (row["chunk_id"],)
        ).fetchone()
        text = (
            self.sources[d[1]]
            .execute("SELECT embedding_input FROM fragments WHERE id=?", (fid,))
            .fetchone()[0]
        )
        value = text.split("\n\n", 1)[-1]
        return {
            "document_id": d[0],
            "fragment_id": fid,
            "node_id": d[2],
            "corpus": d[1],
            "kind": d[3],
            "name": d[4],
            "title": d[5],
            "owner": d[6],
            "canonical": d[7],
            "source": self._source(json.loads(d[8])),
            "analysis": json.loads(d[9]),
            "rank": rank,
            "score": row["score"],
            "channels": row.get("channels", {}),
            "snippet": value[:1200],
            "snippet_truncated": len(value) > 1200,
            "fragment_start": left,
            "fragment_end": right,
        }

    def _source(self, source):
        logical = source.get("logical_id", "")
        prefix = self.project + "/"
        if self.project and logical.startswith(prefix):
            namespace = logical[len(prefix) :].split("/", 1)[0]
            source = {
                **source,
                "namespace": namespace,
                "configuration_name": self.namespace_names.get(namespace, namespace),
                "is_extension": namespace != "base",
            }
        return source

    def search(
        self,
        query,
        mode="hybrid",
        corpus="all",
        limit=10,
        kind=None,
        owner=None,
        allow_api=True,
        vector=None,
        graph=True,
        origin="interactive",
    ):
        started = time.perf_counter()
        if (
            not query.strip()
            or len(query) > 2000
            or not WORD.search(query)
            or not isinstance(limit, int)
            or not 1 <= limit <= 50
        ):
            raise ValueError(
                "Query must have words, at most 2000 characters; limit is 1..50"
            )
        if mode not in {"exact", "text", "vector", "hybrid"}:
            raise ValueError("Unknown search mode")
        if origin not in {"interactive", "evaluation", "development"}:
            raise ValueError("Unknown logging origin")
        where, args = self._where(corpus, kind, owner)
        channels = {}
        warnings = []
        api = {"api_request": False, "api_tokens": 0}
        exact_total = 0
        candidate_limit = max(60, limit * 4)
        if mode in {"exact", "hybrid"}:
            channels["exact"], exact_total = self._exact(
                query, where, args, candidate_limit
            )
        direct = (
            mode == "hybrid"
            and bool(re.fullmatch(r"\s*\w+(?:\s*\.\s*\w+)+(?:\(\s*\))?\s*", query))
            and bool(channels.get("exact"))
        )
        if mode in {"text", "hybrid"} and not direct:
            channels["text"], capped = self._text(query, where, args, candidate_limit)
            if capped:
                warnings.append("Lexical candidate window reached its limit")
        if mode in {"vector", "hybrid"} and not direct:
            try:
                if not self.manifest.get("vector_enabled", True):
                    raise QueryEmbeddingUnavailable(
                        "Vector index is not configured; exact/text search is available"
                    )
                if vector is None:
                    if self.encoder is None:
                        self.encoder = QueryEncoder(self.directory)
                    vector, api = self.encoder.encode(query, allow_api)
                channels["vector"] = self._vector(vector, where, args, candidate_limit)
            except QueryEmbeddingUnavailable as exc:
                if mode == "vector":
                    raise
                warnings.append(str(exc))
                warnings.append("Hybrid degraded to available exact/text channels")
        fused = fusion(channels)
        if exact_total and (direct or (len(query.split()) == 1 and mode == "hybrid")):
            exact_ids = {h["document_id"] for h in channels["exact"]}
            fused.sort(
                key=lambda r: (
                    r["document_id"] not in exact_ids,
                    -r["score"],
                    r["document_id"],
                )
            )
        hits = [self._hit(row, i + 1) for i, row in enumerate(fused[:limit])]
        context = None
        if graph and mode == "hybrid":
            seeds = [h["node_id"] for h in hits if h["node_id"]][:2]
            if seeds:
                try:
                    context = expand(seeds)
                    self._context_documents(context)
                except Exception as exc:
                    context = {"available": False, "error": type(exc).__name__}
                    warnings.append(
                        "Graph context unavailable; source results retained"
                    )
        elapsed = time.perf_counter() - started
        sid = self.log.execute(
            "INSERT INTO searches(query,mode,corpus,seconds,api_tokens,origin) VALUES (?,?,?,?,?,?)",
            (query, mode, corpus, elapsed, api.get("api_tokens", 0), origin),
        ).lastrowid
        self.log.executemany(
            "INSERT INTO hits VALUES (?,?,?,?,?,?)",
            (
                (
                    sid,
                    h["document_id"],
                    h["fragment_id"],
                    h["rank"],
                    json_text(h["channels"]),
                    h["source"].get("source_path") or h["source"].get("entry"),
                )
                for h in hits
            ),
        )
        self.log.commit()
        exact_returned = sum("exact" in h["channels"] for h in hits)
        return {
            "query": query,
            "mode": mode,
            "corpus": corpus,
            "hits": hits,
            "exact_candidates": exact_total,
            "ambiguous_exact": exact_total > 1,
            "exact_returned": exact_returned,
            "exact_truncated": exact_total > exact_returned,
            "channels_used": list(channels),
            "routing": "exact_identifier" if direct else "requested_channels",
            "warnings": warnings,
            "query_embedding": api,
            "graph_context": context,
            "seconds": elapsed,
            "search_id": sid,
            "ranking": {"method": "weighted_rrf", "k": RRF_K, "weights": RRF_WEIGHTS},
            "index_graph_build": json.loads(
                Path(self.manifest["ready_manifest"]).read_text(encoding="utf-8")
            )["graph"]["build_id"],
        }

    def read(self, document_id, offset=0, limit=12000):
        if offset < 0 or not 1 <= limit <= 50000:
            raise ValueError("Invalid read range")
        row = self.db.execute(
            "SELECT corpus,source_json,original_id FROM documents WHERE original_id=? OR node_id=?",
            (document_id, document_id),
        ).fetchone()
        if row is None:
            raise KeyError("Document not found")
        document_id = row[2]
        table, field = (
            ("documents", "text")
            if row[0] == "configuration"
            else ("pages", "full_text")
        )
        text = (
            self.sources[row[0]]
            .execute(f"SELECT {field} FROM {table} WHERE id=?", (document_id,))
            .fetchone()[0]
        )
        if offset > len(text):
            raise ValueError("Offset exceeds document length")
        end = min(offset + limit, len(text))
        return {
            "document_id": document_id,
            "corpus": row[0],
            "source": self._source(json.loads(row[1])),
            "text": text[offset:end],
            "offset": offset,
            "end": end,
            "total_characters": len(text),
            "truncated": end < len(text),
            "next_offset": end if end < len(text) else None,
        }

    def neighbors(self, node_id, depth=2):
        build = json.loads(
            Path(self.manifest["ready_manifest"]).read_text(encoding="utf-8")
        )["graph"]["build_id"]
        valid = (
            self.graph_db.execute(
                "SELECT 1 FROM nodes WHERE id=?", (node_id,)
            ).fetchone()
            is not None
            if self.graph_db is not None
            else node_id.startswith(build + "/")
        )
        if not valid:
            raise ValueError(
                "Node belongs to a different graph build; repeat the source search"
            )
        context = expand([node_id], depth=depth)
        self._context_documents(context)
        return context

    def _context_documents(self, context):
        for node in context.get("nodes", []):
            row = self.db.execute(
                "SELECT original_id FROM documents WHERE node_id=?", (node["node_id"],)
            ).fetchone()
            node["document_id"] = row[0] if row else None
            namespace = node.get("namespace")
            if namespace:
                node["configuration_name"] = self.namespace_names.get(
                    namespace, namespace
                )
                node["is_extension"] = namespace != "base"

    def close(self):
        matrix = getattr(self.matrix, "_mmap", None)
        if matrix is not None:
            matrix.close()
        if self.graph_db is not None:
            self.graph_db.close()
        if self.encoder:
            self.encoder.close()
        for c in self.sources.values():
            c.close()
        self.log.close()
        self.db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=settings.index_path())
    p.add_argument("--query")
    p.add_argument(
        "--mode", choices=["exact", "text", "vector", "hybrid"], default="hybrid"
    )
    p.add_argument(
        "--corpus", choices=["all", "configuration", "reference"], default="all"
    )
    p.add_argument("--kind")
    p.add_argument("--owner")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--read")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--neighbors")
    p.add_argument("--depth", type=int, default=2)
    a = p.parse_args()
    s = Search(a.index)
    try:
        result = (
            s.neighbors(a.neighbors, a.depth)
            if a.neighbors
            else (
                s.read(a.read, a.offset)
                if a.read
                else s.search(
                    a.query or "",
                    a.mode,
                    a.corpus,
                    a.limit,
                    a.kind,
                    a.owner,
                    not a.offline,
                    graph=not a.no_graph,
                )
            )
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, QueryEmbeddingUnavailable) as exc:
        p.exit(2, json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n")
    finally:
        s.close()


if __name__ == "__main__":
    main()
