"""One retrieval interface for full configuration and platform reference."""

from . import settings
import json
import re
from pathlib import Path
import sqlite3
import time
import heapq
from functools import wraps

from .lexical import query_expression
from .neo4j import graph_lock

import numpy as np

from .common import json_text
from .graph_context import expand
from .query_embeddings import QueryEncoder, QueryEmbeddingUnavailable
from .search_common import (
    identifier,
    expression,
    fusion,
    convex_fusion,
    normalized,
    WORD,
    RRF_K,
    RRF_WEIGHTS,
)
from .voyage import DIMENSIONS, MODEL


def snapshot(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        if not self.modern:
            return method(self, *args, **kwargs)
        with graph_lock():
            self.db.execute("BEGIN")
            try:
                self._refresh()
                return method(self, *args, **kwargs)
            finally:
                self.db.rollback()

    return run


class Search:
    def __init__(self, index):
        self.directory = Path(index).resolve()
        self.manifest = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        self.modern = self.manifest.get("format") == "self-contained"
        if self.modern:
            self._init_modern()
            self._open_log()
            return
        for name in ("graph", "ready_manifest", "embeddings"):
            if self.manifest.get(name):
                self.manifest[name] = str(
                    settings.artifact_path(self.directory, self.manifest[name])
                )
        self.manifest["corpora"] = {
            name: str(settings.artifact_path(self.directory, value))
            for name, value in self.manifest["corpora"].items()
        }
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
        self._open_log()

    def _open_log(self):
        log_path = settings.data_dir() / "runtime/search-log.sqlite"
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

    def _init_modern(self):
        self.db = sqlite3.connect(
            (self.directory / "index.sqlite").as_uri() + "?mode=ro", uri=True
        )
        self.sources = {}
        self.encoder = None
        self.graph_db = None
        self.matrix = np.zeros((0, DIMENSIONS), dtype=np.float32)
        self.generation = None
        self.vector_seq = 0
        self.vector_generation = None
        self.doc_keys = {}
        self.db.execute("BEGIN")
        try:
            self._refresh()
        finally:
            self.db.rollback()

    def _refresh(self):
        from .search_index import state

        info = state(self.db)
        if not info or not info.get("ready"):
            raise ValueError("Search index is not ready")
        graph = settings.artifact_path(self.directory, info["graph"])
        if self.graph_db is not None and info["generation"] != self.generation:
            self.graph_db.close()
            self.graph_db = None
        if self.graph_db is None:
            self.graph_db = sqlite3.connect(
                (graph / "staging.sqlite").as_uri() + "?mode=ro", uri=True
            )
        current = self.graph_db.execute(
            "SELECT name FROM nodes WHERE kind='Build'"
        ).fetchone()
        if not current or current[0] != info["graph_build_id"]:
            raise ValueError(
                "Search index is behind the graph; finish embeddings and index-knowledge --mode delta"
            )
        if info["generation"] == self.generation:
            return
        self.project = info["project"]
        self.namespace_names = info["namespaces"]
        self.build_id = info["graph_build_id"]
        self.generation = info["generation"]
        self.index_info = info
        self.doc_keys = {}
        self.manifest.update(info)
        self.manifest["embeddings"] = str(
            settings.artifact_path(self.directory, info["embeddings"])
        )

    def _doc_key(self, did):
        if did not in self.doc_keys:
            self.doc_keys[did] = self.db.execute(
                "SELECT original_id FROM documents WHERE id=?", (int(did),)
            ).fetchone()[0]
        return self.doc_keys[did]

    def _ensure_vector_cache(self):
        if self.vector_generation == self.generation:
            return
        info = self.index_info
        if not info.get("vector_file"):
            raise ValueError("Rebuild the search index for memory-mapped vectors")
        path = settings.artifact_path(self.directory, info["vector_file"])
        rows = info["vector_rows"]
        if path.stat().st_size < rows * DIMENSIONS * 4:
            raise ValueError("Committed vector matrix is incomplete")
        mapped = getattr(self.matrix, "_mmap", None)
        if mapped is not None:
            mapped.close()
        self.matrix = np.memmap(path, dtype="<f4", mode="r", shape=(rows, DIMENSIONS))
        self.vector_rows = rows
        self.doc_keys = dict(self.db.execute("SELECT id,original_id FROM documents"))
        self.links = np.asarray(
            self.db.execute(
                "SELECT vector_id,document_id,id FROM chunks ORDER BY document_id,id"
            ).fetchall(),
            dtype=np.int64,
        ).reshape(-1, 3)
        self.doc_count = self.db.execute(
            "SELECT coalesce(max(id),0) FROM documents"
        ).fetchone()[0]
        self.doc_offsets = np.searchsorted(
            self.links[:, 1], np.arange(self.doc_count + 2)
        )
        self.vector_generation = self.generation
        self.vector_seq = info["seq"]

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

    def _text(self, q, where, args, limit, stemming=True):
        value = (
            query_expression(q, with_stems=stemming) if self.modern else expression(q)
        )
        if not value:
            return [], False
        if self.modern:
            cap = max(128, limit * 4)
            while True:
                rows = self.db.execute(
                    "SELECT c.document_id,c.id,lexical.rank,d.original_id,c.original_id FROM lexical JOIN chunks c ON c.id=lexical.rowid JOIN documents d ON d.id=c.document_id WHERE lexical MATCH ? AND rank MATCH 'bm25(5.0,3.0,1.0)'"
                    + where
                    + " ORDER BY rank LIMIT ?",
                    (value, *args, cap),
                ).fetchall()
                if len({r[0] for r in rows}) >= limit or len(rows) < cap or cap >= 8192:
                    break
                cap = min(8192, cap * 4)
            rows = sorted(rows, key=lambda r: (r[2], r[3], r[4]))
        else:
            cap = min(8192, max(512, limit * 32))
            rows = self.db.execute(
                "SELECT c.document_id,c.id,bm25(lexical,5.0,3.0,1.0) FROM lexical JOIN chunks c ON c.id=lexical.rowid JOIN documents d ON d.id=c.document_id WHERE lexical MATCH ?"
                + where
                + " ORDER BY bm25(lexical,5.0,3.0,1.0),d.original_id,c.original_id LIMIT ?",
                (value, *args, cap),
            ).fetchall()
        hits = []
        seen = set()
        for row in rows:
            did, cid, score = row[:3]
            if did not in seen:
                seen.add(did)
                hits.append(dict(document_id=did, chunk_id=cid, score=-score))
                if len(hits) >= limit:
                    break
        return hits, len(rows) == cap and len(hits) < limit

    def _vector(self, qvector, where, args, limit):
        v = normalized(qvector)
        if len(v) != DIMENSIONS:
            raise ValueError("Query vector dimensions mismatch")
        if self.modern:
            return self._vector_modern(v, where, args, limit)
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

    def _vector_modern(self, v, where, args, limit):
        self._ensure_vector_cache()
        if not len(self.links):
            return []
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
        links = self.links[allowed[self.links[:, 1]]]
        if not len(links):
            return []
        # Use exact cosine as the recall reference; select top-k documents without a full sort.
        vector_ids = np.unique(links[:, 0])
        if len(vector_ids) < self.vector_rows // 4:
            scores = np.full(self.vector_rows, -np.inf, dtype=np.float32)
            scores[vector_ids] = self.matrix[vector_ids] @ v
        else:
            scores = self.matrix[: self.vector_rows] @ v
        doc_scores = np.full(self.doc_count + 1, -np.inf, dtype=np.float32)
        np.maximum.at(doc_scores, links[:, 1], scores[links[:, 0]])
        finite = np.flatnonzero(np.isfinite(doc_scores))
        if len(finite) > limit:
            threshold = np.partition(doc_scores[finite], len(finite) - limit)[
                len(finite) - limit
            ]
            greater = finite[doc_scores[finite] > threshold]
            tied = finite[doc_scores[finite] == threshold]
            ties = heapq.nsmallest(
                limit - len(greater), tied, key=lambda i: self._doc_key(int(i))
            )
            finite = np.concatenate((greater, ties)).astype(np.int64)
        order = sorted(
            finite, key=lambda i: (-float(doc_scores[i]), self._doc_key(int(i)))
        )
        hits = []
        for did in order:
            choices = self.links[self.doc_offsets[did] : self.doc_offsets[did + 1]]
            top = choices[scores[choices[:, 0]] == doc_scores[did]]
            cid = int(np.min(top[:, 2]))
            hits.append(
                dict(document_id=int(did), chunk_id=cid, score=float(doc_scores[did]))
            )
        return hits

    def _owner_metadata(self, did):
        doc = self.db.execute(
            "SELECT owner,corpus,canonical,source_json FROM documents WHERE id=?",
            (did,),
        ).fetchone()
        if doc is None or doc[1] != "configuration":
            return []
        parts = doc[0].split(".")
        namespace = json.loads(doc[3]).get("namespace", "base")
        while parts:
            owner = ".".join(parts)
            if owner == doc[2]:
                parts.pop()
                continue
            rows = self.db.execute(
                "SELECT id,original_id,kind,name,canonical FROM documents WHERE canonical=? AND corpus='configuration' AND kind NOT IN ('BSLRoutine','BSLModuleText','Query','Help','Aggregate','CalculatedField','PredefinedContent') ORDER BY CASE json_extract(source_json,'$.namespace') WHEN ? THEN 0 WHEN 'base' THEN 1 ELSE 2 END,original_id LIMIT 3",
                (owner, namespace),
            ).fetchall()
            rows = [r for r in rows if r[0] != did]
            if rows:
                return rows
            parts.pop()
        return []

    def _rerank_candidates(self, fused, qvector, limit):
        from .embedding_texts import METADATA_KINDS
        from .metadata_names import RU_SINGULAR

        localized = {en: ru for ru, en in RU_SINGULAR.items()}
        candidates = []
        seen = set()
        for hit in fused[: max(20, limit * 2)]:
            if hit["document_id"] not in seen:
                candidates.append(dict(hit))
                seen.add(hit["document_id"])
            for did, _, _, _, _ in self._owner_metadata(hit["document_id"])[:1]:
                if did in seen:
                    continue
                chunks = self.db.execute(
                    "SELECT id,vector_id FROM chunks WHERE document_id=? ORDER BY id",
                    (did,),
                ).fetchall()
                if not chunks:
                    continue
                if qvector is not None:
                    scores = self.matrix[[v for _, v in chunks]] @ normalized(qvector)
                    cid = chunks[int(np.argmax(scores))][0]
                else:
                    cid = chunks[0][0]
                candidates.append(
                    dict(
                        document_id=did,
                        chunk_id=cid,
                        score=0,
                        channels={
                            "structure": {"rank": len(candidates) + 1, "score": 0}
                        },
                    )
                )
                seen.add(did)
            if len(candidates) >= 40:
                break
        texts = []
        bounded = []
        total = 0
        for hit in candidates[:40]:
            kind, title, owner = self.db.execute(
                "SELECT kind,title,owner FROM documents WHERE id=?",
                (hit["document_id"],),
            ).fetchone()
            inp = self.db.execute(
                "SELECT embedding_input FROM chunks WHERE id=?", (hit["chunk_id"],)
            ).fetchone()[0]
            text = (
                f"Тип источника: {localized.get(kind, kind)}. Название: {title}. Владелец: {owner}.\n"
                + inp
            )
            if kind in METADATA_KINDS:
                related = self.db.execute(
                    "SELECT text FROM documents WHERE corpus='configuration' AND kind='Help' AND owner_norm=? ORDER BY original_id LIMIT 1",
                    (identifier(owner),),
                ).fetchone()
                if related:
                    text += (
                        "\nОписание этого объекта из справки конфигурации:\n"
                        + related[0][:1000]
                    )
            bound = (
                2 * len((text).encode()) + 2 * len(self.current_query.encode()) + 256
            )
            if bound > 32000 or total + bound > 560000:
                continue
            texts.append(text)
            bounded.append(hit)
            total += bound
        return bounded, texts

    def _hit(self, row, rank):
        d = self.db.execute(
            "SELECT original_id,corpus,node_id,kind,name,title,owner,canonical,source_json,analysis_json FROM documents WHERE id=?",
            (row["document_id"],),
        ).fetchone()
        fid, left, right = self.db.execute(
            "SELECT original_id,start,end FROM chunks WHERE id=?", (row["chunk_id"],)
        ).fetchone()
        text = (
            self.db.execute(
                "SELECT embedding_input FROM chunks WHERE id=?", (row["chunk_id"],)
            ).fetchone()[0]
            if self.modern
            else (
                self.sources[d[1]]
                .execute("SELECT embedding_input FROM fragments WHERE id=?", (fid,))
                .fetchone()[0]
            )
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

    @snapshot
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
        fusion_method=None,
        fusion_alpha=None,
        rrf_k=None,
        vector_weight=None,
        lexical_stemming=True,
        rerank=None,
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
        method = fusion_method or (
            settings.get("search.fusion", "cc") if self.modern else "rrf"
        )
        alpha = float(
            fusion_alpha
            if fusion_alpha is not None
            else settings.get("search.fusion_alpha", 0.75)
        )
        k = int(rrf_k if rrf_k is not None else settings.get("search.rrf_k", RRF_K))
        weights = {
            **RRF_WEIGHTS,
            "vector": float(
                vector_weight
                if vector_weight is not None
                else settings.get("search.vector_weight", RRF_WEIGHTS["vector"])
            ),
        }
        if (
            method not in {"rrf", "cc"}
            or not 0 <= alpha <= 1
            or not 1 <= k <= 1000
            or not np.isfinite(weights["vector"])
            or not 0 <= weights["vector"] <= 10
        ):
            raise ValueError("Invalid fusion settings")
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
            channels["text"], capped = self._text(
                query,
                where,
                args,
                candidate_limit,
                stemming=lexical_stemming,
            )
            if capped:
                warnings.append("Lexical candidate window reached its limit")
        if mode in {"vector", "hybrid"} and not direct:
            try:
                if not self.manifest.get("vector_enabled", True):
                    raise QueryEmbeddingUnavailable(
                        "Vector index is not configured; exact/text search is available"
                    )
                if vector is None:
                    if not allow_api:
                        raise QueryEmbeddingUnavailable("Local exact and text search")
                    if self.encoder is None:
                        self.encoder = QueryEncoder(self.directory)
                    vector, api = self.encoder.encode(query, allow_api)
                channels["vector"] = self._vector(vector, where, args, candidate_limit)
            except QueryEmbeddingUnavailable as exc:
                if mode == "hybrid" and allow_api and vector is None:
                    from .availability import queries

                    queries.record(False)
                    allow_api = False
                if mode == "vector":
                    raise
                warnings.append(str(exc))
                warnings.append("Hybrid degraded to available exact/text channels")
        if mode != "hybrid":
            fused = [
                {**h, "channels": {mode: {"rank": i + 1, "score": h["score"]}}}
                for i, h in enumerate(channels.get(mode, []))
            ]
        else:
            fused = (
                convex_fusion(channels, alpha)
                if method == "cc"
                else fusion(channels, k=k, weights=weights)
            )
        if self.modern:
            fused.sort(key=lambda r: (-r["score"], self._doc_key(r["document_id"])))
        if exact_total and (direct or (len(query.split()) == 1 and mode == "hybrid")):
            exact_ids = {h["document_id"] for h in channels["exact"]}
            fused.sort(
                key=lambda r: (
                    r["document_id"] not in exact_ids,
                    -r["score"],
                    self._doc_key(r["document_id"])
                    if self.modern
                    else r["document_id"],
                )
            )
        reranking = dict(api_request=False, api_tokens=0)
        do_rerank = (
            bool(settings.get("search.rerank_enabled", False))
            if rerank is None
            else rerank
        )
        if (
            self.modern
            and mode == "hybrid"
            and not direct
            and do_rerank
            and allow_api
            and fused
        ):
            from .reranking import rerank as rerank_request

            try:
                self.current_query = query
                candidates, inputs = self._rerank_candidates(fused, vector, limit)
                if not inputs:
                    raise QueryEmbeddingUnavailable("No bounded reranking inputs")
                ranked, reranking = rerank_request(query, inputs)
                fused = [
                    {
                        **candidates[r["index"]],
                        "score": r["relevance_score"],
                        "channels": {
                            **candidates[r["index"]].get("channels", {}),
                            "rerank": {"rank": i + 1, "score": r["relevance_score"]},
                        },
                    }
                    for i, r in enumerate(ranked)
                ]
            except QueryEmbeddingUnavailable as exc:
                warnings.append(str(exc) + "; retrieval results retained")
        hits = [self._hit(row, i + 1) for i, row in enumerate(fused[:limit])]
        if self.modern:
            for hit, row in zip(hits, fused[:limit]):
                hit["related_metadata"] = [
                    dict(document_id=oid, kind=kind, name=name, canonical=canonical)
                    for _, oid, kind, name, canonical in self._owner_metadata(
                        row["document_id"]
                    )
                ]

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
        # Keep operational ledgers separate from optional search diagnostics.
        limit = settings.get("maintenance.search_log_limit", 10000)
        if isinstance(limit, int) and limit > 0 and sid % min(100, limit) == 0:
            cutoff = self.log.execute(
                "SELECT id FROM searches ORDER BY id DESC LIMIT 1 OFFSET ?", (limit,)
            ).fetchone()
            if cutoff:
                self.log.execute("DELETE FROM hits WHERE search_id<=?", cutoff)
                self.log.execute("DELETE FROM searches WHERE id<=?", cutoff)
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
            "reranking": reranking,
            "graph_context": context,
            "seconds": elapsed,
            "search_id": sid,
            "ranking": (
                {"method": {"exact": "exact", "text": "bm25", "vector": "cosine"}[mode]}
                if mode != "hybrid"
                else {"method": "convex_combination", "alpha": alpha}
                if method == "cc"
                else {"method": "weighted_rrf", "k": k, "weights": weights}
            ),
            "index_graph_build": self.build_id
            if self.modern
            else json.loads(
                Path(self.manifest["ready_manifest"]).read_text(encoding="utf-8")
            )["graph"]["build_id"],
        }

    @snapshot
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
            self.db.execute(
                "SELECT text FROM documents WHERE original_id=?", (document_id,)
            ).fetchone()[0]
            if self.modern
            else (
                self.sources[row[0]]
                .execute(f"SELECT {field} FROM {table} WHERE id=?", (document_id,))
                .fetchone()[0]
            )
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

    @snapshot
    def neighbors(self, node_id, depth=2):
        build = (
            self.build_id
            if self.modern
            else json.loads(
                Path(self.manifest["ready_manifest"]).read_text(encoding="utf-8")
            )["graph"]["build_id"]
        )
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
