import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mcp_1c.graph_context import expand
from mcp_1c.query_embeddings import QueryEncoder, QueryEmbeddingUnavailable
from mcp_1c.search import Search
from mcp_1c.search_common import fusion, identifier
from mcp_1c.voyage import DIMENSIONS


def fixture(root):
    index, conf, ref, full = (
        root / name for name in ("index", "configuration", "reference", "full")
    )
    for path in (index, conf, ref, full):
        path.mkdir()
    c = sqlite3.connect(conf / "corpus.sqlite", uri=True)
    c.executescript(
        "CREATE TABLE documents(id PRIMARY KEY,text); CREATE TABLE fragments(id PRIMARY KEY,embedding_input);"
    )
    r = sqlite3.connect(ref / "corpus.sqlite", uri=True)
    r.executescript(
        "CREATE TABLE pages(id PRIMARY KEY,full_text); CREATE TABLE fragments(id PRIMARY KEY,embedding_input);"
    )
    db = sqlite3.connect(index / "index.sqlite", uri=True)
    db.executescript("""
      CREATE TABLE documents(id INTEGER PRIMARY KEY,original_id,corpus,node_id,kind,name,title,owner,owner_norm,canonical,source_json,analysis_json);
      CREATE TABLE chunks(id INTEGER PRIMARY KEY,original_id,document_id,vector_id,start,end,input_sha);
      CREATE TABLE aliases(value,document_id);
      CREATE VIRTUAL TABLE lexical USING fts5(title,context,body,content='');
    """)
    rows = [
        (
            "configuration",
            "AccumulationRegister",
            "Продажи",
            "AccumulationRegister.Продажи",
            "Себестоимость и сумма продаж",
        ),
        (
            "reference",
            "object_procedure",
            "УстановитьПараметр",
            "Запрос",
            "Передать значение параметра запроса",
        ),
        (
            "configuration",
            "AccumulationRegister",
            "Запасы",
            "AccumulationRegister.Запасы",
            "Остатки товаров на складах",
        ),
        ("configuration", "Report", "Продажи", "Report.Продажи", "Отчет по продажам"),
        ("reference", "object", "Запрос", "Запрос", "Объект Запрос (Query)"),
    ]
    for i, (corpus, kind, name, owner, body) in enumerate(rows, 1):
        source = {"source_path": f"{name}.xml"}
        oid = f"doc{i}"
        fid = f"fragment{i}"
        db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                i,
                oid,
                corpus,
                f"n{i}" if corpus == "configuration" else None,
                kind,
                name,
                name,
                owner,
                identifier(owner),
                owner,
                json.dumps(source),
                json.dumps({"status": "partial"}),
            ),
        )
        db.execute(
            "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
            (i, fid, i, i - 1, 0, len(body), "hash"),
        )
        for alias in {
            name,
            owner + "." + name,
            owner if corpus == "configuration" else owner + "." + name,
            "Query.SetParameter" if i == 2 else name,
            "Query" if i == 5 else name,
        }:
            db.execute("INSERT INTO aliases VALUES (?,?)", (identifier(alias), i))
        db.execute(
            "INSERT INTO lexical(rowid,title,context,body) VALUES (?,?,?,?)",
            (i, name, owner, body),
        )
        src = c if corpus == "configuration" else r
        src.execute(
            "INSERT INTO documents VALUES (?,?)"
            if corpus == "configuration"
            else "INSERT INTO pages VALUES (?,?)",
            (oid, body),
        )
        src.execute("INSERT INTO fragments VALUES (?,?)", (fid, "Header\n\n" + body))
    for src in (db, c, r):
        src.commit()
        src.close()
    m = np.zeros((len(rows), DIMENSIONS), dtype=np.float32)
    for i in range(len(rows)):
        m[i, i] = 1
    np.save(index / "vectors.npy", m)
    ready = root / "ready.json"
    ready.write_text(json.dumps({"graph": {"build_id": "test"}}), encoding="utf-8")
    from mcp_1c.voyage import MODEL

    (index / "manifest.json").write_text(
        json.dumps(
            {
                "ready": True,
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "dtype": "float32",
                "unique_vectors": len(rows),
                "corpora": {"configuration": str(conf), "reference": str(ref)},
                "embeddings": str(full),
                "ready_manifest": str(ready),
            }
        ),
        encoding="utf-8",
    )
    f = sqlite3.connect(full / "vectors.sqlite", uri=True)
    f.execute("CREATE TABLE attempts(state,tokens,reservation)")
    f.close()
    (full / "progress.json").write_text(
        json.dumps({"free_budget_limit": 1000}), encoding="utf-8"
    )
    return index


class UnifiedSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.index = fixture(Path(self.tmp.name))
        self.storage_patch = patch(
            "mcp_1c.search.settings.data_dir", return_value=Path(self.tmp.name)
        )
        self.storage_patch.start()
        self.addCleanup(self.storage_patch.stop)
        self.s = Search(self.index)

    def tearDown(self):
        self.s.close()
        self.tmp.cleanup()

    def test_exact_russian_english_and_ambiguity(self):
        for q in ["Query.SetParameter()", "Запрос.УстановитьПараметр"]:
            hit = self.s.search(q, "hybrid", graph=False, allow_api=False)
            self.assertEqual(hit["hits"][0]["document_id"], "doc2")
            self.assertEqual(hit["routing"], "exact_identifier")
            self.assertEqual(hit["channels_used"], ["exact"])
        r = self.s.search("Продажи", "exact", limit=1, graph=False)
        self.assertEqual(r["exact_candidates"], 2)
        self.assertTrue(r["ambiguous_exact"])
        self.assertTrue(r["exact_truncated"])
        self.assertEqual(
            self.s.search("РегистрНакопления.Продажи", "exact", graph=False)["hits"][0][
                "document_id"
            ],
            "doc1",
        )

    def test_text_source_and_pagination(self):
        r = self.s.search("себестоимость", "text", graph=False)
        self.assertEqual(r["hits"][0]["document_id"], "doc1")
        self.assertEqual(r["hits"][0]["analysis"]["status"], "partial")
        page = self.s.read("doc1", limit=5)
        self.assertTrue(page["truncated"])
        self.assertEqual(page["next_offset"], 5)
        self.assertEqual(self.s.read("n1")["document_id"], "doc1")
        with self.assertRaises(ValueError):
            self.s.read("doc1", offset=1000000)

    def test_incompatible_model_is_rejected(self):
        path = self.index / "manifest.json"
        r = json.loads(path.read_text(encoding="utf-8"))
        r["model"] = "different-model"
        path.write_text(json.dumps(r), encoding="utf-8")
        with self.assertRaises(ValueError):
            Search(self.index)

    def test_filters_apply_before_vector_selection(self):
        v = np.zeros(DIMENSIONS, dtype=np.float32)
        v[0] = 1
        r = self.s.search(
            "параметр",
            "vector",
            "reference",
            1,
            "object_procedure",
            "Query",
            vector=v,
            graph=False,
        )
        self.assertEqual([h["document_id"] for h in r["hits"]], ["doc2"])
        self.assertEqual(
            self.s.search(
                "параметр", "vector", "reference", vector=v, kind="missing", graph=False
            )["hits"],
            [],
        )

    def test_hybrid_degradation_and_literal_input(self):
        r = self.s.search("остатки на складах", "hybrid", allow_api=False, graph=False)
        self.assertTrue(r["warnings"])
        self.assertEqual(r["hits"][0]["document_id"], "doc3")
        self.s.search('" OR body:остатки', "text", graph=False)
        with self.assertRaises(ValueError):
            self.s.search("()", graph=False)

    def test_rank_fusion_is_scale_independent(self):
        a = [
            {"document_id": 1, "chunk_id": 1, "score": 1000000},
            {"document_id": 2, "chunk_id": 2, "score": 5},
        ]
        b = [{"document_id": 2, "chunk_id": 2, "score": 0.9}]
        self.assertEqual(fusion({"text": a, "vector": b})[0]["document_id"], 2)


class QueryBudgetTests(unittest.TestCase):
    @patch("mcp_1c.query_embeddings.settings.embedding_allowed", return_value=True)
    def test_no_query_cache_and_unknown_reservation(self, _allowed):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(Path(tmp))
            e = QueryEncoder(path)
            with patch(
                "mcp_1c.query_embeddings.embed",
                return_value=(
                    [np.ones(DIMENSIONS).tolist()],
                    {"tokens": 5, "seconds": 0.1},
                ),
            ) as call:
                e.encode("пример")
                _, usage = e.encode("пример")
                self.assertTrue(usage["api_request"])
                self.assertEqual(call.call_count, 2)
                self.assertEqual(
                    e.db.execute(
                        "SELECT COUNT(*) FROM sqlite_master WHERE name='cache'"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    e.db.execute(
                        "SELECT SUM(tokens) FROM attempts WHERE state='done'"
                    ).fetchone()[0],
                    10,
                )
            before = e.remaining()
            with patch("mcp_1c.query_embeddings.embed", side_effect=TimeoutError):
                with self.assertRaises(QueryEmbeddingUnavailable):
                    e.encode("другой пример")
            self.assertLess(e.remaining(), before)
            e.db.execute(
                "INSERT INTO attempts(state,reservation) VALUES ('unknown',10000)"
            )
            e.db.commit()
            with patch("mcp_1c.query_embeddings.embed") as call:
                with self.assertRaises(QueryEmbeddingUnavailable):
                    e.encode("лимит")
                call.assert_not_called()
            e.close()


class GraphContextTests(unittest.TestCase):
    def test_cycles_and_evidence_are_bounded(self):
        def q(statement, params):
            return [
                {
                    "source": node,
                    "target": "b" if node == "a" else "a",
                    "name": "method",
                    "kind": "BSLRoutine",
                    "relation": "CALLS",
                    "confidence": "static",
                    "evidence": ['{"line_start":5}'],
                    "evidence_count": 3,
                }
                for node in params["ids"]
            ]

        with patch("mcp_1c.graph_context.query", side_effect=q):
            result = expand(["a"], depth=5, max_nodes=2, max_edges=3)
        self.assertEqual(len(result["edges"]), 2)
        self.assertEqual(result["edges"][0]["evidence_count"], 3)

    def test_incoming_walk_preserves_fact_direction(self):
        row = {
            "source": "parent",
            "target": "child",
            "neighbor": "parent",
            "name": "schema",
            "kind": "DataCompositionSchema",
            "relation": "HAS_FIELD",
            "confidence": "declared",
            "evidence": [],
            "evidence_count": 1,
        }
        with patch("mcp_1c.graph_context.query", return_value=[row]):
            r = expand(["child"], depth=1)
        self.assertEqual(r["nodes"][0]["node_id"], "parent")
        self.assertEqual(
            (r["edges"][0]["source"], r["edges"][0]["target"]), ("parent", "child")
        )
