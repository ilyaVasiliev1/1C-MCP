"""Independent retrieval channels and transactional index patches."""

import unittest
from unittest.mock import patch

import numpy as np
import test_embeddings

from mcp_1c import settings
from mcp_1c.lexical import expand, query_expression, stem
from mcp_1c.search import Search
from mcp_1c.search_common import identifier
from mcp_1c.search_index import build_index, publish_index, state


class SearchIndexTests(unittest.TestCase):
    def setUp(self):
        self.f = test_embeddings.EmbeddingTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.embed()
        self.index = self.f.root / "index"
        self.assertTrue(build_index(self.f.output, output=self.index)["success"])
        self.s = Search(self.index)
        self.addCleanup(self.s.close)

    def update(self, body):
        self.f.apply({"CommonModules/B/Ext/Module.bsl": body})
        self.f.embed("delta")

    def test_exact_and_vector_are_independent_and_filters_precede_selection(self):
        exact = self.s.search(
            "CommonModule.B.Работа", "exact", graph=False, allow_api=False
        )
        self.assertEqual(exact["hits"][0]["name"], "Работа")
        self.assertEqual(exact["channels_used"], ["exact"])
        direct = self.s.search(
            "ОбщийМодуль.B.Работа()", "hybrid", graph=False, allow_api=False
        )
        self.assertEqual(direct["routing"], "exact_identifier")
        did = self.s.db.execute(
            "SELECT id FROM documents WHERE kind='BSLRoutine' AND name='Работа'"
        ).fetchone()[0]
        vid = self.s.db.execute(
            "SELECT vector_id FROM chunks WHERE document_id=?", (did,)
        ).fetchone()[0]
        self.s._ensure_vector_cache()
        query = self.s.matrix[vid].copy()
        result = self.s.search(
            "описание",
            "vector",
            kind="BSLRoutine",
            owner="CommonModule.B",
            vector=query,
            graph=False,
        )
        self.assertEqual(result["hits"][0]["name"], "Работа")
        self.assertEqual(
            self.s.search(
                "описание", "vector", kind="missing", vector=query, graph=False
            )["hits"],
            [],
        )

    def test_russian_inflections_code_splitting_and_safe_match(self):
        self.update(
            "// Возвращает остатки товаров на складах\nПроцедура Работа() Экспорт\nКонецПроцедуры\n"
        )
        build_index(self.f.output, output=self.index, mode="delta")
        result = self.s.search("остатками товаров на складе", "text", graph=False)
        self.assertEqual(result["hits"][0]["name"], "Работа")
        self.s.search('" OR stems:остатки', "text", graph=False)
        self.assertIn("HTTP Сервис", expand("HTTPСервис"))
        self.assertEqual(stem("накладными"), stem("накладная"))
        self.assertIn("stems", query_expression("накладными"))

    def test_index_delta_refreshes_existing_reader_and_removes_ghost_terms(self):
        self.update("// Чудомаркер\nПроцедура Работа() Экспорт\nКонецПроцедуры\n")
        build_index(self.f.output, output=self.index, mode="delta")
        self.assertTrue(self.s.search("чудомаркер", "text", graph=False)["hits"])
        self.update("// Новомаркер\nПроцедура Другая() Экспорт\nКонецПроцедуры\n")
        with self.assertRaisesRegex(ValueError, "behind the graph"):
            self.s.search("чудомаркер", "text", graph=False)
        with patch(
            "mcp_1c.graph.GraphBuilder.run",
            side_effect=AssertionError("full graph rebuild"),
        ):
            result = build_index(self.f.output, output=self.index, mode="delta")
        self.assertTrue(result["success"])
        self.assertFalse(self.s.search("чудомаркер", "text", graph=False)["hits"])
        self.assertEqual(
            self.s.search("новомаркер", "text", graph=False)["hits"][0]["name"],
            "Другая",
        )
        self.assertTrue(
            build_index(self.f.output, output=self.index, mode="delta")["unchanged"]
        )

    def test_failed_patch_rolls_back_fts_documents_and_generation(self):
        before = state(self.s.db)
        matrix_before = (self.index / "vectors.f32").read_bytes()
        self.update("// Новыйтекст\nПроцедура Другая() Экспорт\nКонецПроцедуры\n")
        with patch(
            "mcp_1c.search_index.projection", side_effect=RuntimeError("injected")
        ):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                build_index(self.f.output, output=self.index, mode="delta")
        self.assertEqual(state(self.s.db), before)
        self.assertEqual((self.index / "vectors.f32").read_bytes(), matrix_before)
        self.assertIsNotNone(
            self.s.db.execute("SELECT 1 FROM documents WHERE name='Работа'").fetchone()
        )
        self.assertTrue(
            build_index(self.f.output, output=self.index, mode="delta")["success"]
        )

    def test_compact_retired_rows_preserves_live_payloads_and_reader(self):
        from mcp_1c.search_index import compact_vectors
        from mcp_1c.search_vectors import ROW_BYTES

        def snapshot():
            current = state(self.s.db)
            matrix = (self.index / current["vector_file"]).read_bytes()
            return {
                k: matrix[i * ROW_BYTES : (i + 1) * ROW_BYTES]
                for k, i in self.s.db.execute(
                    "SELECT c.original_id,c.vector_id FROM chunks c"
                )
            }

        for i in [3, 4]:
            self.update(f"Процедура Работа() Экспорт\n X = {i};\nКонецПроцедуры\n")
            build_index(self.f.output, output=self.index, mode="delta")
            before = snapshot()
            old = state(self.s.db)
            with patch(
                "mcp_1c.search_index.os.fsync", side_effect=OSError("test failure")
            ):
                with self.assertRaises(OSError):
                    compact_vectors(self.index, publish=False)
            self.assertEqual(old, state(self.s.db))
            self.assertEqual(before, snapshot())
            self.assertGreater(compact_vectors(self.index, publish=False), 0)
            self.assertEqual(before, snapshot())
            self.assertEqual(compact_vectors(self.index, publish=False), 0)
            self.assertFalse((self.index / old["vector_file"]).exists())
            self.assertEqual(
                self.s.db.execute(
                    "SELECT count(*) FROM vectors WHERE active=0"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                state(self.s.db)["vector_rows"],
                len(
                    set(r[0] for r in self.s.db.execute("SELECT vector_id FROM chunks"))
                )
                + 1,
            )
            self.assertTrue(
                self.s.search("CommonModule.B.Работа", "exact", graph=False)["hits"]
            )
            self.assertTrue(
                self.s.search(
                    "test", "vector", vector=np.ones(1024), allow_api=False, graph=False
                )["hits"]
            )

    def test_matrix_prefix_is_immutable_even_when_old_text_returns(self):
        prefix = (self.index / "vectors.f32").read_bytes()
        self.update("Процедура Работа() Экспорт\n X = 100;\nКонецПроцедуры\n")
        build_index(self.f.output, output=self.index, mode="delta")
        self.update("Процедура Работа() Экспорт\nКонецПроцедуры\n")
        build_index(self.f.output, output=self.index, mode="delta")
        self.assertEqual(
            (self.index / "vectors.f32").read_bytes()[: len(prefix)], prefix
        )
        self.assertTrue(
            self.s.search("CommonModule.B.Работа", "exact", graph=False)["hits"]
        )

    def test_delta_matches_independent_full_index(self):
        self.update("// Остатки товаров\nПроцедура Другая() Экспорт\nКонецПроцедуры\n")
        build_index(self.f.output, output=self.index, mode="delta")
        oracle = self.f.root / "oracle-index"
        build_index(self.f.output, output=oracle)
        other = Search(oracle)
        try:
            for query, mode in [("Другая", "exact"), ("остатками товаров", "text")]:
                a = self.s.search(query, mode, graph=False, allow_api=False)
                b = other.search(query, mode, graph=False, allow_api=False)
                self.assertEqual(
                    [x["document_id"] for x in a["hits"]],
                    [x["document_id"] for x in b["hits"]],
                )
            v = np.zeros(1024, dtype=np.float32)
            v[0] = 1
            a = self.s.search("вектор", "vector", vector=v, graph=False)
            b = other.search("вектор", "vector", vector=v, graph=False)
            self.assertEqual(
                [x["document_id"] for x in a["hits"]],
                [x["document_id"] for x in b["hits"]],
            )
        finally:
            other.close()

    def test_publish_pointer_and_self_contained_reads(self):
        publish_index(self.index)
        self.assertEqual(settings.index_path(), self.index.resolve())
        hit = self.s.search("CommonModule.B.Работа", "exact", graph=False)["hits"][0]
        page = self.s.read(hit["document_id"], limit=5)
        self.assertTrue(page["truncated"])
        self.assertIn("Процедура", self.s.read(hit["node_id"])["text"])
        self.assertEqual(self.s.sources, {})

    def test_retention_keeps_recent_results_only(self):
        with patch.dict(settings._VALUES, {"maintenance": {"search_log_limit": 2}}):
            for _ in range(4):
                self.s.search("CommonModule.B.Работа", "exact", graph=False)
        self.assertEqual(
            self.s.log.execute("SELECT COUNT(*) FROM searches").fetchone()[0], 2
        )
        self.assertFalse(
            self.s.log.execute(
                "SELECT 1 FROM hits WHERE search_id NOT IN (SELECT id FROM searches)"
            ).fetchone()
        )

    def test_literal_names_are_not_truncated_as_platform_types(self):
        self.assertEqual(identifier("GetObject"), "getobject")
        self.assertNotEqual(identifier("GetObject"), identifier("Get"))
        self.assertEqual(identifier("CatalogObject.Products"), "catalog.products")

    def test_natural_query_does_not_infer_metadata_types(self):
        for query in (
            "поле",
            "реквизиты",
            "измерение",
            "ресурс",
            "справочник",
            "документ",
        ):
            value = query_expression(query).casefold()
            for added in (
                "attribute",
                "dimension",
                "resource",
                "catalog",
                "document",
                "tabularsection",
            ):
                self.assertNotIn(added, value)
        self.assertIn("attribute", query_expression("Attribute").casefold())

    def test_failed_initial_build_can_be_restarted(self):
        target = self.f.root / "interrupted-index"
        with patch(
            "mcp_1c.search_index.upsert_document",
            side_effect=RuntimeError("interrupted"),
        ):
            with self.assertRaises(RuntimeError):
                build_index(self.f.output, output=target)
        self.assertTrue(build_index(self.f.output, output=target)["success"])

    def test_exact_cosine_matches_brute_force_document_maximum(self):
        query = np.arange(1024, dtype=np.float32) + 1
        query /= np.linalg.norm(query)
        self.s._ensure_vector_cache()
        expected = {}
        for oid, vid in self.s.db.execute(
            "SELECT d.original_id,v.id FROM documents d JOIN chunks c ON c.document_id=d.id JOIN vectors v ON v.id=c.vector_id"
        ):
            score = float(self.s.matrix[vid] @ query)
            expected[oid] = max(score, expected.get(oid, float("-inf")))
        gold = sorted(expected, key=lambda oid: (-expected[oid], oid))
        actual = self.s.search("вектор", "vector", vector=query, limit=10, graph=False)
        self.assertEqual([h["document_id"] for h in actual["hits"]], gold[:10])

    def test_rerank_candidates_include_owner_card_and_preserve_sources(self):
        from mcp_1c import reranking

        settings._VALUES.setdefault("search", {})["rerank_enabled"] = True

        def rank(query, documents):
            return (
                [
                    dict(index=i, relevance_score=1 - i / 100)
                    for i in range(len(documents))
                ],
                dict(api_request=True, api_tokens=1),
            )

        self.s._ensure_vector_cache()
        v = self.s.matrix[1].copy()
        with patch.object(reranking, "rerank", side_effect=rank) as api:
            result = self.s.search(
                "описание работы", "hybrid", vector=v, rerank=True, graph=False
            )
        self.assertTrue(result["reranking"]["api_request"])
        self.assertTrue(api.called)
        for hit in result["hits"]:
            self.assertIn("source_path", hit["source"])


if __name__ == "__main__":
    unittest.main()
