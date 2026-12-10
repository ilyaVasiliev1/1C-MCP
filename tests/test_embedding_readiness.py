import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from onec_mcp.embedding_readiness import (
    BATCH_BYTE_BUDGET,
    BATCH_ITEMS,
    BATCH_TOKEN_BUDGET,
    CONTEXT_LIMIT,
    pack_batches,
    verify_sources,
)
from onec_mcp.pipeline import file_hash


class EmbeddingReadinessTests(unittest.TestCase):
    def test_batch_item_limit_and_complete_coverage(self):
        rows = [(str(i), 1, 1) for i in range(BATCH_ITEMS + 1)]
        batches = list(pack_batches(rows))
        self.assertEqual([len(keys) for keys, _, _ in batches], [BATCH_ITEMS, 1])
        self.assertEqual(
            [key for keys, _, _ in batches for key in keys], [r[0] for r in rows]
        )

    def test_large_inputs_are_not_combined_above_token_budget(self):
        rows = [(str(i), CONTEXT_LIMIT, 1) for i in range(32)]
        batches = list(pack_batches(rows))
        self.assertGreater(len(batches), 1)
        self.assertTrue(all(tokens <= BATCH_TOKEN_BUDGET for _, tokens, _ in batches))
        self.assertEqual(sum(tokens for _, tokens, _ in batches), 32 * CONTEXT_LIMIT)

    def test_byte_budget_is_independent_of_token_budget(self):
        rows = [(str(i), 1, BATCH_BYTE_BUDGET // 2) for i in range(3)]
        batches = list(pack_batches(rows))
        self.assertEqual([len(keys) for keys, _, _ in batches], [2, 1])

    def test_oversized_input_fails_instead_of_truncating(self):
        for row in [
            ("too_many_tokens", CONTEXT_LIMIT + 1, 1),
            ("too_many_bytes", 1, BATCH_BYTE_BUDGET + 1),
        ]:
            with self.assertRaises(ValueError):
                list(pack_batches([row]))
        self.assertEqual(list(pack_batches([])), [])

    def test_source_change_is_detected_and_graph_checks_are_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, parsed, graph, out = (
                root / name for name in ("source", "parsed", "graph", "out")
            )
            for d in (source, parsed, graph, out):
                d.mkdir()
            file = source / "module.bsl"
            file.write_text("Процедура Тест()\nКонецПроцедуры", encoding="utf-8")
            row = {
                "path": file.name,
                "size": file.stat().st_size,
                "sha256": file_hash(file),
            }
            (parsed / "manifest.jsonl").write_text(
                json.dumps(row) + "\n", encoding="utf-8"
            )
            (parsed / "summary.json").write_text(
                json.dumps({"source": str(source)}), encoding="utf-8"
            )
            (graph / "summary.json").write_text(
                json.dumps(
                    {
                        "project": "test",
                        "build_id": "test",
                        "nodes": 2,
                        "relationships": 1,
                        "inputs": [
                            {
                                "directory": str(parsed),
                                "manifest_sha256": file_hash(parsed / "manifest.jsonl"),
                                "namespace": "base",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def read_query(q):
                self.assertTrue(q.startswith("MATCH "))
                if "active_build_id" in q:
                    return [{"build_id": "test"}]
                return [{"count": 1 if "-[r]" in q else 2}]

            with patch("onec_mcp.neo4j.query", side_effect=read_query):
                freshness, live = verify_sources(graph, out)
                self.assertTrue(freshness["success"])
                self.assertTrue(live["success"])
                file.write_text("Теперь содержимое другое", encoding="utf-8")
                freshness, live = verify_sources(graph, out)
                self.assertFalse(freshness["success"])
                self.assertEqual(freshness["issues"][0]["issue"], "changed")
