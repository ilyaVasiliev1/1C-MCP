"""Full/delta correctness and recovery without external embedding requests."""

from contextlib import closing
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mcp_1c import embeddings as emb, settings, voyage
from mcp_1c.cli import main
from mcp_1c.common import MD_NS, SKD_NS, digest, write_json_atomic
from mcp_1c.embedding_texts import TextBuilder, split_document, token_bound
from mcp_1c.graph import GraphBuilder
from mcp_1c.graph_update import apply_graph_patch
from mcp_1c.configuration_processing import run
import test_graph_update


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(settings.load)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        self.root = Path(self.temp.name)
        self.config = self.root / "settings.toml"
        self.configure()
        self.helper = test_graph_update.IncrementalGraphTests()
        self.source, self.graph = self.helper.setup_source(self.root)
        self.output = self.root / "embeddings"
        self.requests = []
        self.provider = patch.object(voyage, "embed", side_effect=self.encode)
        self.provider.start()
        self.addCleanup(self.provider.stop)
        self.revision = 0

    def configure(self, budget=2_000_000, enabled=True):
        settings.save_values(
            self.config,
            {
                "paths": {"data_dir": "./data"},
                "neo4j": {"project": "embedding-test"},
                "voyage": {
                    "documents_enabled": enabled,
                    "document_token_budget": budget,
                },
            },
        )
        settings.load(self.config)

    def encode(self, texts, input_type, max_attempts=1):
        self.assertEqual(input_type, "document")
        self.assertEqual(max_attempts, 1)
        self.requests.extend(texts)
        vectors = []
        for text in texts:
            self.assertFalse(text.startswith("Represent the document for retrieval:"))
            v = np.zeros(1024, dtype=np.float32)
            v[:32] = (
                np.frombuffer(
                    bytes.fromhex(digest(text.encode())), dtype=np.uint8
                ).astype(float)
                + 1
            )
            vectors.append(v)
        return vectors, {"tokens": sum(len(t.encode()) // 4 + 1 for t in texts)}

    def embed(self, mode="full", **kwargs):
        return emb.embed_graph(
            self.graph, mode=mode, output=self.output, allow_api=True, **kwargs
        )

    def apply(self, files, removed=()):
        delta = self.root / "delta"
        if delta.exists():
            shutil.rmtree(delta)
        delta.mkdir()
        for path, text in files.items():
            self.helper.write(delta, path, text)
        self.revision += 1
        result = apply_graph_patch(
            self.graph,
            {"base": delta},
            removed_files=removed,
            revision={
                "build_id": f"test-{self.revision}",
                "publication_id": f"{self.revision:032x}",
            },
        )
        if not result["unchanged"]:
            write_json_atomic(self.graph / "summary.json", result["summary"])
        return result

    def vectors(self):
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            return dict(db.execute("SELECT job_key,vector FROM vectors"))

    @staticmethod
    def snapshot(directory):
        with closing(sqlite3.connect(directory / "embeddings.sqlite")) as db:
            return {
                table: db.execute("SELECT * FROM " + table + " ORDER BY 1,2").fetchall()
                for table in ("documents", "fragments", "dependencies", "vectors")
            }

    def test_full_then_delta_only_changed_text_and_preserves_vector_bytes(self):
        first = self.embed()
        self.assertTrue(first["success"])
        before = self.vectors()
        self.requests.clear()
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Работа() Экспорт\n X = 42;\nКонецПроцедуры\n"
            }
        )
        result = self.embed("delta")
        self.assertTrue(result["success"])
        self.assertEqual(len(self.requests), 1)
        self.assertIn("42", self.requests[0])
        after = self.vectors()
        self.assertEqual(len(set(before) - set(after)), 1)
        self.assertTrue(all(before[k] == after[k] for k in set(before) & set(after)))
        requests = len(self.requests)
        again = self.embed("delta")
        self.assertTrue(again["unchanged"])
        self.assertEqual(len(self.requests), requests)

    def test_compatible_document_model_preserves_old_vectors_and_provenance(self):
        self.embed()
        before = self.vectors()
        settings._VALUES["voyage"]["document_model"] = "voyage-4"
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Работа() Экспорт\n X = 100;\nКонецПроцедуры\n"
            }
        )
        result = self.embed("delta")
        self.assertTrue(result["success"])
        after = self.vectors()
        self.assertTrue(all(before[k] == after[k] for k in set(before) & set(after)))
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            self.assertEqual(
                dict(
                    db.execute(
                        "SELECT producer_model,count(*) FROM vectors GROUP BY producer_model"
                    )
                )["voyage-4"],
                1,
            )
            self.assertEqual(
                emb.meta(db, "current")["document_models"],
                ["voyage-4", "voyage-4-lite"],
            )

    def test_full_delta_match_and_deleted_vectors_are_pruned(self):
        self.embed()
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Другая() Экспорт\nКонецПроцедуры\n"
            }
        )
        self.embed("delta")
        self.apply(
            {},
            removed=[
                ("base", "CommonModules/B.xml"),
                ("base", "CommonModules/B/Ext/Module.bsl"),
            ],
        )
        self.embed("delta")
        oracle = self.root / "oracle"
        requests = len(self.requests)
        result = emb.embed_graph(self.graph, output=oracle, caches=[self.output])
        self.assertTrue(result["success"])
        self.assertEqual(len(self.requests), requests)
        self.assertEqual(self.snapshot(self.output), self.snapshot(oracle))
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM fragments f LEFT JOIN vectors v USING(job_key) WHERE v.job_key IS NULL"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM vectors v WHERE NOT EXISTS(SELECT 1 FROM fragments f WHERE f.job_key=v.job_key)"
                ).fetchone()[0],
                0,
            )

    def test_multiple_graph_updates_are_consumed_from_outbox(self):
        self.embed()
        for value in (1, 2):
            self.apply(
                {
                    "CommonModules/B/Ext/Module.bsl": f"Процедура Работа() Экспорт\n X = {value};\nКонецПроцедуры\n"
                }
            )
        self.requests.clear()
        self.assertTrue(self.embed("delta")["success"])
        self.assertEqual(len(self.requests), 1)
        self.assertIn("X = 2", self.requests[0])

    def test_field_type_changes_refresh_parent_card(self):
        xml = f'<MetaDataObject xmlns="{MD_NS}"><Catalog uuid="catalog"><Properties><Name>Items</Name></Properties><ChildObjects><Attribute uuid="field"><Properties><Name>Цена</Name><Type><Type>xs:decimal</Type></Type></Properties></Attribute></ChildObjects></Catalog></MetaDataObject>'
        manifest = '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg"/><Metadata name="CommonModule.A" id="a"/><Metadata name="CommonModule.B" id="b"/><Metadata name="Catalog.Items" id="catalog"/><Metadata name="Catalog.Items.Attribute.Цена" id="field"/></ConfigDumpInfo>'
        self.apply({"Catalogs/Items.xml": xml, "ConfigDumpInfo.xml": manifest})
        self.embed()
        self.requests.clear()
        self.apply({"Catalogs/Items.xml": xml.replace("xs:decimal", "xs:string")})
        self.embed("delta")
        self.assertEqual(len(self.requests), 1)
        self.assertIn("Цена", self.requests[0])
        self.assertIn("xs:string", self.requests[0])

    def test_skd_query_formula_and_dataset_fields_are_covered(self):
        xml = f'<DataCompositionSchema xmlns="{SKD_NS}"><dataSet><name>Данные</name><field><dataPath>Сумма</dataPath></field><query>ВЫБРАТЬ П.Сумма ИЗ РегистрНакопления.Продажи КАК П</query></dataSet><totalField><dataPath>Прибыль</dataPath><expression>Сумма(Сумма)</expression></totalField></DataCompositionSchema>'
        self.apply({"Reports/R/Templates/T/Ext/Template.xml": xml})
        self.embed()
        texts = "\n".join(self.requests)
        self.assertIn("ВЫБРАТЬ П.Сумма", texts)
        self.assertIn("Сумма(Сумма)", texts)
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            schema = db.execute(
                "SELECT text FROM documents WHERE kind='DataCompositionSchema'"
            ).fetchone()[0]
            self.assertIn("Сумма", schema)

    def test_deduplicates_exact_inputs_and_does_not_prune_shared_vector(self):
        with closing(emb.open_store(self.output)) as db:
            for i in ("a", "b"):
                emb.stage_document(
                    db,
                    dict(
                        id=i,
                        source_node_id=i,
                        kind="test",
                        name="same",
                        text="same",
                        header="same",
                        source_json="{}",
                        dependencies=set(),
                    ),
                    "configuration",
                )
            emb.put_meta(
                db, "pending", dict(graph_build_id="test", profile=emb.profile())
            )
            db.commit()
            self.assertTrue(emb.obtain_vectors(db, [], True)["ready"])
            emb.publish(db)
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(
                db.execute("SELECT count(*) FROM vectors").fetchone()[0], 1
            )
            db.execute("INSERT INTO staged_removed VALUES ('a')")
            emb.put_meta(
                db, "pending", dict(graph_build_id="next", profile=emb.profile())
            )
            db.commit()
            emb.publish(db)
            self.assertEqual(
                db.execute("SELECT count(*) FROM vectors").fetchone()[0], 1
            )

    def test_cache_only_stages_without_changing_published_generation_then_resumes(self):
        self.embed()
        before = self.snapshot(self.output)
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Работа() Экспорт\n X = 77;\nКонецПроцедуры\n"
            }
        )
        requests = len(self.requests)
        result = emb.embed_graph(self.graph, mode="delta", output=self.output)
        self.assertFalse(result["success"])
        self.assertTrue(result["pending"])
        self.assertEqual(self.snapshot(self.output), before)
        self.assertEqual(len(self.requests), requests)
        self.assertTrue(self.embed("delta")["success"])
        self.assertEqual(len(self.requests), requests + 1)

    def test_unknown_response_blocks_retry_until_explicit_count_as_spent(self):
        with patch.object(voyage, "embed", side_effect=TimeoutError("lost response")):
            with self.assertRaisesRegex(RuntimeError, "pending work"):
                self.embed()
        with self.assertRaisesRegex(ValueError, "Uncertain"):
            self.embed()
        self.assertEqual(len(self.requests), 0)
        self.assertTrue(self.embed(retry_unknown=True)["success"])
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            abandoned = db.execute(
                "SELECT tokens,reserved_tokens FROM attempts WHERE state='abandoned'"
            ).fetchone()
            self.assertEqual(abandoned[0], abandoned[1])

    def test_budget_and_disabled_flag_prevent_requests(self):
        self.configure(budget=1)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.embed()
        self.assertEqual(self.requests, [])
        self.configure(enabled=False)
        self.assertFalse(self.embed()["success"])
        self.assertEqual(self.requests, [])

    def test_invalid_provider_vector_never_publishes(self):
        with patch.object(
            voyage, "embed", return_value=([[float("nan")] * 1024], {"tokens": 1})
        ):
            with self.assertRaises(RuntimeError):
                self.embed()
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            self.assertIsNone(emb.meta(db, "current"))
            self.assertIsNotNone(emb.meta(db, "pending"))
            self.assertEqual(
                db.execute("SELECT count(*) FROM vectors").fetchone()[0], 0
            )

    def test_full_rebuild_with_new_physical_ids_reuses_all_vectors(self):
        self.embed()
        before = self.vectors()
        self.requests.clear()
        parsed = self.root / "parsed-again"
        run(self.source, parsed, "parse", 1, "base")
        rebuilt = self.root / "rebuilt"
        GraphBuilder([parsed], rebuilt, "fixture").run()
        result = emb.embed_graph(rebuilt, output=self.output, allow_api=True)
        self.assertTrue(result["success"])
        self.assertEqual(self.requests, [])
        self.assertEqual(before, self.vectors())

    def test_existing_standard_pool_is_reused_automatically(self):
        self.embed()
        known = settings.data_dir() / "knowledge/embeddings"
        known.parent.mkdir(parents=True)
        shutil.move(self.output, known)
        self.requests.clear()
        result = emb.embed_graph(self.graph, output=self.output)
        self.assertTrue(result["success"])
        self.assertGreater(result["reused_vectors"], 0)
        self.assertEqual(self.requests, [])

    def test_outbox_is_rolled_back_with_failed_graph_commit(self):
        delta = self.root / "failed"
        self.helper.write(
            delta,
            "CommonModules/B/Ext/Module.bsl",
            "Процедура Другая() Экспорт\nКонецПроцедуры\n",
        )

        def fail(*args):
            raise RuntimeError("failed publication")

        with self.assertRaises(RuntimeError):
            apply_graph_patch(
                self.graph,
                {"base": delta},
                revision={"build_id": "failed", "publication_id": "f" * 32},
                before_commit=fail,
            )
        with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM embedding_revisions").fetchone()[0], 0
            )

    def test_missing_revision_chain_refused_and_full_mode_recovers(self):
        self.embed()
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Другая() Экспорт\nКонецПроцедуры\n"
            }
        )
        with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
            db.execute("DELETE FROM embedding_revisions")
            db.commit()
        with self.assertRaisesRegex(ValueError, "missing from outbox"):
            self.embed("delta")
        self.assertTrue(self.embed()["success"])

    def test_chunk_coverage_for_long_multibyte_text_and_no_double_prefix(self):
        text = ("😀Поле\n" * 3000) + "LAST"
        chunks = list(split_document(text, "Объект: Тест"))
        covered = 0
        for left, right, value in chunks:
            self.assertLessEqual(left, covered)
            self.assertEqual(value.split("\n\n", 1)[1], text[left:right])
            self.assertLessEqual(token_bound(value), 32000)
            covered = max(covered, right)
        self.assertEqual(covered, len(text))
        self.assertTrue(chunks[-1][2].endswith("LAST"))

    def test_full_and_lazy_renderers_agree(self):
        with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
            full, lazy = TextBuilder(db, full=True), TextBuilder(db)
            for row in db.execute("SELECT * FROM nodes"):
                self.assertEqual(full.render(row), lazy.render(row))

    def test_nested_dataset_fields_are_present_in_card_and_dependencies(self):
        with closing(sqlite3.connect(self.graph / "staging.sqlite")) as db:
            for nid, kind in [
                ("schema", "DataCompositionSchema"),
                ("outer", "Dataset"),
                ("inner", "Dataset"),
                ("NestedField", "ReportField"),
            ]:
                db.execute(
                    "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        nid,
                        nid,
                        kind,
                        "GraphNode;" + kind,
                        nid,
                        nid,
                        "",
                        "base",
                        "{}",
                        "",
                        "test.xml",
                        "sha",
                        None,
                        None,
                        "",
                    ),
                )
            for i, (parent, child, kind) in enumerate(
                [
                    ("schema", "outer", "HAS_DATASET"),
                    ("outer", "inner", "HAS_DATASET"),
                    ("inner", "NestedField", "HAS_FIELD"),
                ]
            ):
                db.execute(
                    "INSERT INTO edges VALUES (?,?,?,?,?,?)",
                    (f"nested-{i}", parent, child, kind, "declared", "{}"),
                )
            row = db.execute("SELECT * FROM nodes WHERE id='schema'").fetchone()
            full = TextBuilder(db, full=True).render(row)
            lazy = TextBuilder(db).render(row)
            self.assertEqual(full, lazy)
            self.assertIn("NestedField", full["text"])
            self.assertIn("NestedField", full["dependencies"])

    def test_reference_included_preserved_and_changes_detected(self):
        reference = self.root / "reference"
        reference.mkdir()
        with closing(sqlite3.connect(reference / "corpus.sqlite")) as db:
            db.executescript(
                "CREATE TABLE pages(id,title,full_text);CREATE TABLE fragments(page_id,start,end,embedding_input);"
            )
            db.execute(
                "INSERT INTO pages VALUES (?,?,?)",
                ("p", "Запрос", "Документация запроса"),
            )
            db.execute(
                "INSERT INTO fragments VALUES (?,?,?,?)",
                (
                    "p",
                    0,
                    len("Документация запроса"),
                    "Справка 1С\n\nДокументация запроса",
                ),
            )
            db.commit()
        write_json_atomic(reference / "summary.json", {"success": True})
        result = self.embed(reference=reference)
        self.assertTrue(result["success"])
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Другая() Экспорт\nКонецПроцедуры\n"
            }
        )
        self.embed("delta")
        with closing(sqlite3.connect(self.output / "embeddings.sqlite")) as db:
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM documents WHERE corpus='reference'"
                ).fetchone()[0],
                1,
            )
        write_json_atomic(reference / "summary.json", {"success": True, "version": 2})
        with self.assertRaisesRegex(ValueError, "Reference changed"):
            self.embed("delta")
        self.assertTrue(self.embed()["success"])

    def test_cli_cache_only_and_flags(self):
        with patch("sys.stdout", new_callable=io.StringIO) as stdout:
            code = main(
                [
                    "--config",
                    str(self.config),
                    "embed-graph",
                    "--mode",
                    "full",
                    "--graph",
                    str(self.graph),
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(code, 2)
        self.assertTrue(json.loads(stdout.getvalue())["pending"])
        with patch("sys.stdout", new_callable=io.StringIO) as stdout:
            code = main(
                [
                    "--config",
                    str(self.config),
                    "embed-graph",
                    "--mode",
                    "full",
                    "--graph",
                    str(self.graph),
                    "--output",
                    str(self.output),
                    "--allow-api",
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(stdout.getvalue())["success"])

    def test_missing_graph_is_not_created_by_a_read_operation(self):
        missing = self.root / "missing-graph"
        missing.mkdir()
        write_json_atomic(missing / "summary.json", {"success": True})
        with self.assertRaisesRegex(ValueError, "build-graph first"):
            emb.embed_graph(missing, output=self.output)
        self.assertFalse((missing / "staging.sqlite").exists())

    def test_graph_cli_keeps_committed_graph_when_embedding_is_pending(self):
        default_output = settings.data_dir() / "processing/embeddings"
        emb.embed_graph(self.graph, output=default_output, allow_api=True)
        from mcp_1c import neo4j_update

        def publish(*args, **kwargs):
            self.apply(
                {
                    "CommonModules/B/Ext/Module.bsl": "Процедура Работа() Экспорт\n X = 123;\nКонецПроцедуры\n"
                }
            )
            return {"success": True, "build_id": f"test-{self.revision}"}

        with (
            patch.object(neo4j_update, "update_graph", side_effect=publish),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            code = main(
                [
                    "--config",
                    str(self.config),
                    "update-graph",
                    "--graph",
                    str(self.graph),
                    "--delta",
                    str(self.root / "delta"),
                    "--embed",
                ]
            )
        result = json.loads(stdout.getvalue())
        self.assertEqual(code, 2)
        self.assertTrue(result["success"])
        self.assertTrue(result["embeddings"]["pending"])
        resumed = emb.embed_graph(
            self.graph, mode="delta", output=default_output, allow_api=True
        )
        self.assertTrue(resumed["success"])
        self.assertEqual(resumed["published_graph_build_id"], result["build_id"])

    def test_discard_pending_keeps_published_generation(self):
        self.embed()
        before = self.snapshot(self.output)
        self.apply(
            {
                "CommonModules/B/Ext/Module.bsl": "Процедура Работа() Экспорт\n X = 8;\nКонецПроцедуры\n"
            }
        )
        emb.embed_graph(self.graph, mode="delta", output=self.output)
        # A fresh full preparation is possible without deleting active data by hand.
        result = emb.embed_graph(
            self.graph, mode="full", output=self.output, discard_pending=True
        )
        self.assertTrue(result["pending"])
        self.assertEqual(self.snapshot(self.output), before)

    def test_graph_advance_during_api_keeps_snapshot_and_reports_lag(self):
        fired = False

        def encode_and_advance(*args, **kwargs):
            nonlocal fired
            if not fired:
                fired = True
                self.apply(
                    {
                        "CommonModules/B/Ext/Module.bsl": "Процедура Работа() Экспорт\n X = 9;\nКонецПроцедуры\n"
                    }
                )
            return self.encode(*args, **kwargs)

        with patch.object(voyage, "embed", side_effect=encode_and_advance):
            first = self.embed()
        self.assertTrue(first["success"])
        self.assertTrue(first["graph_updates_pending"])
        second = self.embed("delta")
        self.assertTrue(second["success"])
        self.assertFalse(second["graph_updates_pending"])


if __name__ == "__main__":
    unittest.main()
