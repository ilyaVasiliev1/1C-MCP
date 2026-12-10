import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

from onec_mcp.common import MD_NS
from onec_mcp.pipeline import run
from onec_mcp.graph import GraphBuilder
from onec_mcp.incremental import initialize, apply_graph_patch


class IncrementalGraphTests(unittest.TestCase):
    def setup_source(self, root):
        source = root / "source"
        source.mkdir()
        self.write(
            source,
            "Configuration.xml",
            f'<MetaDataObject xmlns="{MD_NS}"><Configuration uuid="cfg"><Properties><Name>Fixture</Name></Properties><ChildObjects><CommonModule>A</CommonModule><CommonModule>B</CommonModule></ChildObjects></Configuration></MetaDataObject>',
        )
        self.module(
            source, "A", "a", "Процедура Начать()\n B.Работа();\nКонецПроцедуры\n"
        )
        self.module(source, "B", "b", "Процедура Работа() Экспорт\nКонецПроцедуры\n")
        self.write(
            source,
            "ConfigDumpInfo.xml",
            '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg"/><Metadata name="CommonModule.A" id="a"/><Metadata name="CommonModule.B" id="b"/></ConfigDumpInfo>',
        )
        parsed = root / "parsed"
        run(source, parsed, "parse", 1, "base")
        graph = root / "graph"
        GraphBuilder([parsed], graph, "fixture").run()
        indexed = root / "indexed"
        initialize(
            {
                "graph": str(graph),
                "parsed": {"base": str(parsed)},
                "project": "fixture",
            },
            indexed,
        )
        return source, indexed

    @staticmethod
    def write(source, path, text):
        p = source / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def module(self, source, name, uid, body, global_=False):
        self.write(
            source,
            f"CommonModules/{name}.xml",
            f'<MetaDataObject xmlns="{MD_NS}"><CommonModule uuid="{uid}"><Properties><Name>{name}</Name><Global>{str(global_).lower()}</Global></Properties></CommonModule></MetaDataObject>',
        )
        self.write(source, f"CommonModules/{name}/Ext/Module.bsl", body)

    @staticmethod
    def calls(graph):
        db = sqlite3.connect(graph / "staging.sqlite", uri=True)
        rows = db.execute(
            "SELECT a.name,b.name FROM edges e JOIN nodes a ON a.id=e.source JOIN nodes b ON b.id=e.target WHERE e.kind='CALLS'"
        ).fetchall()
        db.close()
        return set(rows)

    def test_rename_callee_rebinds_unchanged_caller_and_removes_old_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, graph = self.setup_source(root)
            delta = root / "delta"
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            caller = db.execute(
                "SELECT id FROM nodes WHERE kind='BSLRoutine' AND name='Начать'"
            ).fetchone()[0]
            db.close()
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Другая() Экспорт\nКонецПроцедуры\n",
            )
            result = apply_graph_patch(graph, {"base": delta})
            self.assertEqual(result["parsed_files"], 1)
            self.assertIn(
                ("base", "CommonModules/A/Ext/Module.bsl"), result["affected_files"]
            )
            self.assertEqual(self.calls(graph), set())
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            self.assertEqual(
                db.execute(
                    "SELECT id FROM nodes WHERE kind='BSLRoutine' AND name='Начать'"
                ).fetchone()[0],
                caller,
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM nodes WHERE kind='BSLRoutine' AND name='Работа'"
                ).fetchone()[0],
                0,
            )
            self.assertGreater(
                db.execute(
                    "SELECT refs FROM analysis WHERE node_id=?", (caller,)
                ).fetchone()[0],
                0,
            )
            db.close()

    def test_body_only_change_does_not_relink_external_callers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Работа() Экспорт\n X = 42;\nКонецПроцедуры\n",
            )
            result = apply_graph_patch(graph, {"base": delta})
            self.assertEqual(result["relinked_files"], 1)
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})

    def test_deleted_module_removes_references_and_leaves_no_dangling_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            result = apply_graph_patch(
                graph,
                {},
                removed_files=[
                    ("base", "CommonModules/B.xml"),
                    ("base", "CommonModules/B/Ext/Module.bsl"),
                ],
            )
            self.assertFalse(self.calls(graph))
            self.assertGreater(result["removed_nodes"], 0)
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM edges e LEFT JOIN nodes n ON n.id=e.target WHERE n.id IS NULL"
                ).fetchone()[0],
                0,
            )
            db.close()

    def test_unresolved_call_becomes_resolved_when_definition_is_added(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Другая() Экспорт\nКонецПроцедуры\n",
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertFalse(self.calls(graph))
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Работа() Экспорт\nКонецПроцедуры\n",
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})

    def test_native_version_spelling_does_not_delete_unchanged_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, graph = self.setup_source(root)
            delta = root / "delta"
            manifest = '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg" configVersion="c1"/><Metadata name="CommonModule.A" id="a" configVersion="a1"/><Metadata name="CommonModule.A.Module" id="a.0" configVersion="am1"/><Metadata name="CommonModule.B" id="b" configVersion="b1"/><Metadata name="CommonModule.B.Module" id="b.0" configVersion="bm1"/></ConfigDumpInfo>'
            self.write(delta, "ConfigDumpInfo.xml", manifest)
            apply_graph_patch(graph, {"base": delta})
            self.write(
                delta,
                "ConfigDumpInfo.xml",
                manifest.replace("bm1", "bm2").replace("b1", "b2"),
            )
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Работа() Экспорт\n X = 1;\nКонецПроцедуры\n",
            )
            result = apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})
            self.assertEqual(result["relinked_files"], 1)

    @staticmethod
    def semantic(graph):
        db = sqlite3.connect(graph / "staging.sqlite", uri=True)
        nodes = {
            r[0]: (r[1], r[2], r[3], r[4], r[5], r[6])
            for r in db.execute(
                "SELECT id,logical_id,kind,name,canonical,props,body FROM nodes WHERE kind NOT IN ('Build','Project','SourceFile')"
            )
        }
        edges = {
            (nodes[s][0], nodes[t][0], k, c, e)
            for s, t, k, c, e in db.execute(
                "SELECT source,target,kind,confidence,evidence FROM edges"
            )
            if s in nodes and t in nodes
        }
        result = ({v[0]: v[1:] for v in nodes.values()}, edges)
        db.close()
        return result

    def test_graph_patch_matches_full_builder_oracle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, graph = self.setup_source(root)
            delta = root / "delta"
            body = "Процедура Работа() Экспорт\n Начислить();\nКонецПроцедуры\nПроцедура Начислить()\nКонецПроцедуры\n"
            self.write(delta, "CommonModules/B/Ext/Module.bsl", body)
            self.write(source, "CommonModules/B/Ext/Module.bsl", body)
            apply_graph_patch(graph, {"base": delta})
            run(source, root / "oracle-parsed", "parse", 1, "base")
            GraphBuilder(
                [root / "oracle-parsed"], root / "oracle-graph", "fixture"
            ).run()
            self.assertEqual(self.semantic(graph), self.semantic(root / "oracle-graph"))

    def test_metadata_global_flag_rebinds_previously_unresolved_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/A/Ext/Module.bsl",
                "Процедура Начать()\n Работа();\nКонецПроцедуры\n",
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertFalse(self.calls(graph))
            shutil.rmtree(delta)
            self.module(
                delta,
                "B",
                "b",
                "Процедура Работа() Экспорт\nКонецПроцедуры\n",
                global_=True,
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})

    def test_signature_change_rechecks_call_arity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Работа(Обязательный) Экспорт\nКонецПроцедуры\n",
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertFalse(self.calls(graph))
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Работа(Параметр = 0) Экспорт\nКонецПроцедуры\n",
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})

    def test_new_global_ambiguity_removes_previously_resolved_edge(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            delta = root / "delta"
            self.module(
                delta, "B", "b", "Процедура Работа() Экспорт\nКонецПроцедуры\n", True
            )
            self.write(
                delta,
                "CommonModules/A/Ext/Module.bsl",
                "Процедура Начать()\n Работа();\nКонецПроцедуры\n",
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})
            shutil.rmtree(delta)
            self.module(
                delta, "C", "c", "Процедура Работа() Экспорт\nКонецПроцедуры\n", True
            )
            self.write(
                delta,
                "ConfigDumpInfo.xml",
                '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg"/><Metadata name="CommonModule.A" id="a"/><Metadata name="CommonModule.B" id="b"/><Metadata name="CommonModule.C" id="c"/></ConfigDumpInfo>',
            )
            apply_graph_patch(graph, {"base": delta})
            self.assertFalse(self.calls(graph))

    def test_skd_query_and_formula_patch_matches_full_builder(self):
        from onec_mcp.common import SKD_NS

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, graph = self.setup_source(root)
            delta = root / "delta"
            path = "Reports/R/Templates/T/Ext/Template.xml"
            text = f'<DataCompositionSchema xmlns="{SKD_NS}"><dataSet><name>Данные</name><field><dataPath>Сумма</dataPath></field><field><dataPath>Затраты</dataPath></field><query>ВЫБРАТЬ П.Сумма ИЗ РегистрНакопления.Продажи КАК П</query></dataSet><totalField><dataPath>Прибыль</dataPath><expression>Сумма(Сумма)-Сумма(Затраты)</expression></totalField></DataCompositionSchema>'
            self.write(delta, path, text)
            apply_graph_patch(graph, {"base": delta})
            text = text.replace(
                "Сумма(Сумма)-Сумма(Затраты)", "Сумма(Затраты)"
            ).replace("П.Сумма", "П.Затраты")
            self.write(delta, path, text)
            self.write(source, path, text)
            apply_graph_patch(graph, {"base": delta})
            run(source, root / "oracle-parsed", "parse", 1, "base")
            GraphBuilder(
                [root / "oracle-parsed"], root / "oracle-graph", "fixture"
            ).run()
            self.assertEqual(self.semantic(graph), self.semantic(root / "oracle-graph"))

    def test_metadata_field_rename_keeps_uuid_and_rebinds_query(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, graph = self.setup_source(root)
            delta = root / "delta"
            path = "Catalogs/Items.xml"
            text = f'<MetaDataObject xmlns="{MD_NS}"><Catalog uuid="catalog"><Properties><Name>Items</Name></Properties><ChildObjects><Attribute uuid="field"><Properties><Name>Цена</Name></Properties></Attribute></ChildObjects></Catalog></MetaDataObject>'
            manifest = '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg"/><Metadata name="CommonModule.A" id="a"/><Metadata name="CommonModule.B" id="b"/><Metadata name="Catalog.Items" id="catalog"/><Metadata name="Catalog.Items.Attribute.Цена" id="field"/></ConfigDumpInfo>'
            self.write(delta, "ConfigDumpInfo.xml", manifest)
            self.write(delta, path, text)
            self.write(
                delta,
                "CommonModules/A/Ext/Module.bsl",
                'Процедура Начать()\n Запрос = "ВЫБРАТЬ П.Цена ИЗ Справочник.Items КАК П";\nКонецПроцедуры\n',
            )
            apply_graph_patch(graph, {"base": delta})
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            fid = db.execute("SELECT id FROM nodes WHERE kind='Attribute'").fetchone()[
                0
            ]
            db.close()
            shutil.rmtree(delta)
            self.write(
                delta, "ConfigDumpInfo.xml", manifest.replace("Цена", "Стоимость")
            )
            self.write(delta, path, text.replace("Цена", "Стоимость"))
            result = apply_graph_patch(graph, {"base": delta})
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            self.assertEqual(
                db.execute("SELECT id FROM nodes WHERE kind='Attribute'").fetchone()[0],
                fid,
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM edges WHERE target=? AND kind='USES_FIELD'",
                    (fid,),
                ).fetchone()[0],
                0,
            )
            db.close()
            self.assertIn(
                ("base", "CommonModules/A/Ext/Module.bsl"), result["affected_files"]
            )

    def test_resume_signature_changes_with_payload_or_processor(self):
        from onec_mcp.incremental import delta_request
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write(root, "A.bsl", "a")
            active = {"build_id": "parent"}
            original = delta_request(active, {"base": root}, [("base", "deleted.xml")])
            self.assertEqual(
                json.loads(json.dumps(original)),
                delta_request(active, {"base": root}, [("base", "deleted.xml")]),
            )
            self.write(root, "A.bsl", "b")
            self.assertNotEqual(
                original,
                delta_request(active, {"base": root}, [("base", "deleted.xml")]),
            )
            self.write(root, "A.bsl", "a")
            with patch("onec_mcp.update.fingerprint", return_value="new-processor"):
                self.assertNotEqual(
                    original,
                    delta_request(active, {"base": root}, [("base", "deleted.xml")]),
                )

    def test_recovery_chooses_committed_graph_revision(self):
        from onec_mcp.incremental import recover_patch
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = {"build_id": "old"}
            new = {"build_id": "new"}
            with (
                patch("onec_mcp.update.STATE", root),
                patch("onec_mcp.update.POINTER", root / "current.json"),
            ):
                for revision, want in [("old", old), ("new", new)]:
                    (root / "publication.json").write_text(
                        json.dumps(
                            {"mode": "incremental", "old": old, "new": new, "tx": None}
                        ),
                        encoding="utf-8",
                    )
                    with patch("onec_mcp.neo4j.query", return_value=[{"id": revision}]):
                        recover_patch()
                    self.assertEqual(
                        json.loads((root / "current.json").read_text(encoding="utf-8")),
                        want,
                    )
                    self.assertFalse((root / "publication.json").exists())

    def test_extension_namespace_can_be_added_and_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            extension = root / "extension"
            self.write(
                extension,
                "Configuration.xml",
                f'<MetaDataObject xmlns="{MD_NS}"><Configuration uuid="ext"><Properties><Name>Extension</Name></Properties></Configuration></MetaDataObject>',
            )
            self.module(
                extension, "E", "e", "Процедура Дополнение() Экспорт\nКонецПроцедуры\n"
            )
            self.write(
                extension,
                "ConfigDumpInfo.xml",
                '<ConfigDumpInfo><Metadata name="Configuration.Extension" id="ext"/><Metadata name="CommonModule.E" id="e"/></ConfigDumpInfo>',
            )
            apply_graph_patch(graph, {"extension-test": extension})
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM nodes WHERE ns='extension-test' AND kind='BSLRoutine'"
                ).fetchone()[0],
                1,
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM edges WHERE kind='EXTENDS'"
                ).fetchone()[0],
                1,
            )
            removed = db.execute(
                "SELECT ns,path FROM inc_files WHERE ns='extension-test'"
            ).fetchall()
            db.close()
            apply_graph_patch(graph, {}, removed_files=removed)
            db = sqlite3.connect(graph / "staging.sqlite", uri=True)
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM nodes WHERE ns='extension-test'"
                ).fetchone()[0],
                0,
            )
            db.close()

    def test_empty_semantic_delta_still_advances_native_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            delta = root / "delta"
            self.write(
                delta,
                "ConfigDumpInfo.xml",
                '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg" configVersion="new"/><Metadata name="CommonModule.A" id="a"/><Metadata name="CommonModule.B" id="b"/></ConfigDumpInfo>',
            )
            result = apply_graph_patch(graph, {"base": delta})
            self.assertFalse(result["unchanged"])
            result = apply_graph_patch(graph, {"base": delta})
            self.assertTrue(result["unchanged"])
