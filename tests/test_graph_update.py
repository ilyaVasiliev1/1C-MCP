import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

from mcp_1c.common import MD_NS
from mcp_1c.configuration_processing import run
from mcp_1c.graph import GraphBuilder
from mcp_1c.graph_update import initialize, apply_graph_patch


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
            self.write(delta, "unsupported.bin", "opaque payload")
            self.write(source, "unsupported.bin", "opaque payload")
            apply_graph_patch(graph, {"base": delta})
            run(source, root / "oracle-parsed", "parse", 1, "base")
            GraphBuilder(
                [root / "oracle-parsed"], root / "oracle-graph", "fixture"
            ).run()
            self.assertEqual(self.semantic(graph), self.semantic(root / "oracle-graph"))

            # Source provenance must match too; previous semantic checks skipped it.
            def sources(directory):
                with sqlite3.connect(directory / "staging.sqlite") as db:
                    return {
                        logical: json.loads(props)
                        for logical, props in db.execute(
                            "SELECT logical_id,props FROM nodes WHERE kind='SourceFile'"
                        )
                    }

            self.assertEqual(sources(graph), sources(root / "oracle-graph"))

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
        from mcp_1c.common import SKD_NS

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


class GraphDeltaSafetyTests(unittest.TestCase):
    setup_source = IncrementalGraphTests.setup_source
    module = IncrementalGraphTests.module
    write = staticmethod(IncrementalGraphTests.write)
    calls = staticmethod(IncrementalGraphTests.calls)
    semantic = staticmethod(IncrementalGraphTests.semantic)

    def test_preview_produces_patch_without_mutating_nodes_or_source_registry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            before = self.semantic(graph)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Другая() Экспорт\nКонецПроцедуры\n",
            )
            result = apply_graph_patch(graph, {"base": delta}, commit=False)
            self.assertTrue(result["patch"]["nodes_after"])
            self.assertEqual(self.semantic(graph), before)
            self.assertEqual(self.calls(graph), {("Начать", "Работа")})

    def test_callback_failure_rolls_back_the_entire_local_patch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            before = self.semantic(graph)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Другая() Экспорт\nКонецПроцедуры\n",
            )

            def fail(*a):
                raise RuntimeError("publication rejected")

            with self.assertRaises(RuntimeError):
                apply_graph_patch(graph, {"base": delta}, before_commit=fail)
            self.assertEqual(self.semantic(graph), before)

    def test_malformed_second_file_rolls_back_first_file_and_registry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            before = self.semantic(graph)
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/B/Ext/Module.bsl",
                "Процедура Другая() Экспорт\nКонецПроцедуры\n",
            )
            self.write(delta, "invalid.xml", "<broken>")
            with self.assertRaises(Exception):
                apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.semantic(graph), before)
            # A subsequent update can proceed, proving the failed connection was closed.
            (delta / "invalid.xml").unlink()
            apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.calls(graph), set())

    def test_initialize_existing_graph_in_place_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, graph = self.setup_source(root)
            before = self.semantic(graph)
            result = initialize(
                {
                    "graph": str(graph),
                    "parsed": {"base": str(root / "parsed")},
                    "project": "fixture",
                }
            )
            self.assertTrue(result["unchanged"])
            self.assertEqual(self.semantic(graph), before)

    def test_changed_property_without_payload_is_not_treated_as_deletion(self):
        import gzip
        from mcp_1c.graph_update import version_files
        from mcp_1c.common import Facts, digest
        from mcp_1c.xml_parser import parse_xml
        from xml.etree import ElementTree as ET

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, graph = self.setup_source(root)
            original = '<ConfigDumpInfo><Metadata name="Configuration.Fixture" id="cfg"/><Metadata name="CommonModule.A" id="a"/><Metadata name="CommonModule.B" id="b"><Metadata name="CommonModule.B.Module" id="b.0" configVersion="v1"/></Metadata></ConfigDumpInfo>'
            data = original.encode()
            facts = parse_xml(
                ET.fromstring(data),
                Facts("ConfigDumpInfo.xml", digest(data), "base"),
                "dumpinfo",
            )
            db = sqlite3.connect(graph / "staging.sqlite")
            db.execute(
                "UPDATE inc_files SET data=? WHERE category='dumpinfo'",
                (gzip.compress(json.dumps(facts).encode()),),
            )
            version_files(db)
            db.commit()
            db.close()
            before = self.semantic(graph)
            delta = root / "delta"
            self.write(delta, "ConfigDumpInfo.xml", original.replace("v1", "v2"))
            with self.assertRaisesRegex(ValueError, "missing from delta"):
                apply_graph_patch(graph, {"base": delta})
            self.assertEqual(self.semantic(graph), before)

    def test_base_signature_change_rechecks_extension_callers(self):
        from test_graph_correctness import fixture

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = fixture(
                root, "base", {"Remote": "Procedure Work() Export\nEndProcedure\n"}
            )
            ext = fixture(
                root,
                "extension:one",
                {"Caller": "Procedure Run()\nRemote.Work();\nEndProcedure\n"},
            )
            full = root / "full"
            GraphBuilder([base, ext], full, "fixture").run()
            initialize(
                {
                    "graph": str(full),
                    "parsed": {"base": str(base), "extension:one": str(ext)},
                    "project": "fixture",
                }
            )
            self.assertIn(("Run", "Work"), self.calls(full))
            delta = root / "delta"
            self.write(
                delta,
                "CommonModules/Remote/Ext/Module.bsl",
                "Procedure Work(Required) Export\nEndProcedure\n",
            )
            result = apply_graph_patch(full, {"base": delta})
            self.assertIn(
                ("extension:one", "CommonModules/Caller/Ext/Module.bsl"),
                result["affected_files"],
            )
            self.assertNotIn(("Run", "Work"), self.calls(full))
