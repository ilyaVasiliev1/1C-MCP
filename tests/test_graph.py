import csv
from pathlib import Path
import sqlite3
import tempfile
import unittest

from mcp_1c.bsl_parser import parse_bsl
from mcp_1c.common import Facts, MD_NS, SKD_NS, digest
from mcp_1c.graph import GraphBuilder
from mcp_1c.graph_model import normalize_name
from mcp_1c.configuration_processing import run
from mcp_1c.resolver import CallResolver
from mcp_1c.normalize import formula_field_names


class ResolutionTests(unittest.TestCase):
    def test_formula_function_and_parameter_are_not_fields(self):
        self.assertEqual(
            formula_field_names('Сумма(Себестоимость) + &Сумма + "Сумма"'),
            {"себестоимость"},
        )

    def test_arity_ambiguity_scope_and_shadowing(self):
        resolver = CallResolver()

        def add(rid, module, owner, ns="base", name="Работа", args=0, local=None):
            resolver.add(
                rid,
                module,
                owner,
                ns,
                name,
                {"parameters": [{}] * args, "export": True, "local_names": local or []},
                "CommonModule",
            )

        add("caller", "m", "CommonModule.A", name="Начать")
        add("one", "m", "CommonModule.A", args=1)
        self.assertEqual(
            resolver.resolve("caller", "Работа", 1, normalize_name)[0], "one"
        )
        self.assertIsNone(resolver.resolve("caller", "Работа", 0, normalize_name)[0])
        add("duplicate", "m", "CommonModule.A", args=1)
        self.assertEqual(
            resolver.resolve("caller", "Работа", 1, normalize_name)[1], "ambiguous"
        )
        add("external", "n", "CommonModule.Remote")
        add("extension", "e", "CommonModule.Remote", ns="extension:x")
        self.assertEqual(
            resolver.resolve("caller", "Remote.Работа", 0, normalize_name)[0],
            "external",
        )
        add("shadow", "s", "CommonModule.C", name="Начать", local=["remote"])
        self.assertEqual(
            resolver.resolve("shadow", "Remote.Работа", 0, normalize_name)[1],
            "shadowed_receiver",
        )

    def test_routine_id_survives_insertion(self):
        path = "CommonModules/X/Ext/Module.bsl"

        def rid(text):
            data = text.encode()
            result = parse_bsl(data, Facts(path, digest(data), "base"))
            return next(
                r["id"]
                for r in result["records"]
                if r["kind"] == "BSLRoutine" and r["name"] == "Тест"
            )

        original = "Процедура Тест()\nКонецПроцедуры\n"
        self.assertEqual(
            rid(original), rid("Процедура Новая()\nКонецПроцедуры\n" + original)
        )

    def test_empty_and_nested_call_arguments(self):
        data = (
            b'Procedure Test()\nRemote.Run("x", Inner(1, 2));\nEmpty();\nEndProcedure\n'
        )
        result = parse_bsl(
            data, Facts("CommonModules/X/Ext/Module.bsl", digest(data), "base")
        )
        calls = {
            r["target_name"]: r["evidence"]["args_count"]
            for r in result["references"]
            if r["kind"] == "CALL_CANDIDATE"
        }
        self.assertEqual(calls, {"Remote.Run": 2, "Inner": 2, "Empty": 0})


class GraphTests(unittest.TestCase):
    def test_connected_graph_and_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            uuids = []

            def metadata(path, kind, name, uid, extra="", children=""):
                uuids.append(uid)
                data = f'<MetaDataObject xmlns="{MD_NS}"><{kind} uuid="{uid}"><Properties><Name>{name}</Name>{extra}</Properties><ChildObjects>{children}</ChildObjects></{kind}></MetaDataObject>'
                write(path, data)

            def write(path, data):
                p = source / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(data, encoding="utf-8")

            metadata(
                "Configuration.xml",
                "Configuration",
                "Fixture",
                "config",
                children="<Report>Продажи</Report><AccumulationRegister>Продажи</AccumulationRegister><CommonModule>Remote</CommonModule>",
            )
            metadata(
                "AccumulationRegisters/Продажи.xml",
                "AccumulationRegister",
                "Продажи",
                "reg",
                children='<Resource uuid="amount"><Properties><Name>Сумма</Name></Properties></Resource><Resource uuid="cost"><Properties><Name>Себестоимость</Name></Properties></Resource>',
            )
            uuids.extend(["amount", "cost"])
            metadata(
                "Reports/Продажи.xml",
                "Report",
                "Продажи",
                "report",
                children="<Template>Основная</Template>",
            )
            metadata(
                "Reports/Продажи/Templates/Основная.xml",
                "Template",
                "Основная",
                "template",
            )
            write(
                "Reports/Продажи/Templates/Основная/Ext/Template.xml",
                f'''<DataCompositionSchema xmlns="{SKD_NS}"><dataSet><name>Данные</name>
            <field><dataPath>Сумма</dataPath></field><field><dataPath>Себестоимость</dataPath></field>
            <query>ВЫБРАТЬ П.СуммаОборот, П.СебестоимостьОборот ИЗ РегистрНакопления.Продажи.Обороты() КАК П</query></dataSet>
            <totalField><dataPath>Прибыль</dataPath><expression>Сумма(Сумма) - Сумма(Себестоимость)</expression></totalField></DataCompositionSchema>''',
            )
            metadata("CommonModules/Remote.xml", "CommonModule", "Remote", "common")
            write(
                "CommonModules/Remote/Ext/Module.bsl",
                'Процедура Работа() Экспорт\nКонецПроцедуры\nПроцедура Начать()\n Работа();\n Сообщить("Проверка");\nКонецПроцедуры\n',
            )
            write(
                "ConfigDumpInfo.xml",
                "<ConfigDumpInfo>"
                + "".join(f'<Metadata name="x" id="{u}"/>' for u in uuids)
                + "</ConfigDumpInfo>",
            )
            parsed = root / "parsed"
            self.assertTrue(run(source, parsed, "parse", 1, "base")["success"])
            output = root / "graph"
            report = GraphBuilder([parsed], output, "fixture").run()
            self.assertTrue(report["success"])
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["normalization"]["typed_edges"], 0)
            self.assertEqual(
                report["normalization"]["formula_function_matches_removed"], 0
            )
            self.assertEqual(report["relationship_types"]["READS_FROM"], 1)
            self.assertEqual(report["relationship_types"]["USES_FIELD"], 2)
            self.assertEqual(report["relationship_types"]["CALLS"], 1)
            db = sqlite3.connect(output / "staging.sqlite", uri=True)
            edges = db.execute(
                "SELECT a.name,e.kind,b.name FROM edges e JOIN nodes a ON a.id=e.source JOIN nodes b ON b.id=e.target WHERE e.kind='DECLARES'"
            ).fetchall()
            self.assertIn(("Module", "DECLARES", "Работа"), edges)
            analysis = db.execute(
                "SELECT a.calls,a.status FROM analysis a JOIN nodes n ON n.id=a.node_id WHERE n.kind='BSLRoutine' AND n.name='Начать'"
            ).fetchone()
            self.assertEqual(analysis, (1, "partial"))
            with (output / "csv/nodes.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                rows = list(csv.DictReader(stream))
            routine = next(
                r
                for r in rows
                if r["kind:string"] == "BSLRoutine" and r["name:string"] == "Начать"
            )
            self.assertIn("Работа();", routine["text:string"])
            self.assertEqual(len(rows), report["nodes"])
            db.close()
            extended = root / "parsed-extension"
            self.assertTrue(
                run(source, extended, "parse", 1, "extension:test")["success"]
            )
            ext_output = root / "graph-extension"
            ext_report = GraphBuilder([parsed, extended], ext_output, "fixture").run()
            self.assertEqual(ext_report["relationship_types"]["CALLS"], 2)
            self.assertEqual(ext_report["analysis"]["unmapped_sources"], 0)


if __name__ == "__main__":
    unittest.main()
