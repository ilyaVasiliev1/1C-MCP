import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree as ET

from mcp_1c.bsl_parser import parse_bsl
from mcp_1c.common import Facts, MD_NS, SKD_NS, FORM_NS, digest
from mcp_1c.configuration_processing import classify, process_file, run, verify_one
from mcp_1c.xml_parser import parse_xml


def facts(data, path):
    return Facts(path, digest(data), "base")


class ParserTests(unittest.TestCase):
    def test_metadata_types_and_nested_fields(self):
        data = f'''<MetaDataObject xmlns="{MD_NS}" xmlns:v="urn:types">
        <Catalog uuid="owner"><Properties><Name>Товары</Name></Properties><ChildObjects>
        <Attribute uuid="attr"><Properties><Name>Поставщик</Name><Type><v:Type>cfg:CatalogRef.Контрагенты</v:Type></Type></Properties></Attribute>
        <TabularSection uuid="table"><Properties><Name>Цены</Name></Properties><ChildObjects>
        <Attribute uuid="price"><Properties><Name>Цена</Name><Type><v:Type>xs:decimal</v:Type></Type></Properties></Attribute>
        </ChildObjects></TabularSection></ChildObjects></Catalog></MetaDataObject>'''.encode()
        result = parse_xml(
            ET.fromstring(data), facts(data, "Catalogs/Товары.xml"), "metadata"
        )
        self.assertEqual(len(result["records"]), 4)
        self.assertEqual(len(result["links"]), 3)
        self.assertEqual(
            result["references"][0]["target_name"], "cfg:CatalogRef.Контрагенты"
        )
        self.assertTrue(
            any(
                r["properties"]["full_name"]
                == "Catalog.Товары.TabularSection.Цены.Attribute.Цена"
                for r in result["records"]
            )
        )

    def test_skd_query_formula_and_settings_preserved(self):
        data = f'''<DataCompositionSchema xmlns="{SKD_NS}">
        <dataSource><name>Источник</name><dataSourceType>Local</dataSourceType></dataSource>
        <dataSet><name>Данные</name><dataSource>Источник</dataSource>
        <query>ВЫБРАТЬ Сумма ИЗ РегистрНакопления.Продажи.Обороты(&amp;Начало, &amp;Конец)</query>
        <field><dataPath>Сумма</dataPath></field></dataSet>
        <totalField><dataPath>Прибыль</dataPath><expression>Сумма(Выручка)-Сумма(Затраты)</expression></totalField>
        <parameter><name>Начало</name></parameter><settingsVariant><name>Основной</name><settings><filter>Сумма &gt; 0</filter></settings></settingsVariant>
        </DataCompositionSchema>'''.encode()
        root = ET.fromstring(data)
        self.assertEqual(classify("Reports/X/Ext/Template.xml", root)[0], "skd")
        result = parse_xml(
            root, facts(data, "Reports/X/Templates/T/Ext/Template.xml"), "skd"
        )
        self.assertEqual(sum(r["kind"] == "DataSource" for r in result["records"]), 1)
        dataset = next(r for r in result["records"] if r["kind"] == "Dataset")
        self.assertEqual(dataset["properties"]["dataSource"], "Источник")
        formula = next(r for r in result["records"] if r["kind"] == "Aggregate")
        self.assertEqual(
            formula["properties"]["expression"], "Сумма(Выручка)-Сумма(Затраты)"
        )
        self.assertTrue(
            any(
                r["target_name"] == "РегистрНакопления.Продажи"
                for r in result["references"]
            )
        )
        self.assertIn("Сумма > 0", json.dumps(result, ensure_ascii=False))

    def test_bsl_strings_comments_module_scope_and_query(self):
        source = """Перем Состояние;
ВнешнийМодуль.Запуск();
// Процедура Фальшивая()
Процедура Тест(Знач Параметр = "a,b") Экспорт
    Текст = "Функция Фальшивая() КонецФункции";
    // НеВызывать();
    Модуль.Посчитать(Параметр);
    Запрос.Текст = "ВЫБРАТЬ
        | Сумма
        | ИЗ РегистрНакопления.Продажи.Обороты()";
КонецПроцедуры
ПоследнийВызов();
"""
        data = source.encode()
        result = parse_bsl(data, facts(data, "CommonModules/Тест/Ext/Module.bsl"))
        routines = [r for r in result["records"] if r["kind"] == "BSLRoutine"]
        self.assertEqual([r["name"] for r in routines], ["Тест"])
        self.assertEqual(routines[0]["properties"]["parameters"][0]["name"], "Параметр")
        calls = [
            r["target_name"]
            for r in result["references"]
            if r["kind"] == "CALL_CANDIDATE"
        ]
        self.assertEqual(
            calls, ["ВнешнийМодуль.Запуск", "Модуль.Посчитать", "ПоследнийВызов"]
        )
        self.assertTrue(any(r["kind"] == "QueryLiteral" for r in result["records"]))
        module = next(r for r in result["records"] if r["kind"] == "BSLModule")
        self.assertEqual(module["properties"]["text"], source)
        self.assertTrue(
            any(
                r["target_name"] == "РегистрНакопления.Продажи"
                for r in result["references"]
            )
        )

    def test_bsl_same_declarations_in_conditional_branches(self):
        source = """#Если Сервер Тогда
Процедура Тест()
    Первый();
КонецПроцедуры
#Иначе
Процедура Тест()
    Второй();
КонецПроцедуры
#КонецЕсли
"""
        data = source.encode()
        result = parse_bsl(data, facts(data, "CommonModules/Тест/Ext/Module.bsl"))
        routines = [r for r in result["records"] if r["kind"] == "BSLRoutine"]
        self.assertEqual(len({r["id"] for r in routines}), 2)
        self.assertIn("Первый();", routines[0]["properties"]["text"])
        self.assertNotIn("Второй();", routines[0]["properties"]["text"])
        self.assertIn("Второй();", routines[1]["properties"]["text"])
        call_sources = [
            r["source"] for r in result["references"] if r["kind"] == "CALL_CANDIDATE"
        ]
        self.assertEqual(call_sources, [r["id"] for r in routines])

    def test_form_handlers_without_decorative_controls(self):
        data = f'''<Form xmlns="{FORM_NS}"><ChildItems><Button name="Кнопка"><Width>10</Width>
        <Events><Event name="OnClick">Нажатие</Event></Events><DataPath>Объект.Сумма</DataPath></Button></ChildItems>
        <Attributes><Attribute name="Объект" id="1"/></Attributes><Commands><Command name="Пуск" id="1"><Action>Выполнить</Action></Command></Commands></Form>'''.encode()
        result = parse_xml(
            ET.fromstring(data),
            facts(data, "Documents/X/Forms/Main/Ext/Form.xml"),
            "form",
        )
        self.assertEqual(
            [r["kind"] for r in result["records"]],
            ["FormContent", "FormAttribute", "FormCommand"],
        )
        self.assertEqual(sum(r["kind"] == "HANDLER" for r in result["references"]), 2)
        self.assertEqual(len({r["id"] for r in result["records"]}), 3)

    def test_templates_not_assumed_to_be_skd(self):
        self.assertEqual(
            classify(
                "Reports/X/Ext/Template.xml", ET.fromstring("<SpreadsheetDocument/>")
            )[1],
            "unsupported",
        )
        self.assertEqual(
            classify("Roles/X/Ext/Rights.xml", ET.fromstring("<Rights/>"))[2],
            "permissions_deferred",
        )

    def test_bsl_manager_access_and_query_false_positive(self):
        data = '''Функция Тест()
    Запись = РегистрыСведений.Цены.СоздатьНаборЗаписей();
    Текст = "РегистрыСведений.НеИсточник";
    Запрос.Текст = "ВЫБРАТЬ Номенклатура ИЗ Справочник.Номенклатура ГДЕ Код = ""Документ.Фальшивый""";
    Возврат Запись;
КонецФункции
'''.encode()
        result = parse_bsl(data, facts(data, "CommonModules/X/Ext/Module.bsl"))
        accesses = [
            r["target_name"]
            for r in result["references"]
            if r["kind"] == "DATA_ACCESS_CANDIDATE"
        ]
        self.assertEqual(accesses, ["РегистрыСведений.Цены"])
        query_refs = [
            r["target_name"]
            for r in result["references"]
            if r["kind"] == "DATA_SOURCE_CANDIDATE"
        ]
        self.assertEqual(query_refs, ["Справочник.Номенклатура"])

    def test_utf16_bsl_and_xml_entity_rejection(self):
        text = "Procedure Test(Val Argument) Export\n    Return;\nEndProcedure\n"
        data = text.encode("utf-16")
        result = parse_bsl(data, facts(data, "CommonModules/X/Ext/Module.bsl"))
        routine = next(r for r in result["records"] if r["kind"] == "BSLRoutine")
        self.assertEqual(routine["properties"]["parameters"][0]["name"], "Argument")
        self.assertEqual(routine["properties"]["text"], text.strip())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "attack.xml").write_text(
                '<!DOCTYPE doc [<!ENTITY x "value">]><doc>&x;</doc>', encoding="utf-8"
            )
            row = process_file((tmp, "attack.xml", str(root / "out"), "base", True))
            self.assertEqual(row["status"], "error")
            self.assertEqual(row["error_stage"], "xml_read")

    def test_manifest_hashes_unknown_malformed_and_source_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.mkdir()
            (src / "Configuration.xml").write_text(
                f'<MetaDataObject xmlns="{MD_NS}"><Configuration uuid="c"><Properties><Name>Test</Name></Properties></Configuration></MetaDataObject>',
                encoding="utf-8",
            )
            (src / "unknown.bin").write_bytes(b"binary")
            (src / "bad.xml").write_text("<bad>", encoding="utf-8")
            out = root / "output"
            report = run(src, out, "parse", 1, "base")
            self.assertFalse(report["success"])
            self.assertEqual(
                report["statuses"], {"parsed": 1, "error": 1, "unsupported": 1}
            )
            rows = [
                json.loads(line)
                for line in (out / "manifest.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            row = next(r for r in rows if r["path"] == "Configuration.xml")
            self.assertEqual(
                row["sha256"],
                hashlib.sha256((src / row["path"]).read_bytes()).hexdigest(),
            )
            # Verification catches a byte change even when its timestamp is restored.
            before = (src / row["path"]).stat()
            (src / row["path"]).write_bytes(b"changed")
            import os

            os.utime(src / row["path"], ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(verify_one((str(src), row)), row["path"])
            with self.assertRaises(ValueError):
                run(src, src / "output", "parse", 1, "base")

    def test_namespace_isolates_borrowed_uuid(self):
        data = f'<MetaDataObject xmlns="{MD_NS}"><Catalog uuid="same"><Properties><Name>Товары</Name></Properties></Catalog></MetaDataObject>'.encode()
        a = parse_xml(
            ET.fromstring(data),
            Facts("Catalogs/X.xml", digest(data), "base"),
            "metadata",
        )
        b = parse_xml(
            ET.fromstring(data),
            Facts("Catalogs/X.xml", digest(data), "extension:custom"),
            "metadata",
        )
        self.assertNotEqual(a["records"][0]["id"], b["records"][0]["id"])


if __name__ == "__main__":
    unittest.main()
