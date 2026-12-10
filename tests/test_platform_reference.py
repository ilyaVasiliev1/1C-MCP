import io
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from onec_mcp.platform_reference import classify_entry, fragments, parse_page
from onec_mcp.vendor.help_archive import (
    HelpBookArchive,
    HelpBookArchiveError,
    _read_block,
)


def block(payload, size=None, next_page=0x7FFFFFFF, total=None):
    size = len(payload) if size is None else size
    total = len(payload) if total is None else total
    return b"\r\n%08x %08x %08x \r\n" % (total, size, next_page) + payload


class ArchiveTests(unittest.TestCase):
    def test_multipage_container_file_storage(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("topic.html", "<html><h1>Тема</h1><p>Описание</p></html>")
        content = stream.getvalue()
        name = b"\0" * 20 + "FileStorage".encode("utf-16-le") + b"\0\0"
        header_address = 16 + 31 + 12
        data_address = header_address + 31 + len(name)
        result = bytearray(
            b"\0" * 16
            + block(struct.pack("<III", header_address, data_address, 0x7FFFFFFF))
            + block(name)
        )
        for offset in range(0, len(content), 64):
            part = content[offset : offset + 64]
            next_page = (
                len(result) + 31 + 64 if offset + 64 < len(content) else 0x7FFFFFFF
            )
            result += block(part, size=64, next_page=next_page, total=len(content))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.hbk"
            path.write_bytes(result)
            with HelpBookArchive(path) as archive:
                self.assertEqual(archive.names(), ["topic.html"])
                self.assertIn("Описание", archive.read("topic.html").decode())

    def test_cycle_and_truncation_fail(self):
        with self.assertRaises(HelpBookArchiveError):
            _read_block(block(b"x", size=1, next_page=0, total=2), 0)
        with self.assertRaises(HelpBookArchiveError):
            _read_block(block(b"x", size=8, total=8), 0)


class CorpusTests(unittest.TestCase):
    def test_extensionless_document_and_templates(self):
        self.assertEqual(
            classify_entry("GROUPBY", b"\xef\xbb\xbf<html><body>x</body></html>"),
            "document",
        )
        self.assertEqual(
            classify_entry("nested/__categories__", b"metadata"), "service"
        )
        self.assertEqual(
            classify_entry("example.st", b"<html>x</html>"), "editor_template"
        )

    def test_chunks_cover_every_character_and_preserve_literals(self):
        text = ('Запрос.Текст = "a  b";\n' * 1000) + "Конец"
        intervals = list(fragments(text, 300, 40))
        covered = 0
        for start, end, value in intervals:
            self.assertLessEqual(start, covered)
            self.assertEqual(value, text[start:end])
            self.assertLessEqual(len(value), 300)
            covered = max(covered, end)
        self.assertEqual(covered, len(text))
        with self.assertRaises(ValueError):
            list(fragments(text, 10, 10))

    def test_method_card_unknown_requiredness_and_unmodified_code(self):
        page = """<html><body><h1 class="V8SH_pagetitle">Объект.Тест (Object.Test)</h1>
        <p class="V8SH_title">Объект (Object)</p><p class="V8SH_heading">Тест (Test)</p>
        <p class="V8SH_chapter">Синтаксис:</p>Тест(&lt;Value&gt;)
        <p class="V8SH_chapter">Параметры:</p><div class="V8SH_rubric"><p>&lt;Value&gt;</p></div>
        Тип: Строка.<p class="V8SH_chapter">Описание:</p>Описание.
        <p class="V8SH_chapter">Пример:</p><p class="V8SH_codesample">Объект.Тест("a  b");</p>
        </body></html>"""
        result = parse_page(
            ("shcntx", "objects/Test/methods/Test.html", page.encode(), "8.3.test")
        )
        self.assertEqual(
            result["topics"][0]["card"]["variants"][0]["parameters"][0]["required"],
            None,
        )
        self.assertIn('Объект.Тест("a  b");', result["full_text"])
        self.assertIn("<Value>", result["full_text"])

    def test_query_table_is_not_bsl_method(self):
        page = '<html><body><h1>РегистрНакопления.&lt;Имя&gt;.Обороты (AccumulationRegister.&lt;Name&gt;.Turnovers)</h1><p class="V8SH_chapter">Параметры</p>Начало</body></html>'
        result = parse_page(("shcntx", "tables/table1.html", page.encode(), "8.3.test"))
        self.assertEqual(result["topics"][0]["kind"], "query_table")
        self.assertEqual(result["topics"][0]["name_ru"], "Обороты")


if __name__ == "__main__":
    unittest.main()
