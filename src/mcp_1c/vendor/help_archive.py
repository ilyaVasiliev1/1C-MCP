# Adapted from IElagin/mcp-1c-syntax-assistant, MIT; see NOTICE in this directory.
"""Чтение книги справки 1С: контейнер V8 и zip внутри него."""

import io
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

MAX_FILE_SIZE_MB = 256

NO_PAGE = 0x7FFFFFFF
FILE_HEADER_SIZE = 16
BLOCK_HEADER_SIZE = 31
ELEMENT_NAME_OFFSET = 20
ADDRESS_RECORD_SIZE = 12
CONTENT_ELEMENT = "FileStorage"


class HelpBookArchiveError(Exception):
    """Файл не является книгой справки 1С или испорчен."""


def _block_header(data: bytes, offset: int) -> Tuple[int, int, int]:
    """Размер данных, размер страницы и адрес следующей страницы."""
    header = data[offset : offset + BLOCK_HEADER_SIZE]
    if (
        len(header) < BLOCK_HEADER_SIZE
        or header[:2] != b"\r\n"
        or header[-2:] != b"\r\n"
    ):
        raise HelpBookArchiveError(f"Нет заголовка блока по смещению {offset}")
    try:
        return int(header[2:10], 16), int(header[11:19], 16), int(header[20:28], 16)
    except ValueError as error:
        raise HelpBookArchiveError(
            f"Нечитаемый заголовок блока по смещению {offset}"
        ) from error


def _page_limit(data: bytes) -> int:
    """Сколько страниц вообще помещается в файл — цепочка длиннее зациклена."""
    return len(data) // BLOCK_HEADER_SIZE + 1


def _read_block(data: bytes, offset: int) -> bytes:
    data_size, page_size, next_page = _block_header(data, offset)
    if data_size > len(data):
        raise HelpBookArchiveError(
            f"Блок по смещению {offset} объявляет {data_size} байт — больше файла "
            f"({len(data)})"
        )
    body = bytearray()
    start = offset + BLOCK_HEADER_SIZE
    pages_left = _page_limit(data)
    visited = {offset}
    while True:
        if page_size == 0:
            raise HelpBookArchiveError(
                f"Блок по смещению {offset} объявляет страницу нулевого размера"
            )
        body += data[start : start + min(page_size, data_size - len(body))]
        if len(body) >= data_size or next_page == NO_PAGE:
            break
        pages_left -= 1
        if pages_left <= 0:
            raise HelpBookArchiveError(
                f"Цепочка страниц блока по смещению {offset} не кончается"
            )
        if next_page in visited:
            raise HelpBookArchiveError("Cyclic page chain")
        visited.add(next_page)
        _, page_size, following = _block_header(data, next_page)
        start = next_page + BLOCK_HEADER_SIZE
        next_page = following
    if len(body) < data_size:
        raise HelpBookArchiveError(
            f"Блок по смещению {offset} обрывается: {len(body)} байт из {data_size}"
        )
    return bytes(body[:data_size])


def _element_name(header: bytes) -> str:
    raw = header[ELEMENT_NAME_OFFSET:].split(b"\x00\x00")[0]
    if len(raw) % 2:
        raw += b"\x00"
    return raw.decode("utf-16-le", "replace").rstrip("\x00")


def _elements(data: bytes) -> Dict[str, bytes]:
    table = _read_block(data, FILE_HEADER_SIZE)
    found: Dict[str, bytes] = {}
    if len(table) % ADDRESS_RECORD_SIZE:
        raise HelpBookArchiveError("Address table has trailing bytes")
    for position in range(
        0, len(table) - len(table) % ADDRESS_RECORD_SIZE, ADDRESS_RECORD_SIZE
    ):
        header_address, data_address, _ = struct.unpack_from("<III", table, position)
        if header_address == NO_PAGE:
            continue
        name = _element_name(_read_block(data, header_address))
        if name in found:
            raise HelpBookArchiveError("Duplicate container element name")
        found[name] = (
            b"" if data_address == NO_PAGE else _read_block(data, data_address)
        )
    return found


class HelpBookArchive:
    """Файлы книги справки 1С, читаемые по имени."""

    def __init__(self, path: Path):
        path = Path(path)
        size = path.stat().st_size
        if size > MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HelpBookArchiveError(
                f"Книга {path} больше допустимых {MAX_FILE_SIZE_MB} МБ: "
                f"{size / 1024 / 1024:.1f} МБ"
            )

        raw = path.read_bytes()
        if len(raw) < FILE_HEADER_SIZE + BLOCK_HEADER_SIZE:
            raise HelpBookArchiveError(f"Файл слишком мал для книги справки: {path}")

        elements = _elements(raw)
        self.elements_manifest = {
            name: len(content) for name, content in elements.items()
        }
        if CONTENT_ELEMENT not in elements:
            raise HelpBookArchiveError(
                f"В книге {path} нет элемента {CONTENT_ELEMENT}, "
                f"есть только {sorted(elements)}"
            )
        try:
            self._files = zipfile.ZipFile(io.BytesIO(elements[CONTENT_ELEMENT]))
        except zipfile.BadZipFile as error:
            raise HelpBookArchiveError(
                f"Содержимое книги {path} не читается: {error}"
            ) from error

    def names(self) -> List[str]:
        """Имена файлов книги, без каталогов."""
        return [item.filename for item in self._files.infolist() if not item.is_dir()]

    def read(self, name: str) -> bytes:
        """Содержимое одного файла книги."""
        return self._files.read(name)

    def close(self) -> None:
        self._files.close()

    def __enter__(self) -> "HelpBookArchive":
        return self

    def __exit__(self, *exception) -> None:
        self.close()
