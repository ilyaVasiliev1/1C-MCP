# Adapted from IElagin/mcp-1c-syntax-assistant, MIT; see NOTICE in this directory.
import re
from typing import Optional, Tuple

_NAME_RU_EN_RE = re.compile(r"^(?P<ru>.+?)\s+\((?P<en>(?=[^)]*[A-Za-z])[^()Ѐ-ӿ]+)\)$")


def split_name_ru_en(name: Optional[str]) -> Tuple[str, Optional[str]]:
    """Раскладывает "Добавить (Add)" на русскую и английскую части.

    Имя без английской части возвращается как есть — так устроены разделы
    вида "ОбъектМетаданных: Измерение".
    """
    stripped = (name or "").strip()
    if not stripped:
        return "", None

    match = _NAME_RU_EN_RE.match(stripped)
    if match:
        return match.group("ru").strip(), match.group("en").strip()
    return stripped, None
