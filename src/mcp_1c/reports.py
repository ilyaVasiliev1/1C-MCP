"""Native UNF report variants. Only the packaged BSL is executed."""

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

from mcp.server.fastmcp import Context
from mcp.types import ToolAnnotations
from pydantic import Field

SCRIPT = (
    (Path(__file__).parent / "assets/report.bsl").read_text(encoding="utf-8").strip()
)
CATALOG = """ВЫБРАТЬ ПЕРВЫЕ 51 Р.Ссылка КАК Вариант, Р.Отчет.ПолноеИмя КАК Имя,
 Р.Наименование КАК Название, Р.КлючВарианта КАК Ключ
 ИЗ Справочник.ВариантыОтчетов КАК Р
 ГДЕ НЕ Р.ПометкаУдаления И НЕ Р.Пользовательский
 И Р.Отчет ССЫЛКА Справочник.ИдентификаторыОбъектовМетаданных
 И Р.Отчет.ПолноеИмя ПОДОБНО "Отчет.%"
 И (Р.Отчет.ПолноеИмя ПОДОБНО &Поиск СПЕЦСИМВОЛ "~"
 ИЛИ Р.Наименование ПОДОБНО &Поиск СПЕЦСИМВОЛ "~"
 ИЛИ Р.КлючВарианта ПОДОБНО &Поиск СПЕЦСИМВОЛ "~")
 УПОРЯДОЧИТЬ ПО Р.Отчет.ПолноеИмя, Р.КлючВарианта, Р.Ссылка"""
OPS = {
    "eq": "Равно",
    "ne": "НеРавно",
    "gt": "Больше",
    "ge": "БольшеИлиРавно",
    "lt": "Меньше",
    "le": "МеньшеИлиРавно",
    "in": "ВСписке",
    "not_in": "НеВСписке",
    "contains": "Содержит",
    "not_contains": "НеСодержит",
    "hierarchy": "ВИерархии",
    "not_hierarchy": "НеВИерархии",
    "in_hierarchy": "ВСпискеПоИерархии",
    "not_in_hierarchy": "НеВСпискеПоИерархии",
    "starts": "НачинаетсяС",
}
MULTI = {"in", "not_in", "in_hierarchy", "not_in_hierarchy"}


def invalid(message):
    return {
        "ok": False,
        "status": "failed",
        "error": {"code": "REPORT_SETTINGS", "message": message},
    }


def scalar(v):
    if type(v) in (bool, int, float) and math.isfinite(v):
        return v
    if isinstance(v, str) and len(v) <= 500:
        return v
    if isinstance(v, dict):
        if v.get("type") == "date" and set(v) == {"type", "value"}:
            raw = v["value"]
            if not isinstance(raw, str) or not re.fullmatch(
                r"\d{4}-\d\d-\d\d(T\d\d:\d\d:\d\d)?", raw
            ):
                raise ValueError("Ожидается дата YYYY-MM-DD или YYYY-MM-DDTHH:MM:SS")
            return {"type": "date", "value": datetime.fromisoformat(raw).isoformat()}
        if (
            v.get("type") == "reference"
            and set(v) <= {"type", "metadata", "uuid", "presentation"}
            and re.fullmatch(
                r"(Справочник|Документ)\.[^\W\d]\w*", str(v.get("metadata"))
            )
        ):
            return {
                "type": "reference",
                "metadata": v["metadata"],
                "uuid": str(UUID(str(v.get("uuid")))),
            }
    raise ValueError("Недопустимый тип значения отчёта")


def changes(settings):
    result = []
    if len(settings) > 80:
        raise ValueError("Слишком много настроек")
    for key, raw in settings.items():
        kind = key.split(":", 1)[0]
        if not 1 <= len(key) <= 256 or kind not in {
            "filter",
            "param",
            "option",
            "group",
            "column",
        }:
            raise ValueError("Укажите id из get_report_settings")
        item = {"id": key, "enabled": True}
        if kind in {"column", "group"}:
            if type(raw) is not bool:
                raise ValueError("Видимость задаётся true или false")
            item["enabled"] = raw
        elif raw is None:
            item["enabled"] = False
        elif kind == "param" and isinstance(raw, dict) and set(raw) == {"start", "end"}:
            for field, target in (("start", "value"), ("end", "end")):
                item[target] = scalar({"type": "date", "value": raw[field]})
            if item["value"]["value"][:10] > item["end"]["value"][:10]:
                raise ValueError("Период задан в обратном порядке")
        else:
            if kind == "filter":
                op = "eq"
                if isinstance(raw, dict) and set(raw) == {"op", "value"}:
                    op, raw = raw["op"], raw["value"]
                if not isinstance(op, str) or op not in OPS:
                    raise ValueError("Неизвестный вид сравнения")
                item["op"] = OPS[op]
                if op in MULTI:
                    if not isinstance(raw, list) or not 1 <= len(raw) <= 100:
                        raise ValueError("Нужен непустой список до 100 значений")
                    item["value"] = [scalar(x) for x in raw]
            if "value" not in item:
                item["value"] = scalar(raw)
        result.append(item)
    return result


def conditions(where):
    result = []
    for group, rule in enumerate(where or [], 1):
        block = rule if isinstance(rule, list) else [rule]
        if not block:
            raise ValueError("Пустая группа условий")
        for spec in block:
            if (
                not isinstance(spec, dict)
                or set(spec) != {"field", "op", "value"}
                or spec.get("value") is None
            ):
                raise ValueError("Условие требует field, op, value")
            name = spec["field"]
            if not isinstance(name, str) or not name or len(result) >= 50:
                raise ValueError("Проверьте поля и лимит 50 условий")
            item = changes(
                {"filter:" + name: {"op": spec["op"], "value": spec["value"]}}
            )[0]
            result.append(
                {
                    "field": name,
                    "group": group if len(block) > 1 else 0,
                    "op": item["op"],
                    "value": item["value"],
                }
            )
    return result


async def report(
    backend,
    variant_id,
    options=None,
    order=None,
    offset=0,
    limit=20,
    column=0,
    width=12,
    where=None,
    fields=None,
    group_by=None,
):
    try:
        ref = scalar(
            {
                "type": "reference",
                "metadata": "Справочник.ВариантыОтчетов",
                "uuid": variant_id,
            }
        )
        for items, prefix in ((fields, "column:"), (group_by, "group:")):
            if items and (
                len(items) > 50
                or len(set(items)) != len(items)
                or any(k.startswith(prefix) for k in options or {})
            ):
                raise ValueError(
                    "Выберите либо конкретные поля, либо изменение настроек варианта"
                )
        sort = []
        for field in order or []:
            if (
                not re.fullmatch(r"-?[^\W\d]\w*(\.[^\W\d]\w*)*", field)
                or len(field) > 180
                or len(sort) >= 10
            ):
                raise ValueError("Проверьте поля сортировки")
            sort.append(
                {"field": field.removeprefix("-"), "desc": field.startswith("-")}
            )
        if not (1 <= width <= 50 and 1 <= limit <= 100 and offset >= 0 and column >= 0):
            raise ValueError("Проверьте границы вывода")
        limit = min(limit, 1000 // width)
        params = {
            "Вариант": ref,
            "Условия": conditions(where),
            "Поля": fields or [],
            "Группы": group_by or [],
            "Запуск": options is not None,
            "Изменения": changes(options or {}),
            "Сортировка": sort,
            "Смещение": offset,
            "Лимит": limit,
            "Колонка": column,
            "Ширина": width,
        }
    except (ValueError, OverflowError) as exc:
        return invalid(str(exc))
    response = await backend.call(
        "execute_1c", SCRIPT, params, "report:" + str(uuid4())
    )
    if not response.get("ok"):
        return response
    data = response.get("result")
    if (
        not isinstance(data, dict)
        or ("rows" if options is not None else "settings") not in data
    ):
        return invalid("Не получен результат штатного отчёта")
    result = {
        "ok": True,
        "variant_id": ref["uuid"],
        "elapsed_ms": response.get("elapsed_ms"),
        **data,
    }
    if options is not None:
        result.update(
            offset=offset,
            limit=limit,
            width_limit=width,
            column=column,
            requested=options,
            where=where or [],
            fields=fields or [],
            group_by=group_by or [],
            order=order or [],
            truncated=bool(
                offset
                or column
                or offset + limit < data["height"]
                or column + width < data["width"]
                or data["cells_clipped"]
            ),
        )
    return result


def register(server):
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True)

    @server.tool(annotations=read, structured_output=True)
    async def list_reports(
        ctx: Context, search: Annotated[str, Field(max_length=100)] = ""
    ) -> dict[str, Any]:
        """Типовые варианты 1С по части имени или названию. Для простого остатка или случайной позиции используй запрос. Не выбирай склад за сотрудника."""
        pattern = "%" + re.sub(r"([~%_\[\]])", r"~\1", search.strip()) + "%"
        data = await ctx.request_context.lifespan_context.call(
            "execute_1c_query", CATALOG, {"Поиск": pattern}
        )
        if not data.get("ok"):
            return data
        rows = data["rows"]
        return {
            "ok": True,
            "items": [
                {
                    "variant_id": r["Вариант"]["uuid"],
                    "report": r["Имя"],
                    "name": r["Название"],
                    "key": r["Ключ"],
                }
                for r in rows[:50]
            ],
            "truncated": bool(data.get("truncated") or len(rows) > 50),
        }

    @server.tool(annotations=read, structured_output=True)
    async def get_report_settings(variant_id: str, ctx: Context) -> dict[str, Any]:
        """Доступные настройки штатного варианта по UUID из list_reports. Уточни неоднозначные варианты, периоды и отборы до запуска."""
        return await report(ctx.request_context.lifespan_context, variant_id)

    @server.tool(annotations=read, structured_output=True)
    async def run_report(
        variant_id: str,
        settings: dict[str, Any],
        ctx: Context,
        order: list[str] | None = None,
        offset: Annotated[int, Field(ge=0, le=1000000)] = 0,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
        column: Annotated[int, Field(ge=0, le=10000)] = 0,
        width: Annotated[int, Field(ge=1, le=50)] = 12,
        where: list[dict[str, Any] | list[dict[str, Any]]] | None = None,
        fields: list[str] | None = None,
        group_by: list[str] | None = None,
    ) -> dict[str, Any]:
        """Сформировать штатный отчёт 1С без сохранения настроек. settings: id из get_report_settings → значение; {} для стандартных. Период {start,end} YYYY-MM-DD; дата и ссылка по контракту MCP. Фильтр {op,value} (eq,ne,gt,ge,lt,le,in,not_in,contains,hierarchy), null отключает. column/group: bool. fields и group_by: колонки и уровни из select_fields. order: поля, минус для убывания. where: массив условий {field,op,value} из filter_fields через И, вложенный список через ИЛИ. Ссылки только по точному UUID. Страница автоматически ограничивается 1000 ячеек, смещения от нуля. Каждый вызов формирует заново. Не суммируй подытоги и не выдавай фрагмент за весь отчёт."""
        return await report(
            ctx.request_context.lifespan_context,
            variant_id,
            settings,
            order,
            offset,
            limit,
            column,
            width,
            where,
            fields,
            group_by,
        )
