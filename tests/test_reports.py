import unittest
from unittest.mock import AsyncMock
from uuid import uuid4

from mcp_1c.reports import SCRIPT, changes, conditions, report


class ReportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ref = str(uuid4())
        self.backend = AsyncMock()
        self.backend.call.return_value = {
            "ok": True,
            "result": {
                "rows": [["Итого", "12"]],
                "height": 1,
                "width": 2,
                "cells_clipped": False,
            },
        }

    async def test_range_and_literal_filters_do_not_change_bsl(self):
        value = '"; Записать(); //'
        d = await report(
            self.backend,
            self.ref,
            {
                "param:Период": {"start": "2026-09-01", "end": "2026-09-30"},
                "filter:Товар": value,
                "column:1:Сумма": False,
            },
            order=["-Сумма"],
        )
        self.assertFalse(d["truncated"])
        op, src, p, key = self.backend.call.await_args.args
        self.assertEqual(op, "execute_1c")
        self.assertEqual(src, SCRIPT)
        self.assertNotIn(value, src)
        self.assertEqual(p["Изменения"][1]["value"], value)
        self.assertEqual(p["Изменения"][0]["end"]["value"], "2026-09-30T00:00:00")
        self.assertTrue(p["Сортировка"][0]["desc"])
        self.assertTrue(key.startswith("report:"))

    async def test_no_retry_or_fallback(self):
        for state in ("unknown", "failed", "rejected"):
            self.backend.call.reset_mock()
            self.backend.call.return_value = {"ok": False, "status": state}
            self.assertEqual(
                (await report(self.backend, self.ref, {}))["status"], state
            )
            self.backend.call.assert_awaited_once()

    async def test_invalid_settings_rejected_before_io(self):
        for s in [
            {"param:Период": {"start": "2026-02-31", "end": "2026-03-01"}},
            {"param:Период": {"start": "2026-02-01", "end": "2026-01-01"}},
            {"filter:Товар": {"op": "in", "value": []}},
            {"column:1:Товар": 1},
            {"filter:Товар": {"op": "execute", "value": "1"}},
            {"code": "Попытка"},
        ]:
            self.assertFalse((await report(self.backend, self.ref, s))["ok"])
        for kw in [
            {"limit": 100, "width": 51},
            {"order": ["a;"]},
            {"where": [[]]},
            {"group_by": ["a", "a"]},
        ]:
            self.assertFalse((await report(self.backend, self.ref, {}, **kw))["ok"])
        self.backend.call.assert_not_awaited()

    def test_grouped_filters(self):
        r = {"field": "Количество", "op": "gt", "value": 10}
        self.assertEqual([x["group"] for x in conditions([r, [r, r]])], [0, 2, 2])
        self.assertFalse(changes({"filter:Склад": None})[0]["enabled"])
        self.assertEqual(
            changes({"filter:Товар": {"op": "in", "value": [1, 2]}})[0]["op"], "ВСписке"
        )

    async def test_partial_output_is_explicit(self):
        self.assertTrue(
            (await report(self.backend, self.ref, {}, width=1))["truncated"]
        )
        self.backend.call.return_value["result"]["cells_clipped"] = True
        self.assertTrue((await report(self.backend, self.ref, {}))["truncated"])

    async def test_large_page_reduced_without_repeating_the_report(self):
        self.backend.call.return_value["result"]["height"] = 90
        data = await report(self.backend, self.ref, {}, limit=100)
        self.assertEqual(data["limit"], 83)
        self.assertTrue(data["truncated"])
        self.backend.call.assert_awaited_once()

    async def test_settings_only(self):
        self.backend.call.return_value = {"ok": True, "result": {"settings": []}}
        self.assertTrue((await report(self.backend, self.ref))["ok"])
        self.assertFalse(self.backend.call.await_args.args[2]["Запуск"])
