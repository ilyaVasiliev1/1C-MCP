from contextlib import closing
import os
from pathlib import Path
import unittest
import tempfile
from unittest.mock import Mock
import uuid

from onec_mcp.bsl_operations import (
    BSLOperations,
    ExecutionIntegration,
    OperationJournal,
    canonical_code,
    parameters_json,
)
from onec_mcp.live_1c import Live1CError


class BSLOperationTests(unittest.TestCase):
    def test_normalization_and_hash_input_are_stable(self):
        self.assertEqual(
            canonical_code("\ufeffРезультат = 42;\r\n"), "Результат = 42;\n"
        )
        self.assertEqual(
            parameters_json({"b": [{"x": 1}], "a": "text"}),
            parameters_json({"a": "text", "b": [{"x": 1}]}),
        )

    def test_review_guard_ignores_literals_but_blocks_transaction_and_privilege_control(
        self,
    ):
        canonical_code('Результат = "ЗафиксироватьТранзакцию();"; // Execute(x)')
        canonical_code(
            'Запрос = Новый Запрос("ВЫБРАТЬ 42 КАК Значение"); Результат = Запрос . Выполнить();'
        )
        for code in (
            "ЗафиксироватьТранзакцию();",
            "SetPrivilegedMode(True);",
            "Выполнить Параметры.Код;",
            "Eval(Параметры.Код)",
        ):
            with self.assertRaises(ValueError):
                canonical_code(code)

    def test_requires_id_before_dispatch_and_never_automatically_retries(self):
        live = Mock()
        client = BSLOperations(live)
        oid = str(uuid.uuid4())
        live._request.side_effect = Live1CError("timeout", uncertain=True)
        result = client.execute("Результат = Параметры.value;", oid, {"value": 42})
        self.assertEqual(result["operation_id"], oid)
        self.assertEqual(result["status"], "unknown")
        self.assertFalse(result["retry_allowed"])
        self.assertEqual(live._request.call_count, 1)
        live._request.side_effect = None
        client.status(oid)
        self.assertEqual(live._request.call_args.args, ("GET", "bsl/operations/" + oid))

    def test_known_rejection_is_not_reported_as_success_or_unknown(self):
        live = Mock()
        client = BSLOperations(live)
        live._request.side_effect = Live1CError("ACCESS_DENIED")
        with self.assertRaises(Live1CError):
            client.execute("Результат = 1;", str(uuid.uuid4()))
        self.assertEqual(live._request.call_count, 1)

    def test_invalid_parameters_do_not_reach_network(self):
        live = Mock()
        client = BSLOperations(live)
        for value in (None, "not-an-id", "00000000-0000-0000-0000-000000000000"):
            with self.assertRaises(ValueError):
                client.execute("Результат = 1;", value)
        for value in ({"bad-key": 1}, {"x": float("nan")}, {"x": [0] * 1001}):
            with self.assertRaises(ValueError):
                client.execute("Результат = 1;", str(uuid.uuid4()), value)
        live._request.assert_not_called()

    def test_new_code_is_sent_directly_without_admission_call(self):
        live = Mock()
        client = BSLOperations(live)
        oid = str(uuid.uuid4())
        client.execute("Результат = Параметры.value;", oid, {"value": 43})
        self.assertEqual(live._request.call_count, 1)
        method, route, payload = live._request.call_args.args
        self.assertEqual((method, route), ("POST", "bsl/execute"))
        self.assertEqual(payload["code"], "Результат = Параметры.value;")
        self.assertNotIn("code_sha256", payload)
        self.assertFalse(hasattr(client, "approve"))


class AutomaticOperationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "requests.sqlite"
        self.journal = OperationJournal(self.path)
        self.live = Mock()
        self.live.identity.return_value = "connection"
        self.status = Mock()
        self.client = ExecutionIntegration(self.live, self.status, self.journal)

    def test_id_saved_before_send_and_same_transport_call_is_not_executed_twice(self):
        def send(method, route, payload):
            with closing(self.journal.connect()) as db:
                self.assertEqual(
                    db.execute("SELECT operation_id FROM operations").fetchone()[0],
                    payload["operation_id"],
                )
            return {
                "status": "succeeded",
                "result": 42,
                "operation_id": payload["operation_id"],
            }

        self.live._request.side_effect = send
        first = self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(first["result"], 42)
        self.status._request.return_value = {"status": "succeeded", "result": 42}
        second = self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(second["result"], 42)
        self.assertEqual(self.live._request.call_count, 1)
        self.assertNotIn("operation_id", first)
        self.assertEqual(
            self.path.stat().st_mode & 0o777, 0o600
        ) if os.name != "nt" else None

    def test_lost_reply_is_reconciled_inside_same_call(self):
        self.live._request.side_effect = Live1CError("timeout", uncertain=True)
        self.status._request.return_value = {"status": "succeeded", "result": 42}
        r = self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(r["status"], "succeeded")
        self.assertEqual(r["result"], 42)
        self.live._request.assert_called_once()
        self.status._request.assert_called_once()

    def test_pending_call_survives_restart_and_changed_code_is_not_resubmitted(self):
        self.live._request.side_effect = Live1CError("timeout", uncertain=True)
        self.status._request.side_effect = Live1CError(
            "still unavailable", uncertain=True
        )
        r = self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(r["status"], "unknown")
        with closing(self.journal.connect()) as db:
            old = db.execute("SELECT operation_id FROM operations").fetchone()[0]
        fresh = ExecutionIntegration(
            self.live, self.status, OperationJournal(self.path)
        )
        self.status._request.side_effect = None
        self.status._request.return_value = {"status": "succeeded", "result": 42}
        r = fresh.execute("Результат = 43;", {}, "new-session-call")
        self.assertEqual(r["result"], 42)
        self.assertTrue(r["recovered_previous_request"])
        self.assertEqual(self.live._request.call_count, 1)
        self.assertEqual(
            self.status._request.call_args.args[1], "bsl/operations/" + old
        )

    def test_missing_delivery_reuses_same_id_but_confirmed_result_never_resubmits(self):
        self.live._request.side_effect = Live1CError("timeout", uncertain=True)
        self.status._request.return_value = {"status": "not_found"}
        self.client.execute("Результат = 42;", {}, "call-1")
        oid = self.live._request.call_args.args[2]["operation_id"]
        self.live._request.side_effect = None
        self.live._request.return_value = {"status": "succeeded", "result": 42}
        r = self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(r["status"], "succeeded")
        self.assertEqual(self.live._request.call_args.args[2]["operation_id"], oid)
        self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(self.live._request.call_count, 2)
        with closing(self.journal.connect()) as db:
            self.assertEqual(
                db.execute("SELECT state FROM operations").fetchone()[0], "succeeded"
            )

    def test_new_identical_business_command_gets_new_id_and_invalid_input_does_not_send(
        self,
    ):
        self.live._request.return_value = {"status": "succeeded", "result": 42}
        self.client.execute("Результат = 42;", {}, "call-1")
        first = self.live._request.call_args.args[2]["operation_id"]
        self.client.execute("Результат = 42;", {}, "call-2")
        second = self.live._request.call_args.args[2]["operation_id"]
        self.assertNotEqual(first, second)
        r = self.client.execute("ЗафиксироватьТранзакцию();", {}, "call-3")
        self.assertEqual(r["status"], "rejected")
        self.assertEqual(self.live._request.call_count, 2)

    def test_transport_key_cannot_change_payload_or_connection(self):
        self.live._request.return_value = {"status": "succeeded", "result": 42}
        self.client.execute("Результат = 42;", {}, "call-1")
        r = self.client.execute("Результат = 43;", {}, "call-1")
        self.assertEqual(r["status"], "rejected")
        self.live.identity.return_value = "another-connection"
        r = self.client.execute("Результат = 42;", {}, "call-1")
        self.assertEqual(r["status"], "rejected")
        self.live._request.assert_called_once()
