import os
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import tomllib
import threading
import unittest
from unittest.mock import patch

from mcp_1c import settings as config
from mcp_1c.live_1c import (
    Live1C,
    Live1CError,
    validate_settings,
    save_settings,
    read_settings,
)


class LiveReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.seen = []
        seen = self.seen
        self.response = None
        self.limit_headers = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.respond()

            def do_POST(self):
                self.respond()

            def respond(self):
                owner.limit_headers.append(self.headers.get("X-Agent-Limits"))
                seen.append(
                    (
                        self.path,
                        self.headers.get("Authorization"),
                        self.rfile.read(int(self.headers.get("Content-Length", 0))),
                    )
                )
                code, payload = (
                    owner.response
                    if owner.response
                    else (
                        401 if len(seen) == 2 else 200,
                        {"ok": True, "user": "reader", "rows": [{"value": 42}]},
                    )
                )
                self.send_response(code)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.path = Path(self.tmp.name) / "settings.toml"
        save_settings(
            self.path,
            {
                "base_url": f"http://127.0.0.1:{self.http.server_port}/unf/hs/agent",
                "username": "reader",
                "password": "private-test-password",
            },
        )
        self.client = Live1C(self.path, timeout=2)

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def test_wire_payload_and_authentication_error(self):
        result = self.client.query("ВЫБРАТЬ &x КАК Значение", {"x": 42}, 1)
        path, auth, body = self.seen[0]
        self.assertEqual(path, "/unf/hs/agent/query")
        self.assertEqual(
            auth, "Basic " + base64.b64encode(b"reader:private-test-password").decode()
        )
        self.assertEqual(json.loads(body)["parameters"], {"x": 42})
        self.assertEqual(result["rows"], [{"value": 42}])
        self.assertEqual(result["source"], "live_1c")
        with self.assertRaises(Live1CError) as err:
            self.client.info()
        self.assertIn("401", str(err.exception))
        self.assertNotIn("private-test-password", str(err.exception))

    def set_options(self, **options):
        values = tomllib.loads(self.path.read_text())
        values["onec"].update(options)
        config.save_values(self.path, values)

    def test_custom_server_limits_are_sent_and_capability_is_checked_once(self):
        self.set_options(query_max_rows=350, query_max_chars=30000)
        self.response = (200, {"ok": True, "limits_protocol": 1, "rows": []})
        self.client.query("ВЫБРАТЬ 1 КАК Значение", {}, 350)
        self.assertEqual(
            [x[0] for x in self.seen], ["/unf/hs/agent/info", "/unf/hs/agent/query"]
        )
        profile = json.loads(self.limit_headers[1])
        self.assertEqual(profile["query_max_rows"], 350)
        self.assertEqual(profile["query_max_chars"], 30000)
        self.assertEqual(json.loads(self.seen[1][2])["max_rows"], 350)
        self.client.query("ВЫБРАТЬ 1 КАК Значение", {}, 350)
        self.assertEqual(len(self.seen), 3)

    def test_old_extension_rejects_custom_limits_before_execution(self):
        from mcp_1c.bsl_operations import BSLOperations
        import uuid

        self.set_options(bsl_result_max_chars=100)
        self.response = (200, {"ok": True, "extension_version": "0.4.2"})
        with self.assertRaises(Live1CError) as error:
            BSLOperations(self.client).execute("Результат = 1;", str(uuid.uuid4()))
        self.assertEqual(error.exception.code, "LIMITS_UNSUPPORTED")
        self.assertFalse(error.exception.uncertain)
        self.assertEqual([x[0] for x in self.seen], ["/unf/hs/agent/info"])

    def test_failed_capability_check_does_not_mark_execution_unknown(self):
        from mcp_1c.bsl_operations import BSLOperations
        import uuid

        self.set_options(bsl_max_chars=25000)
        with patch.object(
            self.client,
            "info",
            side_effect=Live1CError("timeout", uncertain=True, code="CONNECTION_ERROR"),
        ):
            with self.assertRaises(Live1CError) as error:
                BSLOperations(self.client).execute("Результат = 1;", str(uuid.uuid4()))
        self.assertFalse(error.exception.uncertain)
        self.assertFalse(self.seen)

    def test_response_limit_and_timeouts_are_client_settings(self):
        import uuid

        self.set_options(
            response_max_bytes=128,
            request_timeout_seconds=0.5,
            status_timeout_seconds=0.25,
        )
        client = Live1C(self.path)
        with patch("mcp_1c.live_1c.http.client.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"ok":true}'
            client.info()
            self.assertEqual(connection.call_args.kwargs["timeout"], 0.5)
            response.read.assert_called_with(129)
            client._request("GET", "bsl/operations/" + str(uuid.uuid4()))
            self.assertEqual(connection.call_args.kwargs["timeout"], 0.25)
            response.read.return_value = b"x" * 129
            with self.assertRaisesRegex(Live1CError, "128 bytes"):
                client.info()

    def test_configured_length_limits_apply_to_query_and_bsl(self):
        from mcp_1c.bsl_operations import BSLOperations
        import uuid

        self.set_options(query_max_chars=10)
        with self.assertRaisesRegex(Live1CError, "1..10"):
            self.client.query("ВЫБРАТЬ 1 КАК Значение", {})
        self.assertFalse(self.seen)
        self.set_options(query_max_chars=20000, bsl_max_chars=25000)
        self.response = (
            200,
            {"ok": True, "limits_protocol": 1, "status": "succeeded", "result": 42},
        )
        code = "Результат = 42; //" + "x" * 21000
        BSLOperations(self.client).execute(code, str(uuid.uuid4()))
        self.assertEqual(json.loads(self.seen[-1][2])["code"], code)

    def test_no_network_for_unsafe_endpoint_or_write_request(self):
        with self.assertRaises(Live1CError):
            self.client.query("UPDATE Something SET x=1")
        self.assertFalse(self.seen)
        content = read_settings(self.path)
        content["base_url"] = "http://user:secret@example.com/unf/hs/agent"
        config.save_onec(self.path, content)
        with self.assertRaises(Live1CError):
            self.client.info()
        self.assertFalse(self.seen)

    def test_https_profiles_use_certificate_verification_and_default_port(self):
        import ssl

        content = read_settings(self.path)
        content["base_url"] = "https://erp.example.test/company/hs/agent/"
        config.save_onec(self.path, content)
        with patch("mcp_1c.live_1c.http.client.HTTPSConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"ok":true}'
            self.client.info()
            args, kwargs = connection.call_args
            self.assertEqual(args, ("erp.example.test", None))
            self.assertEqual(kwargs["context"].verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(kwargs["context"].check_hostname)
            self.assertEqual(
                connection.return_value.request.call_args.args[1],
                "/company/hs/agent/info",
            )

    def test_save_connection_is_private_and_accepts_explicit_empty_password(self):
        settings = {
            "base_url": "https://erp.example.test/base/hs/agent",
            "username": "Agent",
            "password": "",
        }
        save_settings(self.path, settings)
        self.assertEqual(read_settings(self.path), settings)
        self.assertEqual(
            self.path.stat().st_mode & 0o777, 0o600
        ) if os.name != "nt" else None
        for endpoint in (
            "ftp://erp.example.test/base/hs/agent",
            "https://erp.example.test/wrong",
            "https://erp.example.test/base/hs/agent?password=x",
        ):
            with self.assertRaises(Live1CError):
                validate_settings({**settings, "base_url": endpoint})

    def test_bad_ca_file_is_reported_without_sending_credentials(self):
        ca = Path(self.tmp.name) / "bad.pem"
        ca.write_text("not a certificate", encoding="utf-8")
        settings = {
            "base_url": "https://erp.example.test/base/hs/agent",
            "username": "Agent",
            "password": "private-test-password",
            "ca_file": str(ca),
        }
        save_settings(self.path, settings)
        with self.assertRaisesRegex(Live1CError, "CA certificate"):
            self.client.info()
        self.assertFalse(self.seen)

    @unittest.skipIf(os.name == "nt", "POSIX mode bits do not represent Windows ACLs")
    def test_credentials_not_world_readable(self):
        self.path.chmod(0o644)
        with self.assertRaises(Live1CError):
            self.client.info()
        self.assertFalse(self.seen)

    def test_execution_server_failure_retains_operation_id_without_retry(self):
        from mcp_1c.bsl_operations import BSLOperations
        import uuid

        self.response = (
            500,
            {"ok": False, "error": {"code": "OUTCOME_UNKNOWN", "message": "uncertain"}},
        )
        oid = str(uuid.uuid4())
        value = BSLOperations(self.client).execute("Результат = 42;", oid)
        self.assertEqual(value["status"], "unknown")
        self.assertEqual(value["operation_id"], oid)
        self.assertEqual(len(self.seen), 1)
        self.assertFalse(value["retry_allowed"])

    def test_admission_rejection_reports_reason_and_is_not_uncertain(self):
        from mcp_1c.bsl_operations import BSLOperations
        import uuid

        self.response = (
            403,
            {
                "ok": False,
                "error": {
                    "code": "OPERATION_LOG_DENIED",
                    "message": "Journal access denied",
                },
            },
        )
        with self.assertRaises(Live1CError) as error:
            BSLOperations(self.client).execute("Результат = 42;", str(uuid.uuid4()))
        self.assertIn("OPERATION_LOG_DENIED", str(error.exception))
        self.assertIn("403", str(error.exception))
        self.assertFalse(error.exception.uncertain)
        self.assertEqual(len(self.seen), 1)

    def test_default_client_uses_profile_loaded_after_import(self):
        previous = config.CONFIG_PATH
        original = __import__("http.client", fromlist=["HTTPConnection"]).HTTPConnection

        def connect(host, port=None, **kwargs):
            self.assertEqual((host, port), ("127.0.0.1", self.http.server_port))
            return original(host, port, **kwargs)

        try:
            config.load(self.path)
            with patch(
                "mcp_1c.live_1c.http.client.HTTPConnection", side_effect=connect
            ):
                value = Live1C().query("ВЫБРАТЬ 42 КАК value", {})
            self.assertEqual(value["rows"], [{"value": 42}])
            self.assertEqual(len(self.seen), 1)
        finally:
            config.load(previous)
