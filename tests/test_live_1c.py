import os
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from onec_mcp.live_1c import (
    Live1C,
    Live1CError,
    validate_settings,
    save_settings,
    read_settings,
)


class LiveDatabaseTests(unittest.TestCase):
    def test_explicit_database_path_and_no_silent_fallback(self):
        from onec_mcp import live_server

        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "connection.json"
            with patch.object(live_server, "CONNECTION", config):
                for value in ({}, {"database_path": "relative/db"}):
                    config.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        live_server.database_path()
                config.write_text(json.dumps({"database_path": temp}), encoding="utf-8")
                self.assertEqual(live_server.database_path(), Path(temp).resolve())

    def test_server_refuses_database_open_in_file_client(self):
        from onec_mcp import live_server

        with tempfile.TemporaryDirectory() as temp:
            database = Path(temp)
            (database / "1Cv8.1CD").touch()
            with (
                patch.object(live_server, "database_path", return_value=database),
                patch.object(live_server, "file_users", return_value=[123]),
            ):
                with self.assertRaisesRegex(ValueError, "Close file-mode clients"):
                    live_server.configure()


class LiveReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.seen = []
        seen = self.seen
        self.response = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.respond()

            def do_POST(self):
                self.respond()

            def respond(self):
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
        self.path = Path(self.tmp.name) / "credentials.json"
        self.path.write_text(
            json.dumps(
                {
                    "base_url": f"http://127.0.0.1:{self.http.server_port}/unf/hs/agent",
                    "username": "reader",
                    "password": "private-test-password",
                }
            ),
            encoding="utf-8",
        )
        self.path.chmod(0o600)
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

    def test_no_network_for_unsafe_endpoint_or_write_request(self):
        with self.assertRaises(Live1CError):
            self.client.query("UPDATE Something SET x=1")
        self.assertFalse(self.seen)
        content = json.loads(self.path.read_text(encoding="utf-8"))
        content["base_url"] = "http://user:secret@example.com/unf/hs/agent"
        self.path.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaises(Live1CError):
            self.client.info()
        self.assertFalse(self.seen)

    def test_https_profiles_use_certificate_verification_and_default_port(self):
        import ssl

        content = json.loads(self.path.read_text(encoding="utf-8"))
        content["base_url"] = "https://erp.example.test/company/hs/agent/"
        self.path.write_text(json.dumps(content), encoding="utf-8")
        with patch("onec_mcp.live_1c.http.client.HTTPSConnection") as connection:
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
        from onec_mcp.bsl_operations import BSLOperations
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
        from onec_mcp.bsl_operations import BSLOperations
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
