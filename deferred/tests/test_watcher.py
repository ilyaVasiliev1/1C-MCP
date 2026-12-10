import json
from contextlib import ExitStack
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from onec_mcp import update
from onec_mcp.watcher import Watcher, make_marker, parse_generation, read_live_marker


def marker(generation="a", extensions=None):
    return make_marker(generation * 40, extensions or [], "/test/db")


class WatcherTests(unittest.TestCase):
    def fixture(self, root, active, observed):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(update, "STATE", root))
        stack.enter_context(
            patch.object(update, "current", side_effect=lambda: dict(active))
        )
        stack.enter_context(patch.object(update, "code_changed", return_value=False))
        stack.enter_context(
            patch.object(update, "reference_changed", return_value=False)
        )
        read = stack.enter_context(
            patch("onec_mcp.watcher.read_live_marker", return_value=observed)
        )
        run = stack.enter_context(patch("onec_mcp.incremental.auto_update"))
        return Watcher(60), read, run

    @staticmethod
    def active(value):
        return {
            "incremental_format": 1,
            "build_id": "build",
            "generation": "revision",
            "source_marker": value,
        }

    def test_equal_source_never_exports_or_changes_pointer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            active = self.active(marker())
            watch, read, run = self.fixture(root, active, marker())
            result = watch.check()
            self.assertEqual(result["phase"], "unchanged")
            self.assertEqual(result["update_available"], 0)
            run.assert_not_called()
            read.assert_called_once()
            self.assertFalse((root / "export").exists())
            self.assertEqual(active["source_marker"], marker())

    def test_missing_baseline_only_sets_flag_and_never_adopts_source(self):
        with tempfile.TemporaryDirectory() as temp:
            active = self.active(None)
            watch, _, run = self.fixture(Path(temp), active, marker())
            for _ in range(2):
                result = watch.check()
                self.assertEqual(result["phase"], "baseline_required")
                self.assertEqual(result["update_available"], 1)
            run.assert_not_called()
            self.assertIsNone(active["source_marker"])

    def test_changed_source_only_sets_flag_until_manual_update(self):
        with tempfile.TemporaryDirectory() as temp:
            active = self.active(marker("a"))
            watch, read, run = self.fixture(Path(temp), active, marker("b"))
            for _ in range(3):
                self.assertEqual(watch.check()["update_available"], 1)
            run.assert_not_called()
            self.assertEqual(active["source_marker"], marker("a"))
            active.update(source_marker=marker("b"), generation="manual-update")
            result = watch.check()
            self.assertEqual(result["update_available"], 0)
            self.assertEqual(result["phase"], "unchanged")
            run.assert_not_called()

    def test_error_preserves_last_confirmed_flag(self):
        with tempfile.TemporaryDirectory() as temp:
            active = self.active(marker("a"))
            watch, read, run = self.fixture(Path(temp), active, marker("b"))
            self.assertEqual(watch.check()["update_available"], 1)
            read.side_effect = TimeoutError("probe timeout")
            result = watch.check()
            self.assertEqual(result["phase"], "error")
            self.assertEqual(result["update_available"], 1)
            run.assert_not_called()

    def test_failed_probe_does_not_trigger_export_or_advance_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            active = self.active(marker())
            watch, read, run = self.fixture(Path(temp), active, marker())
            read.side_effect = TimeoutError("probe timeout")
            self.assertEqual(watch.check()["phase"], "error")
            run.assert_not_called()
            self.assertEqual(active["source_marker"], marker())

    def test_writer_and_unfinished_update_block_polling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            watch, read, run = self.fixture(root, self.active(marker()), marker())
            with update.lock():
                self.assertEqual(watch.check()["phase"], "busy")
            (root / "pending.json").write_text("{}", encoding="utf-8")
            self.assertEqual(watch.check()["phase"], "error")
            read.assert_not_called()
            run.assert_not_called()

    def test_only_one_watcher_and_graceful_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            watch, read, run = self.fixture(root, self.active(marker()), marker())
            event = threading.Event()
            event.set()
            with update.lock("watcher"):
                with self.assertRaises(BlockingIOError):
                    watch.run(event)
            watch.run(event)
            self.assertFalse(
                json.loads((root / "watch.json").read_text(encoding="utf-8"))["running"]
            )
            read.assert_not_called()

    def test_extension_order_does_not_change_fingerprint_but_flags_and_hash_do(self):
        a = {"name": "A", "active": "yes", "hash-sum": "aaa"}
        b = {"name": "B", "active": "yes", "hash-sum": "bbb"}
        original = marker(extensions=[a, b])
        self.assertEqual(original, marker(extensions=[b, a]))
        for changed in (
            {**b, "active": "no"},
            {**b, "hash-sum": "new"},
            {**b, "name": "Renamed"},
        ):
            self.assertNotEqual(
                original["fingerprint"], marker(extensions=[a, changed])["fingerprint"]
            )
        self.assertNotEqual(
            original["fingerprint"], marker(extensions=[a])["fingerprint"]
        )
        with self.assertRaises(ValueError):
            marker(extensions=[{"name": "bad", "active": "yes"}])

    def test_generation_parser_rejects_empty_or_ambiguous_result(self):
        self.assertEqual(parse_generation("ID: " + "a" * 40), "a" * 40)
        for value in ("", "password prompt", "a" * 40 + " " + "b" * 40):
            with self.assertRaises(ValueError):
                parse_generation(value)

    def test_live_probe_only_uses_generation_and_extension_list_and_rejects_race(self):
        with (
            patch("onec_mcp.live_server.database_path", return_value=Path("/test/db")),
            patch(
                "onec_mcp.live_server.served_database_path",
                return_value=Path("/test/db"),
            ),
            patch("onec_mcp.live_server.owned_pid", return_value=123),
            patch.object(
                update, "run_ibcmd", side_effect=["a" * 40, "", "a" * 40]
            ) as call,
        ):
            self.assertEqual(read_live_marker()["base_generation"], "a" * 40)
            self.assertEqual(
                [v.args[0] for v in call.call_args_list],
                [
                    ["config", "generation-id"],
                    ["config", "extension", "list"],
                    ["config", "generation-id"],
                ],
            )
        with (
            patch("onec_mcp.live_server.database_path", return_value=Path("/test/db")),
            patch(
                "onec_mcp.live_server.served_database_path",
                return_value=Path("/test/db"),
            ),
            patch("onec_mcp.live_server.owned_pid", return_value=123),
            patch.object(update, "run_ibcmd", side_effect=["a" * 40, "", "b" * 40]),
        ):
            with self.assertRaises(ValueError):
                read_live_marker()

    def test_different_database_is_not_silently_adopted(self):
        with tempfile.TemporaryDirectory() as temp:
            active = self.active(make_marker("a" * 40, [], "/other/db"))
            watch, read, run = self.fixture(Path(temp), active, marker())
            self.assertEqual(watch.check()["phase"], "error")
            run.assert_not_called()
            self.assertEqual(read.call_count, 1)

    def test_invalid_interval(self):
        for value in (0, -1, 86401, True, 1.5):
            with self.assertRaises(ValueError):
                Watcher(value)

    def test_schedule_subtracts_check_duration_and_does_not_accumulate_drift(self):
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as temp:
            watch, _, _ = self.fixture(Path(temp), self.active(marker()), marker())
            event = Mock()
            event.is_set.return_value = False
            event.wait.return_value = True
            with (
                patch.object(watch, "check", return_value={"phase": "unchanged"}),
                patch("onec_mcp.watcher.time.perf_counter", side_effect=[100, 102]),
            ):
                watch.run(event)
            event.wait.assert_called_once_with(58)

    def test_inactive_extension_edits_do_not_trigger_update_but_activation_does(self):
        inactive = {"name": "Disabled", "active": "no"}
        self.assertEqual(marker(), marker(extensions=[inactive]))
        self.assertEqual(
            marker(), marker(extensions=[{**inactive, "hash-sum": "new-code"}])
        )
        self.assertNotEqual(
            marker(),
            marker(extensions=[{**inactive, "active": "yes", "hash-sum": "new-code"}]),
        )
