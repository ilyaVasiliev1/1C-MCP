"""BSL transport and durable technical IDs owned by the integration."""

from . import settings
import argparse
import hashlib
from pathlib import Path
import sqlite3
import json
import re
import time
import uuid

from .bsl_parser import mask
from .live_1c import Live1C, Live1CError

MAX_CODE = 20000
FORBIDDEN = {
    v.casefold()
    for v in (
        "НачатьТранзакцию",
        "ЗафиксироватьТранзакцию",
        "ОтменитьТранзакцию",
        "BeginTransaction",
        "CommitTransaction",
        "RollbackTransaction",
        "УстановитьПривилегированныйРежим",
        "SetPrivilegedMode",
        "УстановитьБезопасныйРежим",
        "SetSafeMode",
        "Выполнить",
        "Execute",
        "Вычислить",
        "Eval",
    )
}


def canonical_code(code):
    if not isinstance(code, str):
        raise ValueError("code must be a string")
    code = code.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not code.strip() or len(code) > MAX_CODE:
        raise ValueError("code must contain 1..20000 characters")
    clean = mask(code)
    for token in re.finditer(r"\b\w+\b", clean):
        # Query.Execute()/Запрос.Выполнить() is a normal object method, not
        # the global Execute operator. This is a guard, not a BSL sandbox.
        if token[0].casefold() in FORBIDDEN and not clean[
            : token.start()
        ].rstrip().endswith("."):
            raise ValueError(
                "Transaction control, privilege changes and nested dynamic execution are not allowed"
            )
    return code


def operation_uuid(value):
    try:
        parsed = uuid.UUID(value)
    except (ValueError, TypeError, AttributeError):
        raise ValueError("operation_id must be a nonzero UUID") from None
    if not parsed.int:
        raise ValueError("operation_id must be a nonzero UUID")
    return str(parsed)


def parameters_json(parameters):
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict) or len(parameters) > 100:
        raise ValueError("parameters must be an object with at most 100 fields")

    def check(value, depth=0):
        if depth > 16:
            raise ValueError("parameters nesting limit exceeded")
        if isinstance(value, dict):
            if any(
                not isinstance(k, str) or not re.fullmatch(r"[^\W\d]\w*", k)
                for k in value
            ):
                raise ValueError("Parameter keys must be identifiers")
            for v in value.values():
                check(v, depth + 1)
        elif isinstance(value, list):
            if len(value) > 1000:
                raise ValueError("Parameter array limit exceeded")
            for v in value:
                check(v, depth + 1)
        elif value is not None and type(value) not in (str, int, float, bool):
            raise ValueError("Unsupported parameter type")

    check(parameters)
    result = json.dumps(
        parameters,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(result.encode()) > 48000:
        raise ValueError("parameters exceed 48000 UTF-8 bytes")
    return result


class BSLOperations:
    def __init__(self, live=None):
        self.live = live or Live1C()

    def execute(self, code, operation_id, parameters=None):
        code = canonical_code(code)
        oid = operation_uuid(operation_id)
        payload = parameters_json(parameters)
        try:
            return self.live._request(
                "POST",
                "bsl/execute",
                {"operation_id": oid, "code": code, "parameters_json": payload},
            )
        except Live1CError as exc:
            # A timeout/disconnect is not evidence that the remote transaction failed.
            if getattr(exc, "uncertain", False):
                return {
                    "ok": False,
                    "operation_id": oid,
                    "status": "unknown",
                    "retry_allowed": False,
                    "message": "Execution outcome unknown. Query get_operation_status with the same operation_id; do not create a replacement ID.",
                }
            raise

    def status(self, operation_id):
        return self.live._request(
            "GET", "bsl/operations/" + operation_uuid(operation_id)
        )


class OperationJournal:
    """Small durable transport ledger: no credentials, BSL or business results."""

    def __init__(self, path=None):
        self.path = Path(
            path or settings.workspace() / "data/live-read/requests.sqlite"
        )

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        db = sqlite3.connect(self.path, timeout=10, uri=True)
        self.path.chmod(0o600)
        db.row_factory = sqlite3.Row
        db.executescript("""CREATE TABLE IF NOT EXISTS operations (
            operation_id TEXT PRIMARY KEY, scope TEXT NOT NULL, fingerprint TEXT NOT NULL,
            state TEXT NOT NULL, updated REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS pending_scope ON operations(scope,state);
            CREATE TABLE IF NOT EXISTS calls (
            call_key TEXT PRIMARY KEY, operation_id TEXT NOT NULL, fingerprint TEXT NOT NULL);""")
        return db

    def reserve(self, key, scope, fingerprint):
        db = self.connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            bound = db.execute(
                "SELECT * FROM calls WHERE call_key=?", (key,)
            ).fetchone()
            if bound:
                if bound["fingerprint"] != fingerprint:
                    raise ValueError(
                        "Transport request was reused with different input"
                    )
                row = db.execute(
                    "SELECT * FROM operations WHERE operation_id=?",
                    (bound["operation_id"],),
                ).fetchone()
                if row["scope"] != scope:
                    raise ValueError(
                        "Transport request belongs to a different connection"
                    )
                return dict(row), False
            row = db.execute(
                "SELECT * FROM operations WHERE scope=? AND state IN ('submitted','unknown') ORDER BY updated LIMIT 1",
                (scope,),
            ).fetchone()
            new = row is None
            if new:
                oid = str(uuid.uuid4())
                db.execute(
                    "INSERT INTO operations VALUES (?,?,?,?,?)",
                    (oid, scope, fingerprint, "submitted", time.time()),
                )
                row = db.execute(
                    "SELECT * FROM operations WHERE operation_id=?", (oid,)
                ).fetchone()
            db.execute(
                "INSERT INTO calls VALUES (?,?,?)",
                (key, row["operation_id"], fingerprint),
            )
            db.commit()
            return dict(row), new
        finally:
            db.close()

    def state(self, oid, state):
        db = self.connect()
        try:
            db.execute(
                "UPDATE operations SET state=?,updated=? WHERE operation_id=? AND (state NOT IN ('succeeded','failed','rejected') OR ? NOT IN ('submitted','unknown'))",
                (state, time.time(), oid, state),
            )
            db.commit()
        finally:
            db.close()


class ExecutionIntegration:
    def __init__(self, live=None, status_live=None, journal=None):
        self.live = live or Live1C()
        self.operations = BSLOperations(self.live)
        self.status_operations = BSLOperations(status_live or self.live)
        self.journal = journal or OperationJournal()

    @staticmethod
    def public(value, started):
        result = {
            k: v
            for k, v in value.items()
            if k in ("status", "result", "error", "user", "replayed", "http_ms")
        }
        status = result.get("status")
        if status not in ("succeeded", "failed", "rejected", "unknown"):
            result = {
                "status": "unknown",
                "error": {
                    "code": "OUTCOME_UNKNOWN",
                    "message": "Результат выполнения пока не подтверждён",
                },
            }
        if isinstance(result.get("error"), str):
            code, _, message = result["error"].partition(":")
            result["error"] = {"code": code, "message": message.strip() or code}
        result.update(
            ok=result["status"] == "succeeded",
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        if result["status"] == "unknown":
            result["message"] = (
                "Интеграция сохранила вызов и сверяет результат. Не повторяйте действие с изменённым кодом; автоматической повторной записи нет."
            )
        return result

    def execute(self, code, parameters, call_key):
        started = time.perf_counter()
        row = None
        try:
            code = canonical_code(code)
            payload = parameters_json(parameters)
            fingerprint = hashlib.sha256((code + "\n" + payload).encode()).hexdigest()
            scope = self.live.identity()
            row, new = self.journal.reserve(call_key, scope, fingerprint)
        except (ValueError, OSError, sqlite3.Error) as exc:
            return self.public(
                {
                    "status": "rejected",
                    "error": {"code": "INVALID_REQUEST", "message": str(exc)[:700]},
                },
                started,
            )
        oid = row["operation_id"]
        value = None
        try:
            if not new:
                value = self.status_operations.status(oid)
                if (
                    value.get("status") == "not_found"
                    and row["fingerprint"] == fingerprint
                    and row["state"] in ("submitted", "unknown")
                ):
                    # Same durable ID and exact payload; server admission deduplicates delivery.
                    value = self.operations.execute(code, oid, parameters)
            else:
                value = self.operations.execute(code, oid, parameters)
            if value.get("status") == "unknown":
                try:
                    value = self.status_operations.status(oid)
                except Exception:
                    pass
            state = value.get("status")
            if state not in ("succeeded", "failed", "rejected"):
                state = "unknown"
            self.journal.state(oid, state)
            result = self.public(value, started)
            if not new:
                result["replayed"] = True
            if row["fingerprint"] != fingerprint:
                result["recovered_previous_request"] = True
                result["message"] = (
                    "Возвращён результат предыдущего незавершённого вызова. Текущий код не исполнялся."
                )
            return result
        except Live1CError as exc:
            state = "unknown" if exc.uncertain or not new else "rejected"
            try:
                self.journal.state(oid, state)
            except sqlite3.Error:
                state = "unknown"
            return self.public(
                {
                    "status": state,
                    "error": {
                        "code": exc.code or "CONNECTION_ERROR",
                        "message": str(exc)[:700],
                    },
                },
                started,
            )
        except Exception:
            try:
                self.journal.state(oid, "unknown")
            except sqlite3.Error:
                pass
            return self.public(
                {
                    "status": "unknown",
                    "error": {
                        "code": "OUTCOME_UNKNOWN",
                        "message": "Не удалось подтвердить ответ; сохранённый вызов не потерян",
                    },
                },
                started,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status"])
    parser.add_argument("operation_id")
    args = parser.parse_args()
    print(json.dumps(BSLOperations().status(args.operation_id), ensure_ascii=False))


if __name__ == "__main__":
    main()
