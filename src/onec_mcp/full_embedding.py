"""Resumable Voyage embedding with per-request free-token reservations.

Only the frozen readiness manifest is accepted. SQLite commits vectors and
usage together. PAUSE or SIGINT drains in-flight requests before stopping.
Unknown request outcomes keep their reservation until explicitly reconciled.
"""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from .portable import lock_file, rss_bytes
import html
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import time

import numpy as np

from .common import digest, json_text
from .pipeline import file_hash
from .voyage import MODEL, DIMENSIONS, embed


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def reserved_tokens(document_tokens, count):
    # Reserve above the published-tokenizer count, including document prefix.
    return math.ceil(document_tokens * 1.1) + 32 * count


def quota_used(db):
    return db.execute(
        "SELECT COALESCE(SUM(CASE WHEN state='done' THEN tokens WHEN state IN ('inflight','unknown') THEN reservation ELSE 0 END),0) FROM attempts"
    ).fetchone()[0]


class Worker:
    def __init__(self, manifest, output, quota, cache, workers):
        self.manifest_path = Path(manifest).resolve()
        self.output = Path(output).resolve()
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.quota = json.loads(Path(quota).read_text(encoding="utf-8"))
        self.workers = workers
        self.stop_requested = False
        self.failure = None
        if not 1 <= workers <= 8 or not self.manifest["ready"]:
            raise ValueError("Invalid workers or manifest not ready")
        expected = {
            "model": MODEL,
            "dimensions": DIMENSIONS,
            "dtype": "float32",
            "input_type": "document",
            "query_input_type": "query",
            "encoding": "base64",
            "truncation": False,
        }
        if self.manifest["profile"] != expected:
            raise ValueError("Embedding profile mismatch")
        if self.quota["model"] != MODEL or self.quota["paid_spend_authorized_usd"] != 0:
            raise ValueError("Only a verified free-only quota is accepted")
        self.budget = (
            self.quota["free_remaining_tokens"] - self.quota["safety_reserve_tokens"]
        )
        ready = self.manifest_path.parent
        registry = ready / "inputs.sqlite"
        if file_hash(registry) != self.manifest["input_registry_sha256"]:
            raise ValueError("Input registry fingerprint mismatch")
        for item in self.manifest["corpora"].values():
            if (
                file_hash(Path(item["directory"]) / "summary.json")
                != item["summary_sha256"]
            ):
                raise ValueError("Source corpus version changed")
        for source in [
            ready,
            *[Path(i["directory"]) for i in self.manifest["corpora"].values()],
        ]:
            if (
                self.output == source
                or self.output.is_relative_to(source)
                or source.is_relative_to(self.output)
            ):
                raise ValueError("Embedding output must be separate from input corpora")
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / "worker.lock").open("a+", encoding="utf-8")
        lock_file(self.lock, blocking=False)
        self.db = sqlite3.connect(self.output / "vectors.sqlite", uri=True)
        self.db.executescript("""
          PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
          CREATE TABLE IF NOT EXISTS queue(job_key TEXT PRIMARY KEY,batch_id INTEGER,corpus TEXT,fragment_id TEXT,input_sha TEXT,document_tokens INTEGER,raw_tokens INTEGER);
          CREATE INDEX IF NOT EXISTS queue_batch ON queue(batch_id);
          CREATE TABLE IF NOT EXISTS vectors(job_key TEXT PRIMARY KEY,vector BLOB,origin TEXT,attempt_id INTEGER);
          CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,batch_id INTEGER,started TEXT,finished TEXT,state TEXT,reservation INTEGER,tokens INTEGER,usage_json TEXT,error TEXT);
          CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY,started TEXT,finished TEXT,seconds REAL,state TEXT);
        """)
        profile_key = digest(
            json_text(
                [self.manifest_path.read_text(encoding="utf-8"), self.quota]
            ).encode()
        )
        old = self.db.execute(
            "SELECT value FROM metadata WHERE key='profile'"
        ).fetchone()
        if old and old[0] != profile_key:
            raise ValueError(
                "Resume profile/quota changed; explicit reconciliation required"
            )
        self.db.execute(
            "ATTACH DATABASE ? AS plan", ((registry).resolve().as_uri() + "?mode=ro",)
        )
        if not old:
            self.db.execute("INSERT INTO metadata VALUES ('profile',?)", (profile_key,))
            self.db.execute(
                "INSERT INTO queue SELECT job_key,batch_id,corpus,fragment_id,input_sha256,document_tokens,raw_tokens FROM plan.jobs"
            )
            keys = {
                r[0]
                for r in self.db.execute(
                    "SELECT job_key FROM queue WHERE batch_id IS NULL"
                )
            }
            if keys:
                if cache is None:
                    raise ValueError(
                        "Prepared cached jobs require a previous full vector cache"
                    )
                from .vector_cache import rows

                for key, blob in rows(cache):
                    if key in keys:
                        self.db.execute(
                            "INSERT INTO vectors VALUES (?,?,?,NULL)",
                            (key, blob, "previous_cache"),
                        )
            missing = self.db.execute(
                "SELECT COUNT(*) FROM queue q LEFT JOIN vectors v USING(job_key) WHERE q.batch_id IS NULL AND v.job_key IS NULL"
            ).fetchone()[0]
            if missing:
                raise ValueError("A required cache vector is missing")
            self.db.commit()
        self.db.execute(
            "UPDATE attempts SET state='unknown',error='interrupted_unknown_outcome' WHERE state='inflight'"
        )
        self.db.commit()
        self.sources = {
            name: sqlite3.connect(
                (Path(info["directory"]) / "corpus.sqlite").resolve().as_uri()
                + "?mode=ro",
                uri=True,
            )
            for name, info in self.manifest["corpora"].items()
        }
        self.started = time.monotonic()
        self.cpu_start = time.process_time()
        self.initial_vectors = self.db.execute(
            "SELECT COUNT(*) FROM vectors"
        ).fetchone()[0]
        self.previous_seconds = self.db.execute(
            "SELECT COALESCE(SUM(seconds),0) FROM runs"
        ).fetchone()[0]
        self.run_id = self.db.execute(
            "INSERT INTO runs(started,state) VALUES (?,'running')", (timestamp(),)
        ).lastrowid
        self.db.commit()
        self.total = self.db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
        self.futures = {}
        self.current_tokens = 0
        self.current_completed = 0
        self.current_requests = 0

    def pending(self, batch_id):
        return self.db.execute(
            "SELECT q.job_key,q.corpus,q.fragment_id,q.input_sha,q.document_tokens FROM queue q LEFT JOIN vectors v USING(job_key) WHERE q.batch_id=? AND v.job_key IS NULL ORDER BY q.rowid",
            (batch_id,),
        ).fetchall()

    def request_data(self, rows):
        texts = []
        for key, corpus, fid, sha, _ in rows:
            row = (
                self.sources[corpus]
                .execute("SELECT embedding_input FROM fragments WHERE id=?", (fid,))
                .fetchone()
            )
            if (
                row is None
                or digest(row[0].encode()) != sha
                or key
                != digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
            ):
                raise ValueError("Prepared input changed; request blocked")
            texts.append(row[0])
        return texts

    def snapshot(self, state):
        done = self.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        tokens, calls, unknown = self.db.execute(
            "SELECT COALESCE(SUM(CASE WHEN state='done' THEN tokens ELSE 0 END),0),SUM(state='done'),SUM(state='unknown') FROM attempts"
        ).fetchone()
        elapsed = time.monotonic() - self.started
        new_done = done - self.initial_vectors
        remaining_tokens = self.db.execute(
            "SELECT COALESCE(SUM(q.raw_tokens),0) FROM queue q LEFT JOIN vectors v USING(job_key) WHERE v.job_key IS NULL"
        ).fetchone()[0]
        eta = (
            max(
                (self.total - done) / (new_done / elapsed),
                remaining_tokens / (self.current_tokens / elapsed),
            )
            if new_done and self.current_tokens
            else None
        )
        rss = rss_bytes()
        if sys.platform != "darwin":
            rss *= 1024
        result = {
            "state": state,
            "updated_at_utc": timestamp(),
            "model": MODEL,
            "dimensions": DIMENSIONS,
            "unique_vectors_complete": done,
            "unique_vectors_total": self.total,
            "progress_percent": round(done / self.total * 100, 3),
            "new_vectors_this_run": new_done,
            "elapsed_seconds_this_run": round(elapsed, 3),
            "active_seconds_total": round(self.previous_seconds + elapsed, 3),
            "eta_seconds": round(eta, 1) if eta else None,
            "successful_api_batches": calls or 0,
            "known_api_tokens": tokens,
            "unknown_attempts": unknown or 0,
            "quota_reserved_or_used": quota_used(self.db),
            "free_quota_start": self.quota["free_remaining_tokens"],
            "free_safety_reserve": self.quota["safety_reserve_tokens"],
            "free_budget_limit": self.budget,
            "free_only": True,
            "paid_spend_authorized_usd": 0,
            "expected_paid_spend_usd": 0,
            "actual_billed_usd": None,
            "inflight_batches": len(self.futures),
            "cpu_seconds_this_run": round(time.process_time() - self.cpu_start, 3),
            "peak_rss_bytes": rss,
            "failure": self.failure,
            "manifest": str(self.manifest_path),
            "limits": "Usage covers received successful responses. Unknown requests retain a conservative token reservation. Account billing is checked separately.",
        }
        atomic_json(self.output / "progress.json", result)
        page = '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10"><title>Эмбеддинг Voyage</title><style>body{font:18px/1.6 system-ui;max-width:950px;margin:40px auto}progress{width:100%;height:30px}pre{white-space:pre-wrap}</style><h1>Полный эмбеддинг Voyage</h1>'
        page += (
            f"<p>{done:,} / {self.total:,} векторов · {result['progress_percent']}% · {html.escape(state)}</p><progress value='{done}' max='{self.total}'></progress><p>Только бесплатная квота. Разрешённые платные расходы: $0.</p><pre>"
            + html.escape(json.dumps(result, ensure_ascii=False, indent=2))
            + "</pre>"
        )
        (self.output / "progress.html").write_text(page, encoding="utf-8")
        print(
            json_text(
                {
                    k: result[k]
                    for k in [
                        "state",
                        "unique_vectors_complete",
                        "progress_percent",
                        "known_api_tokens",
                        "elapsed_seconds_this_run",
                        "eta_seconds",
                        "inflight_batches",
                        "unknown_attempts",
                    ]
                }
            ),
            flush=True,
        )
        return result

    def run(self):
        queue = deque(
            (r[0], 0, 0.0)
            for r in self.db.execute(
                "SELECT DISTINCT batch_id FROM queue WHERE batch_id IS NOT NULL ORDER BY batch_id"
            )
        )
        state = "running"
        self.snapshot(state)
        last_report = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while queue or self.futures:
                if (self.output / "PAUSE").exists():
                    self.stop_requested = True
                blocked = False
                while (
                    queue
                    and len(self.futures) < self.workers
                    and not self.stop_requested
                ):
                    batch_id, retry, ready_at = queue[0]
                    if ready_at > time.monotonic():
                        break
                    rows = self.pending(batch_id)
                    if not rows:
                        queue.popleft()
                        continue
                    reservation = reserved_tokens(sum(r[4] for r in rows), len(rows))
                    if quota_used(self.db) + reservation > self.budget:
                        blocked = True
                        break
                    try:
                        texts = self.request_data(rows)
                    except Exception:
                        self.failure = "input_validation_failed"
                        self.stop_requested = True
                        break
                    queue.popleft()
                    attempt = self.db.execute(
                        "INSERT INTO attempts(batch_id,started,state,reservation) VALUES (?,?,'inflight',?)",
                        (batch_id, timestamp(), reservation),
                    ).lastrowid
                    self.db.commit()
                    future = pool.submit(
                        embed, texts, "document", encoding="base64", max_attempts=1
                    )
                    self.futures[future] = (attempt, batch_id, retry, rows)
                if not self.futures:
                    if self.stop_requested or blocked:
                        state = (
                            "failed"
                            if self.failure
                            else (
                                "paused" if self.stop_requested else "free_quota_limit"
                            )
                        )
                        break
                    if queue:
                        time.sleep(min(1, max(0.01, queue[0][2] - time.monotonic())))
                        continue
                    break
                completed, _ = wait(
                    self.futures, timeout=1, return_when=FIRST_COMPLETED
                )
                for future in completed:
                    attempt, batch_id, retry, rows = self.futures.pop(future)
                    try:
                        vectors, usage = future.result()
                        matrix = np.asarray(vectors, dtype=np.float32)
                        if (
                            matrix.shape != (len(rows), DIMENSIONS)
                            or not np.isfinite(matrix).all()
                        ):
                            raise ValueError("Invalid vectors")
                        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                        if np.any(norms <= 0):
                            raise ValueError("Zero vectors")
                        matrix /= norms
                        self.db.executemany(
                            "INSERT INTO vectors VALUES (?,?,?,?)",
                            (
                                (r[0], v.tobytes(), "voyage", attempt)
                                for r, v in zip(rows, matrix)
                            ),
                        )
                        self.db.execute(
                            "UPDATE attempts SET state='done',finished=?,tokens=?,usage_json=? WHERE id=?",
                            (timestamp(), usage["tokens"], json_text(usage), attempt),
                        )
                        self.db.commit()
                        with (self.output / "api-usage.jsonl").open(
                            "a", encoding="utf-8"
                        ) as log:
                            log.write(
                                json_text(
                                    {
                                        "attempt_id": attempt,
                                        "batch_id": batch_id,
                                        **usage,
                                    }
                                )
                                + "\n"
                            )
                        self.current_tokens += usage["tokens"]
                        self.current_completed += len(rows)
                        self.current_requests += 1
                        if quota_used(self.db) > self.budget:
                            self.failure = "free_quota_accounting_limit"
                            self.stop_requested = True
                    except Exception as exc:
                        self.db.rollback()
                        code = re.search(r"Voyage HTTP (\d{3})", str(exc))
                        status = int(code[1]) if code else None
                        rejected = status in {400, 401, 403, 404, 413, 422, 429}
                        error = "http_" + str(status) if status else type(exc).__name__
                        self.db.execute(
                            "UPDATE attempts SET state=?,finished=?,error=? WHERE id=?",
                            (
                                "rejected" if rejected else "unknown",
                                timestamp(),
                                error,
                                attempt,
                            ),
                        )
                        self.db.commit()
                        print(
                            json_text(
                                {
                                    "batch_failed": batch_id,
                                    "error": error,
                                    "token_reservation_kept": not rejected,
                                }
                            ),
                            flush=True,
                        )
                        if status in {400, 401, 403, 404, 413, 422} or retry >= 5:
                            self.failure = error
                            self.stop_requested = True
                        else:
                            queue.append(
                                (
                                    batch_id,
                                    retry + 1,
                                    time.monotonic() + min(60, 4 * 2**retry),
                                )
                            )
                if time.monotonic() - last_report >= 10:
                    self.snapshot("draining" if self.stop_requested else "running")
                    last_report = time.monotonic()
            if state == "running":
                state = (
                    "failed"
                    if self.failure
                    else ("paused" if self.stop_requested else "complete")
                )
        if (
            state == "complete"
            and self.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
            != self.total
        ):
            state = "failed"
            self.failure = "incomplete_vector_coverage"
        self.db.execute(
            "UPDATE runs SET finished=?,seconds=?,state=? WHERE id=?",
            (timestamp(), time.monotonic() - self.started, state, self.run_id),
        )
        self.db.commit()
        result = self.snapshot(state)
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return result

    def close(self):
        for db in self.sources.values():
            db.close()
        self.db.close()
        self.lock.close()


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quota", type=Path, required=True)
    p.add_argument(
        "--cache",
        type=Path,
        help="Previous full embedding directory; unnecessary when resuming",
    )
    p.add_argument("--concurrency", type=int, default=4)
    a = p.parse_args()
    worker = Worker(a.manifest, a.output, a.quota, a.cache, a.concurrency)

    def stop(signum, frame):
        worker.stop_requested = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        result = worker.run()
    finally:
        worker.close()
    raise SystemExit(0 if result["state"] == "complete" else 2)


if __name__ == "__main__":
    main()
