"""Per-process Voyage state. Only the background thread probes the query model."""

import threading
import time
from contextlib import closing

from . import settings, voyage
from .query_embeddings import QueryEncoder


def probe(purpose):
    try:
        if not settings.embedding_allowed(purpose) or (
            not voyage.local_enabled()
            and int(settings.get(f"voyage.{purpose}_token_budget", 0)) <= 0
        ):
            return "disabled"
        if purpose == "query":
            # Use normal token accounting. Never send an employee query as a probe.
            with closing(QueryEncoder(settings.index_path())) as encoder:
                encoder.encode("ok")
        else:
            if not voyage.local_enabled():
                settings.voyage_api_key()
            voyage.embed(["ok"], "document", max_attempts=1, timeout_seconds=2)
        return "available"
    except Exception as exc:  # noqa: BLE001 - never expose service responses or credentials
        if "Voyage HTTP 403" in str(exc):
            return "forbidden"
        return "unavailable"


class QueryHealth:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = "checking"
        self.checked = -1e9
        self.started = False
        self.version = 0

    def start(self):
        if not settings.embedding_allowed("query"):
            return
        with self.lock:
            if self.started:
                return
            self.started = True
            threading.Thread(
                target=self._loop, name="voyage-availability", daemon=True
            ).start()

    def _loop(self):
        while True:
            self.refresh()
            time.sleep(2)

    def refresh(self):
        with self.lock:
            now = time.monotonic()
            if now - self.checked < (300 if self.status == "available" else 60):
                return
            version = self.version
        result = probe("query")
        with self.lock:
            if self.version == version:
                self.status = result
                self.checked = time.monotonic()

    def allowed(self):
        # No waiting, I/O, or extra network round trip in the search path.
        return self.status == "available" and time.monotonic() - self.checked < 320

    def record(self, ok):
        with self.lock:
            self.version += 1
            self.status = "available" if ok else "unavailable"
            self.checked = time.monotonic()


queries = QueryHealth()
_document_lock = threading.Lock()
_last_check = -1e9
_last_result = "checking"


def documents(force=False):
    """Short-lived UI state. New updates always recheck before taking the maintenance lock."""
    global _last_check, _last_result
    with _document_lock:
        if force or time.monotonic() - _last_check >= 60:
            _last_result = probe("document")
            _last_check = time.monotonic()
        return _last_result
