import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from onec_mcp.common import digest, json_text
from onec_mcp.full_embedding import Worker, quota_used
from onec_mcp.pipeline import file_hash
from onec_mcp.voyage import MODEL, DIMENSIONS


class FullEmbeddingTests(unittest.TestCase):
    def fixture(self, root, budget=1000000):
        ready, corpus, out = (root / name for name in ("ready", "corpus", "out"))
        for d in (ready, corpus):
            d.mkdir()
        (corpus / "summary.json").write_text("{}", encoding="utf-8")
        c = sqlite3.connect(corpus / "corpus.sqlite", uri=True)
        c.execute("CREATE TABLE fragments(id TEXT PRIMARY KEY,embedding_input TEXT)")
        registry = sqlite3.connect(ready / "inputs.sqlite", uri=True)
        registry.execute(
            "CREATE TABLE jobs(job_key TEXT PRIMARY KEY,input_sha256 TEXT,corpus TEXT,fragment_id TEXT,document_tokens INTEGER,raw_tokens INTEGER,batch_id INTEGER)"
        )
        for i in range(2):
            text = f"Документ {i}: тестовая процедура"
            sha = digest(text.encode())
            key = digest(json_text([MODEL, DIMENSIONS, "document", sha]).encode())
            c.execute("INSERT INTO fragments VALUES (?,?)", (str(i), text))
            registry.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?)",
                (key, sha, "configuration", str(i), 10, 5, i + 1),
            )
        c.commit()
        c.close()
        registry.commit()
        registry.close()
        m = {
            "ready": True,
            "profile": {
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "dtype": "float32",
                "input_type": "document",
                "query_input_type": "query",
                "encoding": "base64",
                "truncation": False,
            },
            "corpora": {
                "configuration": {
                    "directory": str(corpus),
                    "summary_sha256": file_hash(corpus / "summary.json"),
                }
            },
            "input_registry_sha256": file_hash(ready / "inputs.sqlite"),
        }
        manifest = ready / "manifest.json"
        manifest.write_text(json.dumps(m), encoding="utf-8")
        q = ready / "quota.json"
        q.write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "paid_spend_authorized_usd": 0,
                    "free_remaining_tokens": budget + 1000000,
                    "safety_reserve_tokens": 1000000,
                }
            ),
            encoding="utf-8",
        )
        return manifest, out, q, None, corpus

    def test_pause_resume_never_reembeds_committed_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            calls = []

            def fake(texts, input_type, **kwargs):
                calls.extend(texts)
                if len(calls) == 1:
                    (args[1] / "PAUSE").touch()
                return np.ones((len(texts), DIMENSIONS), dtype=np.float32).tolist(), {
                    "tokens": 5 * len(texts),
                    "inputs": len(texts),
                }

            with patch("onec_mcp.full_embedding.embed", side_effect=fake):
                w = Worker(*args[:4], 1)
                r = w.run()
                w.close()
                self.assertEqual(r["state"], "paused")
                self.assertEqual(r["unique_vectors_complete"], 1)
                (args[1] / "PAUSE").unlink()
                w = Worker(*args[:4], 1)
                r = w.run()
                w.close()
                self.assertEqual(r["state"], "complete")
                self.assertEqual(r["known_api_tokens"], 10)
                w = Worker(*args[:4], 1)
                r = w.run()
                w.close()
                self.assertEqual(r["new_vectors_this_run"], 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(set(calls)), 2)

    def test_quota_guard_prevents_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp), budget=1)
            with patch("onec_mcp.full_embedding.embed") as call:
                w = Worker(*args[:4], 4)
                r = w.run()
                w.close()
            self.assertEqual(r["state"], "free_quota_limit")
            call.assert_not_called()

    def test_unknown_outcome_keeps_free_token_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp), budget=50)
            with patch(
                "onec_mcp.full_embedding.embed", side_effect=TimeoutError
            ) as call:
                w = Worker(*args[:4], 1)
                r = w.run()
                self.assertGreater(quota_used(w.db), 0)
                w.close()
            self.assertEqual(r["state"], "free_quota_limit")
            self.assertEqual(r["unknown_attempts"], 1)
            self.assertEqual(call.call_count, 1)

    def test_changed_input_is_blocked_before_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            c = sqlite3.connect(args[-1] / "corpus.sqlite", uri=True)
            c.execute("UPDATE fragments SET embedding_input='changed'")
            c.commit()
            c.close()
            with patch("onec_mcp.full_embedding.embed") as call:
                w = Worker(*args[:4], 1)
                r = w.run()
                w.close()
            self.assertEqual(r["state"], "failed")
            self.assertEqual(r["failure"], "input_validation_failed")
            call.assert_not_called()
