import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from onec_mcp.vector_cache import rows
from onec_mcp.voyage import MODEL, DIMENSIONS


class VectorReuseTests(unittest.TestCase):
    def test_full_cache_profile_and_corrupt_vector_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            profile = {"vectors_ready": True, "model": MODEL, "dimensions": DIMENSIONS}
            (p / "summary.json").write_text(json.dumps(profile), encoding="utf-8")
            c = sqlite3.connect(p / "vectors.sqlite", uri=True)
            c.execute("CREATE TABLE vectors(job_key,vector)")
            c.execute(
                "INSERT INTO vectors VALUES (?,?)",
                (
                    "key",
                    (np.ones(DIMENSIONS, dtype=np.float32) / np.sqrt(DIMENSIONS))
                    .astype(np.float32)
                    .tobytes(),
                ),
            )
            c.commit()
            self.assertEqual(next(rows(p))[0], "key")
            c.execute("UPDATE vectors SET vector=x'00'")
            c.commit()
            c.close()
            with self.assertRaises(ValueError):
                list(rows(p))
            profile["dimensions"] = 512
            (p / "summary.json").write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaises(ValueError):
                list(rows(p))
