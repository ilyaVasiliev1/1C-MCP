"""Read a validated full embedding cache for incremental reuse."""

import json
from pathlib import Path
import sqlite3

import numpy as np

from .voyage import MODEL, DIMENSIONS


def rows(directory):
    directory = Path(directory).resolve()
    profile = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if (
        not profile.get("vectors_ready")
        or profile["model"] != MODEL
        or profile["dimensions"] != DIMENSIONS
    ):
        raise ValueError("Reusable full vector cache profile mismatch")
    db = sqlite3.connect(
        (directory / "vectors.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        for key, blob in db.execute("SELECT job_key,vector FROM vectors"):
            if len(blob) != DIMENSIONS * 4:
                raise ValueError("Invalid cached vector dimensions")
            v = np.frombuffer(blob, dtype=np.float32)
            if not np.isfinite(v).all() or not np.isclose(
                np.linalg.norm(v), 1, atol=1e-4
            ):
                raise ValueError("Invalid cached vector")
            yield key, blob
    finally:
        db.close()
