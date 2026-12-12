"""Append-only float32 matrix. Old committed prefixes are never overwritten."""

import os
from pathlib import Path

from .voyage import DIMENSIONS

ROW_BYTES = DIMENSIONS * 4


class VectorWriter:
    def __init__(self, path, rows=1):
        self.path = Path(path)
        self.rows = rows
        if not self.path.exists():
            if rows != 1:
                raise ValueError("Committed vector matrix is missing")
            self.path.write_bytes(bytes(ROW_BYTES))
        self.stream = self.path.open("r+b")
        if self.path.stat().st_size < rows * ROW_BYTES:
            self.stream.close()
            raise ValueError("Committed vector matrix is incomplete")
        self.stream.truncate(rows * ROW_BYTES)
        self.stream.seek(0, 2)

    def append(self, blob):
        if len(blob) != ROW_BYTES:
            raise ValueError("Invalid matrix vector length")
        slot = self.rows
        self.stream.write(blob)
        self.rows += 1
        return slot

    def sync(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def rollback(self, rows):
        self.stream.flush()
        self.stream.truncate(rows * ROW_BYTES)
        self.stream.seek(0, 2)
        self.rows = rows
        self.sync()

    def close(self):
        self.stream.close()
