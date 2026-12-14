import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from mcp_1c.runtime_pack import inspect_index, pack, status


class ReaderPackageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "data"
        self.out = Path(tmp.name) / "reader"
        idx = self.root / "processing/search"
        graph = self.root / "knowledge/graph"
        for folder in (idx, graph, self.root / "runtime"):
            folder.mkdir(parents=True)
        self.ptr = self.root / "runtime/search-current.json"
        self.ptr.write_text(
            json.dumps({"index": "processing/search", "generation": "A"})
        )
        (self.root / "runtime/query-usage.sqlite").write_text("private")
        info = {
            "ready": True,
            "seq": 1,
            "generation": "A",
            "graph": "../../knowledge/graph",
            "graph_build_id": "X",
            "vector_rows": 1,
            "vector_file": "vectors.f32",
        }
        (idx / "manifest.json").write_text(
            json.dumps(dict(info, format="self-contained"))
        )
        self.vec = idx / "vectors.f32"
        self.vec.write_bytes(bytes(4096) + b"tail")
        with closing(sqlite3.connect(idx / "index.sqlite")) as db:
            db.execute("CREATE TABLE meta(key,value)")
            db.execute("INSERT INTO meta VALUES('current',?)", (json.dumps(info),))
            db.commit()
        self.graph = graph / "staging.sqlite"
        with closing(sqlite3.connect(self.graph)) as db:
            db.executescript(
                "CREATE TABLE nodes(id,kind,name); INSERT INTO nodes VALUES('1','Build','X'),('2','Source','private');"
            )

    def test_snapshot(self):
        pack(self.root, self.out)
        self.assertEqual(inspect_index(self.out), inspect_index(self.root))
        self.assertEqual(
            (self.out / "processing/search/vectors.f32").stat().st_size, 4096
        )
        self.assertFalse((self.out / "runtime/query-usage.sqlite").exists())
        with closing(
            sqlite3.connect(self.out / "knowledge/graph/staging.sqlite")
        ) as db:
            self.assertEqual(
                db.execute("SELECT id,name FROM nodes ORDER BY id").fetchall(),
                [("1", "X"), ("2", None)],
            )
        with self.assertRaises(ValueError):
            pack(self.root, self.out)

    def test_fail_closed(self):
        self.vec.write_bytes(b"short")
        self.assertFalse(status(self.root)["local_index_consistent"])
        with self.assertRaisesRegex(ValueError, "matrix"):
            pack(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_wrong_graph(self):
        with closing(sqlite3.connect(self.graph)) as db:
            db.executescript("UPDATE nodes SET name='Y' WHERE kind='Build';")
        with self.assertRaisesRegex(ValueError, "disagree"):
            pack(self.root, self.out)

    def test_pointer(self):
        self.ptr.write_text(
            json.dumps({"index": "processing/search", "generation": "B"})
        )
        with self.assertRaisesRegex(ValueError, "disagree"):
            pack(self.root, self.out)

    def test_interrupted(self):
        with (
            patch(
                "mcp_1c.runtime_pack.shutil.copyfile",
                side_effect=OSError("interrupted"),
            ),
            self.assertRaises(OSError),
        ):
            pack(self.root, self.out)
        self.assertEqual(list(self.root.parent.iterdir()), [self.root])
