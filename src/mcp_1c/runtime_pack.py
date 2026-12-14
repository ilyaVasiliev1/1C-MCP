"""Export a standalone search reader snapshot. Never modify builder databases."""

import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .common import file_lock
from .neo4j import graph_lock
from .search_index import MATRIX_FILES, state
from .voyage import DIMENSIONS


def size(path):
    if not path.exists() or path.is_symlink():
        return 0
    return sum(
        f.stat().st_size for f in path.rglob("*") if not f.is_symlink() and f.is_file()
    )


def reader(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def inspect_index(root):
    root = root.resolve()
    pointer = root / "runtime/search-current.json"
    pointer_data = json.loads(pointer.read_text())
    if Path(pointer_data.get("index", "")).as_posix() != "processing/search":
        raise ValueError("Expected published processing/search")
    if (root / "runtime/neo4j-publication.json").exists():
        raise ValueError("Unfinished graph publication")
    index = root / "processing/search"
    manifest = json.loads((index / "manifest.json").read_text())
    if manifest.get("format") != "self-contained" or not manifest.get("ready"):
        raise ValueError("Expected ready self-contained index")
    with reader(index / "index.sqlite") as db:
        info = state(db)
    if (
        not info
        or pointer_data.get("generation") != info.get("generation")
        or not info.get("ready")
        or any(
            info.get(k) != manifest.get(k)
            for k in (
                "graph",
                "generation",
                "graph_build_id",
                "vector_file",
                "vector_rows",
                "seq",
            )
        )
    ):
        raise ValueError("Manifest and committed index disagree")
    if (
        info.get("vector_file") not in MATRIX_FILES
        or not info.get("generation")
        or not info.get("graph_build_id")
    ):
        raise ValueError("Missing version or unsupported vector path")
    if Path(info.get("graph", "")).as_posix() not in {
        "../../knowledge/graph",
        "../graph",
        "../../processing/graph",
    }:
        raise ValueError("Unsupported graph path")
    graph = (index / info["graph"]).resolve()
    if (
        not graph.is_relative_to(root)
        or graph == root
        or graph.relative_to(root).as_posix()
        not in {"knowledge/graph", "processing/graph"}
    ):
        raise ValueError("Expected a relative graph inside data_dir")
    with reader(graph / "staging.sqlite") as db:
        builds = db.execute("SELECT name FROM nodes WHERE kind='Build'").fetchall()
    if builds != [(info["graph_build_id"],)]:
        raise ValueError("Graph and search disagree")
    if not isinstance(info.get("vector_rows"), int) or info["vector_rows"] < 1:
        raise ValueError("Invalid vector count")
    length = info["vector_rows"] * DIMENSIONS * 4
    if length <= 0 or (index / info["vector_file"]).stat().st_size < length:
        raise ValueError("Incomplete matrix")
    return {
        "graph_build_id": info["graph_build_id"],
        "generation": info["generation"],
        "graph": Path(info["graph"]).as_posix(),
        "vector_bytes": length,
        "vector_file": info["vector_file"],
    }


def status(root, neo=None):
    try:
        info = dict(inspect_index(root), local_index_consistent=True)
    except (ValueError, KeyError, OSError, sqlite3.Error):
        info = {"local_index_consistent": False}
    groups = {
        name: size(root / name)
        for name in (
            "processing/search",
            "processing/embeddings",
            "knowledge/graph",
            "processing/graph",
            "knowledge/configuration",
            "knowledge/registry",
            "knowledge/reference",
            "knowledge/index",
            "knowledge/embeddings",
            "configuration",
            "archive",
            "runtime",
        )
    }
    neo = neo or root / "neo4j"
    groups["neo4j"] = size(neo)
    return dict(
        **info,
        components_bytes=groups,
        data_dir_bytes=size(root),
        neo4j_present=(neo / "data").is_dir(),
        free_bytes=shutil.disk_usage(root).free,
    )


def compact(source, target, build):
    with reader(source) as src, closing(sqlite3.connect(target)) as dst:
        src.execute("BEGIN")
        dst.execute(
            "CREATE TABLE nodes(id TEXT PRIMARY KEY,kind TEXT,name TEXT) WITHOUT ROWID"
        )
        dst.executemany(
            "INSERT INTO nodes VALUES(?,?,?)",
            src.execute(
                "SELECT id,CASE WHEN kind='Build' THEN kind END,CASE WHEN kind='Build' THEN name END FROM nodes"
            ),
        )
        dst.execute("CREATE INDEX builds ON nodes(kind) WHERE kind='Build'")
        if dst.execute("SELECT name FROM nodes WHERE kind='Build'").fetchall() != [
            (build,)
        ]:
            raise ValueError("Graph changed during export")
        dst.commit()


def pack(root, output):
    root = root.resolve()
    output = output.parent.resolve() / output.name
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(root):
        raise ValueError("Choose a new directory outside data_dir")
    index = root / "processing/search"
    if not index.is_dir():
        raise ValueError("Missing search index")
    with (
        file_lock(index / ".lock", exclusive=False, label="Search index"),
        graph_lock(),
    ):
        info = inspect_index(root)
        if shutil.disk_usage(output.parent).free < size(index) + max(
            512 * 1024**2, size(index) // 10
        ):
            raise ValueError("Insufficient free space")
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp).resolve()
            dest = stage / "processing/search"
            dest.mkdir(parents=True)
            graph = (dest / info["graph"]).resolve()
            graph.mkdir(parents=True)
            compact(
                index / info["graph"] / "staging.sqlite",
                graph / "staging.sqlite",
                info["graph_build_id"],
            )
            with (
                reader(index / "index.sqlite") as src,
                closing(sqlite3.connect(dest / "index.sqlite")) as db,
            ):
                src.backup(db)
                db.execute("PRAGMA journal_mode=DELETE")
                if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("Invalid SQLite snapshot")
            with (
                (index / info["vector_file"]).open("rb") as src,
                (dest / info["vector_file"]).open("xb") as dst,
            ):
                remaining = info["vector_bytes"]
                while remaining:
                    data = src.read(min(remaining, 4 * 1024**2))
                    if not data:
                        raise ValueError("Truncated matrix")
                    dst.write(data)
                    remaining -= len(data)
            shutil.copyfile(index / "manifest.json", dest / "manifest.json")
            (stage / "runtime").mkdir()
            (stage / "runtime/search-current.json").write_text(
                json.dumps(
                    {"index": "processing/search", "generation": info["generation"]}
                )
            )
            if inspect_index(stage) != info or inspect_index(root) != info:
                raise ValueError("Snapshot changed")
            result = dict(
                **info,
                reader_bytes=size(stage),
                graph_keys_bytes=size(graph),
                includes_neo4j=False,
            )
            (stage / "reader-only.json").write_text(json.dumps(result))
            if output.exists():
                raise FileExistsError(output)
            stage.rename(output)
            return result
