"""Validate the local platform corpus and export inspectable source examples."""

import json
from pathlib import Path
import sqlite3

from .common import digest
from .configuration_processing import file_hash


def validate(directory):
    directory = Path(directory).resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(
        (directory / "corpus.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    checks = {
        "successful_full_build": summary["success"] and summary["mode"] == "full",
        "page_count": db.execute("SELECT count(*) FROM pages").fetchone()[0]
        == summary["pages"],
        "topic_count": db.execute("SELECT count(*) FROM topics").fetchone()[0]
        == summary["topics"],
        "fragment_count": db.execute("SELECT count(*) FROM fragments").fetchone()[0]
        == summary["fragments"],
        "source_books_unchanged": all(
            file_hash(Path(b["source"])) == b["sha256"] for b in summary["books"]
        ),
        "topic_parents": db.execute(
            "SELECT count(*) FROM topics t LEFT JOIN pages p ON p.id=t.page_id WHERE p.id IS NULL"
        ).fetchone()[0]
        == 0,
        "fragment_parents": db.execute(
            "SELECT count(*) FROM fragments f LEFT JOIN pages p ON p.id=f.page_id WHERE p.id IS NULL"
        ).fetchone()[0]
        == 0,
        "sqlite_integrity": db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
    }
    coverage_errors, hash_errors, pages_covered = 0, 0, 0
    current, covered, full = None, 0, ""
    rows = db.execute(
        "SELECT p.id,p.full_text,f.start,f.end,f.embedding_input,f.record_json FROM pages p LEFT JOIN fragments f ON f.page_id=p.id ORDER BY p.id,f.start"
    )
    for page_id, full_text, left, right, embedding_input, record_json in rows:
        if current != page_id:
            if current is not None:
                coverage_errors += covered != len(full)
                pages_covered += 1
            current, covered, full = page_id, 0, full_text
        if left is None:
            continue
        row = json.loads(record_json)
        if left > covered or row["text"] != full[left:right] or right <= left:
            coverage_errors += 1
        if (
            digest(embedding_input.encode()) != row["input_sha256"]
            or embedding_input.split("\n\n", 1)[1] != row["text"]
        ):
            hash_errors += 1
        covered = max(covered, right)
    if current is not None:
        coverage_errors += covered != len(full)
        pages_covered += 1
    checks["full_visible_text_coverage"] = (
        coverage_errors == 0 and pages_covered == summary["pages"]
    )
    checks["embedding_input_hashes"] = hash_errors == 0
    report = {
        "success": all(checks.values()),
        "checks": checks,
        "pages_checked_for_coverage": pages_covered,
        "coverage_errors": coverage_errors,
        "input_hash_errors": hash_errors,
        "embedding_api_calls": 0,
    }
    db.close()
    (directory / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
