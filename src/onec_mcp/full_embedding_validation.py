"""Read-only validation of full vector coverage, source links and free usage."""

import argparse
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from .pipeline import file_hash
from .voyage import DIMENSIONS, MODEL


def vector_errors(rows):
    counts = {"dimension": 0, "nonfinite": 0, "not_normalized": 0}
    seen = 0
    for (blob,) in rows:
        seen += 1
        if len(blob) != DIMENSIONS * 4:
            counts["dimension"] += 1
            continue
        v = np.frombuffer(blob, dtype=np.float32)
        if not np.isfinite(v).all():
            counts["nonfinite"] += 1
        elif not np.isclose(np.linalg.norm(v), 1, atol=1e-4):
            counts["not_normalized"] += 1
    return seen, counts


def validate(directory, manifest):
    started = time.perf_counter()
    directory, manifest = Path(directory).resolve(), Path(manifest).resolve()
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(
        (directory / "vectors.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    db.execute(
        "ATTACH DATABASE ? AS plan",
        ((manifest.parent / "inputs.sqlite").resolve().as_uri() + "?mode=ro",),
    )
    expected = db.execute("SELECT COUNT(*) FROM plan.jobs").fetchone()[0]
    actual = db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    checks = {
        "worker_complete": progress["state"] == "complete",
        "expected_model_and_dimensions": progress["model"] == MODEL
        and progress["dimensions"] == DIMENSIONS,
        "all_unique_vectors": actual == expected,
        "no_missing_jobs": db.execute(
            "SELECT COUNT(*) FROM plan.jobs j LEFT JOIN vectors v USING(job_key) WHERE v.job_key IS NULL"
        ).fetchone()[0]
        == 0,
        "no_extra_vectors": db.execute(
            "SELECT COUNT(*) FROM vectors v LEFT JOIN plan.jobs j USING(job_key) WHERE j.job_key IS NULL"
        ).fetchone()[0]
        == 0,
        "all_input_fragments_resolve": db.execute(
            "SELECT COUNT(*) FROM plan.inputs i LEFT JOIN vectors v USING(job_key) WHERE v.job_key IS NULL"
        ).fetchone()[0]
        == 0,
        "registry_unchanged": file_hash(manifest.parent / "inputs.sqlite")
        == plan["input_registry_sha256"],
        "sqlite_integrity": db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
        "no_inflight_or_unknown_requests": db.execute(
            "SELECT COUNT(*) FROM attempts WHERE state IN ('inflight','unknown')"
        ).fetchone()[0]
        == 0,
        "free_quota_guard_obeyed": progress["quota_reserved_or_used"]
        <= progress["free_budget_limit"]
        and progress["paid_spend_authorized_usd"] == 0,
    }
    seen, errors = vector_errors(db.execute("SELECT vector FROM vectors"))
    checks["all_vectors_finite_normalized_1024"] = seen == expected and not any(
        errors.values()
    )
    graph = Path(plan["graph"]["directory"])
    db.execute(
        "ATTACH DATABASE ? AS graph",
        ((graph / "staging.sqlite").resolve().as_uri() + "?mode=ro",),
    )
    checks["configuration_node_links"] = (
        db.execute(
            "SELECT COUNT(*) FROM plan.inputs i LEFT JOIN graph.nodes n ON n.id=i.node_id WHERE i.corpus='configuration' AND n.id IS NULL"
        ).fetchone()[0]
        == 0
    )
    ref = Path(plan["corpora"]["reference"]["directory"])
    db.execute(
        "ATTACH DATABASE ? AS reference",
        ((ref / "corpus.sqlite").resolve().as_uri() + "?mode=ro",),
    )
    checks["reference_page_links"] = (
        db.execute(
            "SELECT COUNT(*) FROM plan.inputs i LEFT JOIN reference.pages p ON p.id=i.document_id WHERE i.corpus='reference' AND p.id IS NULL"
        ).fetchone()[0]
        == 0
    )
    for label, info in plan["corpora"].items():
        checks[label + "_corpus_version_unchanged"] = (
            file_hash(Path(info["directory"]) / "summary.json")
            == info["summary_sha256"]
        )
    coverage = dict(
        db.execute(
            "SELECT i.corpus,COUNT(*) FROM plan.inputs i JOIN vectors v USING(job_key) GROUP BY i.corpus"
        )
    )
    origins = dict(db.execute("SELECT origin,COUNT(*) FROM vectors GROUP BY origin"))
    tokens, batches = db.execute(
        "SELECT SUM(tokens),COUNT(*) FROM attempts WHERE state='done'"
    ).fetchone()
    runs = [
        {
            "id": r[0],
            "started": r[1],
            "finished": r[2],
            "active_seconds": r[3],
            "state": r[4],
        }
        for r in db.execute(
            "SELECT id,started,finished,seconds,state FROM runs ORDER BY id"
        )
    ]
    billing_path = directory / "billing-final.json"
    billing = (
        json.loads(billing_path.read_text(encoding="utf-8"))
        if billing_path.exists()
        else None
    )
    checks["zero_paid_spend_confirmed"] = (
        billing is not None and billing["paid_spend_usd"] == 0
    )
    checks["free_quota_reconciled"] = (
        billing is not None
        and billing["ledger_reconciled"]
        and billing["free_remaining_tokens"] >= 0
    )
    vector_check_names = [
        name
        for name in checks
        if name
        not in {
            "no_inflight_or_unknown_requests",
            "zero_paid_spend_confirmed",
            "free_quota_reconciled",
        }
    ]
    vectors_ready = all(checks[name] for name in vector_check_names)
    account_audit_complete = (
        checks["no_inflight_or_unknown_requests"]
        and checks["zero_paid_spend_confirmed"]
        and checks["free_quota_reconciled"]
    )
    result = {
        "success": all(checks.values()),
        "vectors_ready": vectors_ready,
        "account_audit_complete": account_audit_complete,
        "status": "complete"
        if all(checks.values())
        else (
            "vectors_ready_account_audit_pending"
            if vectors_ready
            else "validation_failed"
        ),
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "dtype": "float32",
        "normalized": True,
        "graph_build_id": plan["graph"]["build_id"],
        "unique_vectors": actual,
        "fragment_coverage": coverage,
        "origins": origins,
        "successful_api_batches": batches,
        "api_tokens_full_run": tokens,
        "active_seconds_total": sum(r["active_seconds"] or 0 for r in runs),
        "runs": runs,
        "billing": billing,
        "checks": checks,
        "vector_errors": errors,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "storage": {
            "sqlite_bytes": (directory / "vectors.sqlite").stat().st_size,
            "raw_vectors_bytes": actual * DIMENSIONS * 4,
        },
        "notes": [
            "Vectors are stored beside the graph, linked via embedding-ready/inputs.sqlite",
            "Full hybrid retrieval/Neo4j ANN publication is a separate step; no live 1C data was queried",
        ],
    }
    db.close()
    (directory / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    result = validate(a.directory, a.manifest)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "success",
                    "unique_vectors",
                    "fragment_coverage",
                    "api_tokens_full_run",
                    "active_seconds_total",
                    "checks",
                    "vector_errors",
                )
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
