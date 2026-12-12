"""Reproducible retrieval evaluation. Not collected by unittest; API requires a flag.

python tests/evaluate_retrieval.py --config settings.toml --index PATH --cases PATH \
  --query-vectors PATH/query-vectors.npy --output PATH/results.json
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from mcp_1c import settings
from mcp_1c.common import digest, write_json_atomic
from mcp_1c.query_embeddings import QueryEncoder
from mcp_1c.search import Search
from mcp_1c.search_common import identifier
from mcp_1c.voyage import MODEL, DIMENSIONS


def relevant(hit, expected):
    if isinstance(expected, dict):
        expected = [expected]
    for target in expected:
        matched = True
        for key, value in target.items():
            actual = (
                hit.get("canonical")
                if key == "path"
                else hit["source"].get(key)
                if key in {"source_path", "namespace"}
                else hit.get(key)
            )
            matched = matched and (
                identifier(actual or "") == identifier(value)
                if key == "path"
                else actual == value
            )
        if matched:
            return True
    return False


def evaluate(index, cases, vectors, *, allow_api=False):
    methods = {
        "exact": dict(mode="exact"),
        "text_plain": dict(mode="text", lexical_stemming=False),
        "text": dict(mode="text"),
        "vector": dict(mode="vector"),
        "hybrid": dict(mode="hybrid"),
    }
    engine = Search(index)
    result = {}
    try:
        for name, options in methods.items():
            rows = []
            for case in cases:
                filters = {
                    k: v
                    for k, v in case.get("filters", {}).items()
                    if k in {"kind", "owner"}
                }
                start = time.perf_counter()
                response = engine.search(
                    case["query"],
                    corpus=case.get("corpus", "all"),
                    limit=10,
                    graph=False,
                    origin="evaluation",
                    allow_api=allow_api,
                    vector=vectors[case["query"]],
                    **filters,
                    **options,
                )
                rank = next(
                    (
                        i + 1
                        for i, h in enumerate(response["hits"])
                        if relevant(h, case["expected"])
                    ),
                    None,
                )
                rows.append(
                    dict(
                        id=case["id"],
                        split=case.get("split", "controls"),
                        group=case.get("group", "semantic"),
                        first_relevant_rank=rank,
                        seconds=time.perf_counter() - start,
                        query_embedding=response["query_embedding"],
                        reranking=response.get("reranking"),
                    )
                )
            summaries = {}
            for split in sorted({r["split"] for r in rows}):
                selected = [r for r in rows if r["split"] == split]
                summaries[split] = dict(
                    cases=len(selected),
                    mrr10=sum(
                        1 / r["first_relevant_rank"] if r["first_relevant_rank"] else 0
                        for r in selected
                    )
                    / len(selected),
                    hit5=sum(
                        bool(r["first_relevant_rank"] and r["first_relevant_rank"] <= 5)
                        for r in selected
                    )
                    / len(selected),
                    hit10=sum(r["first_relevant_rank"] is not None for r in selected)
                    / len(selected),
                    p50_ms=float(np.percentile([r["seconds"] for r in selected], 50))
                    * 1000,
                    p95_ms=float(np.percentile([r["seconds"] for r in selected], 95))
                    * 1000,
                )
            result[name] = dict(summary=summaries, cases=rows)
    finally:
        engine.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--query-vectors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-api", action="store_true")
    args = parser.parse_args()
    settings.load(args.config)
    cases = json.loads(args.cases.read_text())["cases"]
    if not cases or len(cases) > 256:
        raise ValueError("Expected 1..256 labelled cases")
    texts = list(dict.fromkeys(c["query"] for c in cases))
    metadata = args.query_vectors.with_suffix(".json")
    if args.query_vectors.exists():
        info = json.loads(metadata.read_text())
        matrix = np.load(args.query_vectors, allow_pickle=False)
        if (
            info["model"] != MODEL
            or info["dimensions"] != DIMENSIONS
            or matrix.shape != (len(info["queries"]), DIMENSIONS)
        ):
            raise ValueError("Evaluation vector profile mismatch")
        vectors = {q: matrix[i] for i, q in enumerate(info["queries"])}
        if any(q not in vectors for q in texts):
            raise ValueError("Frozen vectors do not cover every case")
    else:
        if not args.allow_api:
            raise ValueError("Supply frozen vectors or explicitly use --allow-api")
        encoder = QueryEncoder(args.index)
        matrix = []
        try:
            for start in range(0, len(texts), 64):
                batch, _ = encoder.encode_many(texts[start : start + 64])
                matrix.extend(batch)
        finally:
            encoder.close()
        args.query_vectors.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.query_vectors, np.asarray(matrix, dtype=np.float32))
        write_json_atomic(
            metadata,
            dict(
                model=MODEL,
                dimensions=DIMENSIONS,
                queries=texts,
                query_hashes=[digest(q.encode()) for q in texts],
                purpose="evaluation only, never production cache",
            ),
        )
        vectors = dict(zip(texts, matrix))
    result = evaluate(args.index, cases, vectors, allow_api=args.allow_api)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        args.output,
        dict(
            methods=result,
            note="Small partial relevance controls, not exhaustive recall or a universal quality guarantee.",
        ),
    )
    print(json.dumps({k: v["summary"] for k, v in result.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
