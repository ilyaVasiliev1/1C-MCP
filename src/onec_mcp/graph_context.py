"""Bounded traversal of confirmed graph relations; never executes 1C code."""

import json

from .neo4j import query


RELATIONS = [
    "READS_FROM",
    "HAS_QUERY",
    "HAS_SCHEMA",
    "HAS_DATASET",
    "USES_DATA_SOURCE",
    "DERIVES_FROM_FIELD",
    "REFERENCES_DATA",
    "CALLS",
    "HAS_LAYOUT",
    "HAS_MODULE",
    "DECLARES",
    "USES_FIELD",
    "HAS_FORMULA",
    "HAS_FIELD",
]


def expand(seeds, depth=2, max_nodes=24, max_edges=40):
    if not 0 <= depth <= 5 or not 1 <= max_nodes <= 100 or not 1 <= max_edges <= 200:
        raise ValueError("Invalid graph traversal budget")
    frontier = list(dict.fromkeys(seeds))[:max_nodes]
    seen = set(frontier)
    nodes = {}
    edges = []
    truncated = False
    priority = " ".join(f"WHEN '{kind}' THEN {i}" for i, kind in enumerate(RELATIONS))
    for level in range(depth):
        if not frontier:
            break
        rows = query(
            "UNWIND $ids AS id MATCH (n:GraphNode {id:id})-[r]-(m:GraphNode) "
            "WHERE type(r) IN $types WITH n,m,startNode(r).id AS source,endNode(r).id AS target,type(r) AS relation,r.confidence AS confidence,"
            "collect(r.evidence_json)[..3] AS evidence,count(r) AS evidence_count "
            "RETURN source,target,m.id AS neighbor,m.name AS name,m.kind AS kind,m.namespace AS namespace,relation,confidence,evidence,evidence_count "
            f"ORDER BY CASE relation {priority} ELSE 99 END,source,target LIMIT $limit",
            {"ids": frontier, "types": RELATIONS, "limit": max_edges - len(edges) + 1},
        )
        following = []
        for row in rows:
            neighbor = row.get("neighbor", row["target"])
            if len(edges) >= max_edges or (
                neighbor not in seen and len(seen) >= max_nodes
            ):
                truncated = True
                continue
            edge = {k: row[k] for k in ("source", "target", "relation", "confidence")}
            edge["evidence"] = [json.loads(e) for e in row.get("evidence", [])]
            edge["evidence_count"] = row["evidence_count"]
            if not any(
                (e["source"], e["target"], e["relation"], e["confidence"])
                == (
                    edge["source"],
                    edge["target"],
                    edge["relation"],
                    edge["confidence"],
                )
                for e in edges
            ):
                edges.append(edge)
            nodes[neighbor] = {
                "node_id": neighbor,
                "name": row["name"],
                "kind": row["kind"],
                "namespace": row.get("namespace"),
            }
            if neighbor not in seen:
                seen.add(neighbor)
                following.append(neighbor)
        frontier = following
    return {
        "available": True,
        "nodes": list(nodes.values()),
        "edges": edges,
        "truncated": truncated,
        "depth_limit": depth,
        "depth_limit_reached": bool(frontier),
        "note": "Static confirmed/labelled relations only; unresolved calls are not invented",
    }
