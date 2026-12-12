"""Shared, deterministic lexical and ranking rules; no business-name rules."""

import re
import unicodedata

import numpy as np

from .metadata_names import normalize_name


STOPWORDS = set(
    "как где что чтобы нужно можно мне для это в и на по из с со у а или ли к о от при во какой какие каких который the a to of in how do i where what".split()
)
WORD = re.compile(r"\w+", re.UNICODE)
CAMEL = re.compile(r"([a-zа-яё0-9])([A-ZА-ЯЁ])")
RRF_K = 10
RRF_WEIGHTS = {"exact": 1.0, "text": 1.0, "vector": 2.0}


def identifier(value):
    value = unicodedata.normalize("NFC", value).strip()
    value = re.sub(r"\(\s*\)$", "", value)
    value = re.sub(r"\s*\.\s*", ".", value)
    return normalize_name(value).casefold()


def expand_identifiers(value):
    def expand(m):
        word = m[0]
        split = CAMEL.sub(r"\1 \2", word)
        return word if split == word else word + " " + split

    return WORD.sub(expand, value)


def expression(query):
    words = [
        w
        for w in WORD.findall(expand_identifiers(query).casefold())
        if w not in STOPWORDS
    ]
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in dict.fromkeys(words))


def normalized(vector):
    v = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(v)
    if v.ndim != 1 or not np.isfinite(v).all() or norm <= 0:
        raise ValueError("Invalid query vector")
    return v / norm


def fusion(channels, k=RRF_K, weights=None):
    """Weighted RRF; semantic rank is stronger for natural-language discovery.

    These are retrieval defaults, not probabilities or business-specific rules.
    Fully qualified identifiers are routed directly by the search interface.
    """
    weights = RRF_WEIGHTS if weights is None else weights
    result = {}
    for channel, hits in channels.items():
        seen = set()
        for rank, hit in enumerate(hits, 1):
            did = hit["document_id"]
            if did in seen:
                continue
            seen.add(did)
            entry = result.setdefault(
                did,
                {
                    "document_id": did,
                    "score": 0.0,
                    "channels": {},
                    "chunk_id": hit["chunk_id"],
                    "_fragment_contribution": -1,
                },
            )
            contribution = weights.get(channel, 1.0) / (k + rank)
            entry["score"] += contribution
            entry["channels"][channel] = {"rank": rank, "score": hit["score"]}
            if (
                channel in {"vector", "text"}
                and contribution > entry["_fragment_contribution"]
            ):
                entry["chunk_id"] = hit["chunk_id"]
                entry["_fragment_contribution"] = contribution
    for entry in result.values():
        entry.pop("_fragment_contribution")
    return sorted(result.values(), key=lambda x: (-x["score"], x["document_id"]))


def convex_fusion(channels, alpha=0.5):
    """Min-max score interpolation; alpha is the vector weight, tuned on held-out data."""
    if not 0 <= alpha <= 1:
        raise ValueError("Fusion alpha must be between 0 and 1")
    result = {}
    for channel, hits in channels.items():
        if not hits:
            continue
        values = [h["score"] for h in hits]
        low, high = min(values), max(values)
        weight = {"text": 1 - alpha, "vector": alpha, "exact": 1}.get(channel, 0)
        for rank, hit in enumerate(hits, 1):
            score = (hit["score"] - low) / (high - low) if high > low else 1
            contribution = weight * score
            item = result.setdefault(
                hit["document_id"],
                dict(
                    document_id=hit["document_id"],
                    chunk_id=hit["chunk_id"],
                    score=0,
                    channels={},
                    _best=-1,
                ),
            )
            item["score"] += contribution
            item["channels"][channel] = dict(rank=rank, score=hit["score"])
            if channel in {"text", "vector"} and contribution > item["_best"]:
                item["chunk_id"] = hit["chunk_id"]
                item["_best"] = contribution
    for item in result.values():
        item.pop("_best")
    return sorted(result.values(), key=lambda x: (-x["score"], x["document_id"]))
