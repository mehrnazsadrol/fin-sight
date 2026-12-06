from __future__ import annotations

import re
from typing import Callable, Collection, Mapping, Sequence

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
DEFAULT_MATCH_THRESHOLD = 0.5
RECALL_KS = (1, 3, 4, 5)
PRIMARY_MATCHER = "overlap"


def token_set(text: str) -> frozenset[str]:
    return frozenset(TOKEN_PATTERN.findall(text.lower()))


def overlap_coefficient(evidence: frozenset[str], chunk: frozenset[str]) -> float:
    smaller = min(len(evidence), len(chunk))
    return len(evidence & chunk) / smaller if smaller else 0.0


def jaccard(evidence: frozenset[str], chunk: frozenset[str]) -> float:
    union = evidence | chunk
    return len(evidence & chunk) / len(union) if union else 0.0


def containment(evidence: frozenset[str], chunk: frozenset[str]) -> float:
    return len(evidence & chunk) / len(evidence) if evidence else 0.0


MATCHERS: dict[str, Callable[[frozenset[str], frozenset[str]], float]] = {
    PRIMARY_MATCHER: overlap_coefficient,
    "jaccard": jaccard,
    "containment": containment,
}


def gold_chunk_ids(
    doc_chunks: Mapping[str, str],
    evidence_text: str,
    method: str,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> set[str]:
    match = MATCHERS[method]
    evidence = token_set(evidence_text)
    return {
        chunk_id
        for chunk_id, text in doc_chunks.items()
        if match(evidence, token_set(text)) >= threshold
    }


def recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[Collection[str]],
    k: int,
) -> float:
    gold_sets = [set(ids) for ids in gold_ids if ids]
    if not gold_sets:
        raise ValueError("no matchable gold evidence")
    top_k = set(retrieved_ids[:k])
    return sum(bool(top_k & gold) for gold in gold_sets) / len(gold_sets)
