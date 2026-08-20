from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.rag.prompt_formatter import parse_response_citations


def citation_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    cited = 0
    valid = 0
    for record in records:
        citations = parse_response_citations(record["prediction"])
        if not citations:
            continue
        cited += 1
        n_docs = len(record["retrieved_chunk_ids"])
        if all(1 <= index <= n_docs for index in citations):
            valid += 1
    return {
        "n": n,
        "cited": cited,
        "citation_rate": cited / n if n else 0.0,
        "citation_validity_rate": valid / cited if cited else 0.0,
    }
