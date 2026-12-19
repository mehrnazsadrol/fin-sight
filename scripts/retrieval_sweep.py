from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from scripts.eval_retrieval import load_filing_chunks
from src.eval.bootstrap import bootstrap_mean_ci
from src.eval.retrieval_metrics import (
    DEFAULT_MATCH_THRESHOLD,
    PRIMARY_MATCHER,
    gold_chunk_ids,
    token_set,
)
from src.prompt_template import MAX_CHUNK_TOKENS, truncate_to_tokens
from src.rag.indexer import DEFAULT_DB_PATH, SentenceTransformerEncoder
from src.rag.retriever import (
    DEFAULT_MIN_SCORE,
    open_collection,
    retrieve,
    retrieve_from_eval_doc,
)
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

DEFAULT_EVAL_SET = "data/financebench_eval.jsonl"
DEFAULT_OUTPUT = "results/retrieval_sweep.json"
SCOPES = ("shared", "document")
KS = (3, 4, 6, 8, 10)
CAPS = (MAX_CHUNK_TOKENS, 300, None)
DEFAULT_CHUNK_TOKEN_BUDGET = 1250
SURVIVAL_FRACTION = 0.5


def cap_label(cap: int | None) -> str:
    return "full" if cap is None else str(cap)


def survives_truncation(
    evidence_text: str,
    full_text: str,
    truncated_text: str,
    fraction: float = SURVIVAL_FRACTION,
) -> bool:
    evidence = token_set(evidence_text)
    shared_full = evidence & token_set(full_text)
    if not shared_full:
        return False
    shared_truncated = evidence & token_set(truncated_text)
    return len(shared_truncated) >= fraction * len(shared_full)


def evidence_coverage(
    retrieved_ids: Sequence[str],
    full_texts: Mapping[str, str],
    truncated_texts: Mapping[str, str],
    evidence: Sequence[tuple[str, Collection[str]]],
    k: int,
) -> float:
    matchable = [(text, set(gold)) for text, gold in evidence if gold]
    if not matchable:
        raise ValueError("no matchable gold evidence")
    top_k = retrieved_ids[:k]
    hits = 0
    for evidence_text, gold in matchable:
        if any(
            chunk_id in gold
            and survives_truncation(
                evidence_text, full_texts[chunk_id], truncated_texts[chunk_id]
            )
            for chunk_id in top_k
        ):
            hits += 1
    return hits / len(matchable)


def context_tokens(
    retrieved_ids: Sequence[str], token_counts: Mapping[str, int], k: int
) -> int:
    return sum(token_counts[chunk_id] for chunk_id in retrieved_ids[:k])


def truncate_all(
    texts: Mapping[str, str], tokenizer: Any, cap: int | None
) -> tuple[dict[str, str], dict[str, int]]:
    truncated: dict[str, str] = {}
    counts: dict[str, int] = {}
    for chunk_id, text in texts.items():
        shown = text if cap is None else truncate_to_tokens(text, tokenizer, cap)
        truncated[chunk_id] = shown
        counts[chunk_id] = len(tokenizer.encode(shown, add_special_tokens=False))
    return truncated, counts


def question_grid(
    retrieved_ids: Sequence[str],
    full_texts: Mapping[str, str],
    evidence: Sequence[tuple[str, Collection[str]]],
    tokenizer: Any,
    ks: Sequence[int] = KS,
    caps: Sequence[int | None] = CAPS,
) -> dict[str, dict[str, Any]]:
    grid: dict[str, dict[str, Any]] = {}
    for cap in caps:
        truncated, counts = truncate_all(full_texts, tokenizer, cap)
        for k in ks:
            grid[f"k{k}_cap{cap_label(cap)}"] = {
                "k": k,
                "cap": cap,
                "coverage": evidence_coverage(
                    retrieved_ids, full_texts, truncated, evidence, k
                ),
                "context_tokens": context_tokens(retrieved_ids, counts, k),
            }
    return grid


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    return float(ordered[min(int(fraction * len(ordered)), len(ordered) - 1)])


def summarize(
    rows: Sequence[Mapping[str, Any]],
    budget: int = DEFAULT_CHUNK_TOKEN_BUDGET,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for combo in rows[0]["grid"]:
        cells = [row["grid"][combo] for row in rows]
        tokens = [float(cell["context_tokens"]) for cell in cells]
        p95 = percentile(tokens, 0.95)
        summary[combo] = {
            "k": cells[0]["k"],
            "cap": cells[0]["cap"],
            "coverage": bootstrap_mean_ci(
                [float(cell["coverage"]) for cell in cells], seed=seed
            ),
            "context_tokens_mean": sum(tokens) / len(tokens),
            "context_tokens_p95": p95,
            "within_budget": p95 <= budget,
        }
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--budget", type=int, default=DEFAULT_CHUNK_TOKEN_BUDGET)
    parser.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from src.rag.chunker import get_tokenizer

    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    collection = open_collection(args.db_path)
    encoder = SentenceTransformerEncoder()
    tokenizer = get_tokenizer()
    questions = [json.loads(line) for line in Path(args.eval_set).open()]
    max_k = max(KS)
    rows: dict[str, list[dict[str, Any]]] = {scope: [] for scope in SCOPES}
    for index, item in enumerate(questions, start=1):
        filing_chunks = load_filing_chunks(collection, item["doc_name"])
        evidence = [
            (
                entry["evidence_text"],
                gold_chunk_ids(
                    filing_chunks,
                    entry["evidence_text"],
                    PRIMARY_MATCHER,
                    args.threshold,
                ),
            )
            for entry in item["evidence"]
        ]
        if not any(gold for _, gold in evidence):
            continue
        retrieved = {
            "shared": retrieve(item["question"], collection, encoder, top_k=max_k),
            "document": retrieve_from_eval_doc(
                item["question"], collection, encoder, item["doc_name"], top_k=max_k
            ),
        }
        for scope in SCOPES:
            chunks = retrieved[scope] or []
            ids = [str(chunk.metadata["chroma_id"]) for chunk in chunks]
            texts = {str(chunk.metadata["chroma_id"]): chunk.text for chunk in chunks}
            rows[scope].append(
                {
                    "question_id": item["question_id"],
                    "retrieved_ids": ids,
                    "grid": question_grid(ids, texts, evidence, tokenizer),
                }
            )
        if index % 25 == 0:
            logger.info("Swept %d/%d questions", index, len(questions))
    result = {
        "config": {
            "eval_set": args.eval_set,
            "ks": list(KS),
            "caps": [cap_label(cap) for cap in CAPS],
            "primary_matcher": PRIMARY_MATCHER,
            "match_threshold": args.threshold,
            "survival_fraction": SURVIVAL_FRACTION,
            "chunk_token_budget": args.budget,
            "min_score": DEFAULT_MIN_SCORE,
            "seed": args.seed,
        },
        "scopes": {
            scope: summarize(rows[scope], args.budget, args.seed) for scope in SCOPES
        },
        "per_question": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
