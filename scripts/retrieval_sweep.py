from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from scripts.eval_retrieval import load_filing_chunks
from src.eval.bootstrap import bootstrap_mean_ci, paired_bootstrap_diff_ci
from src.eval.retrieval_metrics import (
    DEFAULT_MATCH_THRESHOLD,
    PRIMARY_MATCHER,
    gold_chunk_ids,
    token_set,
)
from src.prompt_template import (
    _DOC_HEADER,
    _PROMPT_STRUCTURE,
    MAX_CHUNK_TOKENS,
    SYSTEM_INSTRUCTION,
    truncate_to_tokens,
)
from src.rag.chunker import get_tokenizer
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
DEFAULT_PROMPT_TOKEN_BUDGET = 1400
CURRENT_COMBO = f"k4_cap{MAX_CHUNK_TOKENS}"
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


def doc_header(index: int, metadata: Mapping[str, Any]) -> str:
    return _DOC_HEADER.format(
        index=index,
        ticker=metadata.get("ticker", "UNKNOWN"),
        filing=metadata.get("filing", "10-K"),
        fy=metadata.get("fy", "unknown"),
        section=metadata.get("section", "unknown"),
    )


def prompt_text(
    question: str,
    retrieved_ids: Sequence[str],
    metadata: Mapping[str, Mapping[str, Any]],
    truncated_texts: Mapping[str, str],
    k: int,
) -> str:
    blocks = [
        f"{doc_header(index, metadata[chunk_id])}\n{truncated_texts[chunk_id]}"
        for index, chunk_id in enumerate(retrieved_ids[:k], start=1)
    ]
    user = "\n\n".join([*blocks, f"Question: {question}"])
    return _PROMPT_STRUCTURE.format(system=SYSTEM_INSTRUCTION, user=user)


def prompt_tokens(
    question: str,
    retrieved_ids: Sequence[str],
    metadata: Mapping[str, Mapping[str, Any]],
    truncated_texts: Mapping[str, str],
    tokenizer: Any,
    k: int,
) -> int:
    text = prompt_text(question, retrieved_ids, metadata, truncated_texts, k)
    return len(tokenizer.encode(text, add_special_tokens=False))


def truncate_all(
    texts: Mapping[str, str], tokenizer: Any, cap: int | None
) -> dict[str, str]:
    return {
        chunk_id: text if cap is None else truncate_to_tokens(text, tokenizer, cap)
        for chunk_id, text in texts.items()
    }


def question_grid(
    question: str,
    retrieved_ids: Sequence[str],
    full_texts: Mapping[str, str],
    metadata: Mapping[str, Mapping[str, Any]],
    evidence: Sequence[tuple[str, Collection[str]]],
    tokenizer: Any,
    ks: Sequence[int] = KS,
    caps: Sequence[int | None] = CAPS,
) -> dict[str, dict[str, Any]]:
    grid: dict[str, dict[str, Any]] = {}
    for cap in caps:
        truncated = truncate_all(full_texts, tokenizer, cap)
        for k in ks:
            grid[f"k{k}_cap{cap_label(cap)}"] = {
                "k": k,
                "cap": cap,
                "coverage": evidence_coverage(
                    retrieved_ids, full_texts, truncated, evidence, k
                ),
                "prompt_tokens": prompt_tokens(
                    question, retrieved_ids, metadata, truncated, tokenizer, k
                ),
            }
    return grid


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(math.ceil(fraction * len(ordered)) - 1, 0)
    return float(ordered[index])


def summarize(
    rows: Sequence[Mapping[str, Any]],
    budget: int = DEFAULT_PROMPT_TOKEN_BUDGET,
    seed: int = DEFAULT_SEED,
    baseline: str = CURRENT_COMBO,
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    baseline_coverage = [float(row["grid"][baseline]["coverage"]) for row in rows]
    for combo in rows[0]["grid"]:
        cells = [row["grid"][combo] for row in rows]
        coverage = [float(cell["coverage"]) for cell in cells]
        tokens = [float(cell["prompt_tokens"]) for cell in cells]
        p95 = percentile(tokens, 0.95)
        summary[combo] = {
            "k": cells[0]["k"],
            "cap": cells[0]["cap"],
            "coverage": bootstrap_mean_ci(coverage, seed=seed),
            "coverage_vs_current": paired_bootstrap_diff_ci(
                coverage, baseline_coverage, seed=seed
            ),
            "prompt_tokens_mean": sum(tokens) / len(tokens),
            "prompt_tokens_p95": p95,
            "within_budget": p95 <= budget,
        }
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--budget", type=int, default=DEFAULT_PROMPT_TOKEN_BUDGET)
    parser.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    collection = open_collection(args.db_path)
    encoder = SentenceTransformerEncoder()
    tokenizer = get_tokenizer()
    questions = [
        json.loads(line) for line in Path(args.eval_set).read_text().splitlines()
    ]
    max_k = max(KS)
    rows: dict[str, list[dict[str, Any]]] = {scope: [] for scope in SCOPES}
    skipped: list[str] = []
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
            skipped.append(item["question_id"])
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
            metadata = {
                str(chunk.metadata["chroma_id"]): chunk.metadata for chunk in chunks
            }
            rows[scope].append(
                {
                    "question_id": item["question_id"],
                    "retrieved_ids": ids,
                    "grid": question_grid(
                        item["question"], ids, texts, metadata, evidence, tokenizer
                    ),
                }
            )
        if index % 25 == 0:
            logger.info("Swept %d/%d questions", index, len(questions))
    result = {
        "config": {
            "eval_set": args.eval_set,
            "n_questions": len(questions),
            "n_scored": len(questions) - len(skipped),
            "skipped_question_ids": skipped,
            "current_combo": CURRENT_COMBO,
            "ks": list(KS),
            "caps": [cap_label(cap) for cap in CAPS],
            "primary_matcher": PRIMARY_MATCHER,
            "match_threshold": args.threshold,
            "survival_fraction": SURVIVAL_FRACTION,
            "prompt_token_budget": args.budget,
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
