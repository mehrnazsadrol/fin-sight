from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.check_contamination import jaccard, token_set
from src.eval.numeric_scorer import extract_numbers, numeric_match
from src.prompt_template import MAX_CHUNK_TOKENS, REFUSAL_TEXT, format_prompt
from src.rag.chunker import get_tokenizer
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

RAW_PATH = "data/finqa_train_raw.json"
CLEAN_PATH = "data/finqa_train_clean.jsonl"
OUTPUT_PATH = "data/raft_train.jsonl"
STATS_PATH = "data/raft_train_stats.json"
MANIFEST_PATH = "data/index_manifest.json"
K_DISTRACTORS = 3
RETRIEVAL_TOP_K = 20
JACCARD_MAX = 0.3
REFUSAL_FRACTION = 0.25
GOLD_TOKEN_BUDGET = MAX_CHUNK_TOKENS
PROMPT_TOKEN_LIMIT = 1024
P95_LIMIT = 1024
MIN_RECORDS = 6000


def per_id_rng(seed: int, record_id: str) -> random.Random:
    return random.Random(f"{seed}:{record_id}")


def parse_finqa_id(record_id: str) -> tuple[str, str]:
    parts = record_id.split("/")
    ticker = parts[0] if parts else "UNKNOWN"
    fy = parts[1] if len(parts) > 1 and parts[1].isdigit() else "unknown"
    return ticker, fy


def load_gold_inds(raw_path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(raw_path).open() as handle:
        raw_records = json.load(handle)
    by_id: dict[str, dict[str, Any]] = {}
    for raw in raw_records:
        qa = raw.get("qa") or {}
        by_id[raw["id"]] = {
            "pre_text": raw.get("pre_text") or [],
            "post_text": raw.get("post_text") or [],
            "table": raw.get("table") or [],
            "gold_inds": qa.get("gold_inds") or {},
        }
    return by_id


def linearize_row(row: Sequence[str]) -> str:
    return " | ".join(str(cell).strip() for cell in row)


def build_gold_chunk_text(
    raw: Mapping[str, Any],
    tokenizer: Any,
    budget: int = GOLD_TOKEN_BUDGET,
) -> str:
    sentences = list(raw["pre_text"]) + list(raw["post_text"])
    table = raw["table"]
    text_indices: list[int] = []
    table_indices: list[int] = []
    for key in raw["gold_inds"]:
        prefix, _, index_text = key.rpartition("_")
        if not index_text.isdigit():
            continue
        index = int(index_text)
        if prefix == "text" and index < len(sentences):
            text_indices.append(index)
        elif prefix == "table" and index < len(table):
            table_indices.append(index)
    table_lines = []
    if table_indices and table:
        if 0 not in table_indices:
            table_lines.append(linearize_row(table[0]))
        table_lines.extend(linearize_row(table[i]) for i in sorted(set(table_indices)))

    def count(parts: Sequence[str]) -> int:
        return len(tokenizer.encode(" ".join(parts), add_special_tokens=False))

    if not text_indices:
        window_start, window_end = 0, 0
        if sentences:
            window_end = 1
    else:
        window_start = min(text_indices)
        window_end = max(text_indices) + 1
    while True:
        parts = sentences[window_start:window_end] + table_lines
        if count(parts) > budget:
            break
        grew = False
        if window_start > 0:
            candidate = sentences[window_start - 1 : window_end] + table_lines
            if count(candidate) <= budget:
                window_start -= 1
                grew = True
        if window_end < len(sentences):
            candidate = sentences[window_start : window_end + 1] + table_lines
            if count(candidate) <= budget:
                window_end += 1
                grew = True
        if not grew:
            break
    return " ".join(sentences[window_start:window_end] + table_lines).strip()


def filter_distractor_candidates(
    candidates: Sequence[Any],
    gold_text: str,
    gold_answer_numeric: float | None,
    gold_answer_text: str = "",
    exclude_ticker_fy: tuple[str, str] | None = None,
) -> list[Any]:
    gold_tokens = token_set(gold_text)
    kept = []
    for chunk in candidates:
        if jaccard(token_set(chunk.text), gold_tokens) > JACCARD_MAX:
            continue
        if gold_answer_numeric is not None and numeric_match(
            extract_numbers(chunk.text), gold_answer_numeric, gold_answer_text
        ):
            continue
        if exclude_ticker_fy is not None:
            metadata = chunk.metadata
            if (
                str(metadata.get("ticker")) == exclude_ticker_fy[0]
                and str(metadata.get("fy")) == exclude_ticker_fy[1]
            ):
                continue
        kept.append(chunk)
    return kept


def chunk_to_prompt_map(chunk: Any) -> dict[str, Any]:
    metadata = chunk.metadata
    return {
        "text": chunk.text,
        "ticker": metadata.get("ticker", "UNKNOWN"),
        "filing": metadata.get("filing", "10-K"),
        "fy": metadata.get("fy", "unknown"),
        "section": metadata.get("section", "unknown"),
        "chunk_id": metadata.get("chroma_id") or metadata.get("chunk_id", ""),
    }


def assemble_record(
    record: Mapping[str, Any],
    gold_text: str,
    distractors: Sequence[Any],
    has_gold: bool,
    tokenizer: Any,
    seed: int,
) -> dict[str, Any]:
    rng = per_id_rng(seed, record["id"])
    ticker, fy = parse_finqa_id(record["id"])
    chunk_maps = [chunk_to_prompt_map(chunk) for chunk in distractors]
    gold_map = {
        "text": gold_text,
        "ticker": ticker,
        "filing": "10-K",
        "fy": fy,
        "section": "context",
        "chunk_id": f"gold_{record['id']}",
    }
    if has_gold:
        chunk_maps.append(gold_map)
    rng.shuffle(chunk_maps)
    prompt = format_prompt(record["question"], chunk_maps, tokenizer)
    if has_gold:
        gold_position = chunk_maps.index(gold_map) + 1
        answer = (
            f"{record['gold_answer_prose']} "
            f"[doc_{gold_position}] ({gold_map['section']})"
        )
    else:
        gold_position = 0
        answer = REFUSAL_TEXT
    return {
        "id": record["id"],
        "prompt": prompt,
        "answer": answer,
        "has_gold": has_gold,
        "gold_position": gold_position,
        "distractor_ids": [
            chunk_map["chunk_id"]
            for chunk_map in chunk_maps
            if chunk_map["chunk_id"] and not chunk_map["chunk_id"].startswith("gold_")
        ],
    }


def prompt_token_count(prompt: str, tokenizer: Any) -> int:
    return len(tokenizer.encode(prompt, add_special_tokens=False))


def percentile(sorted_values: Sequence[int], fraction: float) -> int:
    if not sorted_values:
        return 0
    index = min(int(fraction * len(sorted_values)), len(sorted_values) - 1)
    return sorted_values[index]


def build_all(
    records: Sequence[Mapping[str, Any]],
    raw_by_id: Mapping[str, Mapping[str, Any]],
    retrieve_fn: Any,
    tokenizer: Any,
    seed: int = DEFAULT_SEED,
    refusal_fraction: float = REFUSAL_FRACTION,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(records, key=lambda record: record["id"])
    refusal_count = round(refusal_fraction * len(ordered))
    global_rng = random.Random(seed)
    refusal_ids = set(
        global_rng.sample([record["id"] for record in ordered], refusal_count)
    )
    outputs = []
    stats = {
        "n_records": 0,
        "n_refusal": 0,
        "n_missing_gold_inds": 0,
        "n_pool_starved": 0,
        "n_k_reduced": 0,
    }
    token_counts = []
    for record in ordered:
        record_id = record["id"]
        raw = raw_by_id.get(record_id)
        if raw is None or not raw["gold_inds"]:
            stats["n_missing_gold_inds"] += 1
            raw = raw or {
                "pre_text": [record["context_text"]],
                "post_text": [],
                "table": record.get("context_tables") or [],
                "gold_inds": {},
            }
        gold_text = build_gold_chunk_text(raw, tokenizer)
        has_gold = record_id not in refusal_ids
        ticker, fy = parse_finqa_id(record_id)
        candidates = retrieve_fn(record["question"]) or []
        filtered = filter_distractor_candidates(
            candidates,
            gold_text,
            record.get("gold_answer_numeric"),
            gold_answer_text=record.get("gold_answer_prose", ""),
            exclude_ticker_fy=None if has_gold else (ticker, fy),
        )
        rng = per_id_rng(seed, record_id)
        k = min(K_DISTRACTORS, len(filtered))
        if k < K_DISTRACTORS:
            stats["n_pool_starved"] += 1
        distractors = rng.sample(filtered, k) if k else []
        output = assemble_record(
            record, gold_text, distractors, has_gold, tokenizer, seed
        )
        tokens = prompt_token_count(output["prompt"], tokenizer)
        while tokens > PROMPT_TOKEN_LIMIT and len(distractors) > 1:
            distractors = distractors[:-1]
            stats["n_k_reduced"] += 1
            output = assemble_record(
                record, gold_text, distractors, has_gold, tokenizer, seed
            )
            tokens = prompt_token_count(output["prompt"], tokenizer)
        token_counts.append(tokens)
        stats["n_records"] += 1
        if not has_gold:
            stats["n_refusal"] += 1
        outputs.append(output)
    token_counts.sort()
    stats["refusal_fraction"] = (
        stats["n_refusal"] / stats["n_records"] if stats["n_records"] else 0.0
    )
    stats["prompt_tokens"] = {
        "p50": percentile(token_counts, 0.50),
        "p90": percentile(token_counts, 0.90),
        "p95": percentile(token_counts, 0.95),
        "max": token_counts[-1] if token_counts else 0,
    }
    return outputs, stats


def corpus_chunk_denominator(manifest_path: str | Path = MANIFEST_PATH) -> int:
    manifest = json.loads(Path(manifest_path).read_text())
    return int(manifest["totals"]["corpus_chunks"])


def write_outputs(
    outputs: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any],
    output_path: str | Path,
    stats_path: str | Path,
) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    with temp.open("w") as handle:
        for record in outputs:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    temp.replace(out)
    stats_file = Path(stats_path)
    stats_temp = stats_file.with_suffix(".tmp")
    stats_temp.write_text(json.dumps(dict(stats), indent=2, sort_keys=True) + "\n")
    stats_temp.replace(stats_file)


def validate(outputs: Sequence[Mapping[str, Any]], stats: Mapping[str, Any]) -> None:
    if len(outputs) < MIN_RECORDS:
        raise ValueError(f"Expected >= {MIN_RECORDS} records, got {len(outputs)}")
    fraction = stats["refusal_fraction"]
    if not 0.20 <= fraction <= 0.30:
        raise ValueError(f"Refusal fraction {fraction:.3f} outside [0.20, 0.30]")
    p95 = stats["prompt_tokens"]["p95"]
    if p95 > P95_LIMIT:
        raise ValueError(f"p95 prompt tokens {p95} exceeds {P95_LIMIT}")


def make_corpus_retriever() -> Any:
    from src.rag.indexer import SentenceTransformerEncoder
    from src.rag.retriever import open_collection, retrieve

    collection = open_collection()
    encoder = SentenceTransformerEncoder()

    def retrieve_fn(question: str) -> list[Any] | None:
        return retrieve(
            question,
            collection,
            encoder,
            top_k=RETRIEVAL_TOP_K,
            min_score=0.0,
            source_set="corpus",
        )

    return retrieve_fn


def load_clean_records(path: str | Path, limit: int | None = None) -> list[dict]:
    with Path(path).open() as handle:
        records = [json.loads(line) for line in handle]
    return records[:limit] if limit is not None else records


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", default=CLEAN_PATH)
    parser.add_argument("--raw", default=RAW_PATH)
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument("--stats", default=STATS_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-validate", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    records = load_clean_records(args.clean, args.limit)
    raw_by_id = load_gold_inds(args.raw)
    tokenizer = get_tokenizer()
    retrieve_fn = make_corpus_retriever()
    logger.info("Building RAFT examples for %d records", len(records))
    outputs, stats = build_all(
        records, raw_by_id, retrieve_fn, tokenizer, seed=args.seed
    )
    stats["corpus_chunk_denominator"] = corpus_chunk_denominator()
    stats["seed"] = args.seed
    if not args.skip_validate:
        validate(outputs, stats)
    write_outputs(outputs, stats, args.output, args.stats)
    logger.info(
        "Wrote %d records (refusal %.1f%%, p95 tokens %d) to %s",
        len(outputs),
        stats["refusal_fraction"] * 100,
        stats["prompt_tokens"]["p95"],
        args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
