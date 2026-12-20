from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from scripts.fetch_finqa_filings import finqa_key
from src.eval.retrieval_metrics import overlap_coefficient, token_set
from src.prompt_template import MAX_CHUNK_TOKENS, truncate_to_tokens
from src.rag.chunker import get_tokenizer
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

RAW_PATH = "data/finqa_train_raw.json"
DEFAULT_SEC_DIR = "data/finqa_sec"
MIN_PAGE_OVERLAP = 0.3
MIN_ACCESSION_MARGIN = 0.05
WEAK_INTEGER_MAX = 100
YEAR_RANGE = (1990, 2030)
TABLE_OPS = ("table_average", "table_max", "table_min", "table_sum")

_STEP = re.compile(r"(?P<op>[a-z_]+)\((?P<args>[^)]*)\)")
_OPERAND = re.compile(r"^-?\d+(?:\.\d+)?%?$")
_TEXT_NUMBER = re.compile(r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?")
_TRAILING_NUMBER = re.compile(r"[\d,.]+$")


def program_steps(program: str) -> list[tuple[str, list[str]]]:
    return [
        (match.group("op"), [arg.strip() for arg in match.group("args").split(",")])
        for match in _STEP.finditer(program)
    ]


def program_operands(program: str) -> list[str] | None:
    operands: list[str] = []
    for op, args in program_steps(program):
        if op in TABLE_OPS:
            return None
        for arg in args:
            if _OPERAND.match(arg) and arg not in operands:
                operands.append(arg)
    return operands


def operand_value(operand: str) -> tuple[float, int]:
    text = operand.rstrip("%")
    decimals = len(text.split(".")[1]) if "." in text else 0
    return abs(float(text)), decimals


def number_spans(text: str) -> list[tuple[float, int, int]]:
    return [
        (float(match.group(0).replace(",", "")), match.start(), match.end())
        for match in _TEXT_NUMBER.finditer(text)
    ]


def text_values(text: str) -> list[float]:
    return [value for value, _, _ in number_spans(text)]


def is_weak_operand(operand: str) -> bool:
    text = operand.rstrip("%")
    if "." in text:
        return False
    value = abs(int(text))
    return value <= WEAK_INTEGER_MAX or YEAR_RANGE[0] <= value <= YEAR_RANGE[1]


def strong_operands(operands: Sequence[str]) -> list[str]:
    return [operand for operand in operands if not is_weak_operand(operand)]


def holds_operand(values: Sequence[float], operand: str) -> bool:
    target, _ = operand_value(operand)
    return any(
        math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-9) for value in values
    )


def holds_all_operands(text: str, operands: Sequence[str]) -> bool:
    values = text_values(text)
    return all(holds_operand(values, operand) for operand in operands)


def page_text(raw: Mapping[str, Any]) -> str:
    rows = [" ".join(str(cell) for cell in row) for row in raw.get("table") or []]
    return " ".join(
        [*(raw.get("pre_text") or []), *(raw.get("post_text") or []), *rows]
    )


def locate(
    raw: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    min_page_overlap: float = MIN_PAGE_OVERLAP,
    min_accession_margin: float = MIN_ACCESSION_MARGIN,
) -> dict[str, Any]:
    operands = program_operands(raw["qa"]["program"])
    if operands is None:
        return {"status": "table_op"}
    if not operands:
        return {"status": "no_operands"}
    required = strong_operands(operands)
    if not required:
        return {"status": "weak_operands", "operands": operands}
    if not chunks:
        return {"status": "no_filing"}
    matching = [
        chunk for chunk in chunks if holds_all_operands(chunk["rendered"], required)
    ]
    if not matching:
        n_full = sum(holds_all_operands(chunk["text"], required) for chunk in chunks)
        status = "cut_by_cap" if n_full else "no_chunk"
        return {"status": status, "n_matching": 0, "n_matching_full": n_full}
    page_tokens = token_set(page_text(raw))
    scored = sorted(
        (
            (overlap_coefficient(page_tokens, token_set(chunk["rendered"])), chunk)
            for chunk in matching
        ),
        key=lambda pair: pair[0],
        reverse=True,
    )
    best_overlap, best = scored[0]
    rivals = [
        overlap for overlap, chunk in scored if chunk["accession"] != best["accession"]
    ]
    margin = best_overlap - rivals[0] if rivals else None
    result = {
        "n_matching": len(matching),
        "n_accessions": len({chunk["accession"] for chunk in matching}),
        "page_overlap": round(best_overlap, 4),
        "accession_margin": None if margin is None else round(margin, 4),
        "chunk_id": best["chunk_id"],
        "accession": best["accession"],
        "section": best["section"],
        "operands": operands,
        "required_operands": required,
    }
    if best_overlap < min_page_overlap:
        result["status"] = "weak_match"
    elif margin is not None and margin < min_accession_margin:
        result["status"] = "ambiguous_filing"
    else:
        result["status"] = "ok"
    return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def chunks_for_key(sec_dir: Path, ticker: str, year: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted((sec_dir / "chunks").glob(f"{ticker}_{year}_*.jsonl")):
        chunks.extend(read_jsonl(path))
    return chunks


def visible_text(text: str, rendered: str) -> str:
    if rendered == text:
        return rendered
    return _TRAILING_NUMBER.sub("", rendered.rstrip())


def with_rendered(
    chunks: Sequence[Mapping[str, Any]], render: Callable[[str], str]
) -> list[dict[str, Any]]:
    return [
        {**chunk, "rendered": visible_text(chunk["text"], render(chunk["text"]))}
        for chunk in chunks
    ]


def cap_renderer(chunk_cap: int) -> Callable[[str], str]:
    tokenizer = get_tokenizer()
    return lambda text: truncate_to_tokens(text, tokenizer, chunk_cap)


def locate_all(
    raw_records: Iterable[Mapping[str, Any]],
    sec_dir: Path,
    wanted_keys: set[tuple[str, int]],
    render: Callable[[str], str],
    min_page_overlap: float = MIN_PAGE_OVERLAP,
    min_accession_margin: float = MIN_ACCESSION_MARGIN,
) -> list[dict[str, Any]]:
    cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
    results: list[dict[str, Any]] = []
    for raw in raw_records:
        key = finqa_key(raw["id"])
        if key is None or key not in wanted_keys:
            continue
        if key not in cache:
            cache[key] = with_rendered(chunks_for_key(sec_dir, *key), render)
        result = locate(raw, cache[key], min_page_overlap, min_accession_margin)
        results.append({"id": raw["id"], "ticker": key[0], "year": key[1], **result})
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=RAW_PATH)
    parser.add_argument("--sec-dir", default=DEFAULT_SEC_DIR)
    parser.add_argument("--min-page-overlap", type=float, default=MIN_PAGE_OVERLAP)
    parser.add_argument(
        "--min-accession-margin", type=float, default=MIN_ACCESSION_MARGIN
    )
    parser.add_argument("--chunk-cap", type=int, default=MAX_CHUNK_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args(argv)
    set_seed(args.seed)
    sec_dir = Path(args.sec_dir)
    report = json.loads((sec_dir / "fetch_report.json").read_text())
    if not report.get("complete", False):
        logger.warning(
            "fetch_report.json is partial: %s of %s filing keys done",
            report.get("n_keys_done"),
            report.get("n_keys"),
        )
    wanted = {(entry["ticker"], int(entry["year"])) for entry in report["keys"]}
    raw_records = json.loads(Path(args.raw).read_text())
    results = locate_all(
        raw_records,
        sec_dir,
        wanted,
        cap_renderer(args.chunk_cap),
        args.min_page_overlap,
        args.min_accession_margin,
    )
    output = sec_dir / "gold_locations.jsonl"
    output.write_text(
        "".join(
            json.dumps({**row, "chunk_cap": args.chunk_cap}, sort_keys=True) + "\n"
            for row in results
        )
    )
    counts = Counter(row["status"] for row in results)
    (sec_dir / "gold_locations_summary.json").write_text(
        json.dumps(
            {
                "n_questions": len(results),
                "status_counts": dict(counts),
                "min_page_overlap": args.min_page_overlap,
                "min_accession_margin": args.min_accession_margin,
                "fetch_complete": bool(report.get("complete", False)),
                "chunk_cap": args.chunk_cap,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    logger.info("Gold location status: %s", dict(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
