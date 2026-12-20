from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from scripts.convert_finqa import format_value
from scripts.fetch_finqa_filings import eval_tickers, finqa_key
from scripts.locate_finqa_gold import (
    number_spans,
    program_steps,
    strong_operands,
    visible_text,
)
from src.eval.numeric_scorer import extract_numbers, numeric_correct, numeric_match
from src.eval.retrieval_metrics import overlap_coefficient, token_set
from src.prompt_template import (
    MAX_CHUNK_TOKENS,
    PROMPT_TEMPLATE_HASH,
    REFUSAL_TEXT,
    format_prompt,
    truncate_to_tokens,
)
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

RAW_PATH = "data/finqa_train_raw.json"
MANIFEST_PATH = "data/index_manifest.json"
DEFAULT_SEC_DIR = "data/finqa_sec"
DEFAULT_OUT_DIR = "data/raft_v2"
N_DOCS = 4
REFUSAL_FRACTION = 0.25
SAME_FILING_SHARE = 0.5
VAL_FRACTION = 0.05
ANSWER_TOLERANCE = 0.01
MAX_QUOTES = 3
QUOTE_CONTEXT_CHARS = 90
MAX_TARGET_TOKENS = 160
MAX_ROW_TOKENS = 1536
SFT_MAX_ROW_TOKENS = 1024
SPECIAL_TOKEN_ALLOWANCE = 2
DISTRACTOR_FILINGS = 15
TOP_CANDIDATES = 8
SECTION_BONUS = 0.5
FORM_TYPE = "10-K"
LAYOUT_SAME_FILING = "same_filing"
LAYOUT_TWO_FILINGS = "two_filings"
LAYOUT_GOLD_ONLY = "gold_only"

SYMBOLS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "^"}
UNIT_PRESERVING_OPS = {"add", "subtract"}
UNIT_WINDOW_CHARS = 16
_SCALE_AFTER = re.compile(r"^\s*(thousand|million|billion)s?\b", re.IGNORECASE)


def parse_number(text: str) -> float | None:
    cleaned = str(text).strip().replace(",", "").replace("$", "")
    percent = cleaned.endswith("%")
    try:
        value = float(cleaned.rstrip("%").strip())
    except ValueError:
        return None
    return value / 100 if percent else value


def constant_value(argument: str) -> float | None:
    if not argument.startswith("const_"):
        return None
    rest = argument[len("const_") :]
    if rest == "m1":
        return -1.0
    return float(rest) if rest.isdigit() else None


def answer_value(answer_text: str) -> float | None:
    cleaned = str(answer_text).strip().replace(",", "").replace("$", "")
    try:
        return float(cleaned.rstrip("%").strip())
    except ValueError:
        return None


def stated_decimals(answer_text: str) -> int:
    digits = str(answer_text).strip().rstrip("%").replace(",", "")
    return len(digits.split(".")[1]) if "." in digits else 0


def scale_match(answer_text: str, exe_ans: float) -> float | None:
    stated = answer_value(answer_text)
    if stated is None:
        return None
    allowed = max(
        ANSWER_TOLERANCE * abs(stated), 0.5 * 10 ** (-stated_decimals(answer_text))
    )
    for factor in (1.0, 100.0, 0.01):
        candidate = exe_ans * factor
        same_sign = (candidate >= 0) == (stated >= 0) or stated == 0
        if same_sign and abs(candidate - stated) <= allowed + 1e-12:
            return factor
    return None


def answers_agree(answer_text: str, exe_ans: Any) -> bool:
    if isinstance(exe_ans, str):
        return exe_ans.strip().lower() == str(answer_text).strip().lower()
    if exe_ans is None:
        return False
    return scale_match(answer_text, float(exe_ans)) is not None


def argument_value(argument: str, results: Sequence[float | str]) -> float | None:
    if argument.startswith("#"):
        index = int(argument[1:])
        value = results[index] if index < len(results) else None
        return value if isinstance(value, float) else None
    constant = constant_value(argument)
    if constant is not None:
        return constant
    return parse_number(argument)


def apply_step(op: str, left: float, right: float) -> float | str | None:
    if op == "add":
        return left + right
    if op == "subtract":
        return left - right
    if op == "multiply":
        return left * right
    if op == "divide":
        return None if right == 0 else left / right
    if op == "exp":
        try:
            value = left**right
        except OverflowError:
            return None
        return value if isinstance(value, float) and math.isfinite(value) else None
    if op == "greater":
        return "yes" if left > right else "no"
    return None


def evaluate_program(program: str) -> float | str | None:
    results: list[float | str] = []
    for op, args in program_steps(program):
        if len(args) != 2:
            return None
        left = argument_value(args[0], results)
        right = argument_value(args[1], results)
        if left is None or right is None:
            return None
        value = apply_step(op, left, right)
        if value is None:
            return None
        results.append(value)
    return results[-1] if results else None


def argument_text(argument: str, expressions: Sequence[str]) -> str:
    if argument.startswith("#"):
        return f"({expressions[int(argument[1:])]})"
    constant = constant_value(argument)
    if constant is not None:
        return format_value(constant)
    return argument


def infix_expression(program: str) -> str | None:
    expressions: list[str] = []
    for op, args in program_steps(program):
        if len(args) != 2:
            return None
        if op == "greater":
            symbol = ">"
        elif op in SYMBOLS:
            symbol = SYMBOLS[op]
        else:
            return None
        left = argument_text(args[0], expressions)
        right = argument_text(args[1], expressions)
        expressions.append(f"{left} {symbol} {right}")
    return expressions[-1] if expressions else None


def operand_unit(text: str, operand: str) -> tuple[bool, str | None] | None:
    found = operand_span(text, operand)
    if found is None:
        return None
    start, end = found
    dollar = "$" in text[max(0, start - 3) : start]
    scale = _SCALE_AFTER.match(text[end : end + UNIT_WINDOW_CHARS])
    return dollar, scale.group(1).lower() if scale else None


def inherited_unit(
    text: str, operands: Sequence[str], program: str
) -> tuple[bool, str | None]:
    steps = program_steps(program)
    if not steps or any(op not in UNIT_PRESERVING_OPS for op, _ in steps):
        return False, None
    units = {operand_unit(text, operand) for operand in operands}
    unit = units.pop() if len(units) == 1 else None
    return unit if unit is not None else (False, None)


def display_answer(
    answer_text: str, value: Any, unit: tuple[bool, str | None] = (False, None)
) -> str:
    if isinstance(value, str):
        return value.capitalize()
    stated = re.sub(r"\s+", "", str(answer_text).strip())
    if stated.endswith("%"):
        return stated
    dollar, scale = unit
    prefix = "$" if dollar and not stated.startswith("$") else ""
    suffix = f" {scale}" if scale else ""
    return f"{prefix}{stated}{suffix}"


def format_result(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}"
    if abs(value) < 1:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def operand_span(text: str, operand: str) -> tuple[int, int] | None:
    target = abs(parse_number(operand.rstrip("%")) or 0.0)
    for value, start, end in number_spans(text):
        if math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-9):
            return start, end
    return None


def widen(text: str, start: int, end: int, context: int) -> tuple[int, int]:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    left = max(line_start, start - context)
    right = min(line_end, end + context)
    while left > line_start and not text[left - 1].isspace():
        left -= 1
    while right < line_end and not text[right].isspace():
        right += 1
    return left, right


def quote_spans(
    text: str, operands: Sequence[str], context: int = QUOTE_CONTEXT_CHARS
) -> list[str] | None:
    spans = []
    for operand in operands:
        found = operand_span(text, operand)
        if found is None:
            return None
        spans.append(widen(text, *found, context))
    merged: list[list[int]] = []
    for left, right in sorted(spans):
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return [text[left:right].strip() for left, right in merged]


def build_target(
    answer_text: str,
    program: str,
    value: Any,
    quotes: Sequence[str],
    position: int,
    section: str,
    unit: tuple[bool, str | None] = (False, None),
) -> str:
    expression = infix_expression(program)
    result = value if isinstance(value, str) else format_result(value)
    quoted = "; ".join(f'"{quote}"' for quote in quotes)
    answer = display_answer(answer_text, value, unit)
    return (
        f"From [doc_{position}] ({section}): {quoted}\n"
        f"Calculation: {expression} = {result}\n"
        f"Answer: {answer} [doc_{position}] ({section})"
    )


def is_clean_negative(
    shown: str, operands: Sequence[str], value: Any, answer_text: str
) -> bool:
    if any(operand_span(shown, operand) is not None for operand in operands):
        return False
    if isinstance(value, str):
        return True
    numbers = extract_numbers(shown)
    stated = answer_value(answer_text)
    if stated is not None and numeric_match(numbers, stated, str(answer_text)):
        return False
    return not numeric_match(numbers, float(value), str(value))


def prompt_doc(chunk: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "text": chunk["text"],
        "ticker": chunk["ticker"],
        "filing": chunk.get("filing", FORM_TYPE),
        "fy": chunk["fy"],
        "section": chunk["section"],
        "chunk_id": chunk["chunk_id"],
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def ticker_of(path: Path) -> str:
    return path.name.split("_", 1)[0]


class ChunkStore:
    def __init__(
        self,
        sec_dir: Path,
        render: Callable[[str], str],
        excluded_tickers: Iterable[str] = (),
    ):
        excluded = {ticker.upper() for ticker in excluded_tickers}
        self.chunk_dir = sec_dir / "chunks"
        self.paths = [
            path
            for path in sorted(self.chunk_dir.glob("*.jsonl"))
            if ticker_of(path).upper() not in excluded
        ]
        self._known = set(self.paths)
        self.render = render
        self._files: dict[Path, list[dict[str, Any]]] = {}
        self._shown: dict[str, tuple[str, str]] = {}
        self._tokens: dict[str, frozenset[str]] = {}

    def chunks(self, path: Path) -> list[dict[str, Any]]:
        if path not in self._files:
            self._files[path] = read_jsonl(path)
        return self._files[path]

    def filing_of(self, chunk_id: str) -> list[dict[str, Any]]:
        path = self.chunk_dir / f"{chunk_id.rsplit('_', 1)[0]}.jsonl"
        return self.chunks(path) if path in self._known else []

    def shown(self, chunk: Mapping[str, Any]) -> tuple[str, str]:
        key = chunk["chunk_id"]
        if key not in self._shown:
            rendered = self.render(chunk["text"])
            self._shown[key] = (rendered, visible_text(chunk["text"], rendered))
        return self._shown[key]

    def tokens(self, chunk: Mapping[str, Any]) -> frozenset[str]:
        key = chunk["chunk_id"]
        if key not in self._tokens:
            self._tokens[key] = token_set(self.shown(chunk)[1])
        return self._tokens[key]


def ranked_clean(
    store: ChunkStore,
    candidates: Iterable[Mapping[str, Any]],
    question: str,
    section: str,
    operands: Sequence[str],
    value: Any,
    answer_text: str,
    limit: int,
) -> list[Mapping[str, Any]]:
    question_tokens = token_set(question)
    scored = []
    for chunk in candidates:
        bonus = SECTION_BONUS if chunk["section"] == section else 0.0
        score = overlap_coefficient(question_tokens, store.tokens(chunk)) + bonus
        scored.append((score, chunk["chunk_id"], chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    clean: list[Mapping[str, Any]] = []
    for _, _, chunk in scored:
        if is_clean_negative(store.shown(chunk)[1], operands, value, answer_text):
            clean.append(chunk)
            if len(clean) == limit:
                break
    return clean


def sample_top(
    ranked: Sequence[Mapping[str, Any]], count: int, rng: random.Random
) -> list[Mapping[str, Any]] | None:
    if len(ranked) < count:
        return None
    return rng.sample(list(ranked[: TOP_CANDIDATES * count]), count)


def distractor_pair(
    store: ChunkStore,
    allowed_tickers: set[str],
    question: str,
    section: str,
    operands: Sequence[str],
    value: Any,
    answer_text: str,
    rng: random.Random,
) -> list[Mapping[str, Any]] | None:
    others = [path for path in store.paths if ticker_of(path) in allowed_tickers]
    for path in rng.sample(others, min(DISTRACTOR_FILINGS, len(others))):
        ranked = ranked_clean(
            store,
            store.chunks(path),
            question,
            section,
            operands,
            value,
            answer_text,
            TOP_CANDIDATES * 2,
        )
        pair = sample_top(ranked, 2, rng)
        if pair is not None:
            return pair
    return None


def assemble_row(
    row_id: str,
    question: str,
    docs: Sequence[Mapping[str, Any]],
    gold_id: str | None,
    target_for: Callable[[int, str], str] | None,
    tokenizer: Any,
    rng: random.Random,
) -> dict[str, Any]:
    ordered = [prompt_doc(doc) for doc in docs]
    rng.shuffle(ordered)
    prompt = format_prompt(question, ordered, tokenizer)
    if gold_id is None or target_for is None:
        position = 0
        answer = REFUSAL_TEXT
    else:
        index = next(i for i, doc in enumerate(ordered) if doc["chunk_id"] == gold_id)
        position = index + 1
        answer = target_for(position, ordered[index]["section"])
    return {
        "id": row_id,
        "prompt": prompt,
        "answer": answer,
        "has_gold": gold_id is not None,
        "gold_position": position,
        "doc_ids": [doc["chunk_id"] for doc in ordered],
        "doc_tickers": [doc["ticker"] for doc in ordered],
    }


def split_groups(
    row_counts: Mapping[str, int], seed: int, val_fraction: float = VAL_FRACTION
) -> set[str]:
    ordered = sorted(row_counts)
    random.Random(f"{seed}:split").shuffle(ordered)
    target = val_fraction * sum(row_counts.values())
    chosen: set[str] = set()
    total = 0
    for group in ordered:
        if total >= target:
            break
        chosen.add(group)
        total += row_counts[group]
    return chosen


def token_count(text: str, tokenizer: Any) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(math.ceil(fraction * len(ordered)) - 1, len(ordered) - 1)]


def check_program(raw: Mapping[str, Any]) -> tuple[Any, str]:
    qa = raw["qa"]
    program = str(qa["program"])
    answer_text = str(qa.get("answer", ""))
    exe_ans = qa.get("exe_ans")
    if not answers_agree(answer_text, exe_ans):
        return None, "answer_disagrees"
    value = evaluate_program(program)
    if value is None or infix_expression(program) is None:
        return None, "unsupported_program"
    if isinstance(value, str) or isinstance(exe_ans, str):
        if str(value) != str(exe_ans).strip().lower():
            return None, "program_mismatch"
        return value, "ok"
    if not numeric_correct(value, float(exe_ans), ANSWER_TOLERANCE):
        return None, "program_mismatch"
    factor = scale_match(answer_text, float(exe_ans))
    percent_form = factor == 100.0 and answer_text.strip().endswith("%")
    if factor != 1.0 and not percent_form:
        return None, "scale_ambiguous"
    return value, "ok"


def select_docs(
    store: ChunkStore,
    gold: Mapping[str, Any],
    filing_chunks: Sequence[Mapping[str, Any]],
    question: str,
    operands: Sequence[str],
    value: Any,
    answer_text: str,
    allowed_tickers: set[str],
    rng: random.Random,
) -> tuple[str, list[Mapping[str, Any]], list[Mapping[str, Any]]] | str:
    layout = (
        LAYOUT_SAME_FILING if rng.random() < SAME_FILING_SHARE else LAYOUT_TWO_FILINGS
    )
    section = str(gold["section"])
    siblings = [chunk for chunk in filing_chunks if chunk["text"] != gold["text"]]
    ranked = ranked_clean(
        store,
        siblings,
        question,
        section,
        operands,
        value,
        answer_text,
        TOP_CANDIDATES * N_DOCS,
    )
    if layout == LAYOUT_SAME_FILING:
        negatives = sample_top(ranked, N_DOCS, rng)
        if negatives is None:
            return "no_hard_negatives"
        return layout, [gold, *negatives[: N_DOCS - 1]], list(negatives)
    negatives = sample_top(ranked, 2, rng)
    if negatives is None:
        return "no_hard_negatives"
    pair = distractor_pair(
        store, allowed_tickers, question, section, operands, value, answer_text, rng
    )
    if pair is None:
        return "no_distractors"
    return layout, [gold, negatives[0], *pair], [*negatives, *pair]


def build_record(
    raw: Mapping[str, Any],
    location: Mapping[str, Any],
    store: ChunkStore,
    tokenizer: Any,
    seed: int,
    with_refusal: bool,
    allowed_distractor_tickers: set[str],
    gold_only: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    value, reason = check_program(raw)
    if reason != "ok":
        return [], reason
    qa = raw["qa"]
    question = str(qa["question"])
    program = str(qa["program"])
    answer_text = str(qa.get("answer", ""))
    ticker = str(location["ticker"])
    filing_chunks = store.filing_of(str(location["chunk_id"]))
    gold = next(
        (chunk for chunk in filing_chunks if chunk["chunk_id"] == location["chunk_id"]),
        None,
    )
    if gold is None:
        return [], "gold_missing"
    operands = list(
        location.get("required_operands") or strong_operands(location["operands"])
    )
    rendered, shown = store.shown(gold)
    quotes = quote_spans(shown, operands)
    if quotes is None:
        return [], "operand_not_shown"
    if len(quotes) > MAX_QUOTES:
        return [], "too_many_quotes"
    if any(quote not in rendered for quote in quotes):
        return [], "quote_not_substring"
    unit = inherited_unit(shown, operands, program)
    rng = random.Random(f"{seed}:{raw['id']}")
    if gold_only:
        layout, answerable_docs, refusal_docs = LAYOUT_GOLD_ONLY, [gold], []
    else:
        picked = select_docs(
            store,
            gold,
            filing_chunks,
            question,
            operands,
            value,
            answer_text,
            allowed_distractor_tickers - {ticker},
            rng,
        )
        if isinstance(picked, str):
            return [], picked
        layout, answerable_docs, refusal_docs = picked

    def target_for(position: int, doc_section: str) -> str:
        return build_target(
            answer_text, program, value, quotes, position, doc_section, unit
        )

    answerable = assemble_row(
        raw["id"],
        question,
        answerable_docs,
        gold["chunk_id"],
        target_for,
        tokenizer,
        rng,
    )
    if token_count(answerable["answer"], tokenizer) > MAX_TARGET_TOKENS:
        return [], "target_too_long"
    rows = [answerable]
    if with_refusal and refusal_docs:
        rows.append(
            assemble_row(
                f"{raw['id']}#refusal",
                question,
                refusal_docs,
                None,
                None,
                tokenizer,
                rng,
            )
        )
    for row in rows:
        row["group"] = ticker
        row["layout"] = layout
    return rows, "ok"


def refusal_ids(ids: Sequence[str], seed: int, fraction: float) -> set[str]:
    share = fraction / (1 - fraction)
    ordered = sorted(ids)
    count = round(share * len(ordered))
    return set(random.Random(f"{seed}:refusal").sample(ordered, count))


def build_all(
    raw_records: Iterable[Mapping[str, Any]],
    locations: Mapping[str, Mapping[str, Any]],
    store: ChunkStore,
    tokenizer: Any,
    seed: int = DEFAULT_SEED,
    refusal_fraction: float = REFUSAL_FRACTION,
    val_fraction: float = VAL_FRACTION,
    gold_only: bool = False,
) -> tuple[list[dict[str, Any]], Counter[str], set[str]]:
    usable = sorted(
        (raw for raw in raw_records if raw["id"] in locations),
        key=lambda record: record["id"],
    )
    row_counts = Counter(str(locations[raw["id"]]["ticker"]) for raw in usable)
    val_groups = split_groups(row_counts, seed, val_fraction)
    train_groups = set(row_counts) - val_groups
    with_refusal = (
        set()
        if gold_only
        else refusal_ids([raw["id"] for raw in usable], seed, refusal_fraction)
    )
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for raw in usable:
        ticker = str(locations[raw["id"]]["ticker"])
        allowed = val_groups if ticker in val_groups else train_groups
        built, reason = build_record(
            raw,
            locations[raw["id"]],
            store,
            tokenizer,
            seed,
            raw["id"] in with_refusal,
            allowed,
            gold_only,
        )
        reasons[reason] += 1
        rows.extend(built)
    return rows, reasons, val_groups


def split_rows(
    rows: Sequence[Mapping[str, Any]], val_groups: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [dict(row) for row in rows if row["group"] not in val_groups]
    val = [dict(row) for row in rows if row["group"] in val_groups]
    return train, val


def side_tickers(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    return {ticker for row in rows for ticker in row["doc_tickers"]}


def build_stats(
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    reasons: Mapping[str, int],
    tokenizer: Any,
    seed: int,
    excluded_tickers: set[str],
) -> dict[str, Any]:
    rows = [*train, *val]
    prompt_tokens = [token_count(row["prompt"], tokenizer) for row in rows]
    total_tokens = [
        token_count(row["prompt"] + row["answer"], tokenizer) for row in rows
    ]
    answer_tokens = [
        token_count(row["answer"], tokenizer) for row in rows if row["has_gold"]
    ]
    n_refusal = sum(1 for row in rows if not row["has_gold"])
    seen = side_tickers(rows)
    return {
        "seed": seed,
        "n_rows": len(rows),
        "n_train": len(train),
        "n_val": len(val),
        "n_refusal": n_refusal,
        "refusal_fraction": n_refusal / len(rows) if rows else 0.0,
        "record_outcomes": dict(reasons),
        "layouts": dict(Counter(row["layout"] for row in rows)),
        "layouts_by_split": {
            "train": dict(Counter(row["layout"] for row in train)),
            "val": dict(Counter(row["layout"] for row in val)),
        },
        "n_train_groups": len({row["group"] for row in train}),
        "n_val_groups": len({row["group"] for row in val}),
        "n_shared_groups": len(
            {row["group"] for row in train} & {row["group"] for row in val}
        ),
        "n_tickers_in_both_splits": len(side_tickers(train) & side_tickers(val)),
        "eval_ticker_hits": sorted(
            ticker for ticker in seen if ticker.upper() in excluded_tickers
        ),
        "doc_counts": dict(Counter(len(row["doc_ids"]) for row in rows)),
        "prompt_tokens_p95": percentile(prompt_tokens, 0.95),
        "total_tokens_p95": percentile(total_tokens, 0.95),
        "total_tokens_p99": percentile(total_tokens, 0.99),
        "total_tokens_max": max(total_tokens) if total_tokens else 0,
        "chunk_cap": MAX_CHUNK_TOKENS,
        "prompt_template_hash": PROMPT_TEMPLATE_HASH,
        "answer_tokens_p95": percentile(answer_tokens, 0.95),
    }


def check_row_lengths(stats: Mapping[str, Any], limit: int = MAX_ROW_TOKENS) -> None:
    longest = stats["total_tokens_max"] + SPECIAL_TOKEN_ALLOWANCE
    if longest > limit:
        raise ValueError(
            f"longest row needs {longest} tokens with special tokens, over the "
            f"{limit}-token training sequence; the target would be cut"
        )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temp.replace(path)


def load_locations(
    sec_dir: Path, excluded_tickers: set[str] | None = None
) -> dict[str, dict[str, Any]]:
    excluded = excluded_tickers or set()
    locations = {}
    for row in read_jsonl(sec_dir / "gold_locations.jsonl"):
        if row.get("chunk_cap") != MAX_CHUNK_TOKENS:
            raise ValueError(
                f"gold location {row['id']} has chunk_cap {row.get('chunk_cap')}, "
                f"but the prompt renders {MAX_CHUNK_TOKENS} tokens per chunk; "
                "re-run scripts/locate_finqa_gold.py"
            )
        if row.get("status") != "ok" or finqa_key(row["id"]) is None:
            continue
        if str(row["ticker"]).upper() in excluded:
            continue
        locations[row["id"]] = row
    return locations


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=RAW_PATH)
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--sec-dir", default=DEFAULT_SEC_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gold-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from src.rag.chunker import get_tokenizer

    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args(argv)
    set_seed(args.seed)
    sec_dir = Path(args.sec_dir)
    out_dir = Path(args.out_dir)
    excluded = eval_tickers(json.loads(Path(args.manifest).read_text()))
    tokenizer = get_tokenizer()
    locations = load_locations(sec_dir, excluded)
    raw_records = json.loads(Path(args.raw).read_text())
    if args.limit is not None:
        ids = sorted(locations)[: args.limit]
        locations = {record_id: locations[record_id] for record_id in ids}
    store = ChunkStore(
        sec_dir, lambda text: truncate_to_tokens(text, tokenizer), excluded
    )
    rows, reasons, val_groups = build_all(
        raw_records, locations, store, tokenizer, args.seed, gold_only=args.gold_only
    )
    train, val = split_rows(rows, val_groups)
    stats = build_stats(train, val, reasons, tokenizer, args.seed, excluded)
    if stats["eval_ticker_hits"]:
        raise ValueError(f"FinanceBench companies in rows: {stats['eval_ticker_hits']}")
    check_row_lengths(stats, SFT_MAX_ROW_TOKENS if args.gold_only else MAX_ROW_TOKENS)
    prefix = "sft_v2" if args.gold_only else "raft_v2"
    write_jsonl(out_dir / f"{prefix}_train.jsonl", train)
    write_jsonl(out_dir / f"{prefix}_val.jsonl", val)
    (out_dir / f"{prefix}_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
    logger.info("%s: %s", prefix, json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
