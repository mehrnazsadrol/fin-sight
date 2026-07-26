from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

FINQA_PATH = "data/finqa_train_clean.jsonl"
FINANCEBENCH_PATH = "data/financebench_eval.jsonl"
COMPANY_TICKERS_PATH = "data/company_tickers.json"
DEFAULT_REPORT_PATH = "data/contamination_report.txt"
JACCARD_FAIL_THRESHOLD = 0.7
JACCARD_NEAR_MISS_THRESHOLD = 0.6

COMPANY_ALIASES = {
    "AMD": "AMD",
    "Activision Blizzard": "ATVI",
    "Foot Locker": "FL",
    "JPMorgan": "JPM",
}

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9 ]")
_CORP_SUFFIX_PATTERN = re.compile(
    r"\b(inc|corp|corporation|incorporated|co|company|holdings|holding"
    r"|plc|ltd|the|group|com|new)\b"
)


def normalize_question(text: str) -> str:
    lowered = _NON_ALNUM_PATTERN.sub(" ", text.lower())
    return " ".join(lowered.split())


def token_set(text: str) -> frozenset[str]:
    return frozenset(normalize_question(text).split())


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def normalize_company_name(name: str) -> str:
    lowered = _NON_ALNUM_PATTERN.sub(" ", name.lower())
    stripped = _CORP_SUFFIX_PATTERN.sub(" ", lowered)
    return " ".join(stripped.split())


class CompanyResolver:
    def __init__(self, sec_entries: Sequence[Mapping[str, Any]]) -> None:
        self._normalized_titles: list[tuple[str, str]] = []
        self._exact: dict[str, str] = {}
        for entry in sec_entries:
            normalized = normalize_company_name(str(entry["title"]))
            ticker = str(entry["ticker"])
            self._normalized_titles.append((normalized, ticker))
            self._exact.setdefault(normalized, ticker)

    def resolve(self, company: str) -> str | None:
        if company in COMPANY_ALIASES:
            return COMPANY_ALIASES[company]
        normalized = normalize_company_name(company)
        if normalized in self._exact:
            return self._exact[normalized]
        prefix_matches = [
            (len(title), ticker)
            for title, ticker in self._normalized_titles
            if title.startswith(normalized + " ")
        ]
        if prefix_matches:
            return min(prefix_matches)[1]
        return None


def parse_finqa_ticker_year(record_id: str) -> tuple[str, int] | None:
    parts = record_id.split("/")
    if len(parts) < 2:
        return None
    ticker, year = parts[0], parts[1]
    if not year.isdigit():
        return None
    return ticker, int(year)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def find_question_overlap(
    finqa_records: Sequence[Mapping[str, Any]],
    fb_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fb_sets = [(fb, token_set(str(fb["question"]))) for fb in fb_records]
    flagged: list[dict[str, Any]] = []
    near_misses: list[dict[str, Any]] = []
    for finqa in finqa_records:
        finqa_set = token_set(str(finqa["question"]))
        for fb, fb_set in fb_sets:
            score = jaccard(finqa_set, fb_set)
            if score < JACCARD_NEAR_MISS_THRESHOLD:
                continue
            pair = {
                "finqa_id": finqa["id"],
                "financebench_id": fb["question_id"],
                "jaccard": score,
                "finqa_question": finqa["question"],
                "financebench_question": fb["question"],
            }
            if score > JACCARD_FAIL_THRESHOLD:
                flagged.append(pair)
            else:
                near_misses.append(pair)
    return flagged, near_misses


def find_doc_overlap(
    finqa_records: Sequence[Mapping[str, Any]],
    fb_records: Sequence[Mapping[str, Any]],
    resolver: CompanyResolver,
) -> tuple[list[dict[str, Any]], list[str]]:
    finqa_counts: dict[tuple[str, int], int] = {}
    for record in finqa_records:
        parsed = parse_finqa_ticker_year(str(record["id"]))
        if parsed is not None:
            finqa_counts[parsed] = finqa_counts.get(parsed, 0) + 1
    fb_counts: dict[tuple[str, int], dict[str, Any]] = {}
    unmatched: set[str] = set()
    for record in fb_records:
        company = str(record["company"])
        ticker = resolver.resolve(company)
        if ticker is None:
            unmatched.add(company)
            continue
        key = (ticker, int(record["fiscal_year"]))
        entry = fb_counts.setdefault(
            key, {"company": company, "financebench_questions": 0}
        )
        entry["financebench_questions"] += 1
    overlaps = [
        {
            "ticker": ticker,
            "year": year,
            "company": fb_counts[(ticker, year)]["company"],
            "finqa_records": finqa_counts[(ticker, year)],
            "financebench_questions": fb_counts[(ticker, year)][
                "financebench_questions"
            ],
        }
        for (ticker, year) in sorted(set(finqa_counts) & set(fb_counts))
    ]
    return overlaps, sorted(unmatched)


def find_numeric_crossref(
    finqa_records: Sequence[Mapping[str, Any]],
    fb_records: Sequence[Mapping[str, Any]],
    resolver: CompanyResolver,
) -> list[dict[str, Any]]:
    finqa_by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for record in finqa_records:
        if record.get("gold_answer_numeric") is None:
            continue
        parsed = parse_finqa_ticker_year(str(record["id"]))
        if parsed is not None:
            finqa_by_key.setdefault(parsed, []).append(record)
    matches: list[dict[str, Any]] = []
    for fb in fb_records:
        if fb.get("gold_answer_numeric") is None:
            continue
        ticker = resolver.resolve(str(fb["company"]))
        if ticker is None:
            continue
        key = (ticker, int(fb["fiscal_year"]))
        for finqa in finqa_by_key.get(key, []):
            if finqa["gold_answer_numeric"] == fb["gold_answer_numeric"]:
                matches.append(
                    {
                        "finqa_id": finqa["id"],
                        "financebench_id": fb["question_id"],
                        "ticker": ticker,
                        "year": key[1],
                        "value": fb["gold_answer_numeric"],
                    }
                )
    return matches


def write_report(
    path: str | Path,
    flagged: Sequence[Mapping[str, Any]],
    near_misses: Sequence[Mapping[str, Any]],
    doc_overlaps: Sequence[Mapping[str, Any]],
    numeric_matches: Sequence[Mapping[str, Any]],
    unmatched_companies: Sequence[str],
    finqa_count: int,
    fb_count: int,
) -> None:
    lines = [
        "FinSight contamination report: FinQA train vs FinanceBench",
        "Scope: the gate fails only on question-level Jaccard overlap "
        f"(> {JACCARD_FAIL_THRESHOLD}). Document overlap and numeric "
        "cross-ref sections are logged for transparency but are not gated.",
        f"FinQA train records: {finqa_count}",
        f"FinanceBench questions: {fb_count}",
        "",
        f"[1] Question pairs with Jaccard > {JACCARD_FAIL_THRESHOLD} "
        f"(FAIL if any): {len(flagged)}",
    ]
    for pair in flagged:
        lines.append(
            f"  {pair['finqa_id']} | {pair['financebench_id']} | "
            f"J={pair['jaccard']:.3f}"
        )
        lines.append(f"    finqa: {pair['finqa_question']}")
        lines.append(f"    financebench: {pair['financebench_question']}")
    lines += [
        "",
        f"[2] Near-miss question pairs "
        f"({JACCARD_NEAR_MISS_THRESHOLD} <= Jaccard <= "
        f"{JACCARD_FAIL_THRESHOLD}, review manually): {len(near_misses)}",
    ]
    for pair in near_misses:
        lines.append(
            f"  {pair['finqa_id']} | {pair['financebench_id']} | "
            f"J={pair['jaccard']:.3f}"
        )
        lines.append(f"    finqa: {pair['finqa_question']}")
        lines.append(f"    financebench: {pair['financebench_question']}")
    lines += [
        "",
        f"[3] Company+year present in both datasets (log-only): "
        f"{len(doc_overlaps)}",
    ]
    for overlap in doc_overlaps:
        lines.append(
            f"  {overlap['ticker']} {overlap['year']} ({overlap['company']}): "
            f"finqa_records={overlap['finqa_records']} "
            f"financebench_questions={overlap['financebench_questions']}"
        )
    lines += [
        "",
        f"[4] Numeric answers equal for same company+year (log-only): "
        f"{len(numeric_matches)}",
    ]
    for match in numeric_matches:
        lines.append(
            f"  {match['finqa_id']} | {match['financebench_id']} | "
            f"{match['ticker']} {match['year']} | value={match['value']}"
        )
    lines += [
        "",
        f"[5] FinanceBench companies with no ticker match "
        f"(excluded from [3] and [4]): {len(unmatched_companies)}",
    ]
    for company in unmatched_companies:
        lines.append(f"  {company}")
    lines.append("")
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = report_path.with_suffix(".tmp")
    temp_path.write_text("\n".join(lines))
    temp_path.replace(report_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finqa", default=FINQA_PATH)
    parser.add_argument("--financebench", default=FINANCEBENCH_PATH)
    parser.add_argument("--tickers", default=COMPANY_TICKERS_PATH)
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    finqa_records = load_jsonl(args.finqa)
    fb_records = load_jsonl(args.financebench)
    with Path(args.tickers).open() as handle:
        resolver = CompanyResolver(list(json.load(handle).values()))
    flagged, near_misses = find_question_overlap(finqa_records, fb_records)
    doc_overlaps, unmatched = find_doc_overlap(finqa_records, fb_records, resolver)
    numeric_matches = find_numeric_crossref(finqa_records, fb_records, resolver)
    write_report(
        args.report,
        flagged,
        near_misses,
        doc_overlaps,
        numeric_matches,
        unmatched,
        len(finqa_records),
        len(fb_records),
    )
    logger.info(
        "Question pairs > %.1f: %d | near-misses: %d | company+year overlaps: "
        "%d | numeric matches: %d | unmatched companies: %d",
        JACCARD_FAIL_THRESHOLD,
        len(flagged),
        len(near_misses),
        len(doc_overlaps),
        len(numeric_matches),
        len(unmatched),
    )
    logger.info("Report written to %s", args.report)
    if flagged:
        logger.error(
            "CONTAMINATION DETECTED: %d question pairs exceed Jaccard %.1f",
            len(flagged),
            JACCARD_FAIL_THRESHOLD,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
